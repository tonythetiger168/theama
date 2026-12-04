# SPDX-License-Identifier: Apache-2.0
"""Parallel audio DiT with bidirectional A/V cross-attention bridges.

Architecture pattern (clean-room, ideas only): asymmetric dual-stream DiT as
in LTX-2.5 — each modality keeps its own self-attention stream, with a
bidirectional cross-attention bridge every N layers and modality-aware CFG.
Permissive reference implementations to consult while coding: Kandinsky 6.0
(MIT, 44.1kHz + lip-sync) and MAGI-2 (Apache-2.0). No H3/LTX weights, code,
or outputs are used anywhere in Theama.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from theama.model.rope3d import apply_rope, rope_1d


class HeadRMSNorm(nn.Module):
    """Per-head RMSNorm over the head dim (learnable scale, init 1)."""

    def __init__(self, head_dim: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(head_dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x32 = x.float()
        x32 = x32 * torch.rsqrt(x32.pow(2).mean(-1, keepdim=True) + self.eps)
        return (x32 * self.weight.float()).to(x.dtype)


def _rotate_time(x: torch.Tensor, pos: torch.Tensor, theta: float) -> torch.Tensor:
    """Rotate the largest even prefix of the head dim by time (partial RoPE).

    Odd or tiny head dims (e.g. the latent-grid a2v query at 16 or 48
    channels / 16 heads) rotate what they can; a head dim of 1 is left as is.
    """
    rot = x.shape[-1] - x.shape[-1] % 2
    if rot == 0:
        return x
    angles = rope_1d(pos.to(x.device), rot, theta)
    if rot == x.shape[-1]:
        return apply_rope(x, angles)
    return torch.cat([apply_rope(x[..., :rot], angles), x[..., rot:].float()], dim=-1)


def mha_attend(
    mha: nn.MultiheadAttention,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    *,
    q_pos: torch.Tensor | None = None,
    k_pos: torch.Tensor | None = None,
    q_norm: nn.Module | None = None,
    k_norm: nn.Module | None = None,
    rope_theta: float = 10000.0,
) -> torch.Tensor:
    """``nn.MultiheadAttention`` math with optional QK-norm and 1-D time RoPE.

    Reuses ``mha``'s own projection weights (so checkpoints and the bridge
    LoRA on ``out_proj`` keep working). With no norms and no positions it
    reproduces ``mha(query, key, value)[0]`` (dropout must be 0).

    MAGI-2-style alignment (clean-room): q/k are RMS-normalised per head
    (``q_norm``/``k_norm``, one per modality), then rotated by their shared
    timeline coordinate (``q_pos``/``k_pos``, shape ``(L,)``) so attention
    between an audio token and a video token depends on their time offset.
    """
    if mha.dropout and mha.training:
        raise NotImplementedError("mha_attend does not implement attention dropout")
    if not mha.batch_first:
        raise ValueError("mha_attend expects batch_first=True attention modules")
    embed = mha.embed_dim
    heads = mha.num_heads
    head_dim = embed // heads
    if mha._qkv_same_embed_dim:
        w_q, w_k, w_v = mha.in_proj_weight.chunk(3)
    else:
        w_q, w_k, w_v = mha.q_proj_weight, mha.k_proj_weight, mha.v_proj_weight
    b_q = b_k = b_v = None
    if mha.in_proj_bias is not None:
        b_q, b_k, b_v = mha.in_proj_bias.chunk(3)

    def split(x: torch.Tensor) -> torch.Tensor:
        batch, length, _ = x.shape
        return x.view(batch, length, heads, head_dim).transpose(1, 2)

    q = split(F.linear(query, w_q, b_q))
    k = split(F.linear(key, w_k, b_k))
    v = split(F.linear(value, w_v, b_v))
    if q_norm is not None:
        q = q_norm(q)
    if k_norm is not None:
        k = k_norm(k)
    if (q_pos is None) != (k_pos is None):
        raise ValueError("pass both q_pos and k_pos, or neither")
    if q_pos is not None:
        if q_pos.shape != (q.shape[2],) or k_pos.shape != (k.shape[2],):
            raise ValueError(
                f"time positions {tuple(q_pos.shape)}/{tuple(k_pos.shape)} do not match "
                f"sequence lengths {q.shape[2]}/{k.shape[2]}"
            )
        q = _rotate_time(q, q_pos, rope_theta).to(v.dtype)
        k = _rotate_time(k, k_pos, rope_theta).to(v.dtype)
    out = F.scaled_dot_product_attention(q, k, v)
    batch, _, length, _ = out.shape
    return mha.out_proj(out.transpose(1, 2).reshape(batch, length, embed))


class CrossModalBridge(nn.Module):
    """Bidirectional cross-attention between video and audio token streams.

    Set ``norm_video_kv`` when the video tokens are un-normalised backbone
    hidden states (``wan_blocks`` internal bridging). Wan block activations
    arrive ~40x larger than VAE latents; feeding them raw as v2a
    cross-attention keys/values blows up the audio stream (issue #4 RunPod
    smoke: audio loss 79.0 / grad norm 94.0, ~40x the latent-grid path). The
    flag applies a parameter-free per-token LayerNorm to the video tokens
    used as v2a keys/values only — the a2v direction and the video residual
    keep the raw hidden states, so the frozen backbone stream is untouched.
    Leave it False for the latent-grid path: VAE latents are already ~unit
    scale and their per-token channel statistics carry content.

    MAGI-2-style alignment options (both default off = previous behaviour):

    - ``time_rope``: rotate cross-attention q/k by a shared A/V timeline
      coordinate (video-latent frames; see ``rope3d.audio_token_time_positions``).
      Without it the bridge is permutation-invariant in time: an audio token
      cannot tell which video frame it is attending to. ``forward`` then
      requires ``v_pos``/``a_pos``.
    - ``qk_norm``: per-modality, per-head RMSNorm on q and k before RoPE,
      bounding attention logits whatever the input scale (complements
      ``norm_video_kv`` for issue #4).
    """

    def __init__(self, video_dim: int, audio_dim: int, heads: int = 16,
                 norm_video_kv: bool = False, time_rope: bool = False,
                 qk_norm: bool = False, rope_theta: float = 10000.0):
        super().__init__()
        self.v2a = nn.MultiheadAttention(audio_dim, heads, kdim=video_dim, vdim=video_dim,
                                         batch_first=True)
        self.a2v = nn.MultiheadAttention(video_dim, heads, kdim=audio_dim, vdim=audio_dim,
                                         batch_first=True)
        self.v_norm = nn.LayerNorm(video_dim)
        self.a_norm = nn.LayerNorm(audio_dim)
        self.norm_video_kv = bool(norm_video_kv)
        self.time_rope = bool(time_rope)
        self.qk_norm = bool(qk_norm)
        self.rope_theta = float(rope_theta)
        if self.qk_norm:
            # one norm per (direction, modality): q of v2a is audio, k is video
            self.v2a_q_norm = HeadRMSNorm(audio_dim // heads)
            self.v2a_k_norm = HeadRMSNorm(audio_dim // heads)
            self.a2v_q_norm = HeadRMSNorm(video_dim // heads)
            self.a2v_k_norm = HeadRMSNorm(video_dim // heads)

    @property
    def uses_custom_attention(self) -> bool:
        return self.time_rope or self.qk_norm

    def forward(
        self,
        v: torch.Tensor,
        a: torch.Tensor,
        v_pos: torch.Tensor | None = None,
        a_pos: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """v: (B, Tv, Dv), a: (B, Ta, Da). Returns updated (v, a) with residual adds.

        ``v_pos``/``a_pos``: ``(Tv,)``/``(Ta,)`` shared-timeline coordinates,
        required when ``time_rope`` is on and ignored otherwise.
        """
        v_kv = F.layer_norm(v, self.v_norm.normalized_shape) if self.norm_video_kv else v
        if not self.uses_custom_attention:
            dv, _ = self.a2v(self.v_norm(v), a, a)
            da, _ = self.v2a(self.a_norm(a), v_kv, v_kv)
            return v + dv, a + da
        if self.time_rope:
            if v_pos is None or a_pos is None:
                raise ValueError("time_rope bridge needs v_pos and a_pos (shared A/V timeline)")
        else:
            v_pos = a_pos = None
        norms = {}
        if self.qk_norm:
            norms = {
                "a2v": (self.a2v_q_norm, self.a2v_k_norm),
                "v2a": (self.v2a_q_norm, self.v2a_k_norm),
            }
        a2v_q, a2v_k = norms.get("a2v", (None, None))
        v2a_q, v2a_k = norms.get("v2a", (None, None))
        dv = mha_attend(self.a2v, self.v_norm(v), a, a, q_pos=v_pos, k_pos=a_pos,
                        q_norm=a2v_q, k_norm=a2v_k, rope_theta=self.rope_theta)
        da = mha_attend(self.v2a, self.a_norm(a), v_kv, v_kv, q_pos=a_pos, k_pos=v_pos,
                        q_norm=v2a_q, k_norm=v2a_k, rope_theta=self.rope_theta)
        return v + dv, a + da


class SwiGLUMLP(nn.Module):
    """SwiGLU MLP; hidden width 8/3·dim keeps parameter parity with the 4× GELU MLP."""

    def __init__(self, dim: int):
        super().__init__()
        hidden = dim * 8 // 3
        self.hidden = hidden
        self.w12 = nn.Linear(dim, hidden * 2)
        self.w3 = nn.Linear(hidden, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        a, b = self.w12(x).chunk(2, dim=-1)
        return self.w3(F.silu(a) * b)


class AudioDiTBlock(nn.Module):
    """Single audio-stream DiT block (self-attention + MLP, adaLN modulation).

    All opt-in architecture upgrades default off, keeping the module graph and
    state_dict bit-identical to the pre-flag architecture:

    - ``qk_norm``: per-head RMSNorm on self-attention q/k (same ``HeadRMSNorm``
      as the bridges). Self-attention logits are otherwise unbounded, the same
      loss-scale risk class the bridge ``qk_norm`` closed for issue #4.
    - ``adaln_zero``: zero-initialise the adaLN modulation weights, so every
      block starts as an exact identity in the residual stream (adaLN-Zero
      from the DiT line; stabilises warmup of the bridge LoRA phase).
    - ``swiglu``: SwiGLU MLP (~parameter parity with the 4× GELU MLP).
    """

    def __init__(self, dim: int, heads: int, time_rope: bool = False,
                 qk_norm: bool = False, adaln_zero: bool = False,
                 swiglu: bool = False, rope_theta: float = 10000.0):
        super().__init__()
        self.time_rope = bool(time_rope)
        self.qk_norm = bool(qk_norm)
        self.rope_theta = float(rope_theta)
        self.norm1 = nn.LayerNorm(dim, elementwise_affine=False)
        self.attn = nn.MultiheadAttention(dim, heads, batch_first=True)
        self.norm2 = nn.LayerNorm(dim, elementwise_affine=False)
        if swiglu:
            self.mlp = SwiGLUMLP(dim)
        else:
            self.mlp = nn.Sequential(nn.Linear(dim, dim * 4), nn.GELU(), nn.Linear(dim * 4, dim))
        self.adaln = nn.Linear(dim, dim * 6)  # scale/shift/gate x2 — conditioned on timestep+text
        if adaln_zero:
            nn.init.zeros_(self.adaln.weight)
            nn.init.zeros_(self.adaln.bias)
        if self.qk_norm:
            self.q_norm = HeadRMSNorm(dim // heads)
            self.k_norm = HeadRMSNorm(dim // heads)

    def forward(self, x: torch.Tensor, cond: torch.Tensor,
                pos: torch.Tensor | None = None) -> torch.Tensor:
        """``pos``: ``(T,)`` audio timeline coordinates; required iff ``time_rope``."""
        s1, b1, g1, s2, b2, g2 = self.adaln(cond).chunk(6, dim=-1)
        h = self.norm1(x) * (1 + s1[:, None]) + b1[:, None]
        if self.time_rope or self.qk_norm:
            if self.time_rope:
                if pos is None:
                    raise ValueError("time_rope audio block needs audio time positions")
                q_pos = k_pos = pos
            else:
                q_pos = k_pos = None
            attn = mha_attend(self.attn, h, h, h, q_pos=q_pos, k_pos=k_pos,
                              q_norm=self.q_norm if self.qk_norm else None,
                              k_norm=self.k_norm if self.qk_norm else None,
                              rope_theta=self.rope_theta)
        else:
            attn = self.attn(h, h, h)[0]
        x = x + g1[:, None] * attn
        h = self.norm2(x) * (1 + s2[:, None]) + b2[:, None]
        return x + g2[:, None] * self.mlp(h)


class AudioDiT(nn.Module):
    """Parallel audio stream DiT operating on DAC 44.1kHz stereo latents.

    Bridges into the video stream every `bridge_every` layers. The video
    stream itself lives in the Wan 2.2 backbone; this module owns only the
    audio tokens and the bridges (trained first via LoRA on bridges, M2).

    ``norm_video_kv`` must be True for ``wan_blocks`` internal bridging
    (Wan hidden states are un-normalised; see CrossModalBridge) and False
    for the default latent-grid path.

    ``time_rope`` (MAGI-2-style shared A/V timeline) rotates the audio
    self-attention and every bridge cross-attention by time; callers then pass
    ``a_pos`` (and ``v_pos`` for bridges). ``qk_norm`` adds per-modality
    QK RMSNorm in the bridges. Both default off (previous behaviour).

    Audio-stream architecture upgrades (all default off, previous behaviour):
    ``self_qk_norm`` bounds self-attention logits per head,
    ``adaln_zero`` starts every block as an exact residual identity, and
    ``swiglu`` swaps the MLP for a ~parameter-parity SwiGLU.
    """

    def __init__(self, dim: int = 1024, layers: int = 12, heads: int = 16,
                 video_dim: int = 5120, bridge_every: int = 3, latent_dim: int = 128,
                 norm_video_kv: bool = False, time_rope: bool = False,
                 qk_norm: bool = False, self_qk_norm: bool = False,
                 adaln_zero: bool = False, swiglu: bool = False,
                 rope_theta: float = 10000.0):
        super().__init__()
        self.bridge_every = bridge_every
        self.time_rope = bool(time_rope)
        self.in_proj = nn.Linear(latent_dim, dim)
        self.blocks = nn.ModuleList(
            AudioDiTBlock(dim, heads, time_rope=time_rope, qk_norm=self_qk_norm,
                          adaln_zero=adaln_zero, swiglu=swiglu, rope_theta=rope_theta)
            for _ in range(layers)
        )
        self.bridges = nn.ModuleList(
            CrossModalBridge(video_dim, dim, heads, norm_video_kv=norm_video_kv,
                             time_rope=time_rope, qk_norm=qk_norm, rope_theta=rope_theta)
            for _ in range(layers // bridge_every)
        )
        self.out = nn.Linear(dim, latent_dim)

    def start_stream(self, a_latent: torch.Tensor) -> torch.Tensor:
        """Project DAC tokens into the audio DiT stream."""
        return self.in_proj(a_latent)

    def advance_to_bridge(
        self, a: torch.Tensor, cond: torch.Tensor, bridge_index: int,
        a_pos: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Run the audio-block segment immediately preceding one bridge.

        Wan's internal-bridge adapter calls this from successive backbone-block
        hooks. Advancing in segments (rather than precomputing the whole audio
        stream) keeps later audio blocks downstream of every earlier ``v2a``
        update, so both bridge directions receive useful gradients.
        """
        if not 0 <= bridge_index < len(self.bridges):
            raise IndexError(f"bridge index {bridge_index} out of range")
        start = bridge_index * self.bridge_every
        for block in self.blocks[start : start + self.bridge_every]:
            a = block(a, cond, a_pos)
        return a

    def finish_stream(self, a: torch.Tensor, cond: torch.Tensor,
                      a_pos: torch.Tensor | None = None) -> torch.Tensor:
        """Run any trailing audio blocks and project back to DAC latent size."""
        start = len(self.bridges) * self.bridge_every
        for block in self.blocks[start:]:
            a = block(a, cond, a_pos)
        return self.out(a)

    def forward(self, a_latent: torch.Tensor, v_tokens: torch.Tensor,
                cond: torch.Tensor, v_pos: torch.Tensor | None = None,
                a_pos: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        """One denoising step on the audio stream; returns (audio_eps, updated video tokens).

        ``v_pos``/``a_pos`` are shared-timeline coordinates (required iff
        ``time_rope``; build them with ``rope3d.video_token_time_positions`` /
        ``rope3d.audio_token_time_positions``).
        """
        a = self.start_stream(a_latent)
        for bridge_index, bridge in enumerate(self.bridges):
            a = self.advance_to_bridge(a, cond, bridge_index, a_pos)
            v_tokens, a = bridge(v_tokens, a, v_pos, a_pos)
        return self.finish_stream(a, cond, a_pos), v_tokens
