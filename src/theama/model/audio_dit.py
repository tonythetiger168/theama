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


class TimestepEmbedder(nn.Module):
    """Sinusoidal timestep embedding followed by a 2-layer SiLU MLP (DiT style)."""

    def __init__(self, dim: int, freq_dim: int = 256, scale: float = 1000.0):
        super().__init__()
        self.freq_dim = int(freq_dim)
        self.scale = float(scale)
        self.mlp = nn.Sequential(
            nn.Linear(self.freq_dim, dim),
            nn.SiLU(),
            nn.Linear(dim, dim),
        )

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        half = self.freq_dim // 2
        freq = torch.exp(
            -torch.log(torch.tensor(10000.0, device=t.device, dtype=torch.float32))
            * torch.arange(half, device=t.device, dtype=torch.float32)
            / half
        )
        angles = t.detach().float()[:, None] * self.scale * freq[None, :]
        emb = torch.cat((angles.sin(), angles.cos()), dim=-1)
        if emb.shape[-1] != self.freq_dim:
            emb = F.pad(emb, (0, self.freq_dim - emb.shape[-1]))
        w_dtype = self.mlp[0].weight.dtype
        return self.mlp(emb.to(dtype=w_dtype))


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

    Additional architectural options (all default off for backward
    compatibility with existing checkpoints/tests; enabled in M2 configs):

    - ``time_rope``: rotate cross-attention q/k by a shared A/V timeline
      coordinate (video-latent frames; see ``rope3d.audio_token_time_positions``).
    - ``qk_norm``: per-modality, per-head RMSNorm on q and k before RoPE.
    - ``zero_init``: zero-initialize both ``a2v.out_proj`` and ``v2a.out_proj``
      (and ``v_out_proj`` when ``bridge_inner_dim`` is set) so the bridge is an
      exact identity at step 0 — frozen Wan video tokens are 100% unperturbed
      before training, while LoRA ``lora_b`` still receives non-zero gradients
      on step 1.
    - ``norm_audio_kv``: apply ``a_norm`` to audio keys/values in ``a2v`` so
      unbounded audio residual growth cannot destabilize video updates.
    - ``bridge_inner_dim``: project narrow video tokens (e.g. 16-ch A14B or
      48-ch TI2V-5B latents on the ``latent_pre_backbone`` path) to a wider
      attention width before ``a2v``/``v2a`` so ``head_dim`` never degenerates
      to 1 or 3 (where ``qk_norm`` collapses to +/-1 and RoPE cannot rotate).
    """

    def __init__(self, video_dim: int, audio_dim: int, heads: int = 16,
                 norm_video_kv: bool = False, time_rope: bool = False,
                 qk_norm: bool = False, rope_theta: float = 10000.0,
                 zero_init: bool = False, norm_audio_kv: bool = False,
                 bridge_inner_dim: int | None = None):
        super().__init__()
        self.video_dim = int(video_dim)
        self.audio_dim = int(audio_dim)
        self.bridge_inner_dim = int(bridge_inner_dim) if bridge_inner_dim is not None else None
        attn_video_dim = self.bridge_inner_dim if self.bridge_inner_dim is not None else self.video_dim
        if attn_video_dim % heads != 0:
            raise ValueError(
                f"bridge video attention dim {attn_video_dim} must be divisible by heads={heads}"
            )
        if self.bridge_inner_dim is not None:
            self.v_in_proj = nn.Linear(self.video_dim, attn_video_dim)
            self.v_out_proj = nn.Linear(attn_video_dim, self.video_dim)
        else:
            self.v_in_proj = None
            self.v_out_proj = None
        self.v2a = nn.MultiheadAttention(audio_dim, heads, kdim=attn_video_dim,
                                         vdim=attn_video_dim, batch_first=True)
        self.a2v = nn.MultiheadAttention(attn_video_dim, heads, kdim=audio_dim,
                                         vdim=audio_dim, batch_first=True)
        self.v_norm = nn.LayerNorm(self.video_dim)
        self.a_norm = nn.LayerNorm(audio_dim)
        self.norm_video_kv = bool(norm_video_kv)
        self.norm_audio_kv = bool(norm_audio_kv)
        self.time_rope = bool(time_rope)
        self.qk_norm = bool(qk_norm)
        self.zero_init = bool(zero_init)
        self.rope_theta = float(rope_theta)
        if self.qk_norm:
            # one norm per (direction, modality): q of v2a is audio, k is video
            self.v2a_q_norm = HeadRMSNorm(audio_dim // heads)
            self.v2a_k_norm = HeadRMSNorm(audio_dim // heads)
            self.a2v_q_norm = HeadRMSNorm(attn_video_dim // heads)
            self.a2v_k_norm = HeadRMSNorm(attn_video_dim // heads)
        if self.zero_init:
            nn.init.zeros_(self.a2v.out_proj.weight)
            if self.a2v.out_proj.bias is not None:
                nn.init.zeros_(self.a2v.out_proj.bias)
            nn.init.zeros_(self.v2a.out_proj.weight)
            if self.v2a.out_proj.bias is not None:
                nn.init.zeros_(self.v2a.out_proj.bias)
            if self.v_out_proj is not None and self.v_out_proj.bias is not None:
                nn.init.zeros_(self.v_out_proj.bias)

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
        v_q = self.v_norm(v)
        v_kv = F.layer_norm(v, self.v_norm.normalized_shape) if self.norm_video_kv else v
        if self.v_in_proj is not None:
            v_q = self.v_in_proj(v_q)
            v_kv = self.v_in_proj(v_kv)
        a_q = self.a_norm(a)
        a_kv = a_q if self.norm_audio_kv else a
        if not self.uses_custom_attention:
            dv, _ = self.a2v(v_q, a_kv, a_kv)
            da, _ = self.v2a(a_q, v_kv, v_kv)
            if self.v_out_proj is not None:
                dv = self.v_out_proj(dv)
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
        dv = mha_attend(self.a2v, v_q, a_kv, a_kv, q_pos=v_pos, k_pos=a_pos,
                        q_norm=a2v_q, k_norm=a2v_k, rope_theta=self.rope_theta)
        da = mha_attend(self.v2a, a_q, v_kv, v_kv, q_pos=a_pos, k_pos=v_pos,
                        q_norm=v2a_q, k_norm=v2a_k, rope_theta=self.rope_theta)
        if self.v_out_proj is not None:
            dv = self.v_out_proj(dv)
        return v + dv, a + da


class AudioDiTBlock(nn.Module):
    """Single audio-stream DiT block (self-attention + optional text cross-attn + MLP, adaLN)."""

    def __init__(self, dim: int, heads: int, time_rope: bool = False,
                 rope_theta: float = 10000.0, adaln_zero: bool = False,
                 text_dim: int | None = None, qk_norm: bool = False):
        super().__init__()
        self.time_rope = bool(time_rope)
        self.rope_theta = float(rope_theta)
        self.adaln_zero = bool(adaln_zero)
        self.qk_norm = bool(qk_norm)
        self.text_dim = int(text_dim) if text_dim is not None else None
        self.norm1 = nn.LayerNorm(dim, elementwise_affine=False)
        self.attn = nn.MultiheadAttention(dim, heads, batch_first=True)
        if self.qk_norm:
            self.self_q_norm = HeadRMSNorm(dim // heads)
            self.self_k_norm = HeadRMSNorm(dim // heads)
        else:
            self.self_q_norm = None
            self.self_k_norm = None
        if self.text_dim is not None:
            self.text_norm = nn.LayerNorm(dim, elementwise_affine=False)
            self.text_attn = nn.MultiheadAttention(
                dim, heads, kdim=self.text_dim, vdim=self.text_dim, batch_first=True
            )
            if self.adaln_zero:
                nn.init.zeros_(self.text_attn.out_proj.weight)
                if self.text_attn.out_proj.bias is not None:
                    nn.init.zeros_(self.text_attn.out_proj.bias)
        else:
            self.text_norm = None
            self.text_attn = None
        self.norm2 = nn.LayerNorm(dim, elementwise_affine=False)
        self.mlp = nn.Sequential(nn.Linear(dim, dim * 4), nn.GELU(), nn.Linear(dim * 4, dim))
        self.adaln = nn.Linear(dim, dim * 6)  # scale/shift/gate x2 — conditioned on timestep+text
        if self.adaln_zero:
            nn.init.zeros_(self.adaln.weight)
            nn.init.zeros_(self.adaln.bias)

    def forward(
        self,
        x: torch.Tensor,
        cond: torch.Tensor,
        pos: torch.Tensor | None = None,
        text_tokens: torch.Tensor | None = None,
        text_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """``pos``: ``(T,)`` audio timeline coordinates; required iff ``time_rope``.

        ``text_tokens``: optional ``(B, L, text_dim)`` token-level text
        embeddings for dialogue/speech-content conditioning.
        ``text_mask``: optional ``(B, L)`` valid-token mask (1/True = valid).
        """
        c = F.silu(cond) if self.adaln_zero else cond
        s1, b1, g1, s2, b2, g2 = self.adaln(c).chunk(6, dim=-1)
        h = self.norm1(x) * (1 + s1[:, None]) + b1[:, None]
        if self.time_rope or self.qk_norm:
            if self.time_rope and pos is None:
                raise ValueError("time_rope audio block needs audio time positions")
            use_pos = pos if self.time_rope else None
            attn = mha_attend(
                self.attn, h, h, h,
                q_pos=use_pos, k_pos=use_pos,
                q_norm=self.self_q_norm, k_norm=self.self_k_norm,
                rope_theta=self.rope_theta,
            )
        else:
            attn = self.attn(h, h, h)[0]
        x = x + g1[:, None] * attn
        if self.text_attn is not None and text_tokens is not None:
            key_padding_mask = None
            if text_mask is not None:
                # PyTorch MHA key_padding_mask: True = ignore. Avoid all-True rows
                # (which produce NaN softmax) by leaving empty-mask rows unmasked.
                valid = text_mask.to(device=x.device).bool()
                all_masked = ~valid.any(dim=-1, keepdim=True)
                key_padding_mask = (~valid) & (~all_masked)
            tx, _ = self.text_attn(
                self.text_norm(x), text_tokens, text_tokens,
                key_padding_mask=key_padding_mask,
                need_weights=False,
            )
            x = x + tx
        h = self.norm2(x) * (1 + s2[:, None]) + b2[:, None]
        return x + g2[:, None] * self.mlp(h)


class AudioDiT(nn.Module):
    """Parallel audio stream DiT operating on DAC 44.1kHz stereo latents.

    Bridges into the video stream every `bridge_every` layers. The video
    stream itself lives in the Wan 2.2 backbone; this module owns only the
    audio tokens and the bridges (trained first via Stage 0 audio-only
    pretraining or bridge warmup, M2).

    ``norm_video_kv`` must be True for ``wan_blocks`` internal bridging
    (Wan hidden states are un-normalised; see CrossModalBridge) and False
    for the default latent-grid path.

    Optional architectural upgrades (default off for backward compatibility,
    enabled in ``configs/m2_joint_av*.yaml``):
    - ``time_rope`` / ``qk_norm``: MAGI-2-style shared A/V timeline RoPE and
      per-modality QK RMSNorm in bridges (plus ``block_qk_norm`` for audio
      self-attention).
    - ``physical_time_rope``: use physical pixel-frame timestamps aligned to
      Wan's causal VAE centers instead of endpoint-stretched latent indices.
    - ``zero_init_bridge``: zero-init bridge ``out_proj`` so step 0 is an
      exact identity on frozen Wan.
    - ``norm_audio_kv``: LayerNorm audio K/V in ``a2v`` bridges.
    - ``adaln_zero``: DiT adaLN-Zero blocks + final adaLN-LayerNorm + zero-init
      output projection.
    - ``text_dim``: enable token-level text cross-attention in every audio block
      for dialogue/speech-content fidelity.
    - ``bridge_inner_dim``: project narrow latent-grid video tokens to a wider
      attention width before cross-attention.
    - ``use_time_mlp``: learned 2-layer SiLU MLP timestep embedder inside the
      model (used by ``JointAVTrainer`` when present).
    """

    def __init__(self, dim: int = 1024, layers: int = 12, heads: int = 16,
                 video_dim: int = 5120, bridge_every: int = 3, latent_dim: int = 128,
                 norm_video_kv: bool = False, time_rope: bool = False,
                 qk_norm: bool = False, rope_theta: float = 10000.0,
                 zero_init_bridge: bool = False, norm_audio_kv: bool = False,
                 adaln_zero: bool = False, text_dim: int | None = None,
                 bridge_inner_dim: int | None = None, use_time_mlp: bool = False,
                 block_qk_norm: bool = False, physical_time_rope: bool = False):
        super().__init__()
        self.bridge_every = bridge_every
        self.time_rope = bool(time_rope)
        self.physical_time_rope = bool(physical_time_rope)
        self.adaln_zero = bool(adaln_zero)
        self.text_dim = int(text_dim) if text_dim is not None else None
        self.in_proj = nn.Linear(latent_dim, dim)
        self.time_mlp = TimestepEmbedder(dim) if use_time_mlp else None
        self.blocks = nn.ModuleList(
            AudioDiTBlock(dim, heads, time_rope=time_rope, rope_theta=rope_theta,
                          adaln_zero=adaln_zero, text_dim=text_dim, qk_norm=block_qk_norm)
            for _ in range(layers)
        )
        self.bridges = nn.ModuleList(
            CrossModalBridge(video_dim, dim, heads, norm_video_kv=norm_video_kv,
                             time_rope=time_rope, qk_norm=qk_norm, rope_theta=rope_theta,
                             zero_init=zero_init_bridge, norm_audio_kv=norm_audio_kv,
                             bridge_inner_dim=bridge_inner_dim)
            for _ in range(layers // bridge_every)
        )
        if self.adaln_zero:
            self.final_norm = nn.LayerNorm(dim, elementwise_affine=False)
            self.final_adaln = nn.Linear(dim, dim * 2)
            nn.init.zeros_(self.final_adaln.weight)
            nn.init.zeros_(self.final_adaln.bias)
        else:
            self.final_norm = None
            self.final_adaln = None
        self.out = nn.Linear(dim, latent_dim)
        if self.adaln_zero:
            nn.init.zeros_(self.out.weight)
            nn.init.zeros_(self.out.bias)

    def start_stream(self, a_latent: torch.Tensor) -> torch.Tensor:
        """Project DAC tokens into the audio DiT stream."""
        return self.in_proj(a_latent)

    def advance_to_bridge(
        self, a: torch.Tensor, cond: torch.Tensor, bridge_index: int,
        a_pos: torch.Tensor | None = None,
        text_tokens: torch.Tensor | None = None,
        text_mask: torch.Tensor | None = None,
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
            a = block(a, cond, a_pos, text_tokens=text_tokens, text_mask=text_mask)
        return a

    def finish_stream(
        self, a: torch.Tensor, cond: torch.Tensor,
        a_pos: torch.Tensor | None = None,
        text_tokens: torch.Tensor | None = None,
        text_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Run any trailing audio blocks, optional final adaLN-norm, and project to DAC latent size."""
        start = len(self.bridges) * self.bridge_every
        for block in self.blocks[start:]:
            a = block(a, cond, a_pos, text_tokens=text_tokens, text_mask=text_mask)
        if self.final_norm is not None and self.final_adaln is not None:
            shift, scale = self.final_adaln(F.silu(cond)).chunk(2, dim=-1)
            a = self.final_norm(a) * (1 + scale[:, None]) + shift[:, None]
        return self.out(a)

    def forward_audio_only(
        self, a_latent: torch.Tensor, cond: torch.Tensor,
        a_pos: torch.Tensor | None = None,
        text_tokens: torch.Tensor | None = None,
        text_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Stage-0 audio-only denoising step (skips all cross-modal bridges)."""
        a = self.start_stream(a_latent)
        for block in self.blocks:
            a = block(a, cond, a_pos, text_tokens=text_tokens, text_mask=text_mask)
        if self.final_norm is not None and self.final_adaln is not None:
            shift, scale = self.final_adaln(F.silu(cond)).chunk(2, dim=-1)
            a = self.final_norm(a) * (1 + scale[:, None]) + shift[:, None]
        return self.out(a)

    def forward(
        self, a_latent: torch.Tensor, v_tokens: torch.Tensor,
        cond: torch.Tensor, v_pos: torch.Tensor | None = None,
        a_pos: torch.Tensor | None = None,
        text_tokens: torch.Tensor | None = None,
        text_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """One denoising step on the audio stream; returns (audio_eps, updated video tokens).

        ``v_pos``/``a_pos`` are shared-timeline coordinates (required iff
        ``time_rope``; build them with ``rope3d.video_token_time_positions`` /
        ``rope3d.audio_token_time_positions``).
        """
        a = self.start_stream(a_latent)
        for bridge_index, bridge in enumerate(self.bridges):
            a = self.advance_to_bridge(
                a, cond, bridge_index, a_pos,
                text_tokens=text_tokens, text_mask=text_mask,
            )
            v_tokens, a = bridge(v_tokens, a, v_pos, a_pos)
        return self.finish_stream(
            a, cond, a_pos, text_tokens=text_tokens, text_mask=text_mask
        ), v_tokens
