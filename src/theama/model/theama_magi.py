# SPDX-License-Identifier: Apache-2.0
"""Theama-MAGI: single-stream text/video/audio diffusion transformer.

In-house research model following the published MAGI-2 design (Sand.ai tech
blog "MAGI-2 Preview: Scaling Video Generation Models Efficiently", 2026-08)
and the token layout we read in the MAGI-2 Preview inference code
(Apache-2.0, see docs/magi-2-av-alignment.md). Clean-room implementation:
nothing is copied, and every choice the blog leaves open is listed in
docs/theama-magi.md.

Design, top to bottom:

- **Single stream.** Text, video and audio tokens are concatenated into one
  sequence and processed by self-attention only (no cross-attention, no
  per-modality towers). Small per-modality input/output adapters are the
  only modality-specific weights besides QK-norm.
- **Shared coordinates.** Every token carries ``(t, h, w)``. Video latent
  frame ``j`` sits at ``t = j`` (h/w centred), audio token ``i`` of ``La``
  sits at ``i * (F - 1) / (La - 1)`` (endpoint aligned with video), text
  tokens sit at negative time ``-L .. -1``. Attention uses a 3-axis RoPE over
  those (possibly fractional) coordinates.
- **Per-modality QK-norm**: one RMSNorm scale per modality for q and k.
- **Per-token diffusion time.** Each token has its own flow time ``t`` and
  adaLN modulation, so clean conditioning tokens (text, a reference frame,
  a given audio or video track) simply carry ``t = 0``. This is what lets one
  model do T2VA, I2VA, V2A and A2V.
- **Dense boundary, MoE middle.** The first/last ``dense_boundary`` layers
  use a dense SwiGLU FFN, the middle layers use the multi-head MoE in
  :mod:`theama.model.magi_moe` (MAGI-2: 40 layers, 4 dense, 36 MoE).

Input/output conventions match the existing latent caches: video latents
are ``(B, C, F, H, W)`` from the Wan 2.2 TI2V-5B VAE (C=48), audio latents
``(B, Ta, Da)`` from DAC 44.1 kHz (Da=2048 mid+side), text ``(B, L, Dt)``
from umT5 (Dt=4096) with a boolean padding mask.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint

from theama.model.audio_dit import HeadRMSNorm
from theama.model.magi_moe import MultiHeadMoE, SwiGLUFFN
from theama.model.rope3d import apply_rope, audio_token_time_positions, rope_freqs
from theama.train.train_joint_av import sinusoidal_time_embedding

TEXT, VIDEO, AUDIO = 0, 1, 2
MODALITIES = ("text", "video", "audio")


@dataclass
class TheamaMagiConfig:
    dim: int = 1024
    layers: int = 20
    heads: int = 16
    dense_boundary: int = 2  # dense layers at EACH end
    ffn_hidden: int = 4096  # dense layers
    moe_heads: int = 8
    moe_head_dim: int = 128
    moe_experts: int = 64
    moe_top_k: int = 4
    moe_hidden: int = 512
    moe_bias_update_rate: float = 1e-3
    swiglu_limit: float | None = 7.0
    video_channels: int = 48
    patch: tuple[int, int, int] = (1, 2, 2)
    audio_channels: int = 2048
    text_dim: int = 4096
    time_embed_dim: int = 256
    rope_theta: float = 10000.0
    grad_checkpoint: bool = False  # recompute each block in backward (saves activations)
    extra: dict = field(default_factory=dict)

    @classmethod
    def from_dict(cls, d: dict) -> TheamaMagiConfig:
        known = {k: v for k, v in d.items() if k in cls.__dataclass_fields__}
        if "patch" in known:
            known["patch"] = tuple(known["patch"])
        return cls(**known)

    def to_dict(self) -> dict:
        d = asdict(self)
        d["patch"] = list(self.patch)
        return d

    def is_moe_layer(self, i: int) -> bool:
        return self.dense_boundary <= i < self.layers - self.dense_boundary


# ---- coordinates & RoPE -------------------------------------------------------


def rope_3axis(coords: torch.Tensor, head_dim: int, theta: float = 10000.0) -> torch.Tensor:
    """Rotary angles ``(L, head_dim // 2)`` for ``(L, 3)`` real-valued (t, h, w) coords.

    The rotated pairs are split t : h : w = 1/2 : 1/4 : 1/4 (like
    :func:`theama.model.rope3d.build_3d_rope`), but positions may be
    fractional or negative, which the shared A/V timeline needs.
    """
    if head_dim % 8:
        raise ValueError(f"head_dim must be a multiple of 8 for 3-axis RoPE, got {head_dim}")
    dt, dh = head_dim // 2, head_dim // 4
    parts = []
    for axis, d in ((0, dt), (1, dh), (2, dh)):
        freqs = rope_freqs(d, theta=theta, device=coords.device)
        parts.append(coords[:, axis].float()[:, None] * freqs[None])
    return torch.cat(parts, dim=-1)


def build_coords(
    text_len: int, video_grid: tuple[int, int, int], audio_len: int, device=None
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return ``(coords (L,3), modality ids (L,))`` for the [text | video | audio] layout."""
    f, h, w = video_grid
    text_t = torch.arange(-text_len, 0, device=device, dtype=torch.float32)
    text = torch.stack([text_t, torch.zeros_like(text_t), torch.zeros_like(text_t)], dim=-1)
    ft = torch.arange(f, device=device, dtype=torch.float32)
    hh = torch.arange(h, device=device, dtype=torch.float32) - (h - 1) / 2
    ww = torch.arange(w, device=device, dtype=torch.float32) - (w - 1) / 2
    grid = torch.stack(torch.meshgrid(ft, hh, ww, indexing="ij"), dim=-1).reshape(-1, 3)
    at = audio_token_time_positions(f, audio_len, device=device).float()
    audio = torch.stack([at, torch.zeros_like(at), torch.zeros_like(at)], dim=-1)
    coords = torch.cat([text, grid, audio], dim=0)
    mod = torch.cat([
        torch.full((text_len,), TEXT, device=device, dtype=torch.long),
        torch.full((f * h * w,), VIDEO, device=device, dtype=torch.long),
        torch.full((audio_len,), AUDIO, device=device, dtype=torch.long),
    ])
    return coords, mod


# ---- blocks ------------------------------------------------------------------


class ModalityRMSNorm(nn.Module):
    """Per-head RMSNorm with one learnable scale per modality (MAGI-2 QK-norm)."""

    def __init__(self, head_dim: int, modalities: int = 3, eps: float = 1e-6):
        super().__init__()
        self.norms = nn.ModuleList(HeadRMSNorm(head_dim, eps) for _ in range(modalities))

    def forward(self, x: torch.Tensor, modality: torch.Tensor) -> torch.Tensor:
        # x: (B, heads, L, d); modality: (L,)
        x32 = x.float()
        x32 = x32 * torch.rsqrt(x32.pow(2).mean(-1, keepdim=True) + self.norms[0].eps)
        scale = torch.stack([n.weight for n in self.norms])[modality]  # (L, d)
        return (x32 * scale.float()[None, None]).to(x.dtype)


class TheamaMagiBlock(nn.Module):
    def __init__(self, cfg: TheamaMagiConfig, moe: bool):
        super().__init__()
        self.heads = cfg.heads
        self.head_dim = cfg.dim // cfg.heads
        self.norm1 = nn.LayerNorm(cfg.dim, elementwise_affine=False, eps=1e-6)
        self.norm2 = nn.LayerNorm(cfg.dim, elementwise_affine=False, eps=1e-6)
        self.qkv = nn.Linear(cfg.dim, 3 * cfg.dim, bias=False)
        self.proj = nn.Linear(cfg.dim, cfg.dim, bias=False)
        self.q_norm = ModalityRMSNorm(self.head_dim)
        self.k_norm = ModalityRMSNorm(self.head_dim)
        # Per-layer learned offset on the shared per-token modulation (Wan-style).
        self.modulation = nn.Parameter(torch.zeros(6, cfg.dim))
        self.is_moe = moe
        if moe:
            self.ffn = MultiHeadMoE(
                cfg.dim, cfg.moe_heads, cfg.moe_head_dim, cfg.moe_experts, cfg.moe_top_k,
                cfg.moe_hidden, bias_update_rate=cfg.moe_bias_update_rate,
                swiglu_limit=cfg.swiglu_limit,
            )
        else:
            self.ffn = SwiGLUFFN(cfg.dim, cfg.ffn_hidden, cfg.swiglu_limit)

    def forward(
        self,
        x: torch.Tensor,
        mod6: torch.Tensor,
        rope: torch.Tensor,
        modality: torch.Tensor,
        attn_mask: torch.Tensor | None,
    ) -> torch.Tensor:
        b, n, d = x.shape
        shift1, scale1, gate1, shift2, scale2, gate2 = (
            mod6 + self.modulation[None, None].to(mod6.dtype)
        ).unbind(dim=2)
        h = self.norm1(x) * (1 + scale1) + shift1
        q, k, v = self.qkv(h).view(b, n, 3, self.heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q = apply_rope(self.q_norm(q, modality), rope).to(v.dtype)
        k = apply_rope(self.k_norm(k, modality), rope).to(v.dtype)
        a = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask)
        x = x + gate1 * self.proj(a.transpose(1, 2).reshape(b, n, d))
        h = self.norm2(x) * (1 + scale2) + shift2
        return x + gate2 * self.ffn(h)


class TheamaMagi(nn.Module):
    """Single-stream joint audio-video flow-matching transformer."""

    def __init__(self, cfg: TheamaMagiConfig | dict):
        super().__init__()
        if isinstance(cfg, dict):
            cfg = TheamaMagiConfig.from_dict(cfg)
        if cfg.dim % cfg.heads:
            raise ValueError("dim must be divisible by heads")
        if cfg.layers < 2 * cfg.dense_boundary:
            raise ValueError("layers must be >= 2 * dense_boundary")
        self.cfg = cfg
        pt, ph, pw = cfg.patch
        self.video_in = nn.Linear(cfg.video_channels * pt * ph * pw, cfg.dim)
        self.audio_in = nn.Linear(cfg.audio_channels, cfg.dim)
        self.text_in = nn.Sequential(
            nn.Linear(cfg.text_dim, cfg.dim), nn.GELU(approximate="tanh"), nn.Linear(cfg.dim, cfg.dim)
        )
        self.modality_embed = nn.Parameter(torch.zeros(3, cfg.dim))
        self.time_mlp = nn.Sequential(
            nn.Linear(cfg.time_embed_dim, cfg.dim), nn.SiLU(), nn.Linear(cfg.dim, cfg.dim)
        )
        self.time_mod = nn.Sequential(nn.SiLU(), nn.Linear(cfg.dim, 6 * cfg.dim))
        self.blocks = nn.ModuleList(
            TheamaMagiBlock(cfg, cfg.is_moe_layer(i)) for i in range(cfg.layers)
        )
        self.norm_out = nn.LayerNorm(cfg.dim, elementwise_affine=False, eps=1e-6)
        self.out_mod = nn.Parameter(torch.zeros(2, cfg.dim))
        self.video_out = nn.Linear(cfg.dim, cfg.video_channels * pt * ph * pw)
        self.audio_out = nn.Linear(cfg.dim, cfg.audio_channels)
        self._init_weights()

    def _init_weights(self) -> None:
        # adaLN-zero: every residual branch starts closed, outputs start at 0.
        nn.init.zeros_(self.time_mod[-1].weight)
        nn.init.zeros_(self.time_mod[-1].bias)
        for head in (self.video_out, self.audio_out):
            nn.init.zeros_(head.weight)
            nn.init.zeros_(head.bias)

    # -- patchify ------------------------------------------------------------

    def patchify(self, video: torch.Tensor) -> tuple[torch.Tensor, tuple[int, int, int]]:
        b, c, f, h, w = video.shape
        pt, ph, pw = self.cfg.patch
        if f % pt or h % ph or w % pw:
            raise ValueError(f"video latent {tuple(video.shape)} not divisible by patch {self.cfg.patch}")
        x = video.view(b, c, f // pt, pt, h // ph, ph, w // pw, pw)
        x = x.permute(0, 2, 4, 6, 1, 3, 5, 7).reshape(b, (f // pt) * (h // ph) * (w // pw), -1)
        return x, (f // pt, h // ph, w // pw)

    def unpatchify(self, x: torch.Tensor, grid: tuple[int, int, int]) -> torch.Tensor:
        b = x.shape[0]
        f, h, w = grid
        pt, ph, pw = self.cfg.patch
        c = self.cfg.video_channels
        x = x.view(b, f, h, w, c, pt, ph, pw).permute(0, 4, 1, 5, 2, 6, 3, 7)
        return x.reshape(b, c, f * pt, h * ph, w * pw)

    # -- forward -------------------------------------------------------------

    def forward(
        self,
        video: torch.Tensor,
        audio: torch.Tensor,
        text: torch.Tensor,
        text_mask: torch.Tensor,
        video_t: torch.Tensor,
        audio_t: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Predict flow velocities for the video and audio latents.

        ``video_t`` is ``(B,)`` or per latent frame ``(B, F)``; ``audio_t`` is
        ``(B,)`` or per token ``(B, Ta)``. A time of 0 marks a clean
        conditioning token. Text is always clean.
        """
        b = video.shape[0]
        cfg = self.cfg
        v_tok, grid = self.patchify(video)
        lt, ta = text.shape[1], audio.shape[1]
        coords, modality = build_coords(lt, grid, ta, device=video.device)
        x = torch.cat(
            [self.text_in(text), self.video_in(v_tok), self.audio_in(audio)], dim=1
        ) + self.modality_embed[modality][None].to(v_tok.dtype)

        # Per-token flow time.
        f_tok = grid[0]
        if video_t.ndim == 1:
            vt = video_t[:, None].expand(b, f_tok)
        else:
            if video_t.shape[1] != f_tok * cfg.patch[0]:
                raise ValueError("per-frame video_t must have one entry per latent frame")
            vt = video_t[:, :: cfg.patch[0]]
        vt = vt.repeat_interleave(grid[1] * grid[2], dim=1)
        at = audio_t[:, None].expand(b, ta) if audio_t.ndim == 1 else audio_t
        tt = torch.zeros(b, lt, device=video.device, dtype=vt.dtype)
        t_all = torch.cat([tt, vt, at.to(vt.dtype)], dim=1)  # (B, N)
        temb = sinusoidal_time_embedding(t_all.reshape(-1), cfg.time_embed_dim)
        temb = self.time_mlp(temb.to(x.dtype)).view(b, -1, cfg.dim)
        mod6 = self.time_mod(temb).view(b, -1, 6, cfg.dim)

        rope = rope_3axis(coords, cfg.dim // cfg.heads, cfg.rope_theta)
        key_ok = torch.cat(
            [text_mask.bool(), torch.ones(b, x.shape[1] - lt, dtype=torch.bool, device=x.device)],
            dim=1,
        )
        attn_mask = None if bool(key_ok.all()) else key_ok[:, None, None, :]

        for blk in self.blocks:
            if cfg.grad_checkpoint and self.training and torch.is_grad_enabled():
                x = torch.utils.checkpoint.checkpoint(
                    blk, x, mod6, rope, modality, attn_mask, use_reentrant=False
                )
            else:
                x = blk(x, mod6, rope, modality, attn_mask)

        shift, scale = (self.out_mod[None, None] + temb[:, :, None]).unbind(dim=2)
        x = self.norm_out(x) * (1 + scale) + shift
        nv = grid[0] * grid[1] * grid[2]
        v_pred = self.unpatchify(self.video_out(x[:, lt:lt + nv]), grid)
        a_pred = self.audio_out(x[:, lt + nv:])
        return v_pred, a_pred

    # -- utilities -----------------------------------------------------------

    def moe_layers(self) -> list[MultiHeadMoE]:
        return [blk.ffn for blk in self.blocks if blk.is_moe]

    @torch.no_grad()
    def update_moe_bias(self) -> dict[str, float]:
        stats = [m.update_bias() for m in self.moe_layers()]
        if not stats:
            return {}
        return {k: sum(s[k] for s in stats) / len(stats) for k in stats[0]}

    def param_report(self) -> dict[str, int]:
        total = sum(p.numel() for p in self.parameters())
        expert = sum(m.w_gate_up.numel() + m.w_down.numel() for m in self.moe_layers())
        active_expert = sum(
            m.active_params_per_token() - m.w_in.weight.numel() - m.w_out.weight.numel()
            - m.router.numel()
            for m in self.moe_layers()
        )
        return {
            "total_params": total,
            "expert_params": expert,
            "active_params_per_token": total - expert + active_expert,
            "moe_layers": len(self.moe_layers()),
            "dense_layers": self.cfg.layers - len(self.moe_layers()),
        }
