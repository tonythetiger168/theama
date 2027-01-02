# SPDX-License-Identifier: Apache-2.0
"""AudioDrive: audio stream -> facial/body motion conditioning with lip-sync.

Clean-room Apache-2.0 implementation. M6a fallback path: LatentSync
(Apache-2.0) lip-sync pipeline on top of Wan-Animate (Apache-2.0); native
M6a+ path drives Wan-Animate directly with time-aligned, locally windowed
audio cross-attention over MIT DAC / clean-room speech latents.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from theama.model.audio_dit import HeadRMSNorm, _rotate_time
from theama.model.rope3d import audio_token_time_positions


class AudioDrive(nn.Module):
    """Time-aligned audio latent -> per-frame motion conditioning tokens (lip-sync).

    Each video frame ``j`` attends to audio tokens along the shared timeline
    using 1-D relative time RoPE and a local temporal window of ``self.window``
    audio tokens centered at frame ``j`` (plus per-head QK RMSNorm). This
    ensures distinct video frames receive distinct, lip-sync-aligned motion
    conditioning rather than a time-blind global average.
    """

    def __init__(
        self,
        audio_dim: int = 1024,
        motion_dim: int = 512,
        window: int = 16,
        *,
        heads: int = 8,
        time_aligned: bool = True,
        qk_norm: bool = True,
        rope_theta: float = 10000.0,
    ):
        super().__init__()
        if motion_dim % heads != 0:
            raise ValueError(f"motion_dim={motion_dim} must be divisible by heads={heads}")
        self.window = int(window)  # audio frames of context per video frame
        self.time_aligned = bool(time_aligned)
        self.qk_norm = bool(qk_norm)
        self.rope_theta = float(rope_theta)
        self.attn_pool = nn.MultiheadAttention(
            motion_dim, heads, kdim=audio_dim, vdim=audio_dim, batch_first=True
        )
        self.frame_query = nn.Parameter(torch.randn(1, 1, motion_dim))
        if self.qk_norm:
            head_dim = motion_dim // heads
            self.q_norm = HeadRMSNorm(head_dim)
            self.k_norm = HeadRMSNorm(head_dim)
        else:
            self.q_norm = None
            self.k_norm = None

    def _local_window_mask(
        self,
        n_video_frames: int,
        n_audio_tokens: int,
        device: torch.device,
    ) -> torch.Tensor | None:
        """Boolean SDPA attention mask ``(1, 1, Tv, Ta)`` (True = allowed)."""
        if self.window <= 0 or n_audio_tokens <= self.window:
            return None
        v_centers = torch.linspace(0.0, max(n_audio_tokens - 1, 0), n_video_frames, device=device)
        a_idx = torch.arange(n_audio_tokens, device=device, dtype=torch.float32)
        half = 0.5 * float(self.window)
        # Ensure every video frame sees at least the nearest audio token
        dist = (a_idx[None, :] - v_centers[:, None]).abs()
        allowed = dist <= half
        nearest = dist.argmin(dim=-1, keepdim=True)
        allowed.scatter_(1, nearest, True)
        return allowed[None, None]

    def forward(self, audio_tokens: torch.Tensor, n_video_frames: int) -> torch.Tensor:
        """audio_tokens: (B, Ta, Da) -> motion cond (B, Tv, Dm), one token per video frame."""
        if audio_tokens.ndim != 3:
            raise ValueError(f"expected audio_tokens (B, Ta, Da), got {tuple(audio_tokens.shape)}")
        if n_video_frames < 1:
            raise ValueError(f"n_video_frames must be >= 1, got {n_video_frames}")
        batch, ta, _ = audio_tokens.shape
        q = self.frame_queries(batch, n_video_frames, audio_tokens.device, audio_tokens.dtype)
        if not self.time_aligned:
            out, _ = self.attn_pool(q, audio_tokens, audio_tokens, need_weights=False)
            return out

        mha = self.attn_pool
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

        def _split(x: torch.Tensor) -> torch.Tensor:
            return x.view(batch, x.shape[1], heads, head_dim).transpose(1, 2)

        q_h = _split(F.linear(q, w_q, b_q))
        k_h = _split(F.linear(audio_tokens, w_k, b_k))
        v_h = _split(F.linear(audio_tokens, w_v, b_v))
        if self.q_norm is not None:
            q_h = self.q_norm(q_h)
        if self.k_norm is not None:
            k_h = self.k_norm(k_h)

        v_pos = torch.arange(n_video_frames, device=audio_tokens.device, dtype=torch.float32)
        a_pos = audio_token_time_positions(n_video_frames, ta, device=audio_tokens.device)
        q_h = _rotate_time(q_h, v_pos, self.rope_theta).to(v_h.dtype)
        k_h = _rotate_time(k_h, a_pos, self.rope_theta).to(v_h.dtype)

        attn_mask = self._local_window_mask(n_video_frames, ta, audio_tokens.device)
        out = F.scaled_dot_product_attention(q_h, k_h, v_h, attn_mask=attn_mask)
        return mha.out_proj(out.transpose(1, 2).reshape(batch, n_video_frames, embed))

    def frame_queries(self, batch: int, n: int, device, dtype) -> torch.Tensor:
        return self.frame_query.expand(batch, n, -1).to(device=device, dtype=dtype)
