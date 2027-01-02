# SPDX-License-Identifier: Apache-2.0
"""3D multimodal RoPE over (t, h, w) — with a time-axis scaling map so video
latent frames and audio latent frames share one timeline.

Idea reference (clean-room): MiniMax H3's 3D multimodal RoPE as described in
its public model card. Implementation here is original.
"""

from __future__ import annotations

import torch


def rope_freqs(dim: int, theta: float = 10000.0, device=None) -> torch.Tensor:
    """Standard rotary frequency vector of size dim//2."""
    return 1.0 / (theta ** (torch.arange(0, dim, 2, device=device).float() / dim))


def build_3d_rope(t: int, h: int, w: int, dim: int, device=None) -> torch.Tensor:
    """Position tensor for a (t, h, w) token grid, split dims as t:dim/2, h:dim/4, w:dim/4."""
    dt, dh = dim // 2, dim // 4
    ft = torch.arange(t, device=device)[:, None] * rope_freqs(dt, device=device)[None]
    fh = torch.arange(h, device=device)[:, None] * rope_freqs(dh, device=device)[None]
    fw = torch.arange(w, device=device)[:, None] * rope_freqs(dh, device=device)[None]
    ft = ft[:, None, None, :].expand(t, h, w, -1)
    fh = fh[None, :, None, :].expand(t, h, w, -1)
    fw = fw[None, None, :, :].expand(t, h, w, -1)
    return torch.cat([ft, fh, fw], dim=-1).reshape(t * h * w, -1)  # (T*H*W, dim//2)


def audio_time_map(video_t: int, audio_t: int) -> torch.Tensor:
    """Linear map from audio latent index to the video (t) axis, for shared-time RoPE."""
    return torch.linspace(0, max(video_t - 1, 1), audio_t)


def apply_rope(x: torch.Tensor, freqs: torch.Tensor) -> torch.Tensor:
    """Apply rotary embedding. x: (B, heads, L, dim); freqs: (L, dim//2)."""
    x1, x2 = x[..., 0::2], x[..., 1::2]
    cos, sin = freqs.cos()[None, None], freqs.sin()[None, None]
    out = torch.stack([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)
    return out.flatten(-2)


# ---- shared A/V timeline (MAGI-2-style, clean-room) --------------------------
#
# MAGI-2 Preview (Sand.ai, Apache-2.0 inference code) places video and audio
# tokens on ONE time axis measured in video-latent frames: video latent ``j``
# sits at ``t = j`` and audio latent ``i`` of ``La`` sits at
# ``t = i * (Tv - 1) / (La - 1)`` (first and last tokens of both streams
# coincide), then rotates q/k with that shared ``t``. ``audio_time_map`` above
# already implements this endpoint map; the helpers below expose it for the
# bridge cross-attention and the audio self-attention. Code here is original.


def causal_vae_latent_frames(num_frames: int, temporal_stride: int = 4) -> int:
    """Latent frame count of a causal video VAE whose first latent is the first frame.

    Wan 2.2 VAEs (and MAGI-2, which reuses the TI2V-5B VAE) map ``n`` pixel
    frames to ``(n - 1) // stride + 1`` latents, e.g. 121 -> 31 at stride 4.
    """
    if num_frames < 1 or temporal_stride < 1:
        raise ValueError("num_frames and temporal_stride must be positive")
    return (num_frames - 1) // temporal_stride + 1


def video_token_time_positions(frames: int, height: int, width: int,
                               device=None) -> torch.Tensor:
    """Time coordinate of each flattened ``(F, H, W)`` video token, in latent frames."""
    if min(frames, height, width) < 1:
        raise ValueError("video token grid dims must be positive")
    t = torch.arange(frames, device=device, dtype=torch.float32)
    return t.repeat_interleave(height * width)


def audio_token_time_positions(video_frames: int, audio_t: int, device=None) -> torch.Tensor:
    """Audio token time coordinates on the video-latent axis (endpoint aligned).

    A single audio token sits at 0; a single video frame collapses every audio
    token to 0 (no temporal information to share).
    """
    if video_frames < 1 or audio_t < 1:
        raise ValueError("video_frames and audio_t must be positive")
    if audio_t == 1:
        return torch.zeros(1, device=device)
    return audio_time_map(video_frames, audio_t).to(device) * (video_frames > 1)


def physical_video_time_positions(
    frames: int,
    height: int,
    width: int,
    *,
    temporal_stride: int = 4,
    device=None,
) -> torch.Tensor:
    """Physical video-token timestamps in pixel-frame units for a causal 3-D VAE.

    Wan 2.2's causal VAE maps pixel frame 0 -> latent 0 (center 0.0) and pixel
    frames ``[4j-3, 4j]`` -> latent ``j >= 1`` (center ``4j - (stride-1)/2``).
    Using pixel-frame units (e.g. ``[0, 120]`` for 5 s @ 24 fps) gives ~4x
    finer RoPE phase resolution for <40 ms A/V sync than latent-frame units
    ``[0, 30]`` and eliminates the systematic causal-VAE frame-0 offset.
    """
    if min(frames, height, width) < 1 or temporal_stride < 1:
        raise ValueError("video token grid dims and temporal_stride must be positive")
    idx = torch.arange(frames, device=device, dtype=torch.float32)
    centers = torch.where(
        idx == 0,
        torch.zeros_like(idx),
        idx * float(temporal_stride) - 0.5 * float(temporal_stride - 1),
    )
    return centers.repeat_interleave(height * width)


def physical_audio_time_positions(
    audio_t: int,
    *,
    video_fps: float = 24.0,
    audio_latent_rate: float = 44100.0 / 512.0,
    device=None,
) -> torch.Tensor:
    """Physical audio-token timestamps in pixel-frame units (``i * fps / rate``).

    Unlike endpoint-stretched ``audio_token_time_positions``, the per-token
    RoPE step depends only on the codec rate and video fps — never on clip
    duration or video/audio length mismatch — so Stage 0 (``audio_only``) and
    Stage 1/2 (joint A/V) share the exact same RoPE frequency scale.
    """
    if audio_t < 1:
        raise ValueError("audio_t must be positive")
    if video_fps <= 0 or audio_latent_rate <= 0:
        raise ValueError("video_fps and audio_latent_rate must be positive")
    step = float(video_fps) / float(audio_latent_rate)
    return torch.arange(audio_t, device=device, dtype=torch.float32) * step


def rope_1d(positions: torch.Tensor, dim: int, theta: float = 10000.0) -> torch.Tensor:
    """Rotary angles ``(L, dim // 2)`` for real-valued (possibly fractional) positions."""
    if dim < 2 or dim % 2:
        raise ValueError(f"rotary dim must be a positive even number, got {dim}")
    freqs = rope_freqs(dim, theta=theta, device=positions.device)
    return positions.float()[:, None] * freqs[None]
