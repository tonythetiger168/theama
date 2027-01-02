# SPDX-License-Identifier: Apache-2.0
"""THEAMA-4K / 1080p: clean-room in-context regenerate, 720p → 1080p / 2K → 4K (M4).

100% Apache-2.0 clean-room implementation running over the frozen Wan 2.2
video backbone (no third-party community-license upscaler weights or outputs).
Works on 5-D video latents ``(B, C, F, H, W)`` while leaving the paired
44.1 kHz stereo audio track untouched so A/V sync is preserved exactly.

Each stage:
  1. Spatially resizes the video latents to the target stage's latent grid.
  2. Injects rectified-flow noise at ``t_start = stage.denoise_strength``:
     ``x_t = (1 - t_start) * x_up + t_start * noise``.
  3. Integrates the flow-matching Euler ODE from ``t_start -> 0`` (with
     optional CFG and cosine-feathered spatial tiling when ``stage.tiled`` is
     enabled) to synthesize crisp high-frequency detail without altering
     scene layout or temporal motion.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F

from theama.inference.config import WAN_SPATIAL_MULT
from theama.inference.joint_av_sampler import flow_shift_schedule

__all__ = [
    "UpscaleStage",
    "STAGES_1080P",
    "STAGES_2K",
    "STAGES_4K",
    "STAGES_8K",
    "DEFAULT_STAGES",
    "RESOLUTION_TARGETS",
    "stages_for_target",
    "crop_to_1080p",
    "resize_video_latents",
    "cosine_tile_weight",
    "tiled_velocity_predict",
    "regenerate_latents",
    "TwoStageUpscaler",
]


@dataclass
class UpscaleStage:
    name: str
    width: int
    height: int
    denoise_strength: float
    tiled: bool = False


# Progressive clean-room Apache-2.0 resolution ladder (every stage is divisible
# by Wan 2.2's 16x spatial VAE stride):
#   720p -> 1080p (1920x1088, center-crop to 1080 on decode)
#        -> 2K    (2560x1440)
#        -> 4K    (3840x2160, tiled)
#        -> 8K    (7680x4320, tiled, conservative denoise 0.20 per docs/training-plan.md M4b)
_STAGE_1080P = UpscaleStage("regen1080p", 1920, 1088, denoise_strength=0.30, tiled=False)
_STAGE_2K = UpscaleStage("regen2k", 2560, 1440, denoise_strength=0.35, tiled=False)
_STAGE_4K = UpscaleStage("regen4k", 3840, 2160, denoise_strength=0.25, tiled=True)
_STAGE_8K = UpscaleStage("regen8k", 7680, 4320, denoise_strength=0.20, tiled=True)

STAGES_1080P = [_STAGE_1080P]
STAGES_2K = [_STAGE_1080P, _STAGE_2K]
STAGES_4K = [_STAGE_1080P, _STAGE_2K, _STAGE_4K]
STAGES_8K = [_STAGE_1080P, _STAGE_2K, _STAGE_4K, _STAGE_8K]

# Preserved for M4 contract compatibility (direct 720p -> 2K -> 4K)
DEFAULT_STAGES = [
    UpscaleStage("regen2k", 2560, 1440, denoise_strength=0.35),
    UpscaleStage("regen4k", 3840, 2160, denoise_strength=0.25, tiled=True),
]

RESOLUTION_TARGETS: dict[str, list[UpscaleStage]] = {
    "1080p": STAGES_1080P,
    "2k": STAGES_2K,
    "4k": STAGES_4K,
    "8k": STAGES_8K,
}


def stages_for_target(target: str) -> list[UpscaleStage]:
    """Return the progressive clean-room regenerate stages up to ``target`` (1080p/2k/4k/8k)."""
    key = str(target).strip().lower()
    if key not in RESOLUTION_TARGETS:
        raise ValueError(
            f"unknown upscale target {target!r}; expected one of {sorted(RESOLUTION_TARGETS)}"
        )
    return list(RESOLUTION_TARGETS[key])


def crop_to_1080p(frames: torch.Tensor, *, target_height: int = 1080) -> torch.Tensor:
    """Center-crop decoded ``(..., H, W)`` or ``(T, H, W, C)`` frames from 1088 -> 1080."""
    if frames.ndim == 4 and frames.shape[-1] in {1, 3, 4}:
        h = frames.shape[1]
        if h < target_height:
            raise ValueError(f"frame height {h} < target_height {target_height}")
        top = (h - target_height) // 2
        return frames[:, top : top + target_height, :, :]
    if frames.ndim >= 3:
        h = frames.shape[-2]
        if h < target_height:
            raise ValueError(f"frame height {h} < target_height {target_height}")
        top = (h - target_height) // 2
        return frames[..., top : top + target_height, :]
    raise ValueError(f"expected >= 3-D video tensor, got {tuple(frames.shape)}")


def resize_video_latents(
    latents: torch.Tensor,
    target_h: int,
    target_w: int,
    *,
    mode: str = "bilinear",
) -> torch.Tensor:
    """Spatially resize 5-D video latents ``(B, C, F, H, W)`` per frame."""
    if latents.ndim != 5:
        raise ValueError(f"expected 5-D video latents (B,C,F,H,W), got {tuple(latents.shape)}")
    if target_h < 1 or target_w < 1:
        raise ValueError(f"target latent spatial dims must be positive, got {(target_h, target_w)}")
    b, c, f, h, w = latents.shape
    if h == target_h and w == target_w:
        return latents
    flat = latents.permute(0, 2, 1, 3, 4).reshape(b * f, c, h, w)
    resized = F.interpolate(
        flat.float(),
        size=(target_h, target_w),
        mode=mode,
        align_corners=False if mode in {"bilinear", "bicubic"} else None,
    ).to(dtype=latents.dtype)
    return resized.reshape(b, f, c, target_h, target_w).permute(0, 2, 1, 3, 4)


def cosine_tile_weight(
    tile_h: int,
    tile_w: int,
    overlap_h: int,
    overlap_w: int,
    *,
    device=None,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Smooth raised-cosine 2-D tile blending mask ``(1, 1, 1, tile_h, tile_w)``."""
    def _axis(size: int, ov: int) -> torch.Tensor:
        w = torch.ones(size, device=device, dtype=torch.float32)
        ramp = min(ov, size // 2)
        if ramp > 0:
            t = torch.linspace(0.0, math.pi, ramp + 2, device=device)[1:-1]
            fade = 0.5 * (1.0 - torch.cos(t))
            w[:ramp] = fade
            w[-ramp:] = fade.flip(0)
        return w.clamp(min=1e-4)

    wy = _axis(tile_h, overlap_h)
    wx = _axis(tile_w, overlap_w)
    return (wy[:, None] * wx[None, :]).to(dtype=dtype).reshape(1, 1, 1, tile_h, tile_w)


def _tile_starts(length: int, tile: int, overlap: int) -> list[int]:
    if tile >= length:
        return [0]
    stride = max(1, tile - overlap)
    starts = list(range(0, length - tile, stride))
    if not starts or starts[-1] != length - tile:
        starts.append(length - tile)
    return starts


def tiled_velocity_predict(
    predict_fn,
    latents: torch.Tensor,
    t: torch.Tensor,
    cond: torch.Tensor,
    *,
    tile_h: int,
    tile_w: int,
    overlap: int = 8,
) -> torch.Tensor:
    """Run ``predict_fn`` over overlapping spatial tiles with cosine feathering."""
    _, _, _, h, w = latents.shape
    th = min(int(tile_h), h)
    tw = min(int(tile_w), w)
    if th == h and tw == w:
        return predict_fn(latents, t, cond)
    ov_h = min(int(overlap), th // 2)
    ov_w = min(int(overlap), tw // 2)
    ys = _tile_starts(h, th, ov_h)
    xs = _tile_starts(w, tw, ov_w)

    acc = torch.zeros_like(latents, dtype=torch.float32)
    wsum = torch.zeros((1, 1, 1, h, w), device=latents.device, dtype=torch.float32)
    base_mask = cosine_tile_weight(th, tw, ov_h, ov_w, device=latents.device, dtype=torch.float32)
    for y in ys:
        for x in xs:
            patch = latents[:, :, :, y : y + th, x : x + tw]
            pred = predict_fn(patch, t, cond).float()
            acc[:, :, :, y : y + th, x : x + tw] += pred * base_mask
            wsum[:, :, :, y : y + th, x : x + tw] += base_mask
    return (acc / wsum.clamp(min=1e-6)).to(dtype=latents.dtype)


@torch.no_grad()
def regenerate_latents(
    backbone,
    latents: torch.Tensor,
    cond: torch.Tensor,
    stage: UpscaleStage,
    *,
    num_steps: int = 20,
    flow_shift: float = 5.0,
    guidance_scale: float = 3.0,
    uncond: torch.Tensor | None = None,
    spatial_stride: int = WAN_SPATIAL_MULT,
    tile_size_latents: int = 64,
    tile_overlap_latents: int = 16,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Run one low-denoise rectified-flow regeneration stage on 5-D video latents."""
    if not 0.0 < float(stage.denoise_strength) <= 1.0:
        raise ValueError(f"denoise_strength must be in (0, 1], got {stage.denoise_strength}")
    if stage.height % spatial_stride or stage.width % spatial_stride:
        raise ValueError(
            f"stage {stage.name!r} resolution {stage.width}x{stage.height} must be "
            f"divisible by spatial_stride={spatial_stride}"
        )
    target_h = stage.height // spatial_stride
    target_w = stage.width // spatial_stride
    x_up = resize_video_latents(latents, target_h, target_w)

    device = x_up.device
    dtype = x_up.dtype
    batch = x_up.shape[0]
    noise = torch.randn(x_up.shape, generator=generator, device=device, dtype=dtype)
    t_start = float(stage.denoise_strength)
    x_t = (1.0 - t_start) * x_up + t_start * noise

    # Build a sub-schedule spanning [t_start -> 0.0] with Wan's flow shift.
    full_sched = flow_shift_schedule(num_steps, shift=flow_shift, device=device)
    schedule = full_sched * t_start

    use_cfg = float(guidance_scale) != 1.0
    if use_cfg and uncond is None:
        uncond = torch.zeros_like(cond)

    def _predict(z: torch.Tensor, t_vec: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        if stage.tiled:
            return tiled_velocity_predict(
                backbone.predict_velocity,
                z,
                t_vec,
                c,
                tile_h=tile_size_latents,
                tile_w=tile_size_latents,
                overlap=tile_overlap_latents,
            )
        return backbone.predict_velocity(z, t_vec, c)

    for idx in range(num_steps):
        t_cur = schedule[idx]
        t_next = schedule[idx + 1]
        dt = (t_next - t_cur).to(dtype=dtype)
        t_vec = torch.full((batch,), float(t_cur), device=device, dtype=torch.float32)
        v_cond = _predict(x_t, t_vec, cond)
        if use_cfg:
            v_uncond = _predict(x_t, t_vec, uncond)
            v_pred = v_uncond + float(guidance_scale) * (v_cond - v_uncond)
        else:
            v_pred = v_cond
        x_t = x_t + dt * v_pred
    return x_t


class TwoStageUpscaler:
    """Clean-room Apache-2.0 low-denoise in-context regenerate upscaler (1080p / 2K / 4K)."""

    def __init__(self, backbone, stages: list[UpscaleStage] | None = None):
        self.backbone = backbone
        self.stages = stages or DEFAULT_STAGES

    def upscale(
        self,
        latents,
        prompt_or_cond,
        *,
        num_steps: int = 20,
        flow_shift: float = 5.0,
        guidance_scale: float = 3.0,
        uncond: torch.Tensor | None = None,
        spatial_stride: int = WAN_SPATIAL_MULT,
        tile_size_latents: int = 64,
        tile_overlap_latents: int = 16,
        generator: torch.Generator | None = None,
    ):
        """Run stages in order; each feeds the next.

        ``latents`` is a 5-D video latent tensor ``(B, C, F, H, W)`` and
        ``prompt_or_cond`` is the encoded text conditioning tensor. Audio stays
        outside this loop so 44.1 kHz A/V sync is preserved bit-for-bit.
        """
        if self.backbone is None or not hasattr(self.backbone, "predict_velocity"):
            raise NotImplementedError("M4: two-stage 4K regenerate requires a video backbone")
        cur = latents
        for stage in self.stages:
            cur = regenerate_latents(
                self.backbone,
                cur,
                prompt_or_cond,
                stage,
                num_steps=num_steps,
                flow_shift=flow_shift,
                guidance_scale=guidance_scale,
                uncond=uncond,
                spatial_stride=spatial_stride,
                tile_size_latents=tile_size_latents,
                tile_overlap_latents=tile_overlap_latents,
                generator=generator,
            )
        return cur

    def upscale_av(
        self,
        video_latents: torch.Tensor,
        audio_track: torch.Tensor,
        prompt_or_cond: torch.Tensor,
        **upscale_kwargs,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Upscale video latents to 1080p/2K/4K while keeping the paired audio track bit-exact."""
        upscaled_video = self.upscale(video_latents, prompt_or_cond, **upscale_kwargs)
        return upscaled_video, audio_track
