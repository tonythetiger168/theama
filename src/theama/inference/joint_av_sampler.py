# SPDX-License-Identifier: Apache-2.0
"""Joint A/V rectified-flow sampler with modality-aware CFG (M2 inference).

Integrates the flow-matching ODE ``dx/dt = v(x_t, t)`` from ``t = 1`` (pure
Gaussian noise) to ``t = 0`` (clean video + audio latents) under the Wan
noise-minus-data convention (``v = noise - data``).

Supports:
  * ``t2va`` — joint text-to-video-and-audio generation;
  * ``i2va`` — image-to-video-and-audio (clean first video latent frame
    clamped at every step, with optional per-token TI2V-5B timesteps);
  * ``v2a``  — video-to-audio foley/soundtrack (clean video latent held at
    ``t_v = 0`` while only the audio latent is denoised);
  * modality-aware CFG (independent ``video_guidance_scale`` and
    ``audio_guidance_scale``);
  * both ``wan_blocks`` (internal hooks) and ``latent_pre_backbone`` bridges;
  * optional :class:`~theama.model.audio_codec.AudioLatentStats`
    denormalization of the output audio latent before DAC decoding.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from theama.model.audio_codec import AudioLatentStats, denormalize_audio_latents
from theama.model.wan_adapter import (
    flatten_video_latents,
    shared_av_time_positions,
    unflatten_video_tokens,
)
from theama.train.train_joint_av import TASKS, sinusoidal_time_embedding

__all__ = [
    "JointAVSamplerConfig",
    "JointAVSampler",
    "flow_shift_schedule",
]


def flow_shift_schedule(
    num_steps: int,
    *,
    shift: float = 5.0,
    device=None,
) -> torch.Tensor:
    """Monotone flow schedule from 1.0 to 0.0 with Wan's SNR shift.

    Returns ``num_steps + 1`` float32 timesteps ``[t_0=1.0, ..., t_N=0.0]``.
    ``shift = 1.0`` is linear; ``shift > 1.0`` spends more steps at high noise
    (Wan 2.2 uses ``5.0`` at 720p).
    """
    if num_steps < 1:
        raise ValueError(f"num_steps must be >= 1, got {num_steps}")
    if shift <= 0:
        raise ValueError(f"flow shift must be > 0, got {shift}")
    linear = torch.linspace(1.0, 0.0, num_steps + 1, device=device, dtype=torch.float32)
    shifted = (shift * linear) / (1.0 + (shift - 1.0) * linear)
    shifted[0] = 1.0
    shifted[-1] = 0.0
    return shifted


@dataclass(frozen=True)
class JointAVSamplerConfig:
    """Sampling hyperparameters for :class:`JointAVSampler`."""

    num_steps: int = 40
    video_guidance_scale: float = 5.0
    audio_guidance_scale: float = 4.0
    flow_shift: float = 5.0
    bridge_location: str = "wan_blocks"  # "wan_blocks" | "latent_pre_backbone"
    time_scale: float = 1000.0
    i2va_expand_timesteps: bool = True
    exclude_last_bridge_block: bool = True


class JointAVSampler:
    """Euler rectified-flow ODE sampler for joint video + audio generation."""

    def __init__(
        self,
        video_backbone,
        audio_dit,
        config: JointAVSamplerConfig | None = None,
    ):
        self.video = video_backbone
        self.audio = audio_dit
        self.config = config or JointAVSamplerConfig()
        if self.config.bridge_location not in {"wan_blocks", "latent_pre_backbone"}:
            raise ValueError(f"unknown bridge_location: {self.config.bridge_location!r}")

    def _audio_cond(self, pooled_cond: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        time_mlp = getattr(self.audio, "time_mlp", None)
        if time_mlp is not None:
            return pooled_cond + time_mlp(t).to(dtype=pooled_cond.dtype)
        emb = sinusoidal_time_embedding(t, pooled_cond.shape[-1], self.config.time_scale)
        return pooled_cond + emb.to(dtype=pooled_cond.dtype)

    def _predict_pair(
        self,
        video_t: torch.Tensor,
        audio_t: torch.Tensor,
        t_v: torch.Tensor,
        t_a: torch.Tensor,
        video_cond: torch.Tensor,
        audio_cond: torch.Tensor,
        *,
        task: str,
        audio_text_tokens: torch.Tensor | None = None,
        audio_text_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor | None, torch.Tensor]:
        a_cond = self._audio_cond(audio_cond, t_a)
        text_kwargs = (
            {"text_tokens": audio_text_tokens, "text_mask": audio_text_mask}
            if getattr(self.audio, "text_dim", None) is not None and audio_text_tokens is not None
            else {}
        )
        first_frame_clean = bool(task == "i2va" and self.config.i2va_expand_timesteps)
        if self.config.bridge_location == "wan_blocks":
            extra = {}
            if first_frame_clean:
                extra["first_frame_clean"] = True
            if self.config.exclude_last_bridge_block:
                extra["exclude_last_bridge_block"] = True
            if text_kwargs:
                extra["audio_text_tokens"] = audio_text_tokens
                extra["audio_text_mask"] = audio_text_mask
            v_pred, a_pred = self.video.predict_joint_velocity(
                video_t,
                t_v,
                video_cond,
                audio_dit=self.audio,
                audio_latent=audio_t,
                audio_cond=a_cond,
                **extra,
            )
            return (None if task == "v2a" else v_pred), a_pred

        video_is_5d = video_t.ndim == 5
        bridge_tokens = flatten_video_latents(video_t) if video_is_5d else video_t
        if getattr(self.audio, "time_rope", False):
            v_pos, a_pos = shared_av_time_positions(
                tuple(video_t.shape[2:]),
                audio_t.shape[1],
                device=video_t.device,
                physical_time=bool(getattr(self.audio, "physical_time_rope", False)),
            )
            a_pred, joint_tokens = self.audio(
                audio_t, bridge_tokens, a_cond, v_pos, a_pos, **text_kwargs
            )
        else:
            a_pred, joint_tokens = self.audio(audio_t, bridge_tokens, a_cond, **text_kwargs)
        if task == "v2a":
            return None, a_pred
        joint_video = (
            unflatten_video_tokens(joint_tokens, tuple(video_t.shape))
            if video_is_5d
            else joint_tokens
        )
        if first_frame_clean:
            v_pred = self.video.predict_velocity(
                joint_video, t_v, video_cond, first_frame_clean=True
            )
        else:
            v_pred = self.video.predict_velocity(joint_video, t_v, video_cond)
        return v_pred, a_pred

    @torch.no_grad()
    def sample(
        self,
        *,
        video_shape: tuple[int, ...],
        audio_shape: tuple[int, int, int],
        video_cond: torch.Tensor,
        audio_cond: torch.Tensor,
        video_uncond: torch.Tensor | None = None,
        audio_uncond: torch.Tensor | None = None,
        audio_text_tokens: torch.Tensor | None = None,
        audio_text_mask: torch.Tensor | None = None,
        task: str = "t2va",
        clean_video: torch.Tensor | None = None,
        first_frame: torch.Tensor | None = None,
        audio_stats: AudioLatentStats | None = None,
        generator: torch.Generator | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Denoise ``(video_latent, audio_latent)`` from Gaussian noise to ``t = 0``."""
        if task not in TASKS:
            raise ValueError(f"unknown sampling task {task!r}; expected one of {TASKS}")
        if task == "v2a" and clean_video is None:
            raise ValueError("v2a sampling requires clean_video")
        if task == "i2va" and first_frame is None:
            raise ValueError("i2va sampling requires first_frame")

        device = audio_cond.device
        dtype = audio_cond.dtype
        batch = audio_shape[0]
        audio_t = torch.randn(audio_shape, generator=generator, device=device, dtype=dtype)
        if task == "v2a":
            video_t = clean_video.to(device=device, dtype=dtype)
        else:
            video_t = torch.randn(video_shape, generator=generator, device=device, dtype=dtype)
            if task == "i2va":
                video_t = torch.cat((first_frame.to(device=device, dtype=dtype), video_t[:, :, 1:]), dim=2)

        g_v = float(self.config.video_guidance_scale)
        g_a = float(self.config.audio_guidance_scale)
        use_cfg = (g_v != 1.0 and task != "v2a") or (g_a != 1.0)
        if use_cfg:
            if video_uncond is None:
                video_uncond = torch.zeros_like(video_cond)
            if audio_uncond is None:
                audio_uncond = torch.zeros_like(audio_cond)
            null_text_tokens = (
                torch.zeros_like(audio_text_tokens) if audio_text_tokens is not None else None
            )
        else:
            null_text_tokens = None

        schedule = flow_shift_schedule(
            self.config.num_steps, shift=self.config.flow_shift, device=device
        )
        zeros_t = torch.zeros(batch, device=device, dtype=torch.float32)

        for idx in range(self.config.num_steps):
            t_cur = schedule[idx]
            t_next = schedule[idx + 1]
            dt = (t_next - t_cur).to(dtype=dtype)  # negative: t decreases 1 -> 0
            t_a = torch.full((batch,), float(t_cur), device=device, dtype=torch.float32)
            t_v = zeros_t if task == "v2a" else t_a

            v_cond_pred, a_cond_pred = self._predict_pair(
                video_t,
                audio_t,
                t_v,
                t_a,
                video_cond,
                audio_cond,
                task=task,
                audio_text_tokens=audio_text_tokens,
                audio_text_mask=audio_text_mask,
            )
            if use_cfg:
                v_uncond_pred, a_uncond_pred = self._predict_pair(
                    video_t,
                    audio_t,
                    t_v,
                    t_a,
                    video_uncond,
                    audio_uncond,
                    task=task,
                    audio_text_tokens=null_text_tokens,
                    audio_text_mask=audio_text_mask,
                )
                a_pred = a_uncond_pred + g_a * (a_cond_pred - a_uncond_pred)
                v_pred = (
                    None
                    if v_cond_pred is None
                    else v_uncond_pred + g_v * (v_cond_pred - v_uncond_pred)
                )
            else:
                v_pred, a_pred = v_cond_pred, a_cond_pred

            audio_t = audio_t + dt * a_pred
            if v_pred is not None:
                video_t = video_t + dt * v_pred
                if task == "i2va":
                    video_t = torch.cat(
                        (first_frame.to(device=device, dtype=dtype), video_t[:, :, 1:]), dim=2
                    )

        if audio_stats is not None:
            audio_t = denormalize_audio_latents(audio_t, audio_stats)
        return video_t, audio_t
