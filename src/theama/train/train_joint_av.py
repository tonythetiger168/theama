# SPDX-License-Identifier: Apache-2.0
"""Joint audio-video flow-matching trainer (M2 CPU-testable core).

The external path uses ``predict_velocity(video_tokens, t, cond)`` after
``AudioDiT`` updates flattened latent tokens. The ``wan_blocks`` path instead
uses ``predict_joint_velocity`` to interleave audio segments and bridges inside
Wan. Both paths keep audio and video losses connected to both bridge directions.

The production Wan/DAC adapter is intentionally separate: this module contains
only framework-independent training math and parameter/optimizer handling.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F

from theama.model.lora import (
    inject_lora_into_audio_dit,
    iter_lora_modules,
    lora_parameters,
    merge_lora,
)
from theama.model.wan_adapter import (
    flatten_video_latents,
    shared_av_time_positions,
    unflatten_video_tokens,
)


# Multi-task training (docs/seedance-lessons.md P0-2, Seedance 1.5 recipe):
#   t2va — text -> video+audio: both streams noised, both losses (default);
#   i2va — first video latent frame given clean (TI2V-5B first-frame
#          conditioning), video loss on the remaining frames only;
#   v2a  — video given clean (t_v = 0), audio-only loss. The cheapest task
#          and the one that trains A/V alignment most directly, so it is the
#          intended main task of bridge warmup.
# Video-only tasks (t2v/i2v) are omitted: the Wan backbone is frozen, so a
# video-only loss would train nothing but the a2v bridges.
TASKS = ("t2va", "i2va", "v2a")


def logit_normal_sample(
    batch: int,
    mu: float = 0.0,
    sigma: float = 1.0,
    device=None,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Sample flow-matching timesteps in the open unit interval."""
    u = torch.randn(batch, device=device, generator=generator) * sigma + mu
    return torch.sigmoid(u)


def _time_view(t: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    return t.to(device=x.device, dtype=x.dtype).reshape(x.shape[0], *([1] * (x.ndim - 1)))


def flow_match_pair(
    x: torch.Tensor,
    noise: torch.Tensor,
    t: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return ``x_t`` and velocity target for the Wan noise-minus-data convention.

    ``x_t = (1 - t) * x + t * noise`` and ``v_true = noise - x``.
    ``t`` has shape ``(batch,)`` and is broadcast over all remaining dims.
    """
    if x.shape != noise.shape:
        raise ValueError(f"data/noise shape mismatch: {x.shape} vs {noise.shape}")
    if t.ndim != 1 or t.shape[0] != x.shape[0]:
        raise ValueError(f"t must have shape ({x.shape[0]},), got {tuple(t.shape)}")
    tv = _time_view(t, x)
    return (1.0 - tv) * x + tv * noise, noise - x


def flow_matching_loss(
    model_velocity: torch.Tensor,
    x1: torch.Tensor,
    x0_noise: torch.Tensor,
    t: torch.Tensor,
) -> torch.Tensor:
    """MSE against the noise-minus-data velocity at the sampled timesteps."""
    _, target = flow_match_pair(x1, x0_noise, t)
    return F.mse_loss(model_velocity, target)


def sinusoidal_time_embedding(
    t: torch.Tensor,
    dim: int,
    scale: float = 1000.0,
) -> torch.Tensor:
    """Sinusoidal embedding for continuous ``[0, 1]`` flow timesteps."""
    if dim < 2:
        raise ValueError("time embedding dim must be >= 2")
    half = dim // 2
    freq = torch.exp(
        -math.log(10000.0)
        * torch.arange(half, device=t.device, dtype=torch.float32)
        / half
    )
    angles = t.detach().float()[:, None] * scale * freq[None, :]
    emb = torch.cat((angles.sin(), angles.cos()), dim=-1)
    if emb.shape[-1] != dim:
        emb = F.pad(emb, (0, dim - emb.shape[-1]))
    return emb


def sample_cfg_drop_mask(
    batch: int,
    drop_prob: float,
    device=None,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Bernoulli mask over batch rows; True rows train on the null text cond.

    This is the training half of classifier-free guidance (CFG) for the audio
    stream: a fraction of rows sees the unconditional (null) conditioning so
    inference can later extrapolate between null and text-conditioned
    predictions per modality. ``p == 0`` and ``p == 1`` short-circuit without
    touching the RNG, so a zero dropout rate leaves the training stream
    bit-identical to pre-CFG runs.
    """
    if batch < 1:
        raise ValueError(f"batch must be >= 1, got {batch}")
    p = float(drop_prob)
    if not 0.0 <= p <= 1.0:
        raise ValueError(f"cfg drop probability must be in [0, 1], got {drop_prob}")
    if p == 0.0:
        return torch.zeros(batch, dtype=torch.bool, device=device)
    if p == 1.0:
        return torch.ones(batch, dtype=torch.bool, device=device)
    return torch.rand(batch, device=device, generator=generator) < p


def apply_cfg_dropout(
    cond: torch.Tensor,
    drop_mask: torch.Tensor,
    null_cond: torch.Tensor | None = None,
) -> torch.Tensor:
    """Return ``cond`` with masked rows replaced by the null (unconditional) embedding.

    ``cond`` is the pooled text conditioning ``(B, D)``; ``drop_mask`` is a
    bool tensor of shape ``(B,)`` — True rows become unconditional. The null
    embedding defaults to a zero vector (state-free null token, so enabling
    CFG dropout adds no checkpointed parameters); pass ``null_cond`` of shape
    ``(D,)`` or ``(1, D)`` to override. An all-False mask returns ``cond``
    unchanged (no copy, no numeric drift).
    """
    if cond.ndim != 2:
        raise ValueError(f"cond must be 2-D, got {tuple(cond.shape)}")
    if not isinstance(drop_mask, torch.Tensor) or drop_mask.dtype != torch.bool:
        raise TypeError("drop mask must be a bool tensor")
    if drop_mask.ndim != 1 or drop_mask.shape[0] != cond.shape[0]:
        raise ValueError(
            f"drop mask must have shape ({cond.shape[0]},), got {tuple(drop_mask.shape)}"
        )
    if not bool(drop_mask.any()):
        return cond
    if null_cond is None:
        null = torch.zeros(cond.shape[-1], device=cond.device, dtype=cond.dtype)
    else:
        if null_cond.ndim not in {1, 2} or null_cond.shape[-1] != cond.shape[-1]:
            raise ValueError(
                f"null_cond must have shape (D,) or (1,D) with D={cond.shape[-1]}, "
                f"got {tuple(null_cond.shape)}"
            )
        null = null_cond.reshape(1, -1).to(device=cond.device, dtype=cond.dtype)
    out = cond.clone()
    out[drop_mask.to(cond.device)] = null.expand(int(drop_mask.sum()), -1)
    return out


class JointAVTrainer:
    """Bridge-warmup then full-audio fine-tuning with a frozen video backbone.

    Config keys: ``phase`` (``bridge`` or ``full``), ``lr``, ``weight_decay``,
    ``audio_loss_weight``, ``video_loss_weight``, ``max_grad_norm``, ``mu``,
    ``sigma``, ``time_scale``, ``bridge_lora_rank`` (0 disables LoRA),
    ``bridge_lora_alpha`` (defaults to ``2 * rank``), ``bridge_location``
    (``latent_pre_backbone`` or ``wan_blocks``) and ``cfg_dropout`` (text-
    conditioning drop probability for classifier-free guidance; default 0.0
    disables it and leaves training bit-identical to pre-CFG runs). Changing
    phase rebuilds the optimizer so no stale optimizer state is carried
    across the warmup/full boundary.

    With ``bridge_lora_rank > 0`` the bridge phase injects LoRA into every
    bridge ``v2a``/``a2v`` out-projection and trains only the low-rank
    tensors; switching to ``full`` merges the adapters back into plain
    linears first, so full fine-tuning starts from the warmed-up bridges.
    """

    def __init__(self, video_backbone, audio_dit, config: dict | None = None):
        self.video = video_backbone
        self.audio = audio_dit
        self.config = {
            "phase": "bridge",
            "lr": 1e-4,
            "weight_decay": 0.01,
            "audio_loss_weight": 1.0,
            "video_loss_weight": 1.0,
            "max_grad_norm": 1.0,
            "mu": 0.0,
            "sigma": 1.0,
            "time_scale": 1000.0,
            "bridge_lora_rank": 0,
            "bridge_lora_alpha": None,
            "bridge_location": "latent_pre_backbone",
            "cfg_dropout": 0.0,
            "i2va_expand_timesteps": False,
            "exclude_last_bridge_block": False,
            **(config or {}),
        }
        if self.config["bridge_location"] not in {"latent_pre_backbone", "wan_blocks"}:
            raise ValueError(f"unknown M2 bridge_location: {self.config['bridge_location']}")
        if not 0.0 <= float(self.config["cfg_dropout"]) <= 1.0:
            raise ValueError(f"cfg_dropout must be in [0, 1], got {self.config['cfg_dropout']}")
        self.optimizer: torch.optim.Optimizer | None = None
        self._trainable_params: list[torch.nn.Parameter] = []
        self.set_phase(self.config["phase"])

    def set_phase(self, phase: str) -> None:
        """Freeze Wan always; optimize audio_only (Stage 0), bridges only, or full audio."""
        if phase not in {"audio_only", "bridge", "full"}:
            raise ValueError(f"unknown M2 training phase: {phase}")
        self.phase = phase
        self.config["phase"] = phase
        rank = int(self.config["bridge_lora_rank"])
        if phase == "full" and rank > 0 and iter_lora_modules(self.audio):
            merge_lora(self.audio)
        for param in self.video.parameters():
            param.requires_grad_(False)
        for param in self.audio.parameters():
            param.requires_grad_(False)
        if phase == "audio_only":
            bridge_ids = {id(p) for p in self.audio.bridges.parameters()}
            self._trainable_params = [
                p for p in self.audio.parameters() if id(p) not in bridge_ids
            ]
        elif phase == "bridge" and rank > 0:
            inject_lora_into_audio_dit(
                self.audio, rank=rank, alpha=self.config["bridge_lora_alpha"]
            )
            self._trainable_params = lora_parameters(self.audio.bridges)
        else:
            params = (
                self.audio.bridges.parameters() if phase == "bridge" else self.audio.parameters()
            )
            self._trainable_params = list(params)
        if not self._trainable_params:
            raise ValueError(f"{phase} phase has no trainable parameters; check bridge schedule")
        for param in self._trainable_params:
            param.requires_grad_(True)
        self.optimizer = torch.optim.AdamW(
            self._trainable_params,
            lr=float(self.config["lr"]),
            weight_decay=float(self.config["weight_decay"]),
        )

    def _condition(self, cond: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        time_mlp = getattr(self.audio, "time_mlp", None)
        if time_mlp is not None:
            return cond + time_mlp(t).to(dtype=cond.dtype)
        emb = sinusoidal_time_embedding(t, cond.shape[-1], float(self.config["time_scale"]))
        return cond + emb.to(dtype=cond.dtype)

    def train_step(self, batch: dict[str, torch.Tensor]) -> dict[str, float]:
        """Run one real forward/backward/optimizer step and return finite metrics.

        Required batch keys are ``audio_latent`` (B,Ta,Da), ``video_tokens``
        (B,Tv,Dv) or Wan latents (B,C,F,H,W), and pooled audio ``cond`` (B,Da).
        Wan batches additionally supply ``video_cond`` (B,L,4096), which is
        passed directly to the video adapter. Optional ``audio_noise`` and
        ``video_noise`` make the step deterministic for tests/replays, and an
        optional bool ``cfg_drop_mask`` (B,) overrides the sampled CFG dropout
        mask (rows marked True train on the null text cond; the mask is
        applied to the pooled ``cond`` before the time embedding is added, so
        unconditional rows still receive their timestep). Optional ``task``
        (one of :data:`TASKS`, default ``t2va``) selects the multi-task
        objective for the whole batch; ``t2va`` is the pre-task-mix step.
        Noise/timestep sampling consumes the RNG identically for every task,
        so switching tasks does not shift the random stream of later steps.
        An optional ``weight`` (B,) float tensor in (0, 1] down-weights
        flagged rows per-row in the loss mean (manifest_filter
        ``--down-weight`` stamped rows); absent keeps the plain batch-mean
        path bit-identical.
        """
        if self.optimizer is None:
            raise RuntimeError("optimizer is not initialized")
        missing = {"audio_latent", "video_tokens", "cond"} - batch.keys()
        if missing:
            raise KeyError(f"missing M2 batch keys: {sorted(missing)}")

        audio = batch["audio_latent"]
        video = batch["video_tokens"]
        cond = batch["cond"]
        if audio.shape[0] != video.shape[0] or audio.shape[0] != cond.shape[0]:
            raise ValueError("audio, video and cond batch sizes must match")
        if audio.ndim != 3 or video.ndim not in {3, 5} or cond.ndim != 2:
            raise ValueError(
                "expected audio tokens to be 3-D, video to be 3-D/5-D and cond to be 2-D"
            )
        video_cond = batch.get("video_cond")
        if video_cond is not None and (
            video_cond.ndim != 3 or video_cond.shape[0] != audio.shape[0]
        ):
            raise ValueError("expected video_cond to have shape (B,L,D)")

        task = batch.get("task", "t2va")
        if task not in TASKS:
            raise ValueError(f"unknown M2 task {task!r}; expected one of {TASKS}")
        if task == "i2va" and (video.ndim != 5 or video.shape[2] < 2):
            raise ValueError("i2va needs Wan latents (B,C,F,H,W) with F >= 2")

        device = audio.device
        batch_size = audio.shape[0]
        drop_mask = batch.get("cfg_drop_mask")
        if drop_mask is None:
            drop_mask = sample_cfg_drop_mask(
                batch_size,
                float(self.config["cfg_dropout"]),
                device=device,
            )
        cond = apply_cfg_dropout(cond, drop_mask)
        # Token-level text conditioning for audio cross-attention (when enabled on AudioDiT)
        audio_text_tokens = None
        audio_text_mask = None
        if getattr(self.audio, "text_dim", None) is not None:
            if "audio_cond_text" in batch:
                audio_text_tokens = batch["audio_cond_text"]
                audio_text_mask = batch.get("audio_text_mask")
            elif video_cond is not None:
                audio_text_tokens = video_cond
                audio_text_mask = batch.get("text_mask")
            if audio_text_tokens is not None and bool(drop_mask.any()):
                audio_text_tokens = audio_text_tokens.clone()
                audio_text_tokens[drop_mask.to(audio_text_tokens.device)] = 0

        t_a = logit_normal_sample(
            batch_size,
            mu=float(self.config["mu"]),
            sigma=float(self.config["sigma"]),
            device=device,
        )
        t_v = logit_normal_sample(
            batch_size,
            mu=float(self.config["mu"]),
            sigma=float(self.config["sigma"]),
            device=device,
        )
        noise_a = batch["audio_noise"] if "audio_noise" in batch else torch.randn_like(audio)
        noise_v = batch["video_noise"] if "video_noise" in batch else torch.randn_like(video)
        if task == "v2a":
            t_v = torch.zeros_like(t_v)  # video is the clean condition
        audio_t, audio_target = flow_match_pair(audio, noise_a, t_a)
        video_t, video_target = flow_match_pair(video, noise_v, t_v)
        if task == "i2va":
            video_t = torch.cat((video[:, :, :1], video_t[:, :, 1:]), dim=2)

        text_kwargs = (
            {"text_tokens": audio_text_tokens, "text_mask": audio_text_mask}
            if audio_text_tokens is not None
            else {}
        )
        use_physical_time = bool(getattr(self.audio, "physical_time_rope", False))
        if self.phase == "audio_only":
            a_pos = None
            if getattr(self.audio, "time_rope", False):
                frames = video_t.shape[2] if video_t.ndim == 5 else max(audio_t.shape[1], 1)
                _, a_pos = shared_av_time_positions(
                    (frames, 1, 1),
                    audio_t.shape[1],
                    device=audio_t.device,
                    physical_time=use_physical_time,
                )
            audio_pred = self.audio.forward_audio_only(
                audio_t, self._condition(cond, t_a), a_pos, **text_kwargs
            )
            video_pred = None
        else:
            video_is_5d = video_t.ndim == 5
            if video_cond is None:
                video_cond = self._condition(cond, t_v)
            first_frame_clean = bool(
                task == "i2va" and self.config.get("i2va_expand_timesteps", False)
            )
            exclude_last = bool(self.config.get("exclude_last_bridge_block", False))
            if self.config["bridge_location"] == "wan_blocks":
                if not video_is_5d:
                    raise ValueError("wan_blocks bridging requires Wan latents (B,C,F,H,W)")
                if not hasattr(self.video, "predict_joint_velocity"):
                    raise TypeError("wan_blocks requires a WanVideoAdapter video backbone")
                extra_kw = {}
                if first_frame_clean:
                    extra_kw["first_frame_clean"] = True
                if exclude_last:
                    extra_kw["exclude_last_bridge_block"] = True
                if audio_text_tokens is not None:
                    extra_kw["audio_text_tokens"] = audio_text_tokens
                    extra_kw["audio_text_mask"] = audio_text_mask
                video_pred, audio_pred = self.video.predict_joint_velocity(
                    video_t,
                    t_v,
                    video_cond,
                    audio_dit=self.audio,
                    audio_latent=audio_t,
                    audio_cond=self._condition(cond, t_a),
                    **extra_kw,
                )
            else:
                bridge_tokens = flatten_video_latents(video_t) if video_is_5d else video_t
                if getattr(self.audio, "time_rope", False):
                    if not video_is_5d:
                        raise ValueError(
                            "time_rope needs Wan latents (B,C,F,H,W) to build the A/V timeline"
                        )
                    v_pos, a_pos = shared_av_time_positions(
                        tuple(video_t.shape[2:]),
                        audio_t.shape[1],
                        device=video_t.device,
                        physical_time=use_physical_time,
                    )
                    audio_pred, joint_tokens = self.audio(
                        audio_t, bridge_tokens, self._condition(cond, t_a), v_pos, a_pos,
                        **text_kwargs,
                    )
                else:
                    audio_pred, joint_tokens = self.audio(
                        audio_t, bridge_tokens, self._condition(cond, t_a), **text_kwargs
                    )
                joint_video = (
                    unflatten_video_tokens(joint_tokens, tuple(video_t.shape))
                    if video_is_5d
                    else joint_tokens
                )
                if not hasattr(self.video, "predict_velocity"):
                    raise TypeError(
                        "video backbone must implement predict_velocity(tokens, t, cond)"
                    )
                if task == "v2a":
                    video_pred = None  # no video loss: skip the frozen backbone
                elif first_frame_clean:
                    video_pred = self.video.predict_velocity(
                        joint_video, t_v, video_cond, first_frame_clean=True
                    )
                else:
                    video_pred = self.video.predict_velocity(joint_video, t_v, video_cond)
        row_weight = batch.get("weight")
        if row_weight is not None:
            if not torch.is_tensor(row_weight) or row_weight.ndim != 1 \
                    or row_weight.shape[0] != batch_size:
                raise ValueError("expected weight to be a (B,) tensor")
            row_weight = row_weight.to(device=device, dtype=audio_pred.dtype)
            if not bool(torch.isfinite(row_weight).all()) or bool(
                (row_weight <= 0).any() or (row_weight > 1).any()
            ):
                raise ValueError("weight values must be finite and in (0, 1]")

            def _row_mse(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
                dims = tuple(range(1, pred.ndim))
                return ((pred - target) ** 2).mean(dim=dims)

            denom = row_weight.sum().clamp(min=1e-8)
            audio_loss = (row_weight * _row_mse(audio_pred, audio_target)).sum() / denom
            loss = float(self.config["audio_loss_weight"]) * audio_loss
            if task == "v2a" or video_pred is None:
                video_loss = torch.zeros((), device=device)
            else:
                if task == "i2va":
                    video_loss = (
                        row_weight * _row_mse(video_pred[:, :, 1:], video_target[:, :, 1:])
                    ).sum() / denom
                else:
                    video_loss = (
                        row_weight * _row_mse(video_pred, video_target)
                    ).sum() / denom
                loss = loss + float(self.config["video_loss_weight"]) * video_loss
        else:
            audio_loss = F.mse_loss(audio_pred, audio_target)
            loss = float(self.config["audio_loss_weight"]) * audio_loss
            if task == "v2a" or video_pred is None:
                video_loss = torch.zeros((), device=device)
            else:
                if task == "i2va":
                    video_loss = F.mse_loss(video_pred[:, :, 1:], video_target[:, :, 1:])
                else:
                    video_loss = F.mse_loss(video_pred, video_target)
                loss = loss + float(self.config["video_loss_weight"]) * video_loss

        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(
            self._trainable_params, float(self.config["max_grad_norm"])
        )
        self.optimizer.step()
        return {
            "loss": float(loss.detach()),
            "audio_loss": float(audio_loss.detach()),
            "video_loss": float(video_loss.detach()),
            "grad_norm": float(grad_norm.detach()),
            "t_audio_mean": float(t_a.mean()),
            "t_video_mean": float(t_v.mean()),
            "cfg_dropped": float(drop_mask.sum()),
            "task_id": float(TASKS.index(task)),
        }
