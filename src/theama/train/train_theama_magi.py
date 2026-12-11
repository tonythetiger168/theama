# SPDX-License-Identifier: Apache-2.0
"""Flow-matching trainer for the single-stream Theama-MAGI model.

Batches use the existing joint latent cache contract
(:func:`theama.data.joint_latent_loader.collate_joint_latent`):
``video_tokens (B,C,F,H,W)``, ``audio_latent (B,Ta,Da)``, ``video_cond
(B,L,Dt)``, ``text_mask (B,L)`` and optional per-row ``weight``.

Because every token carries its own flow time, one model learns several
tasks by choosing which tokens are clean (t = 0, used as conditioning, no
loss) and which are noised (loss):

====== ====================================== ============================
task   noised (loss)                          clean conditioning
====== ====================================== ============================
t2va   all video + all audio                  text
i2va   video frames 1.. + all audio           text + video latent frame 0
v2a    all audio                              text + full video
a2v    all video                              text + full audio
====== ====================================== ============================

Video and audio draw independent logit-normal times (MAGI-2 uses separate
times per modality as well). CFG text dropout replaces the text mask with
all-False for the selected rows, so the null condition is "no text tokens"
and adds no parameters.
"""

from __future__ import annotations

import random

import torch

from theama.model.theama_magi import TheamaMagi
from theama.train.muon import MuonAdamW
from theama.train.train_joint_av import logit_normal_sample, sample_cfg_drop_mask

TASKS = ("t2va", "i2va", "v2a", "a2v")
DEFAULT_TASK_MIX = {"t2va": 0.6, "i2va": 0.2, "v2a": 0.1, "a2v": 0.1}


def normalize_task_mix(mix: dict | None) -> dict[str, float]:
    mix = dict(DEFAULT_TASK_MIX if mix is None else mix)
    unknown = set(mix) - set(TASKS)
    if unknown:
        raise ValueError(f"unknown task(s) {sorted(unknown)}; expected subset of {TASKS}")
    total = sum(float(v) for v in mix.values())
    if total <= 0 or any(float(v) < 0 for v in mix.values()):
        raise ValueError("task mix weights must be >= 0 with a positive sum")
    return {k: float(v) / total for k, v in mix.items() if float(v) > 0}


def _masked_mse(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor,
                row_weight: torch.Tensor | None) -> torch.Tensor:
    """Mean squared error over masked elements; ``mask`` broadcasts to ``pred``."""
    err = (pred.float() - target.float()).pow(2) * mask
    per_row = err.flatten(1).sum(1)
    count = mask.expand_as(err).flatten(1).sum(1)
    if row_weight is not None:
        per_row = per_row * row_weight
        count = count * (row_weight > 0)
    return per_row.sum() / count.sum().clamp(min=1.0)


class TheamaMagiTrainer:
    def __init__(self, model: TheamaMagi, config: dict | None = None):
        cfg = dict(config or {})
        self.model = model
        self.cfg = cfg
        self.task_mix = normalize_task_mix(cfg.get("task_mix"))
        self.optimizer = MuonAdamW(
            model,
            lr=float(cfg.get("lr", 2e-4)),
            weight_decay=float(cfg.get("weight_decay", 0.01)),
        )
        self.rng = random.Random(int(cfg.get("task_seed", 0)))
        self.step_count = 0

    def sample_task(self) -> str:
        r, acc = self.rng.random(), 0.0
        for task, w in self.task_mix.items():
            acc += w
            if r < acc:
                return task
        return next(reversed(self.task_mix))

    def _times(self, task: str, b: int, frames: int, ta: int, device):
        mu, sigma = float(self.cfg.get("mu", 0.0)), float(self.cfg.get("sigma", 1.0))
        tv = logit_normal_sample(b, mu, sigma, device=device)[:, None].expand(b, frames).clone()
        ta_ = logit_normal_sample(b, mu, sigma, device=device)[:, None].expand(b, ta).clone()
        if task == "i2va":
            tv[:, 0] = 0.0
        elif task == "v2a":
            tv.zero_()
        elif task == "a2v":
            ta_.zero_()
        return tv, ta_

    def train_step(self, batch: dict, task: str | None = None) -> dict[str, float]:
        model = self.model
        model.train()
        device = next(model.parameters()).device
        dtype = next(model.parameters()).dtype
        video = batch["video_tokens"].to(device, dtype)
        audio = batch["audio_latent"].to(device, dtype)
        text = batch["video_cond"].to(device, dtype)
        text_mask = batch["text_mask"].to(device).bool()
        weight = batch.get("weight")
        weight = None if weight is None else weight.to(device).float()
        b, _, f, _, _ = video.shape
        ta = audio.shape[1]
        task = task or self.sample_task()

        tv, t_a = self._times(task, b, f, ta, device)
        drop = sample_cfg_drop_mask(b, float(self.cfg.get("cfg_dropout", 0.1)), device=device)
        if bool(drop.any()):
            text_mask = text_mask & ~drop[:, None]

        nv, na = torch.randn_like(video), torch.randn_like(audio)
        tvv = tv[:, None, :, None, None].to(dtype)
        tav = t_a[:, :, None].to(dtype)
        v_in = (1 - tvv) * video + tvv * nv
        a_in = (1 - tav) * audio + tav * na
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=bool(self.cfg.get("amp_bf16"))):
            v_pred, a_pred = model(v_in, a_in, text, text_mask, tv, t_a)

        v_mask = (tv > 0).to(torch.float32)[:, None, :, None, None]
        a_mask = (t_a > 0).to(torch.float32)[:, :, None]
        loss_v = _masked_mse(v_pred, nv - video, v_mask, weight)
        loss_a = _masked_mse(a_pred, na - audio, a_mask, weight)
        wv = float(self.cfg.get("video_loss_weight", 1.0)) * float(v_mask.sum() > 0)
        wa = float(self.cfg.get("audio_loss_weight", 1.0)) * float(a_mask.sum() > 0)
        loss = (wv * loss_v + wa * loss_a) / max(wv + wa, 1e-9)

        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(
            model.parameters(), float(self.cfg.get("max_grad_norm", 1.0))
        )
        self.optimizer.step()
        moe_stats = model.update_moe_bias()
        self.step_count += 1
        out = {
            "loss": float(loss.detach()),
            "loss_video": float(loss_v.detach()),
            "loss_audio": float(loss_a.detach()),
            "grad_norm": float(grad_norm),
            "task": task,
            "cfg_dropped": int(drop.sum()),
        }
        out.update(moe_stats)
        return out

    def state_dict(self) -> dict:
        return {
            "model": self.model.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "step": self.step_count,
            "rng": self.rng.getstate(),
            "model_config": self.model.cfg.to_dict(),
        }

    def load_state_dict(self, state: dict) -> None:
        self.model.load_state_dict(state["model"])
        self.optimizer.load_state_dict(state["optimizer"])
        self.step_count = int(state["step"])
        self.rng.setstate(state["rng"])


@torch.no_grad()
def sample_euler(
    model: TheamaMagi,
    text: torch.Tensor,
    text_mask: torch.Tensor,
    video_shape: tuple[int, ...],
    audio_shape: tuple[int, ...],
    steps: int = 30,
    video_cfg: float = 5.0,
    audio_cfg: float = 7.0,
    generator: torch.Generator | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Joint T2VA Euler sampler with separate video/audio CFG scales.

    The defaults (5.0 / 7.0) are the per-modality guidance scales in the
    MAGI-2 Preview inference config. Integrates t from 1 (noise) to 0.
    """
    model.eval()
    p = next(model.parameters())
    v = torch.randn(video_shape, generator=generator, device=p.device, dtype=p.dtype)
    a = torch.randn(audio_shape, generator=generator, device=p.device, dtype=p.dtype)
    b = v.shape[0]
    null_mask = torch.zeros_like(text_mask, dtype=torch.bool)
    ts = torch.linspace(1.0, 0.0, steps + 1, device=p.device)
    for i in range(steps):
        t, t_next = ts[i], ts[i + 1]
        tb = t.expand(b)
        vc, ac = model(v, a, text, text_mask, tb, tb)
        if video_cfg != 1.0 or audio_cfg != 1.0:
            vu, au = model(v, a, text, null_mask, tb, tb)
            vc = vu + video_cfg * (vc - vu)
            ac = au + audio_cfg * (ac - au)
        v = v + (t_next - t) * vc
        a = a + (t_next - t) * ac
    return v, a
