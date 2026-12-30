# SPDX-License-Identifier: Apache-2.0
"""Muon + AdamW hybrid optimizer ("MagiMuon"-style split, clean-room).

MAGI-2's blog says matrix parameters are trained with Muon, orthogonalised
independently per matrix, with router gates grouped per head and the expert
up/gate/down projections flattened over the (head x expert) batch; adapters
and gating/scalar parameters use Adam-style updates. This module follows that
split on one GPU:

- a parameter with ``ndim >= 2`` is a stack of matrices over its leading
  dims (e.g. expert weights ``(H, E, a, b)`` or a per-head router
  ``(H, d, E)``); each trailing ``(a, b)`` matrix is orthogonalised on its
  own with a batched Newton-Schulz iteration;
- everything else (1-D scales, biases, embeddings, modulation tables and any
  parameter whose name matches ``adam_name_patterns``) uses AdamW.

The Newton-Schulz quintic coefficients and the shape-aware update scale
``0.2 * sqrt(max(a, b))`` (which makes Muon's update RMS match AdamW's so one
learning rate serves both) follow the public Muon literature (Jordan et al.
2024; Moonshot "Muon is Scalable", 2025).
"""

from __future__ import annotations

import math
import re
from collections.abc import Iterable

import torch

NS_COEFFS = (3.4445, -4.7750, 2.0315)

# Names routed to AdamW even if they are matrices: input/output adapters,
# modality/time tables (the blog keeps "adapters" on Adam).
DEFAULT_ADAM_PATTERNS = (
    r"(^|\.)(video_in|audio_in|text_in|ref_in|lowres_in|video_out|audio_out)\.",
    r"modality_embed",
    r"(^|\.)modulation$",
    r"out_mod",
    r"time_mlp",
    r"time_mod",
)


@torch.no_grad()
def newton_schulz(g: torch.Tensor, steps: int = 5, eps: float = 1e-7) -> torch.Tensor:
    """Approximately orthogonalise each trailing matrix of ``g`` (batched)."""
    if g.ndim < 2:
        raise ValueError("newton_schulz needs a matrix (or a stack of matrices)")
    a, b, c = NS_COEFFS
    x = g.float()
    transpose = x.shape[-2] > x.shape[-1]
    if transpose:
        x = x.transpose(-2, -1)
    x = x / (x.norm(dim=(-2, -1), keepdim=True) + eps)
    for _ in range(steps):
        m = x @ x.transpose(-2, -1)
        x = a * x + (b * m + c * m @ m) @ x
    if transpose:
        x = x.transpose(-2, -1)
    return x.to(g.dtype)


def split_param_groups(
    named_params: Iterable[tuple[str, torch.nn.Parameter]],
    adam_name_patterns: Iterable[str] = DEFAULT_ADAM_PATTERNS,
) -> tuple[list[torch.nn.Parameter], list[torch.nn.Parameter], list[str], list[str]]:
    """Return ``(muon_params, adam_params, muon_names, adam_names)``."""
    pats = [re.compile(p) for p in adam_name_patterns]
    muon, adam, mn, an = [], [], [], []
    for name, p in named_params:
        if not p.requires_grad:
            continue
        if p.ndim >= 2 and not any(r.search(name) for r in pats):
            muon.append(p)
            mn.append(name)
        else:
            adam.append(p)
            an.append(name)
    return muon, adam, mn, an


class MuonAdamW(torch.optim.Optimizer):
    """One optimizer, two update rules, selected per param group (``use_muon``)."""

    def __init__(
        self,
        model: torch.nn.Module,
        lr: float = 2e-4,
        weight_decay: float = 0.01,
        momentum: float = 0.95,
        nesterov: bool = True,
        ns_steps: int = 5,
        betas: tuple[float, float] = (0.9, 0.95),
        eps: float = 1e-8,
        adam_name_patterns: Iterable[str] = DEFAULT_ADAM_PATTERNS,
    ):
        muon, adam, self.muon_names, self.adam_names = split_param_groups(
            model.named_parameters(), adam_name_patterns
        )
        groups = []
        if muon:
            groups.append(dict(params=muon, use_muon=True))
        if adam:
            groups.append(dict(params=adam, use_muon=False))
        defaults = dict(
            lr=lr, weight_decay=weight_decay, momentum=momentum, nesterov=nesterov,
            ns_steps=ns_steps, betas=betas, eps=eps,
        )
        super().__init__(groups, defaults)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            lr, wd = group["lr"], group["weight_decay"]
            for p in group["params"]:
                if p.grad is None:
                    continue
                g = p.grad
                state = self.state[p]
                if group["use_muon"]:
                    buf = state.get("momentum_buffer")
                    if buf is None:
                        buf = state["momentum_buffer"] = torch.zeros_like(g)
                    buf.mul_(group["momentum"]).add_(g)
                    u = g.add(buf, alpha=group["momentum"]) if group["nesterov"] else buf
                    u = newton_schulz(u, group["ns_steps"])
                    scale = 0.2 * math.sqrt(max(p.shape[-2], p.shape[-1]))
                    p.mul_(1 - lr * wd)
                    p.add_(u, alpha=-lr * scale)
                else:
                    b1, b2 = group["betas"]
                    if not state:
                        state["step"] = 0
                        state["exp_avg"] = torch.zeros_like(p)
                        state["exp_avg_sq"] = torch.zeros_like(p)
                    state["step"] += 1
                    m, v = state["exp_avg"], state["exp_avg_sq"]
                    m.mul_(b1).add_(g, alpha=1 - b1)
                    v.mul_(b2).addcmul_(g, g, value=1 - b2)
                    bc1 = 1 - b1 ** state["step"]
                    bc2 = 1 - b2 ** state["step"]
                    denom = (v / bc2).sqrt_().add_(group["eps"])
                    if p.ndim >= 2:  # no decay on scales / biases
                        p.mul_(1 - lr * wd)
                    p.addcdiv_(m, denom, value=-lr / bc1)
        return loss
