# SPDX-License-Identifier: Apache-2.0
"""Multi-head mixture-of-experts FFN (MAGI-2 "MagiMoE" design, clean-room).

Design reference: Sand.ai, "MAGI-2 Preview: Scaling Video Generation Models
Efficiently" (tech blog, 2026-08). Only the published *description* is used;
no MAGI-2 code is copied. What the blog specifies and this module follows:

- a split projection ``W_in`` maps the hidden state into ``H`` routing heads
  of ``head_dim`` each (MAGI-2: 12 x 256 from a 3072-dim hidden);
- every head has its own router and its own pool of ``E`` experts and picks
  Top-``k`` of them independently (MAGI-2: 256 experts, Top-6 per head);
- each expert is a small SwiGLU FFN ``head_dim -> hidden -> head_dim``
  (MAGI-2: 256 -> 1280 -> 256, "SwiGLU7");
- head outputs are concatenated and merged back by ``W_out``;
- routing scores are computed in fp32;
- load balancing is auxiliary-loss-free: a per-(head, expert) bias is added
  to the scores for *selection only* and nudged after each step toward the
  mean load (DeepSeek-V3 style), applied independently per routing head.

Assumptions where the blog is silent (documented in docs/theama-magi.md):

- the score non-linearity is a sigmoid and the selected gates are
  renormalised to sum to 1 per head;
- "SwiGLU7" is read as SwiGLU with the gate/up activations clamped to +-7
  (``swiglu_limit``); set it to ``None`` for a plain SwiGLU.

The expert compute pads each (head, expert) group to the largest group and
runs all experts as one batched matmul (no Python loop over experts). The
first version looped over groups and measured 32 s/step for the S config on
an A40 (2026-12-10); a fused grouped-GEMM kernel is a later optimisation.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def swiglu(gate: torch.Tensor, up: torch.Tensor, limit: float | None = 7.0) -> torch.Tensor:
    """SwiGLU with optional activation clamp (``limit=None`` disables it)."""
    if limit is not None:
        gate = gate.clamp(max=limit)
        up = up.clamp(min=-limit, max=limit)
    return F.silu(gate) * up


class SwiGLUFFN(nn.Module):
    """Dense SwiGLU FFN used by the dense boundary layers."""

    def __init__(self, dim: int, hidden: int, swiglu_limit: float | None = 7.0):
        super().__init__()
        self.w_gate_up = nn.Linear(dim, 2 * hidden, bias=False)
        self.w_down = nn.Linear(hidden, dim, bias=False)
        self.swiglu_limit = swiglu_limit

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate, up = self.w_gate_up(x).chunk(2, dim=-1)
        return self.w_down(swiglu(gate, up, self.swiglu_limit))


class MultiHeadMoE(nn.Module):
    """Per-head routed MoE FFN.

    Args:
        dim: model hidden size.
        heads: number of routing heads ``H``.
        head_dim: width of each routed head slice.
        experts: experts per head ``E``.
        top_k: experts selected per head per token.
        hidden: expert FFN hidden width.
        bias_update_rate: step size of the aux-loss-free bias update.
    """

    def __init__(
        self,
        dim: int,
        heads: int,
        head_dim: int,
        experts: int,
        top_k: int,
        hidden: int,
        *,
        bias_update_rate: float = 1e-3,
        swiglu_limit: float | None = 7.0,
    ):
        super().__init__()
        if not 1 <= top_k <= experts:
            raise ValueError(f"top_k must be in [1, experts={experts}], got {top_k}")
        self.dim, self.heads, self.head_dim = dim, heads, head_dim
        self.experts, self.top_k, self.hidden = experts, top_k, hidden
        self.bias_update_rate = bias_update_rate
        self.swiglu_limit = swiglu_limit

        self.w_in = nn.Linear(dim, heads * head_dim, bias=False)
        self.w_out = nn.Linear(heads * head_dim, dim, bias=False)
        # One router matrix per head: (H, head_dim, E).
        self.router = nn.Parameter(torch.empty(heads, head_dim, experts))
        # Expert weights, batched over (head, expert).
        self.w_gate_up = nn.Parameter(torch.empty(heads, experts, head_dim, 2 * hidden))
        self.w_down = nn.Parameter(torch.empty(heads, experts, hidden, head_dim))
        # Aux-loss-free balancing state (not trained by the optimizer).
        self.register_buffer("expert_bias", torch.zeros(heads, experts), persistent=True)
        self.register_buffer("load_counts", torch.zeros(heads, experts), persistent=False)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.normal_(self.router, std=1.0 / math.sqrt(self.head_dim))
        nn.init.normal_(self.w_gate_up, std=1.0 / math.sqrt(self.head_dim))
        nn.init.normal_(self.w_down, std=1.0 / math.sqrt(self.hidden))

    # -- routing ---------------------------------------------------------------

    def route(self, h: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return (expert indices (N,H,k), gates (N,H,k)) for routed slices ``h`` (N,H,d)."""
        scores = torch.sigmoid(torch.einsum("nhd,hde->nhe", h.float(), self.router.float()))
        _, idx = torch.topk(scores + self.expert_bias.float()[None], self.top_k, dim=-1)
        gates = scores.gather(-1, idx)
        gates = gates / gates.sum(dim=-1, keepdim=True).clamp(min=1e-9)
        return idx, gates

    @torch.no_grad()
    def update_bias(self) -> dict[str, float]:
        """Aux-loss-free balancing step; resets the load counters.

        Overloaded experts get their selection bias lowered, underloaded ones
        raised, by a fixed ``bias_update_rate`` (sign update), per head.
        Returns load statistics accumulated since the last call.
        """
        counts = self.load_counts
        total = counts.sum()
        stats = {"moe_max_over_mean": 0.0, "moe_dead_frac": 0.0}
        if total > 0:
            mean = counts.mean(dim=-1, keepdim=True)
            self.expert_bias.add_(self.bias_update_rate * torch.sign(mean - counts))
            stats["moe_max_over_mean"] = float((counts.max(dim=-1).values / mean[:, 0].clamp(min=1e-9)).mean())
            stats["moe_dead_frac"] = float((counts == 0).float().mean())
        counts.zero_()
        return stats

    # -- compute ---------------------------------------------------------------

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        shape = x.shape
        flat = x.reshape(-1, shape[-1])
        n = flat.shape[0]
        h = self.w_in(flat).view(n, self.heads, self.head_dim)
        idx, gates = self.route(h)
        if self.training:
            with torch.no_grad():
                hits = F.one_hot(idx, self.experts).sum(dim=(0, 2)).to(self.load_counts.dtype)
                self.load_counts.add_(hits)

        # Flatten (token, head, k) assignments and sort them by (head, expert).
        group = (torch.arange(self.heads, device=x.device)[None, :, None] * self.experts + idx)
        group = group.reshape(-1)
        token = torch.arange(n, device=x.device)[:, None, None].expand_as(idx).reshape(-1)
        head = torch.arange(self.heads, device=x.device)[None, :, None].expand_as(idx).reshape(-1)
        gate_flat = gates.reshape(-1)
        order = torch.argsort(group, stable=True)
        group, token, head, gate_flat = group[order], token[order], head[order], gate_flat[order]
        xin_all = h[token, head]  # (N*H*k, d), expert-contiguous layout
        y = self._grouped_expert_ffn(xin_all, group)
        y = y * gate_flat[:, None].to(h.dtype)
        out = torch.zeros_like(h).index_put((token, head), y, accumulate=True)
        return self.w_out(out.reshape(n, -1)).reshape(*shape[:-1], self.dim)

    def _grouped_expert_ffn(self, xin: torch.Tensor, group: torch.Tensor) -> torch.Tensor:
        """Run each row of ``xin`` through expert ``group`` (rows sorted by group).

        Vectorised: rows are scattered into a zero-padded ``(G, C, d)`` buffer
        (``C`` = the largest group's row count) and every expert runs as one
        batched matmul, so there is no Python loop over (head, expert).
        Padding rows are zeros and are dropped on the way out.
        """
        num_groups = self.heads * self.experts
        counts = torch.bincount(group, minlength=num_groups)
        starts = torch.cumsum(counts, 0) - counts
        slot = torch.arange(group.numel(), device=group.device) - starts[group]
        cap = int(counts.max())
        buf = xin.new_zeros(num_groups, cap, self.head_dim)
        buf[group, slot] = xin
        w_gu = self.w_gate_up.reshape(num_groups, self.head_dim, 2 * self.hidden)
        w_dn = self.w_down.reshape(num_groups, self.hidden, self.head_dim)
        a, b = torch.bmm(buf, w_gu.to(buf.dtype)).chunk(2, dim=-1)
        out = torch.bmm(swiglu(a, b, self.swiglu_limit), w_dn.to(buf.dtype))
        return out[group, slot]

    def forward_dense_reference(self, x: torch.Tensor) -> torch.Tensor:
        """Run every expert on every token and mask; test oracle only."""
        shape = x.shape
        flat = x.reshape(-1, shape[-1])
        n = flat.shape[0]
        h = self.w_in(flat).view(n, self.heads, self.head_dim)
        idx, gates = self.route(h)
        weight = torch.zeros(n, self.heads, self.experts, dtype=h.dtype, device=h.device)
        weight.scatter_(-1, idx, gates.to(h.dtype))
        gate_up = torch.einsum("nhd,hedf->nhef", h, self.w_gate_up)
        a, b = gate_up.chunk(2, dim=-1)
        y = torch.einsum("nhef,hefd->nhed", swiglu(a, b, self.swiglu_limit), self.w_down)
        out = (y * weight[..., None]).sum(dim=2)
        return self.w_out(out.reshape(n, -1)).reshape(*shape[:-1], self.dim)

    def active_params_per_token(self) -> int:
        expert = self.head_dim * 2 * self.hidden + self.hidden * self.head_dim
        return (
            self.w_in.weight.numel()
            + self.w_out.weight.numel()
            + self.router.numel()
            + self.heads * self.top_k * expert
        )
