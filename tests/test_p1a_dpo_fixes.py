# SPDX-License-Identifier: Apache-2.0
"""CPU unit tests for video LoRA-DPO fixes (src/theama/train/dpo.py):
shared timestep & noise across (win, lose), bf16 dtype preservation, and
logit-normal vs uniform timestep sampling.
"""

from __future__ import annotations

import math

import pytest
import torch

from theama.train.dpo import compute_pair_dpo_loss, flow_match_pair


def test_dpo_pair_shares_timestep_and_noise_between_win_and_lose():
    seen: list[tuple[torch.Tensor, torch.Tensor]] = []

    def fake_model(x_t, timestep, ctx):
        seen.append((x_t.detach().clone(), timestep.detach().clone()))
        return torch.zeros_like(x_t)

    gen = torch.Generator().manual_seed(42)
    x_w = torch.randn(1, 4, 2, 2, 2)
    x_l = torch.randn(1, 4, 2, 2, 2)
    ctx = torch.randn(1, 8, 16)

    loss = compute_pair_dpo_loss(
        fake_model, fake_model, x_w, x_l, ctx, beta=500.0, gen=gen, t_sampling="logit_normal"
    )
    assert math.isclose(float(loss), math.log(2.0), rel_tol=1e-5)
    x_t, ts = seen[0]
    assert ts[0].item() == ts[1].item(), "win and lose must share the same timestep"
    # Verify noise was shared: x_t_w - x_t_l == (1 - t) * (x_w - x_l)
    # (independent noise would add t * (noise_w - noise_l) != 0)
    t_approx = ts[0].float() / 1000.0
    diff_actual = x_t[0] - x_t[1]
    diff_expected = (1.0 - t_approx) * (x_w[0] - x_l[0])
    assert torch.allclose(diff_actual, diff_expected, atol=1e-2)


def test_dpo_preserves_bfloat16_dtype_through_flow_match_pair():
    observed_dtypes: list[torch.dtype] = []

    def bf16_model(x_t, timestep, ctx):
        observed_dtypes.append(x_t.dtype)
        return torch.zeros_like(x_t)

    x_w = torch.randn(1, 4, 2, 2, 2, dtype=torch.bfloat16)
    x_l = torch.randn(1, 4, 2, 2, 2, dtype=torch.bfloat16)
    ctx = torch.randn(1, 6, 16, dtype=torch.bfloat16)
    gen = torch.Generator().manual_seed(7)

    x_t_direct, v_direct = flow_match_pair(x_w, torch.randn_like(x_w), torch.tensor([0.3]))
    assert x_t_direct.dtype == torch.bfloat16
    assert v_direct.dtype == torch.bfloat16

    loss = compute_pair_dpo_loss(
        bf16_model, bf16_model, x_w, x_l, ctx, beta=200.0, gen=gen, t_sampling="uniform"
    )
    assert torch.isfinite(loss)
    assert observed_dtypes == [torch.bfloat16, torch.bfloat16]


def test_dpo_rejects_unknown_t_sampling_and_shape_mismatch():
    x_w = torch.randn(1, 4, 2, 2, 2)
    x_l = torch.randn(1, 4, 2, 2, 2)
    ctx = torch.randn(1, 4, 8)
    with pytest.raises(ValueError, match="t_sampling"):
        compute_pair_dpo_loss(
            lambda x, t, c: x, lambda x, t, c: x, x_w, x_l, ctx, 100.0, t_sampling="bad"
        )
    with pytest.raises(ValueError, match="mismatch"):
        compute_pair_dpo_loss(
            lambda x, t, c: x, lambda x, t, c: x, x_w, torch.randn(1, 4, 3, 2, 2), ctx, 100.0
        )
