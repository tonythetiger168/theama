# SPDX-License-Identifier: Apache-2.0
"""Boundary pins for ``theama.model.lora`` (M2 bridge warmup LoRA).

Pure-CPU contract tests: no GPU, no network, no weights. Every expected
value below was probed against the real module (torch CPU) before being
pinned.
"""

import inspect
import math

import pytest
import torch
import torch.nn as nn

import theama.model.lora as m
from theama.model.lora import (
    LoRALinear,
    inject_lora_into_audio_dit,
    iter_lora_modules,
    lora_parameters,
    lora_state_dict,
    merge_lora,
)


class _Attn(nn.Module):
    def __init__(self):
        super().__init__()
        self.out_proj = nn.Linear(6, 4)


class _Bridge(nn.Module):
    def __init__(self):
        super().__init__()
        self.v2a = _Attn()
        self.a2v = _Attn()


class _FakeDiT(nn.Module):
    def __init__(self, n_bridges=2):
        super().__init__()
        self.bridges = nn.ModuleList([_Bridge() for _ in range(n_bridges)])


# ---------------------------------------------------------------- module face


def test_all_golden_list():
    assert m.__all__ == [
        "LoRALinear",
        "inject_lora_into_audio_dit",
        "iter_lora_modules",
        "lora_parameters",
        "lora_state_dict",
        "merge_lora",
    ]


def test_all_is_list():
    assert type(m.__all__) is list


def test_module_name():
    assert m.__name__ == "theama.model.lora"


def test_eager_torch_nn_f_math():
    assert m.torch is torch
    assert m.nn is nn
    assert m.F is torch.nn.functional
    assert m.math is math


def test_loralinear_is_nn_module():
    assert issubclass(LoRALinear, nn.Module)


@pytest.mark.parametrize(
    "sym",
    [
        "LoRALinear",
        "inject_lora_into_audio_dit",
        "iter_lora_modules",
        "lora_parameters",
        "lora_state_dict",
        "merge_lora",
    ],
)
def test_symbol_module(sym):
    assert getattr(m, sym).__module__ == "theama.model.lora"


def test_init_signature():
    assert (
        str(inspect.signature(LoRALinear.__init__))
        == "(self, base: 'nn.Linear', rank: 'int', alpha: 'float')"
    )


@pytest.mark.parametrize(
    ("sym", "expected"),
    [
        ("iter_lora_modules", "(module: 'nn.Module') -> 'list[tuple[str, LoRALinear]]'"),
        ("lora_parameters", "(module: 'nn.Module') -> 'list[torch.nn.Parameter]'"),
        ("lora_state_dict", "(module: 'nn.Module') -> 'dict[str, torch.Tensor]'"),
        (
            "inject_lora_into_audio_dit",
            "(audio_dit: 'nn.Module', rank: 'int' = 8, alpha: 'float | None' = None) -> 'int'",
        ),
        ("merge_lora", "(audio_dit: 'nn.Module') -> 'int'"),
    ],
)
def test_function_signatures(sym, expected):
    assert str(inspect.signature(getattr(m, sym))) == expected


# ------------------------------------------------------------- LoRALinear init


@pytest.mark.parametrize("rank", [0, -3])
def test_rank_guard_verbatim(rank):
    with pytest.raises(ValueError) as exc:
        LoRALinear(nn.Linear(6, 4), rank, 2.0)
    assert str(exc.value) == f"LoRA rank must be >= 1, got {rank}"
    assert exc.value.args == (f"LoRA rank must be >= 1, got {rank}",)


def test_rank_guard_precedes_alpha_guard():
    with pytest.raises(ValueError) as exc:
        LoRALinear(nn.Linear(6, 4), 0, 0.0)
    assert str(exc.value) == "LoRA rank must be >= 1, got 0"


@pytest.mark.parametrize(
    ("alpha", "rendered"),
    [(0, "0"), (-1.5, "-1.5")],
    ids=["zero-int", "negative-float"],
)
def test_alpha_guard_verbatim(alpha, rendered):
    with pytest.raises(ValueError) as exc:
        LoRALinear(nn.Linear(6, 4), 2, alpha)
    assert str(exc.value) == f"LoRA alpha must be > 0, got {rendered}"


def test_base_parameters_frozen():
    lora = LoRALinear(nn.Linear(6, 4), 2, 4)
    assert [p.requires_grad for p in lora.base.parameters()] == [False, False]


def test_alpha_coerced_to_float():
    lora = LoRALinear(nn.Linear(6, 4), 2, 4)
    assert type(lora.alpha) is float
    assert lora.alpha == 4.0


def test_scale_alpha_over_rank():
    lora = LoRALinear(nn.Linear(6, 4), 2, 4)
    assert lora.scale == 2.0
    assert type(lora.scale) is float


def test_lora_a_shape_grad_dtype():
    lora = LoRALinear(nn.Linear(6, 4), 2, 4)
    assert tuple(lora.lora_a.shape) == (2, 6)
    assert lora.lora_a.requires_grad is True
    assert lora.lora_a.dtype is torch.float32


def test_lora_b_zero_init():
    lora = LoRALinear(nn.Linear(6, 4), 2, 4)
    assert bool((lora.lora_b == 0).all())
    assert tuple(lora.lora_b.shape) == (4, 2)
    assert lora.lora_b.requires_grad is True


# ----------------------------------------------------------- forward contract


def test_identity_at_step_zero():
    torch.manual_seed(0)
    lora = LoRALinear(nn.Linear(6, 4), 2, 4)
    x = torch.randn(3, 6)
    assert torch.equal(lora(x), lora.base(x))


def test_weight_property_equals_base_at_init():
    lora = LoRALinear(nn.Linear(6, 4), 2, 4)
    assert torch.equal(lora.weight, lora.base.weight)
    assert type(lora.weight) is torch.Tensor


def test_bias_property_identity():
    lora = LoRALinear(nn.Linear(6, 4), 2, 4)
    assert lora.bias is lora.base.bias


def test_bias_property_none():
    lora = LoRALinear(nn.Linear(6, 4, bias=False), 2, 4)
    assert lora.bias is None


def test_trained_weight_differs_and_carries_grad_fn():
    torch.manual_seed(0)
    lora = LoRALinear(nn.Linear(6, 4), 2, 4)
    with torch.no_grad():
        lora.lora_b.copy_(torch.randn_like(lora.lora_b))
    assert not torch.equal(lora.weight, lora.base.weight)
    assert lora.weight.grad_fn is not None


def test_weight_property_backward_reaches_lora_only():
    torch.manual_seed(0)
    lora = LoRALinear(nn.Linear(6, 4), 2, 4)
    with torch.no_grad():
        lora.lora_b.copy_(torch.randn_like(lora.lora_b))
    lora.weight.sum().backward()
    assert lora.lora_a.grad is not None
    assert lora.lora_b.grad is not None
    assert lora.base.weight.grad is None


def test_forward_matches_fused_weight_linear():
    torch.manual_seed(0)
    lora = LoRALinear(nn.Linear(6, 4), 2, 4)
    with torch.no_grad():
        lora.lora_b.copy_(torch.randn_like(lora.lora_b))
    x = torch.randn(3, 6)
    assert torch.allclose(
        lora(x), torch.nn.functional.linear(x, lora.weight, lora.bias)
    )


# -------------------------------------------------------------- merged_linear


def test_merged_linear_type():
    lora = LoRALinear(nn.Linear(6, 4), 2, 4)
    merged = lora.merged_linear()
    assert type(merged) is nn.Linear
    assert not isinstance(merged, LoRALinear)


def test_merged_linear_geometry_and_grad():
    lora = LoRALinear(nn.Linear(6, 4), 2, 4)
    merged = lora.merged_linear()
    assert (merged.in_features, merged.out_features) == (6, 4)
    assert merged.weight.requires_grad is True
    assert merged.bias.requires_grad is True


def test_merged_linear_weight_values():
    torch.manual_seed(0)
    lora = LoRALinear(nn.Linear(6, 4), 2, 4)
    with torch.no_grad():
        lora.lora_b.copy_(torch.randn_like(lora.lora_b))
    merged = lora.merged_linear()
    assert torch.equal(merged.weight.detach(), lora.weight.detach())


def test_merged_linear_bias_copy_not_identity():
    lora = LoRALinear(nn.Linear(6, 4), 2, 4)
    merged = lora.merged_linear()
    assert torch.equal(merged.bias.detach(), lora.base.bias.detach())
    assert merged.bias is not lora.base.bias


def test_merged_linear_no_bias():
    lora = LoRALinear(nn.Linear(6, 4, bias=False), 2, 4)
    assert lora.merged_linear().bias is None


def test_merged_linear_output_equal():
    torch.manual_seed(0)
    lora = LoRALinear(nn.Linear(6, 4), 2, 4)
    with torch.no_grad():
        lora.lora_b.copy_(torch.randn_like(lora.lora_b))
    x = torch.randn(3, 6)
    assert torch.allclose(lora.merged_linear()(x), lora(x))


# ----------------------------------------------------------- module traversal


def test_iter_lora_modules_empty():
    assert iter_lora_modules(nn.Linear(2, 2)) == []


def test_iter_lora_modules_qualified_names():
    dit = _FakeDiT(2)
    inject_lora_into_audio_dit(dit)
    found = iter_lora_modules(dit)
    assert type(found) is list
    assert type(found[0]) is tuple
    assert [name for name, _ in found] == [
        "bridges.0.v2a.out_proj",
        "bridges.0.a2v.out_proj",
        "bridges.1.v2a.out_proj",
        "bridges.1.a2v.out_proj",
    ]


def test_lora_parameters_empty():
    assert lora_parameters(nn.Linear(2, 2)) == []


def test_lora_parameters_identity_and_grad():
    dit = _FakeDiT(2)
    inject_lora_into_audio_dit(dit)
    params = lora_parameters(dit)
    assert len(params) == 8
    first = dit.bridges[0].v2a.out_proj
    assert params[0] is first.lora_a
    assert params[1] is first.lora_b
    assert all(p.requires_grad for p in params)


def test_lora_state_dict_empty():
    assert lora_state_dict(nn.Linear(2, 2)) == {}


def test_lora_state_dict_key_order():
    dit = _FakeDiT(1)
    inject_lora_into_audio_dit(dit)
    assert list(lora_state_dict(dit).keys()) == [
        "bridges.0.v2a.out_proj.lora_a",
        "bridges.0.v2a.out_proj.lora_b",
        "bridges.0.a2v.out_proj.lora_a",
        "bridges.0.a2v.out_proj.lora_b",
    ]


def test_lora_state_dict_detached_clones():
    dit = _FakeDiT(1)
    inject_lora_into_audio_dit(dit)
    state = lora_state_dict(dit)
    lora = dit.bridges[0].v2a.out_proj
    saved = state["bridges.0.v2a.out_proj.lora_a"]
    assert saved.requires_grad is False
    assert saved is not lora.lora_a
    assert torch.equal(saved, lora.lora_a)


# ------------------------------------------------------------------ injection


def test_inject_counts_two_per_bridge():
    dit = _FakeDiT(2)
    assert inject_lora_into_audio_dit(dit) == 4
    assert type(dit.bridges[0].v2a.out_proj) is LoRALinear
    assert type(dit.bridges[1].a2v.out_proj) is LoRALinear


def test_inject_default_rank_alpha():
    dit = _FakeDiT(1)
    inject_lora_into_audio_dit(dit)
    lora = dit.bridges[0].v2a.out_proj
    assert lora.rank == 8
    assert lora.alpha == 16.0


def test_inject_explicit_rank_alpha():
    dit = _FakeDiT(1)
    inject_lora_into_audio_dit(dit, rank=3, alpha=1.5)
    lora = dit.bridges[0].v2a.out_proj
    assert lora.rank == 3
    assert lora.alpha == 1.5
    assert lora.scale == 0.5


def test_inject_idempotent():
    dit = _FakeDiT(1)
    inject_lora_into_audio_dit(dit)
    first = dit.bridges[0].v2a.out_proj
    assert inject_lora_into_audio_dit(dit) == 0
    assert dit.bridges[0].v2a.out_proj is first
    assert inject_lora_into_audio_dit(dit, rank=3, alpha=1.5) == 0
    assert dit.bridges[0].v2a.out_proj is first


def test_inject_rank_guard_propagates():
    with pytest.raises(ValueError) as exc:
        inject_lora_into_audio_dit(_FakeDiT(1), rank=0)
    assert str(exc.value) == "LoRA rank must be >= 1, got 0"


# -------------------------------------------------------------------- merging


def test_merge_lora_empty():
    assert merge_lora(_FakeDiT(1)) == 0


def test_merge_lora_count_and_type():
    dit = _FakeDiT(2)
    inject_lora_into_audio_dit(dit)
    assert merge_lora(dit) == 4
    assert type(dit.bridges[0].v2a.out_proj) is nn.Linear


def test_merge_lora_preserves_effective_weight():
    torch.manual_seed(0)
    dit = _FakeDiT(1)
    inject_lora_into_audio_dit(dit)
    lora = dit.bridges[0].v2a.out_proj
    with torch.no_grad():
        lora.lora_b.copy_(torch.randn_like(lora.lora_b))
    before = lora.weight.detach().clone()
    merge_lora(dit)
    assert torch.allclose(dit.bridges[0].v2a.out_proj.weight.detach(), before)


def test_merge_lora_idempotent():
    dit = _FakeDiT(1)
    inject_lora_into_audio_dit(dit)
    merge_lora(dit)
    assert merge_lora(dit) == 0
