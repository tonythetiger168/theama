# SPDX-License-Identifier: Apache-2.0
"""Boundary pins for theama.avatar.identity (M6a/M6c skeleton).

tests/test_m6_avatar_skeletons.py covers the happy-path bank roundtrip and
encoder dims.  This file pins module-level contracts: the mutable-default
``entries=None`` + ``__post_init__`` or-normalization quirks, dataclass
field shape, exact error messages, tensor-equality edge cases, and the
IdentityEncoder projection wiring.  Pure CPU, real torch, no fakes, no GPU,
no network, no weights.
"""

import dataclasses
import inspect

import pytest
import torch
import torch.nn as nn

from theama.avatar.identity import IdentityBank, IdentityEncoder


class TestIdentityBankDataclass:
    def test_is_dataclass_and_module(self):
        assert dataclasses.is_dataclass(IdentityBank)
        assert IdentityBank.__module__ == "theama.avatar.identity"

    def test_single_field_shape(self):
        fields = dataclasses.fields(IdentityBank)
        assert [f.name for f in fields] == ["entries"]
        f = fields[0]
        # quirk: mutable default pinned as None, normalised in __post_init__
        assert f.default is None
        assert f.default_factory is dataclasses.MISSING
        # quirk: future-annotations stringified type
        assert f.type == "dict[str, torch.Tensor]"

    def test_default_entries_fresh_dict(self):
        bank = IdentityBank()
        assert bank.entries == {}
        assert type(bank.entries) is dict

    def test_none_entries_normalised(self):
        assert IdentityBank(entries=None).entries == {}

    def test_falsy_entries_normalised(self):
        # quirk: ``self.entries or {}`` normalises ANY falsy value.
        assert IdentityBank(entries={}).entries == {}
        assert IdentityBank(entries=[]).entries == {}
        assert IdentityBank(entries=0).entries == {}

    def test_truthy_entries_kept_by_identity(self):
        sentinel = {"a": 1}
        assert IdentityBank(entries=sentinel).entries is sentinel

    def test_two_banks_entries_independent_objects(self):
        a, b = IdentityBank(), IdentityBank()
        assert a.entries is not b.entries

    def test_unhashable_exact_message(self):
        with pytest.raises(TypeError) as exc:
            hash(IdentityBank())
        assert str(exc.value) == "unhashable type: 'IdentityBank'"

    def test_eq_empty_banks(self):
        assert IdentityBank() == IdentityBank()

    def test_eq_same_tensor_object_via_identity_shortcut(self):
        t = torch.zeros(3)
        assert IdentityBank(entries={"x": t}) == IdentityBank(entries={"x": t})

    def test_eq_distinct_single_element_tensors(self):
        a = IdentityBank(entries={"x": torch.zeros(1)})
        b = IdentityBank(entries={"x": torch.zeros(1)})
        assert a == b

    def test_eq_distinct_multi_element_tensors_raises(self):
        # quirk: dict eq falls back to tensor bool() -> RuntimeError.
        a = IdentityBank(entries={"x": torch.zeros(3)})
        b = IdentityBank(entries={"x": torch.zeros(3)})
        with pytest.raises(RuntimeError) as exc:
            a == b
        assert str(exc.value) == (
            "Boolean value of Tensor with more than one value is ambiguous"
        )

    def test_repr_exact_empty(self):
        assert repr(IdentityBank()) == "IdentityBank(entries={})"


class TestIdentityBankRegisterSwap:
    def test_register_returns_none(self):
        bank = IdentityBank()
        assert bank.register("a", torch.zeros(2)) is None

    def test_register_stores_by_identity(self):
        bank = IdentityBank()
        t = torch.zeros(2)
        bank.register("a", t)
        assert bank.entries["a"] is t

    def test_swap_returns_same_tensor_object(self):
        bank = IdentityBank()
        t = torch.zeros(2)
        bank.register("a", t)
        assert bank.swap("a") is t

    def test_swap_does_not_remove_entry(self):
        bank = IdentityBank()
        bank.register("a", torch.zeros(2))
        bank.swap("a")
        assert "a" in bank.entries

    def test_swap_unknown_keyerror_exact(self):
        bank = IdentityBank()
        with pytest.raises(KeyError) as exc:
            bank.swap("zzz")
        assert str(exc.value) == "'unknown identity: zzz'"
        assert exc.value.args == ("unknown identity: zzz",)

    def test_swap_empty_name_keyerror_exact(self):
        bank = IdentityBank()
        with pytest.raises(KeyError) as exc:
            bank.swap("")
        assert exc.value.args == ("unknown identity: ",)

    def test_keyerror_no_chaining(self):
        bank = IdentityBank()
        with pytest.raises(KeyError) as exc:
            bank.swap("no")
        assert exc.value.__cause__ is None

    def test_register_signature(self):
        sig = inspect.signature(IdentityBank.register)
        assert list(sig.parameters) == ["self", "name", "emb"]
        assert sig.parameters["name"].default is inspect.Parameter.empty
        assert sig.parameters["emb"].default is inspect.Parameter.empty
        assert sig.return_annotation == "None"

    def test_swap_signature(self):
        sig = inspect.signature(IdentityBank.swap)
        assert list(sig.parameters) == ["self", "name"]
        assert sig.return_annotation == "torch.Tensor"


class TestIdentityEncoderWiring:
    def test_is_nn_module(self):
        assert isinstance(IdentityEncoder(), nn.Module)

    def test_default_proj_shape(self):
        enc = IdentityEncoder()
        assert enc.proj.in_features == 512
        assert enc.proj.out_features == 1024
        assert enc.proj.bias is not None

    def test_weight_dtype_and_grad(self):
        enc = IdentityEncoder()
        assert tuple(enc.proj.weight.shape) == (1024, 512)
        assert enc.proj.weight.dtype == torch.float32
        assert enc.proj.weight.requires_grad is True

    def test_named_parameters_exact_order(self):
        keys = [k for k, _ in IdentityEncoder().named_parameters()]
        assert keys == ["proj.weight", "proj.bias"]

    def test_init_signature_default_dim(self):
        sig = inspect.signature(IdentityEncoder.__init__)
        assert list(sig.parameters) == ["self", "dim"]
        assert sig.parameters["dim"].default == 1024

    def test_custom_dim_keeps_in_features(self):
        enc = IdentityEncoder(dim=64)
        assert enc.proj.out_features == 64
        assert enc.proj.in_features == 512

    def test_two_encoders_random_init_differ(self):
        a, b = IdentityEncoder(), IdentityEncoder()
        assert not torch.equal(a.proj.weight, b.proj.weight)

    def test_forward_signature(self):
        sig = inspect.signature(IdentityEncoder.forward)
        assert list(sig.parameters) == ["self", "ref_features"]
        assert sig.return_annotation == "torch.Tensor"


class TestIdentityEncoderForward:
    def test_forward_shape_and_dtype(self):
        enc = IdentityEncoder()
        y = enc(torch.randn(2, 512))
        assert tuple(y.shape) == (2, 1024)
        assert y.dtype == torch.float32

    def test_forward_is_bare_proj(self):
        enc = IdentityEncoder()
        x = torch.randn(3, 512)
        assert torch.equal(enc(x), enc.proj(x))

    def test_forward_returns_tensor(self):
        out = IdentityEncoder()(torch.randn(1, 512))
        assert type(out) is torch.Tensor

    def test_grad_flows_to_proj(self):
        enc = IdentityEncoder()
        enc(torch.randn(2, 512)).sum().backward()
        assert enc.proj.weight.grad is not None
        assert enc.proj.weight.grad.abs().sum().item() > 0

    def test_dtype_follows_module(self):
        enc = IdentityEncoder(dim=32).to(torch.float64)
        y = enc(torch.randn(1, 512, dtype=torch.float64))
        assert y.dtype == torch.float64

    def test_wrong_feature_dim_runtime_error_exact(self):
        enc = IdentityEncoder()
        with pytest.raises(RuntimeError) as exc:
            enc(torch.randn(1, 999))
        assert str(exc.value) == (
            "mat1 and mat2 shapes cannot be multiplied (1x999 and 512x1024)"
        )

    def test_no_grad_output_has_no_grad(self):
        enc = IdentityEncoder()
        with torch.no_grad():
            y = enc(torch.randn(1, 512))
        assert y.requires_grad is False
