# SPDX-License-Identifier: Apache-2.0
"""Boundary-contract pins for theama.image.keyframe (M7c KeyframeBridge).

Complements tests/test_m3_m4_m7c_skeletons.py (happy-path shape only).
All values probed against the real module before writing; pure CPU, no
GPU / network / weights — dataclass + NIE skeleton only.
"""

import dataclasses
import inspect
from dataclasses import MISSING, fields

import pytest

from theama.image.keyframe import KeyframeBridge, KeyframeSpec


class TestKeyframeSpecDataclass:
    def test_is_dataclass_and_module(self):
        assert dataclasses.is_dataclass(KeyframeSpec)
        assert KeyframeSpec.__module__ == "theama.image.keyframe"

    def test_field_names_and_order(self):
        assert [f.name for f in fields(KeyframeSpec)] == [
            "prompt",
            "aspect",
            "style_lock",
            "seed",
        ]

    def test_field_types_are_strings(self):
        # `from __future__ import annotations` -> f.type is str, not type.
        assert [f.type for f in fields(KeyframeSpec)] == [
            "str",
            "tuple[int, int]",
            "str | None",
            "int | None",
        ]

    def test_field_defaults(self):
        fs = {f.name: f for f in fields(KeyframeSpec)}
        assert fs["prompt"].default is MISSING
        assert fs["aspect"].default == (1280, 720)
        assert fs["style_lock"].default is None
        assert fs["seed"].default is None

    def test_no_field_has_default_factory(self):
        assert all(f.default_factory is MISSING for f in fields(KeyframeSpec))

    def test_init_parameter_order(self):
        params = list(inspect.signature(KeyframeSpec.__init__).parameters)
        assert params == ["self", "prompt", "aspect", "style_lock", "seed"]

    def test_positional_construction(self):
        spec = KeyframeSpec("pos", (1, 2), "s", 3)
        assert (spec.prompt, spec.aspect, spec.style_lock, spec.seed) == (
            "pos",
            (1, 2),
            "s",
            3,
        )

    def test_default_aspect_tuple_shared(self):
        # Module-level default object is shared across instances (immutable,
        # so harmless) — pinned as observed behavior.
        assert KeyframeSpec(prompt="a").aspect is KeyframeSpec(prompt="b").aspect

    def test_no_type_enforcement(self):
        spec = KeyframeSpec(prompt="p", aspect=[640, 360], style_lock=123, seed="x")
        assert spec.aspect == [640, 360]
        assert spec.style_lock == 123
        assert spec.seed == "x"

    def test_repr_exact(self):
        assert repr(KeyframeSpec(prompt="p")) == (
            "KeyframeSpec(prompt='p', aspect=(1280, 720), "
            "style_lock=None, seed=None)"
        )

    def test_eq_by_value(self):
        assert KeyframeSpec(prompt="p") == KeyframeSpec(prompt="p")
        assert KeyframeSpec(prompt="a") != KeyframeSpec(prompt="b")

    def test_unhashable_exact_message(self):
        with pytest.raises(TypeError) as exc:
            hash(KeyframeSpec(prompt="p"))
        assert str(exc.value) == "unhashable type: 'KeyframeSpec'"

    def test_mutable_not_frozen(self):
        spec = KeyframeSpec(prompt="p")
        spec.seed = 9
        assert spec.seed == 9

    def test_dataclasses_replace_keeps_original(self):
        spec = KeyframeSpec(prompt="p")
        out = dataclasses.replace(spec, seed=7)
        assert out.seed == 7
        assert spec.seed is None
        assert out is not spec

    def test_missing_prompt_typeerror_exact(self):
        with pytest.raises(TypeError) as exc:
            KeyframeSpec()
        assert str(exc.value) == (
            "KeyframeSpec.__init__() missing 1 required "
            "positional argument: 'prompt'"
        )

    def test_unknown_kwarg_typeerror_exact(self):
        with pytest.raises(TypeError) as exc:
            KeyframeSpec(prompt="p", bogus=1)
        assert str(exc.value) == (
            "KeyframeSpec.__init__() got an unexpected "
            "keyword argument 'bogus'"
        )


class TestKeyframeBridgeWiring:
    def test_init_signature(self):
        assert str(inspect.signature(KeyframeBridge.__init__)) == "(self, image_backbone)"

    def test_image_identity_passthrough(self):
        backbone = object()
        assert KeyframeBridge(backbone).image is backbone

    def test_none_backbone_stored(self):
        assert KeyframeBridge(None).__dict__ == {"image": None}

    def test_only_two_public_methods(self):
        public = [k for k in KeyframeBridge.__dict__ if not k.startswith("_")]
        assert sorted(public) == ["first_last_frames", "identity_reference"]

    def test_method_signatures(self):
        flf = inspect.signature(KeyframeBridge.first_last_frames)
        assert str(flf) == "(self, spec: 'KeyframeSpec') -> 'tuple'"
        ir = inspect.signature(KeyframeBridge.identity_reference)
        assert str(ir) == "(self, spec: 'KeyframeSpec')"
        assert ir.return_annotation is inspect.Signature.empty

    def test_first_last_frames_docstring(self):
        assert KeyframeBridge.first_last_frames.__doc__ == (
            "Return (first_frame, last_frame) with a shared style/seed policy."
        )


class TestSkeletonRaiseContract:
    def test_first_last_frames_nie_exact_message(self):
        with pytest.raises(NotImplementedError) as exc:
            KeyframeBridge(None).first_last_frames(KeyframeSpec(prompt="p"))
        assert str(exc.value) == "M7c: first/last keyframe generation"
        assert exc.value.args == ("M7c: first/last keyframe generation",)

    def test_identity_reference_nie_exact_message(self):
        with pytest.raises(NotImplementedError) as exc:
            KeyframeBridge(None).identity_reference(KeyframeSpec(prompt="p"))
        assert str(exc.value) == "M7c: identity reference generation"
        assert exc.value.args == ("M7c: identity reference generation",)

    def test_nie_is_runtimeerror_subclass(self):
        bridge = KeyframeBridge(None)
        with pytest.raises(RuntimeError):
            bridge.first_last_frames(KeyframeSpec(prompt="p"))
        with pytest.raises(RuntimeError):
            bridge.identity_reference(KeyframeSpec(prompt="p"))

    @pytest.mark.parametrize("weird", [None, "str", 42, object()])
    def test_weird_spec_same_nie(self, weird):
        # No spec validation before the raise — any object hits the same NIE.
        with pytest.raises(NotImplementedError) as exc:
            KeyframeBridge(None).first_last_frames(weird)
        assert str(exc.value) == "M7c: first/last keyframe generation"

    def test_raise_does_not_mutate_state(self):
        bridge = KeyframeBridge("BB")
        with pytest.raises(NotImplementedError):
            bridge.first_last_frames(KeyframeSpec(prompt="p"))
        with pytest.raises(NotImplementedError):
            bridge.identity_reference(None)
        assert bridge.image == "BB"
        assert bridge.__dict__ == {"image": "BB"}

    def test_spec_untouched_by_raise(self):
        spec = KeyframeSpec(prompt="p", seed=5)
        with pytest.raises(NotImplementedError):
            KeyframeBridge(None).identity_reference(spec)
        assert (spec.prompt, spec.aspect, spec.style_lock, spec.seed) == (
            "p",
            (1280, 720),
            None,
            5,
        )
