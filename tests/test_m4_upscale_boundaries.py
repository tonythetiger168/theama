# SPDX-License-Identifier: Apache-2.0
"""Boundary pins for theama.inference.upscale_4k (M4 skeleton).

Two-stage in-context regenerate (720p -> 2K -> 4K) is a pure-Python
skeleton: the UpscaleStage dataclass, the module-level DEFAULT_STAGES
list, and TwoStageUpscaler whose only entry point raises
NotImplementedError until the M4 implementation lands. These pins lock
the contract beyond what tests/test_m3_m4_m7c_skeletons.py covers
(stage order/params, fallback identity, M4-raise) — dataclass surface,
signature shapes, exact error text, and the falsy-stages fallback quirk.

All values were probed against the real module before writing this file.
No GPU, no network, no weights.
"""

from __future__ import annotations

import dataclasses
import inspect

import pytest

from theama.inference.upscale_4k import (
    DEFAULT_STAGES,
    TwoStageUpscaler,
    UpscaleStage,
)


# ---------------------------------------------------------------------------
# UpscaleStage dataclass contract
# ---------------------------------------------------------------------------


def test_stage_is_dataclass():
    assert dataclasses.is_dataclass(UpscaleStage)


def test_stage_module_path_exact():
    assert UpscaleStage.__module__ == "theama.inference.upscale_4k"
    assert TwoStageUpscaler.__module__ == "theama.inference.upscale_4k"


def test_stage_field_names_and_order():
    assert [f.name for f in dataclasses.fields(UpscaleStage)] == [
        "name",
        "width",
        "height",
        "denoise_strength",
        "tiled",
    ]


def test_stage_only_tiled_has_default():
    fields = {f.name: f for f in dataclasses.fields(UpscaleStage)}
    for name in ("name", "width", "height", "denoise_strength"):
        assert fields[name].default is dataclasses.MISSING
    assert fields["tiled"].default is False


def test_stage_positional_construction_order():
    stage = UpscaleStage("regen2k", 2560, 1440, 0.35)
    assert stage.name == "regen2k"
    assert (stage.width, stage.height) == (2560, 1440)
    assert stage.denoise_strength == 0.35
    assert stage.tiled is False


def test_stage_missing_denoise_typeerror_message():
    with pytest.raises(TypeError) as excinfo:
        UpscaleStage("x", 1, 2)
    assert (
        str(excinfo.value)
        == "UpscaleStage.__init__() missing 1 required positional "
        "argument: 'denoise_strength'"
    )


def test_stage_unknown_kwarg_typeerror_message():
    with pytest.raises(TypeError) as excinfo:
        UpscaleStage("x", 1, 2, 0.5, bogus=1)
    assert (
        str(excinfo.value)
        == "UpscaleStage.__init__() got an unexpected keyword argument 'bogus'"
    )


def test_stage_not_frozen_mutable():
    stage = UpscaleStage("a", 1, 2, 0.5)
    stage.width = 999
    assert stage.width == 999


def test_stage_unhashable():
    with pytest.raises(TypeError, match="unhashable type"):
        hash(UpscaleStage("a", 1, 2, 0.5))


def test_stage_eq_by_value():
    assert UpscaleStage("a", 1, 2, 0.5) == UpscaleStage("a", 1, 2, 0.5)
    assert UpscaleStage("a", 1, 2, 0.5) != UpscaleStage("a", 1, 2, 0.5, tiled=True)


def test_stage_repr_exact():
    assert repr(UpscaleStage("regen2k", 2560, 1440, 0.35)) == (
        "UpscaleStage(name='regen2k', width=2560, height=1440, "
        "denoise_strength=0.35, tiled=False)"
    )


def test_stage_replace_keeps_original():
    stage = UpscaleStage("a", 1, 2, 0.5)
    replaced = dataclasses.replace(stage, tiled=True)
    assert replaced.tiled is True
    assert stage.tiled is False


# ---------------------------------------------------------------------------
# DEFAULT_STAGES module-level list
# ---------------------------------------------------------------------------


def test_default_stages_is_list_of_two_stages():
    assert type(DEFAULT_STAGES) is list
    assert len(DEFAULT_STAGES) == 2
    assert all(type(s) is UpscaleStage for s in DEFAULT_STAGES)


def test_default_stages_exact_values():
    regen2k, regen4k = DEFAULT_STAGES
    assert (regen2k.name, regen2k.width, regen2k.height) == ("regen2k", 2560, 1440)
    assert regen2k.denoise_strength == 0.35
    assert regen2k.tiled is False
    assert (regen4k.name, regen4k.width, regen4k.height) == ("regen4k", 3840, 2160)
    assert regen4k.denoise_strength == 0.25
    assert regen4k.tiled is True


def test_default_stages_shared_across_upscaler_instances():
    # ``stages or DEFAULT_STAGES`` hands out the module-global list object,
    # never a copy: every default upscaler aliases the same list.
    assert TwoStageUpscaler(None).stages is DEFAULT_STAGES
    assert TwoStageUpscaler(object()).stages is TwoStageUpscaler(None).stages


# ---------------------------------------------------------------------------
# TwoStageUpscaler wiring
# ---------------------------------------------------------------------------


def test_upscaler_init_signature_default_none():
    sig = inspect.signature(TwoStageUpscaler.__init__)
    assert list(sig.parameters) == ["self", "backbone", "stages"]
    assert sig.parameters["stages"].default is None


def test_upscaler_none_backbone_accepted():
    up = TwoStageUpscaler(None)
    assert up.backbone is None
    assert up.stages is DEFAULT_STAGES


def test_upscaler_custom_stages_kept_by_identity():
    stages = [UpscaleStage("only4k", 3840, 2160, 0.2, tiled=True)]
    up = TwoStageUpscaler(None, stages=stages)
    assert up.stages is stages


def test_upscaler_empty_list_falls_back_to_default_quirk():
    # ``stages or DEFAULT_STAGES`` is a falsy fallback, not a None check:
    # an explicit empty list is silently replaced by DEFAULT_STAGES.
    up = TwoStageUpscaler(None, stages=[])
    assert up.stages is DEFAULT_STAGES
    assert len(up.stages) == 2


def test_upscaler_empty_tuple_also_falls_back_quirk():
    up = TwoStageUpscaler(None, stages=())
    assert up.stages is DEFAULT_STAGES


def test_upscaler_single_stage_list_respected():
    stage = UpscaleStage("solo", 1920, 1080, 0.4)
    up = TwoStageUpscaler(None, stages=[stage])
    assert up.stages == [stage]
    assert up.stages[0] is stage


# ---------------------------------------------------------------------------
# upscale() skeleton raise contract
# ---------------------------------------------------------------------------


def test_upscale_raises_exact_m4_message():
    up = TwoStageUpscaler(None)
    with pytest.raises(NotImplementedError) as excinfo:
        up.upscale(object(), "a prompt")
    assert excinfo.value.args == ("M4: two-stage 4K regenerate",)


@pytest.mark.parametrize("frames", [None, [], 0, object()])
def test_upscale_any_frames_type_raises_same(frames):
    up = TwoStageUpscaler(None)
    with pytest.raises(NotImplementedError) as excinfo:
        up.upscale(frames, "p")
    assert excinfo.value.args == ("M4: two-stage 4K regenerate",)


def test_upscale_non_str_prompt_also_raises():
    # The ``prompt: str`` annotation is not enforced in the skeleton.
    up = TwoStageUpscaler(None)
    with pytest.raises(NotImplementedError) as excinfo:
        up.upscale(object(), 123)
    assert excinfo.value.args == ("M4: two-stage 4K regenerate",)


def test_upscale_missing_prompt_typeerror_message():
    up = TwoStageUpscaler(None)
    with pytest.raises(TypeError) as excinfo:
        up.upscale(object())
    assert (
        str(excinfo.value)
        == "TwoStageUpscaler.upscale() missing 1 required positional "
        "argument: 'prompt'"
    )


def test_upscale_raise_does_not_mutate_state():
    backbone = object()
    up = TwoStageUpscaler(backbone)
    with pytest.raises(NotImplementedError):
        up.upscale(object(), "p")
    assert up.backbone is backbone
    assert up.stages is DEFAULT_STAGES


def test_upscale_signature():
    sig = inspect.signature(TwoStageUpscaler.upscale)
    assert list(sig.parameters) == ["self", "frames", "prompt"]
    assert sig.parameters["prompt"].annotation == "str"
    assert sig.parameters["frames"].default is inspect.Parameter.empty
