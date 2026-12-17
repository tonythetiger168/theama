# SPDX-License-Identifier: Apache-2.0
"""Boundary tests for theama.image.t2i (M7a T2I backbone wrapper).

Base coverage is import-only (test_smoke.py pulls the three repo constants;
test_m7a_script_split.py exercises theama.image.eval, a different module).
These pins lock the declarative contract so the M7a/M7b implementation
cannot silently drift: repo id constants (Apache-2.0 anchors -- Qwen-Image
2.1 is deliberately NOT referenced, Qwen Research License is NC), ImageConfig
defaults, mode validation, and the exact NotImplementedError gates.

Pure-python module (dataclass + lazy wrapper) -- no GPU / network / weights.
All values probed against the real module before writing (先實測後落稿).
"""

from __future__ import annotations

import dataclasses
import inspect

import pytest
import torch

from theama.image.t2i import (
    EDIT_REPO,
    FAST_REPO,
    QUALITY_REPO,
    ImageBackbone,
    ImageConfig,
)


# ---------------------------------------------------------------------------
# Module constants (license-sensitive repo anchors)
# ---------------------------------------------------------------------------


class TestModuleConstants:
    def test_quality_repo_exact(self):
        assert QUALITY_REPO == "Qwen/Qwen-Image-2512"

    def test_fast_repo_exact(self):
        assert FAST_REPO == "Tongyi-MAI/Z-Image-Turbo"

    def test_edit_repo_exact(self):
        assert EDIT_REPO == "Qwen/Qwen-Image-Edit-2511"


# ---------------------------------------------------------------------------
# ImageConfig dataclass
# ---------------------------------------------------------------------------


class TestImageConfig:
    def test_defaults_exact(self):
        c = ImageConfig()
        assert c.quality_repo == "Qwen/Qwen-Image-2512"
        assert c.fast_repo == "Tongyi-MAI/Z-Image-Turbo"
        assert c.edit_repo == "Qwen/Qwen-Image-Edit-2511"
        assert c.dtype is torch.bfloat16
        assert c.fast_steps == 8
        assert c.quality_steps == 50

    def test_field_names_and_order(self):
        assert [f.name for f in dataclasses.fields(ImageConfig)] == [
            "quality_repo",
            "fast_repo",
            "edit_repo",
            "dtype",
            "fast_steps",
            "quality_steps",
        ]

    def test_not_frozen_mutable(self):
        c = ImageConfig()
        c.fast_steps = 9
        assert c.fast_steps == 9

    def test_unhashable_exact_message(self):
        with pytest.raises(TypeError, match=r"^unhashable type: 'ImageConfig'$"):
            hash(ImageConfig())

    def test_eq_defaults(self):
        assert ImageConfig() == ImageConfig()

    def test_ne_after_mutation(self):
        a, b = ImageConfig(), ImageConfig()
        b.quality_steps = 51
        assert a != b

    def test_custom_dtype_stored_as_is(self):
        assert ImageConfig(dtype=torch.float16).dtype is torch.float16


# ---------------------------------------------------------------------------
# ImageBackbone construction
# ---------------------------------------------------------------------------


class TestBackboneInit:
    def test_default_mode_quality(self):
        assert ImageBackbone().mode == "quality"

    def test_default_config_fresh_instance_each_time(self):
        assert ImageBackbone().config is not ImageBackbone().config

    def test_default_config_values(self):
        assert ImageBackbone().config == ImageConfig()

    def test_config_identity_stored(self):
        cfg = ImageConfig()
        assert ImageBackbone(cfg).config is cfg

    def test_pipe_starts_none(self):
        assert ImageBackbone(mode="fast")._pipe is None


# ---------------------------------------------------------------------------
# Mode validation
# ---------------------------------------------------------------------------


class TestModeValidation:
    def test_fast_mode_accepted(self):
        assert ImageBackbone(mode="fast").mode == "fast"

    @pytest.mark.parametrize(
        "bad,msg",
        [
            ("turbo", "unknown mode: turbo"),
            ("", "unknown mode: "),
            (None, "unknown mode: None"),
            ("QUALITY", "unknown mode: QUALITY"),
            (0, "unknown mode: 0"),
        ],
    )
    def test_invalid_mode_exact_message(self, bad, msg):
        with pytest.raises(ValueError) as ei:
            ImageBackbone(mode=bad)
        assert str(ei.value) == msg

    def test_mode_checked_regardless_of_config(self):
        # Validation fires even when a valid config is supplied.
        with pytest.raises(ValueError, match="^unknown mode: bogus$"):
            ImageBackbone(ImageConfig(), mode="bogus")


# ---------------------------------------------------------------------------
# load() M7a gate
# ---------------------------------------------------------------------------


class TestLoadGate:
    @pytest.mark.parametrize("mode", ["quality", "fast"])
    def test_load_not_implemented_exact(self, mode):
        b = ImageBackbone(mode=mode)
        with pytest.raises(NotImplementedError) as ei:
            b.load()
        assert str(ei.value) == "M7a: pipeline load"
        assert b._pipe is None

    def test_load_message_has_no_mode(self):
        # Same message in both modes -- mode is not interpolated.
        msgs = []
        for mode in ("quality", "fast"):
            try:
                ImageBackbone(mode=mode).load()
            except NotImplementedError as e:
                msgs.append(str(e))
        assert msgs == ["M7a: pipeline load", "M7a: pipeline load"]

    def test_no_grad_decorator_layout(self):
        # generate/edit are @torch.no_grad-wrapped; load is not.
        assert hasattr(ImageBackbone.generate, "__wrapped__")
        assert hasattr(ImageBackbone.edit, "__wrapped__")
        assert not hasattr(ImageBackbone.load, "__wrapped__")


# ---------------------------------------------------------------------------
# generate() M7a gate
# ---------------------------------------------------------------------------


class TestGenerateGate:
    def test_generate_not_implemented_exact(self):
        with pytest.raises(NotImplementedError) as ei:
            ImageBackbone().generate("a cat")
        assert str(ei.value) == "M7a: T2I generation"

    def test_generate_full_args_same_gate(self):
        with pytest.raises(NotImplementedError, match="^M7a: T2I generation$"):
            ImageBackbone(mode="fast").generate("a cat", (512, 512), 7)

    def test_generate_missing_prompt_typeerror_exact(self):
        with pytest.raises(TypeError) as ei:
            ImageBackbone().generate()
        assert str(ei.value) == (
            "ImageBackbone.generate() missing 1 required positional argument: 'prompt'"
        )

    def test_generate_signature_defaults(self):
        sig = inspect.signature(ImageBackbone.generate)
        assert sig.parameters["size"].default == (1664, 928)
        assert sig.parameters["seed"].default is None


# ---------------------------------------------------------------------------
# edit() M7b gate
# ---------------------------------------------------------------------------


class TestEditGate:
    @pytest.mark.parametrize("images", [[], ["a.png"], ["a.png", "b.png"]])
    def test_edit_not_implemented_m7b_exact(self, images):
        with pytest.raises(NotImplementedError) as ei:
            ImageBackbone().edit(images, "make it night")
        # Cross-milestone pin: edit() is gated at M7b, not M7a.
        assert str(ei.value) == "M7b: instruction editing"
