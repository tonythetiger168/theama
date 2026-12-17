# SPDX-License-Identifier: Apache-2.0
"""Boundary tests for the M1 model registry + frames_for_seconds snap logic.

Base coverage note: ``theama.inference.config`` was the only M1 module with
zero direct test coverage — test_m1.py exercises eval-set schema / mux, and
the script-level boundary suites (gen_eval_set, run_vbench) go through CLIs.
This file pins the registry values and the 4k+1 frame-snap arithmetic so the
Wan 2.2 hard numbers (docs/landscape-2026-11.md anchors) cannot drift
silently:

- MODELS registry: exact key set, name==key invariant, the
  num_frames == fps * native_seconds + 1 cadence identity (81 @16fps,
  121 @24fps), 14-field ModelSpec shape, task/repo_id/VRAM values, and the
  MoE-only optional fields (guidance_scale_2 / boundary_ratio are None
  exactly on the dense TI2V-5B).
- Frozen dataclass contract: assignment raises FrozenInstanceError with the
  exact stdlib message, dataclasses.replace still works, hash/eq make
  registry entries usable as set/dict keys.
- frames_for_seconds: native-cadence anchors (5s -> 81/121), the snap-up
  rule to the next 4k+1, the 0 -> 1 floor, and observed quirks pinned as-is:
  banker's rounding at exact .5 frame (round(0.5) == 0 -> 1 frame) and
  negative seconds flowing through the modulo arithmetic to negative frame
  counts (no validation in the function — call sites own that).

Pure-python module (dataclasses + arithmetic only) — CPU, no fakes.
"""

from __future__ import annotations

import dataclasses

import pytest

from theama.inference import config as C
from theama.inference.config import MODELS, ModelSpec, frames_for_seconds

TI2V = MODELS["ti2v-5b"]
T2V = MODELS["t2v-a14b"]
I2V = MODELS["i2v-a14b"]


class TestRegistryShape:
    def test_keys_exact(self):
        assert sorted(MODELS) == ["i2v-a14b", "t2v-a14b", "ti2v-5b"]

    def test_name_matches_key(self):
        assert all(key == spec.name for key, spec in MODELS.items())

    def test_native_cadence_identity(self):
        # 4k+1 causal-VAE cadence: 81 = 16*5+1 (A14B), 121 = 24*5+1 (TI2V-5B).
        for spec in MODELS.values():
            assert spec.num_frames == spec.fps * spec.native_seconds + 1
            assert (spec.num_frames - 1) % C.WAN_TEMPORAL_STRIDE == 0

    def test_field_names_and_order(self):
        assert [f.name for f in dataclasses.fields(ModelSpec)] == [
            "name", "repo_id", "task", "width", "height", "fps",
            "native_seconds", "num_frames", "steps", "guidance_scale",
            "guidance_scale_2", "flow_shift", "boundary_ratio", "min_vram_gb",
        ]

    def test_task_and_repo_wiring(self):
        assert (T2V.task, T2V.repo_id) == ("t2v", C.T2V_A14B)
        assert (I2V.task, I2V.repo_id) == ("i2v", C.I2V_A14B)
        assert (TI2V.task, TI2V.repo_id) == ("ti2v", C.TI2V_5B)
        assert C.T2V_A14B == "Wan-AI/Wan2.2-T2V-A14B-Diffusers"
        assert C.I2V_A14B == "Wan-AI/Wan2.2-I2V-A14B-Diffusers"
        assert C.TI2V_5B == "Wan-AI/Wan2.2-TI2V-5B-Diffusers"

    def test_a14b_pair_shares_generation_numbers(self):
        for spec in (T2V, I2V):
            assert (spec.width, spec.height) == (1280, 720)
            assert (spec.fps, spec.native_seconds, spec.num_frames) == (16, 5, 81)
            assert (spec.steps, spec.guidance_scale) == (40, 3.0)
            assert (spec.guidance_scale_2, spec.boundary_ratio) == (4.0, 0.875)
            assert (spec.flow_shift, spec.min_vram_gb) == (5.0, 40)

    def test_ti2v_dense_path_numbers(self):
        assert (TI2V.width, TI2V.height) == (1280, 704)
        assert (TI2V.fps, TI2V.native_seconds, TI2V.num_frames) == (24, 5, 121)
        assert (TI2V.steps, TI2V.guidance_scale) == (50, 5.0)
        assert (TI2V.flow_shift, TI2V.min_vram_gb) == (5.0, 16)

    def test_moe_optional_fields_none_exactly_on_dense_model(self):
        assert TI2V.guidance_scale_2 is None
        assert TI2V.boundary_ratio is None
        assert all(
            s.guidance_scale_2 is not None and s.boundary_ratio is not None
            for s in (T2V, I2V)
        )


class TestFrozenContract:
    def test_assignment_raises_exact_message(self):
        with pytest.raises(dataclasses.FrozenInstanceError) as exc:
            TI2V.width = 640
        assert str(exc.value) == "cannot assign to field 'width'"

    def test_replace_still_works(self):
        resized = dataclasses.replace(TI2V, width=640)
        assert resized.width == 640
        assert TI2V.width == 1280  # original untouched

    def test_hash_eq_set_semantics(self):
        assert hash(TI2V) == hash(MODELS["ti2v-5b"])
        assert TI2V == MODELS["ti2v-5b"]
        assert len({TI2V, MODELS["ti2v-5b"], T2V}) == 2
        assert TI2V != T2V


class TestFramesForSeconds:
    @pytest.mark.parametrize(
        "spec,seconds,expected",
        [
            (TI2V, 5, 121),      # native cadence anchor, no snap
            (TI2V, 5.0, 121),    # float seconds, same anchor
            (T2V, 5, 81),
            (I2V, 5, 81),
            (I2V, 7, 113),       # 112+1, already 4k+1
            (TI2V, 1, 25),
            (T2V, 1, 17),
            (T2V, 2, 33),
            (TI2V, 0.5, 13),     # 12+1, already 4k+1
            (T2V, 0.5, 9),
            (T2V, 1.5, 25),
            (TI2V, 2.5, 61),
        ],
    )
    def test_exact_4k1_no_snap(self, spec, seconds, expected):
        assert frames_for_seconds(spec, seconds) == expected

    @pytest.mark.parametrize(
        "seconds,expected",
        [
            (0.1, 5),      # round(2.4)=2 -> n=3 -> snap +2
            (0.0625, 5),   # round(1.5)=2 (banker's rounds-half-even up here)
        ],
    )
    def test_snap_up_to_next_4k1(self, seconds, expected):
        n = frames_for_seconds(TI2V, seconds)
        assert n == expected
        assert (n - 1) % C.WAN_TEMPORAL_STRIDE == 0

    def test_zero_seconds_floors_to_single_frame(self):
        assert frames_for_seconds(TI2V, 0) == 1
        assert frames_for_seconds(T2V, 0) == 1

    def test_bankers_rounding_half_frame_quirk(self):
        # seconds * fps == 0.5 exactly: round(0.5) == 0 (banker's) -> 1 frame,
        # NOT the 2 -> snap-to-5 path. Observed behaviour, pinned as-is.
        assert frames_for_seconds(TI2V, 0.5 / TI2V.fps) == 1

    def test_negative_seconds_flow_through_quirk(self):
        # No validation: modulo arithmetic keeps (n-1) % 4 == 0 on negatives.
        assert frames_for_seconds(TI2V, -1) == -23   # round(-24)+1
        assert frames_for_seconds(TI2V, -2) == -47
        assert frames_for_seconds(T2V, -1) == -15
        n = frames_for_seconds(TI2V, -0.04)          # round(-0.96)=-1 -> n=0 -> snap +1
        assert n == 1
        assert (n - 1) % C.WAN_TEMPORAL_STRIDE == 0

    def test_returns_int_for_float_input(self):
        assert isinstance(frames_for_seconds(TI2V, 5.0), int)


class TestModuleConstants:
    def test_vae_strides(self):
        assert C.WAN_TEMPORAL_STRIDE == 4
        assert C.WAN_SPATIAL_MULT == 16

    def test_default_negative_prompt(self):
        text = C.DEFAULT_NEGATIVE_PROMPT
        assert len(text) == 137
        assert text.startswith("色调艳丽，过曝，")
        assert text.endswith("，倒着走")
        assert not text.isascii()
        for phrase in ("JPEG压缩残留", "多余的手指", "三条腿"):
            assert phrase in text
