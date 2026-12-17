# SPDX-License-Identifier: Apache-2.0
"""Boundary nails for src/theama/inference/extend_30s.py (M3 SVI skeleton).

Module-layer semantics not covered by tests/test_m3_m4_m7c_skeletons.py
(which only smoke-imports the skeleton). All values here were probed against
the real module first (CPU-only, no GPU/network/weights).

Quirks nailed as observed values (do not "fix" them here):
- target_seconds <= 0 still yields 1 segment (max(1, ...) floor).
- native_seconds=0 raises ZeroDivisionError (no validation in num_segments).
- negative native_seconds collapses to 1 segment via max(1, negative).
- float native_seconds returns a float segment count (no int coercion).
- ExtendConfig is NOT frozen (unlike inference/config.py model configs).
"""

from __future__ import annotations

import dataclasses

import pytest

from theama.inference.extend_30s import ExtendConfig, SVIContinuation


def _segments(native: int, target: int) -> int:
    return SVIContinuation(
        backbone=None, config=ExtendConfig(native_seconds=native, target_seconds=target)
    ).num_segments()


# ---- ExtendConfig ----------------------------------------------------------


def test_config_defaults():
    c = ExtendConfig()
    assert c.native_seconds == 5
    assert c.target_seconds == 30
    assert c.anchor_frames == 8
    assert c.audio_crossfade_ms == 250


def test_config_field_names_and_order():
    assert [f.name for f in dataclasses.fields(ExtendConfig)] == [
        "native_seconds",
        "target_seconds",
        "anchor_frames",
        "audio_crossfade_ms",
    ]


def test_config_is_mutable_not_frozen():
    # Contrast: inference/config.py model configs are frozen; this one is not.
    c = ExtendConfig()
    c.native_seconds = 10
    assert c.native_seconds == 10


def test_config_unhashable():
    with pytest.raises(TypeError, match="unhashable type: 'ExtendConfig'"):
        hash(ExtendConfig())


def test_config_equality_by_value():
    assert ExtendConfig() == ExtendConfig()
    assert ExtendConfig(native_seconds=6) != ExtendConfig(native_seconds=5)


# ---- SVIContinuation construction ------------------------------------------


def test_default_config_instance():
    s = SVIContinuation(backbone=None)
    assert isinstance(s.config, ExtendConfig)
    assert s.config.native_seconds == 5
    assert s.config.target_seconds == 30


def test_explicit_config_stored_by_identity():
    cfg = ExtendConfig(target_seconds=12)
    s = SVIContinuation(backbone=None, config=cfg)
    assert s.config is cfg


def test_backbone_stored_by_identity():
    marker = object()
    assert SVIContinuation(backbone=None).backbone is None
    assert SVIContinuation(backbone=marker).backbone is marker


# ---- num_segments ceil math ------------------------------------------------


def test_num_segments_default_is_six():
    assert SVIContinuation(backbone=None).num_segments() == 6


@pytest.mark.parametrize(
    "native,target,expected",
    [
        (5, 29, 6),
        (5, 30, 6),
        (5, 31, 7),
        (5, 5, 1),
        (5, 6, 2),
        (5, 1, 1),
        (7, 30, 5),
        (3, 16, 6),
    ],
)
def test_num_segments_ceil(native, target, expected):
    assert _segments(native, target) == expected


def test_num_segments_zero_target_floors_to_one():
    # quirk: max(1, 0) — a zero-length target still plans one segment.
    assert _segments(5, 0) == 1


@pytest.mark.parametrize("target", [-7, -30])
def test_num_segments_negative_target_floors_to_one(target):
    # quirk: negative ceil collapses via max(1, ...).
    assert _segments(5, target) == 1


def test_num_segments_zero_native_raises():
    # quirk: no validation — floor division by zero propagates.
    with pytest.raises(ZeroDivisionError, match="integer division or modulo by zero"):
        _segments(0, 30)


def test_num_segments_negative_native_collapses_to_one():
    # quirk: ceil(30 / -5) = -6 → max(1, -6) = 1.
    assert _segments(-5, 30) == 1


def test_num_segments_float_native_returns_float():
    # quirk: no int coercion — ceil via // on floats yields a float.
    result = _segments(2.5, 30)
    assert result == 12.0
    assert isinstance(result, float)


def test_num_segments_sees_live_config_mutation():
    cfg = ExtendConfig()
    s = SVIContinuation(backbone=None, config=cfg)
    assert s.num_segments() == 6
    cfg.target_seconds = 11
    assert s.num_segments() == 3


# ---- extend() M3 gate -------------------------------------------------------


def test_extend_raises_not_implemented_with_message():
    s = SVIContinuation(backbone=None)
    with pytest.raises(NotImplementedError, match="^M3: SVI continuation$"):
        s.extend([], None, "a prompt")


def test_extend_raises_regardless_of_payload():
    s = SVIContinuation(backbone=object())
    with pytest.raises(NotImplementedError):
        s.extend(object(), object(), "")
