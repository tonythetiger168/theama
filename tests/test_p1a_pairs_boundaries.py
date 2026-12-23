# SPDX-License-Identifier: Apache-2.0
"""Boundary tests for theama.reward.pairs (P1a preference-pair core).

test_p1a.py covers build_pairs/coverage_report on happy paths only; this file
pins module-boundary semantics: PrefPair dataclass shape/frozenness, margin
property, as_dict golden layout, build_pairs sort/slice/threshold quirks, and
coverage_report edge behaviour. All values probed against the real module
(pure stdlib, CPU-only, no GPU/network/weights).
"""

import dataclasses
import inspect
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from theama.reward.pairs import PrefPair, build_pairs, coverage_report


def _row(pid, video, overall, prompt="q"):
    return {"prompt_id": pid, "prompt": prompt, "video": video, "overall": overall}


# ---- PrefPair dataclass shape ----------------------------------------------


def test_is_dataclass_and_module():
    assert dataclasses.is_dataclass(PrefPair)
    assert PrefPair.__module__ == "theama.reward.pairs"


def test_field_names_and_order():
    names = [f.name for f in dataclasses.fields(PrefPair)]
    assert names == [
        "prompt_id",
        "prompt",
        "win_video",
        "lose_video",
        "win_score",
        "lose_score",
    ]


def test_field_types_are_stringified():
    # `from __future__ import annotations` turns f.type into str objects.
    types = [f.type for f in dataclasses.fields(PrefPair)]
    assert types == ["str", "str", "str", "str", "float", "float"]


def test_fields_have_no_defaults():
    for f in dataclasses.fields(PrefPair):
        assert f.default is dataclasses.MISSING
        assert f.default_factory is dataclasses.MISSING


def test_frozen_flag():
    assert PrefPair.__dataclass_params__.frozen is True


def test_positional_construction_order():
    p = PrefPair("p1", "hello", "a.mp4", "b.mp4", 0.9, 0.1)
    assert (p.prompt_id, p.prompt, p.win_video, p.lose_video) == (
        "p1",
        "hello",
        "a.mp4",
        "b.mp4",
    )
    assert (p.win_score, p.lose_score) == (0.9, 0.1)


def test_repr_verbatim():
    p = PrefPair("p1", "hello", "a.mp4", "b.mp4", 0.9, 0.1)
    assert repr(p) == (
        "PrefPair(prompt_id='p1', prompt='hello', win_video='a.mp4', "
        "lose_video='b.mp4', win_score=0.9, lose_score=0.1)"
    )


def test_eq_by_value_and_ne():
    a = PrefPair("p1", "hello", "a.mp4", "b.mp4", 0.9, 0.1)
    b = PrefPair("p1", "hello", "a.mp4", "b.mp4", 0.9, 0.1)
    assert a == b
    assert a != PrefPair("p1", "hello", "a.mp4", "b.mp4", 0.9, 0.2)


def test_hashable_frozen_quirk():
    # frozen=True generates __hash__ (unlike mutable dataclasses).
    p = PrefPair("p1", "hello", "a.mp4", "b.mp4", 0.9, 0.1)
    assert hash(p) == hash(PrefPair("p1", "hello", "a.mp4", "b.mp4", 0.9, 0.1))
    assert {p: 1}[PrefPair("p1", "hello", "a.mp4", "b.mp4", 0.9, 0.1)] == 1


def test_setattr_frozen_error_verbatim():
    p = PrefPair("p1", "hello", "a.mp4", "b.mp4", 0.9, 0.1)
    with pytest.raises(dataclasses.FrozenInstanceError) as ei:
        p.win_score = 1.0
    assert str(ei.value) == "cannot assign to field 'win_score'"


def test_margin_is_property_not_field():
    assert isinstance(inspect.getattr_static(PrefPair, "margin"), property)
    assert "margin" not in [f.name for f in dataclasses.fields(PrefPair)]


def test_margin_value_and_type():
    p = PrefPair("p1", "hello", "a.mp4", "b.mp4", 0.9, 0.1)
    assert p.margin == pytest.approx(0.8)
    assert type(p.margin) is float


def test_margin_negative_allowed_no_guard():
    # The dataclass performs no win>=lose validation (quirk observed).
    p = PrefPair("p1", "q", "a.mp4", "b.mp4", 0.1, 0.9)
    assert p.margin == pytest.approx(-0.8)


def test_no_type_enforcement_quirk():
    # int/str fields accept any object; margin still computes on ints.
    p = PrefPair(1, 2, 3, 4, 5, 6)
    assert p.prompt_id == 1
    assert p.margin == -1


def test_as_dict_golden_and_key_order():
    p = PrefPair("p1", "hello", "a.mp4", "b.mp4", 0.9, 0.1)
    d = p.as_dict()
    assert list(d.keys()) == [
        "prompt_id",
        "prompt",
        "win_video",
        "lose_video",
        "win_score",
        "lose_score",
        "margin",
    ]
    assert d == {
        "prompt_id": "p1",
        "prompt": "hello",
        "win_video": "a.mp4",
        "lose_video": "b.mp4",
        "win_score": 0.9,
        "lose_score": 0.1,
        "margin": pytest.approx(0.8),
    }


def test_as_dict_fresh_dict_each_call():
    p = PrefPair("p1", "hello", "a.mp4", "b.mp4", 0.9, 0.1)
    assert p.as_dict() is not p.as_dict()


def test_method_signatures():
    sig = inspect.signature(build_pairs)
    assert list(sig.parameters) == ["rows", "margin", "max_pairs_per_prompt"]
    assert sig.parameters["margin"].default == 0.5
    assert sig.parameters["max_pairs_per_prompt"].default == 1
    assert sig.return_annotation == "list[PrefPair]"
    assert str(inspect.signature(PrefPair.as_dict)) == "(self) -> 'dict'"
    assert str(inspect.signature(coverage_report)) == (
        "(rows: 'list[dict]', pairs: 'list[PrefPair]') -> 'dict'"
    )


# ---- build_pairs grouping / threshold --------------------------------------


def test_basic_best_vs_worst():
    rows = [_row("p1", "v1.mp4", 0.9), _row("p1", "v2.mp4", 0.1)]
    out = build_pairs(rows)
    assert len(out) == 1
    pair = out[0]
    assert type(pair) is PrefPair
    assert (pair.win_video, pair.lose_video) == ("v1.mp4", "v2.mp4")
    assert (pair.win_score, pair.lose_score) == (0.9, 0.1)


def test_exact_margin_passes_threshold():
    # Filter is strict `<`: diff == margin still emits a pair.
    rows = [_row("p1", "v1.mp4", 0.9), _row("p1", "v2.mp4", 0.1)]
    assert len(build_pairs(rows, margin=0.8)) == 1


def test_above_margin_blocked():
    rows = [_row("p1", "v1.mp4", 0.9), _row("p1", "v2.mp4", 0.1)]
    assert build_pairs(rows, margin=0.81) == []


def test_negative_margin_emits():
    rows = [_row("p1", "v1.mp4", 0.9), _row("p1", "v2.mp4", 0.1)]
    assert len(build_pairs(rows, margin=-1.0)) == 1


def test_single_candidate_yields_nothing():
    assert build_pairs([_row("p1", "v1.mp4", 0.9)]) == []


def test_empty_rows_yields_nothing():
    assert build_pairs([]) == []


def test_tie_broken_by_video_path():
    # Equal overall: ascending video path wins the "best" slot.
    rows = [
        _row("p1", "z.mp4", 0.9),
        _row("p1", "a.mp4", 0.9),
        _row("p1", "m.mp4", 0.0),
    ]
    (pair,) = build_pairs(rows, margin=0.5)
    assert pair.win_video == "a.mp4"
    assert pair.lose_video == "m.mp4"


def test_prompt_id_string_sort_order():
    rows = [
        _row("p2", "a.mp4", 0.9),
        _row("p2", "b.mp4", 0.1),
        _row("p10", "c.mp4", 0.9),
        _row("p10", "d.mp4", 0.1),
    ]
    assert [p.prompt_id for p in build_pairs(rows)] == ["p10", "p2"]


def test_max_pairs_two_keeps_slice_order():
    rows = [
        _row("p1", "a.mp4", 0.9),
        _row("p1", "b.mp4", 0.5),
        _row("p1", "c.mp4", 0.1),
    ]
    out = build_pairs(rows, margin=0.2, max_pairs_per_prompt=2)
    assert [(p.win_video, p.lose_video) for p in out] == [
        ("a.mp4", "b.mp4"),
        ("a.mp4", "c.mp4"),
    ]


def test_max_pairs_zero_quirk_selects_all():
    # cands[-0:] == cands[0:]: the whole list, best skipped only by identity.
    rows = [
        _row("p1", "a.mp4", 0.9),
        _row("p1", "b.mp4", 0.5),
        _row("p1", "c.mp4", 0.1),
    ]
    out = build_pairs(rows, margin=0.2, max_pairs_per_prompt=0)
    assert [(p.win_video, p.lose_video) for p in out] == [
        ("a.mp4", "b.mp4"),
        ("a.mp4", "c.mp4"),
    ]


def test_max_pairs_negative_quirk_matches_zero():
    # cands[-(-1):] == cands[1:]: same observable output as the 0 quirk here.
    rows = [
        _row("p1", "a.mp4", 0.9),
        _row("p1", "b.mp4", 0.5),
        _row("p1", "c.mp4", 0.1),
    ]
    out = build_pairs(rows, margin=0.2, max_pairs_per_prompt=-1)
    assert [(p.win_video, p.lose_video) for p in out] == [
        ("a.mp4", "b.mp4"),
        ("a.mp4", "c.mp4"),
    ]


def test_worst_is_best_identity_skip():
    # max_pairs_per_prompt >= len(cands): slice covers best, skipped via `is`.
    rows = [
        _row("p1", "a.mp4", 0.9),
        _row("p1", "b.mp4", 0.5),
        _row("p1", "c.mp4", 0.1),
    ]
    out = build_pairs(rows, margin=0.05, max_pairs_per_prompt=5)
    assert [(p.win_video, p.lose_video) for p in out] == [
        ("a.mp4", "b.mp4"),
        ("a.mp4", "c.mp4"),
    ]


def test_identity_skip_uses_is_not_eq():
    # A distinct dict equal in value to best is NOT skipped.
    best = _row("p1", "a.mp4", 0.9)
    clone = dict(best)
    rows = [best, clone]
    out = build_pairs(rows, margin=0.0, max_pairs_per_prompt=2)
    assert len(out) == 1
    assert out[0].win_video == "a.mp4"
    assert out[0].lose_video == "a.mp4"


def test_prompt_text_taken_from_best_row():
    rows = [
        _row("p1", "a.mp4", 0.9, prompt="BEST_TEXT"),
        _row("p1", "b.mp4", 0.1, prompt="WORST_TEXT"),
    ]
    assert build_pairs(rows)[0].prompt == "BEST_TEXT"


def test_missing_prompt_id_keyerror_verbatim():
    with pytest.raises(KeyError) as ei:
        build_pairs([{"prompt": "q", "video": "a.mp4", "overall": 1.0}])
    assert str(ei.value) == "'prompt_id'"


def test_missing_overall_keyerror_verbatim():
    rows = [
        {"prompt_id": "p", "prompt": "q", "video": "a.mp4"},
        {"prompt_id": "p", "prompt": "q", "video": "b.mp4"},
    ]
    with pytest.raises(KeyError) as ei:
        build_pairs(rows)
    assert str(ei.value) == "'overall'"


def test_input_rows_not_mutated():
    rows = [_row("p1", "a.mp4", 0.9), _row("p1", "b.mp4", 0.5), _row("p1", "c.mp4", 0.1)]
    build_pairs(rows, margin=0.2, max_pairs_per_prompt=2)
    assert [r["video"] for r in rows] == ["a.mp4", "b.mp4", "c.mp4"]


def test_generator_rows_accepted():
    rows = iter([_row("p1", "v1.mp4", 0.9), _row("p1", "v2.mp4", 0.1)])
    assert len(build_pairs(rows)) == 1


# ---- coverage_report --------------------------------------------------------


def test_coverage_report_golden_and_key_order():
    rows = [
        _row("p2", "a.mp4", 0.9),
        _row("p2", "b.mp4", 0.1),
        _row("p10", "c.mp4", 0.9),
        _row("p10", "d.mp4", 0.1),
    ]
    pairs = build_pairs(rows)
    rep = coverage_report(rows, pairs)
    assert list(rep.keys()) == ["prompts_total", "prompts_paired", "pairs", "pair_rate"]
    assert rep == {"prompts_total": 2, "prompts_paired": 2, "pairs": 2, "pair_rate": 1.0}


def test_coverage_report_empty_guard():
    # prompt_ids empty -> rate forced to 0.0 (no ZeroDivisionError).
    assert coverage_report([], []) == {
        "prompts_total": 0,
        "prompts_paired": 0,
        "pairs": 0,
        "pair_rate": 0.0,
    }


def test_coverage_report_unpaired_prompt_counted_in_total():
    rows = [
        _row("p2", "a.mp4", 0.9),
        _row("p2", "b.mp4", 0.1),
        _row("p10", "c.mp4", 0.9),
        _row("p10", "d.mp4", 0.1),
        _row("pX", "z.mp4", 0.5),
    ]
    pairs = build_pairs([r for r in rows if r["prompt_id"] != "pX"])
    rep = coverage_report(rows, pairs)
    assert rep["prompts_total"] == 3
    assert rep["prompts_paired"] == 2
    assert rep["pairs"] == 2
    assert rep["pair_rate"] == pytest.approx(2 / 3)


def test_coverage_report_duplicate_prompt_id_counted_once():
    rows = [_row("p1", "a.mp4", 0.9), _row("p1", "b.mp4", 0.1)]
    rep = coverage_report(rows, [])
    assert rep["prompts_total"] == 1
    assert rep["pair_rate"] == 0.0


def test_coverage_report_pair_rate_is_float():
    rows = [_row("p1", "a.mp4", 0.9), _row("p1", "b.mp4", 0.1)]
    rep = coverage_report(rows, build_pairs(rows))
    assert type(rep["pair_rate"]) is float
    assert type(rep["prompts_total"]) is int
    assert type(rep["pairs"]) is int


def test_coverage_report_foreign_pair_quirk():
    # `paired` comes only from `pairs`; a pair whose prompt_id is absent from
    # rows still counts as paired even when the empty-rows guard zeroes rate.
    pair = PrefPair("zzz", "q", "a.mp4", "b.mp4", 0.9, 0.1)
    rep = coverage_report([], [pair])
    assert rep["prompts_total"] == 0
    assert rep["prompts_paired"] == 1
    assert rep["pairs"] == 1
    assert rep["pair_rate"] == 0.0
