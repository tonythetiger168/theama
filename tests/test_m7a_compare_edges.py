# SPDX-License-Identifier: Apache-2.0
"""Edge tests for scripts/compare_m7a_summaries.py (M7a comparator).

The base suite (test_m7a_compare.py) pins the happy paths: label/overall
assembly, category union with null fill, diagnostic-only flagging via the
provenance model field, duplicate-label rejection by substring, stem
fallback basics, missing-key substring, CLI table + deterministic --out,
single-summary / unreadable / missing-file exits (all by substring).

Provenance (landing-order discipline): this file was drafted as
``test_m7a_compare_boundaries.py`` (32 pins), but the sibling session's
``tests/test_m7a_compare_boundaries.py`` on branch
``kimi/m7a-compare-boundary-tests`` (commit 58cce291) landed while this
file was in flight. After comparing pin-by-pin, the overlapping pins were
dropped here so the two files carry zero duplicate pins:

- dropped (theirs already pins): label_for empty/non-string/whitespace/
  uppercase-suffix; load_summary non-dict payloads, missing-keys order,
  per_category non-object; duplicate label via stem fallback; NaN spread
  (theirs pins the full column-order quirk); spread 4-decimal rounding;
  model label CLI order; CLI no-args exit 2; bad-JSON exact message;
  first-bad aborts; duplicate label exact stderr; --out nested missing
  parent; --out exact bytes + [ok] line + raw unicode + trailing newline.

The 11 pins below are unique to this file — every expected value was
probed against the real module and CLI first (probe-then-write
discipline), including pass-through exception shapes kept as observed
values.
"""

import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

_spec = importlib.util.spec_from_file_location(
    "compare_m7a_summaries", ROOT / "scripts" / "compare_m7a_summaries.py"
)
cmp7a = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(cmp7a)


def _summary(model, exact=0.5, recall=0.8, per_cat=None):
    return {
        "scorer": "cjk-text-1",
        "model": model,
        "total": 100,
        "scored": 100,
        "exact_hit_rate": exact,
        "mean_char_recall": recall,
        "per_category_char_recall": per_cat if per_cat is not None else {},
    }


def _entries(*pairs):
    return [(Path(f"{model}.summary.json"), s) for model, s in pairs]


# ---------------------------------------------------------------------------
# build_comparison edges unique to this file
# ---------------------------------------------------------------------------


def test_all_none_category_spread_raises_value_error_observed():
    # Every side explicitly null -> max()/min() over an empty iterable leaks
    # out of build_comparison. Observed pass-through, pinned as-is.
    entries = _entries(
        ("a", _summary("a", per_cat={"poster": None})),
        ("b", _summary("b", per_cat={"poster": None})),
    )
    with pytest.raises(ValueError, match="max\\(\\)"):
        cmp7a.build_comparison(entries)


def test_explicit_none_category_value_treated_like_missing():
    # An explicit null in per_category sits next to a real score exactly like
    # a never-scored category: the spread sees only the scored side.
    comp = cmp7a.build_comparison(_entries(
        ("a", _summary("a", per_cat={"poster": None})),
        ("b", _summary("b", per_cat={"poster": 0.5})),
    ))
    assert comp["categories"]["poster"] == {"a": None, "b": 0.5}
    assert comp["per_category_spread"]["poster"] == 0.0


def test_string_category_value_raises_type_error_observed():
    entries = _entries(
        ("a", _summary("a", per_cat={"poster": "high"})),
        ("b", _summary("b", per_cat={"poster": 0.5})),
    )
    with pytest.raises(TypeError):
        cmp7a.build_comparison(entries)


def test_spread_spans_all_three_columns():
    comp = cmp7a.build_comparison(_entries(
        ("m1", _summary("m1", per_cat={"poster": 0.9})),
        ("m2", _summary("m2", per_cat={"poster": 0.6})),
        ("m3", _summary("m3", per_cat={"poster": 0.1})),
    ))
    assert comp["per_category_spread"]["poster"] == pytest.approx(0.8)


def test_model_entry_exact_key_set():
    comp = cmp7a.build_comparison(_entries(
        ("a", _summary("a")), ("b", _summary("b")),
    ))
    assert sorted(comp["models"][0]) == [
        "diagnostic_only", "exact_hit_rate", "label",
        "mean_char_recall", "path", "scored", "total",
    ]


# ---------------------------------------------------------------------------
# render_table edges unique to this file
# ---------------------------------------------------------------------------


def test_render_table_int_rates_format_as_floats():
    comp = cmp7a.build_comparison(_entries(
        ("a", _summary("a", exact=1, recall=0)),
        ("b", _summary("b", exact=0, recall=1)),
    ))
    table = cmp7a.render_table(comp)
    assert "OVERALL(char_recall)  0.0000  1.0000  -" in table
    assert "OVERALL(exact_hit)    1.0000  0.0000  -" in table


def test_render_table_empty_categories_exact_form():
    comp = cmp7a.build_comparison(_entries(("a", _summary("a")), ("b", _summary("b"))))
    assert cmp7a.render_table(comp) == (
        "category              a       b       spread\n"
        "OVERALL(char_recall)  0.8000  0.8000  -\n"
        "OVERALL(exact_hit)    0.5000  0.5000  -"
    )


def test_stem_fallback_onto_experimental_name_still_flagged():
    # Stem fallback can also land on an EXPERIMENTAL_MODELS name: a summary
    # with no model field stored as ming-image-design.summary.json is still
    # flagged diagnostic-only and excluded from the gate.
    comp = cmp7a.build_comparison([
        (Path("qwen.summary.json"), _summary("qwen-image-2512")),
        (Path("ming-image-design.summary.json"), _summary(None)),
    ])
    assert comp["gate_models"] == ["qwen-image-2512"]
    assert [m["diagnostic_only"] for m in comp["models"]] == [False, True]


# ---------------------------------------------------------------------------
# CLI edges unique to this file
# ---------------------------------------------------------------------------


def _write_summary(tmp_path: Path, name: str, obj: dict) -> Path:
    path = tmp_path / name
    path.write_text(json.dumps(obj, ensure_ascii=False), encoding="utf-8")
    return path


def _run_cli(*argv):
    return subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "compare_m7a_summaries.py"), *argv],
        capture_output=True,
        text=True,
    )


def test_cli_single_summary_exact_stderr_and_empty_stdout(tmp_path):
    good = _write_summary(tmp_path, "a.summary.json", _summary("a"))
    res = _run_cli(str(good))
    assert res.returncode == 1
    assert res.stderr == "[error] need at least two summaries to compare\n"
    assert res.stdout == ""


def test_cli_out_pointing_at_directory_is_a_directory_error_observed(tmp_path):
    a = _write_summary(tmp_path, "a.summary.json", _summary("a"))
    b = _write_summary(tmp_path, "b.summary.json", _summary("b"))
    res = _run_cli(str(a), str(b), "--out", str(tmp_path))
    assert res.returncode == 1
    assert "IsADirectoryError" in res.stderr
    assert "OVERALL(char_recall)" in res.stdout  # table printed before the write


def test_cli_out_overwrites_existing_file(tmp_path):
    a = _write_summary(tmp_path, "a.summary.json", _summary("a"))
    b = _write_summary(tmp_path, "b.summary.json", _summary("b"))
    out = _write_summary(tmp_path, "exist.json", {"old": 1})
    res = _run_cli(str(a), str(b), "--out", str(out))
    assert res.returncode == 0
    comp = json.loads(out.read_text(encoding="utf-8"))
    assert "old" not in comp  # previous content fully replaced
    assert [m["label"] for m in comp["models"]] == ["a", "b"]
