# SPDX-License-Identifier: Apache-2.0
"""Edge tests for scripts/compare_m7a_summaries.py (M7a comparator).

The base suite (test_m7a_compare.py) pins the happy paths: label/overall
assembly, category union with null fill, diagnostic-only flagging via the
provenance model field, duplicate-label rejection by substring, stem
fallback basics, missing-key substring, CLI table + deterministic --out,
single-summary / unreadable / missing-file exits. This file pins the edges
the base suite leaves open — every value below was probed against the real
module and CLI first (probe-then-write discipline), including the
pass-through exception shapes recorded as observed values.

Naming note: this file was drafted as ``test_m7a_compare_boundaries.py``
but the branch name ``kimi/m7a-compare-boundary-tests`` was claimed by a
concurrent session mid-flight (branch created at main HEAD, content not
yet visible at push time). Per the landing-order discipline this file was
renamed to ``..._edges.py`` on its own branch so both can coexist; any
pin overlap is adjudicated at PR-review time by the user.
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
# label_for edges
# ---------------------------------------------------------------------------


def test_label_for_empty_string_model_falls_back_to_stem():
    # "" is a str but falsy -> the `isinstance(model, str) and model` guard
    # treats it as absent and the file stem wins.
    assert cmp7a.label_for(Path("zimg.summary.json"), _summary("")) == "zimg"


def test_label_for_non_string_model_falls_back_to_stem():
    assert cmp7a.label_for(Path("zimg.summary.json"), _summary(123)) == "zimg"


def test_label_for_whitespace_model_is_accepted_observed():
    # " " is truthy, so it becomes the label verbatim — observed value, the
    # guard does no stripping.
    assert cmp7a.label_for(Path("zimg.summary.json"), _summary(" ")) == " "


def test_label_for_uppercase_suffix_not_stripped():
    # endswith(".summary.json") is case-sensitive: ".SUMMARY.JSON" does not
    # match, so Path.stem applies and only the final ".JSON" is removed.
    assert cmp7a.label_for(Path("X.SUMMARY.JSON"), _summary(None)) == "X.SUMMARY"


# ---------------------------------------------------------------------------
# load_summary structural edges
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("payload", ["[1, 2]", '"hello"', "42", "null"])
def test_load_summary_non_dict_payloads_exact_reason(tmp_path, payload):
    p = tmp_path / "s.summary.json"
    p.write_text(payload, encoding="utf-8")
    with pytest.raises(ValueError) as exc:
        cmp7a.load_summary(p)
    assert str(exc.value) == f"{p}: summary is not a JSON object"


def test_load_summary_missing_keys_exact_list_order(tmp_path):
    p = tmp_path / "mk.summary.json"
    p.write_text(json.dumps({"total": 1}), encoding="utf-8")
    with pytest.raises(ValueError) as exc:
        cmp7a.load_summary(p)
    assert str(exc.value) == (
        f"{p}: missing keys "
        "['scored', 'exact_hit_rate', 'mean_char_recall', 'per_category_char_recall']"
    )


@pytest.mark.parametrize("bad", [[1], "x", 3])
def test_load_summary_per_category_not_object_exact_reason(tmp_path, bad):
    obj = _summary("a")
    obj["per_category_char_recall"] = bad
    p = tmp_path / "pc.summary.json"
    p.write_text(json.dumps(obj), encoding="utf-8")
    with pytest.raises(ValueError) as exc:
        cmp7a.load_summary(p)
    assert str(exc.value) == f"{p}: per_category_char_recall is not an object"


# ---------------------------------------------------------------------------
# build_comparison edges
# ---------------------------------------------------------------------------


def test_duplicate_label_via_stem_fallback_reports_second_path():
    entries = [
        (Path("r1/out.summary.json"), _summary(None)),
        (Path("r2/out.summary.json"), _summary(None)),
    ]
    with pytest.raises(ValueError) as exc:
        cmp7a.build_comparison(entries)
    assert str(exc.value) == "duplicate model label 'out' (r2/out.summary.json)"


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


def test_nan_category_value_spreads_to_nan_observed():
    comp = cmp7a.build_comparison(_entries(
        ("a", _summary("a", per_cat={"poster": float("nan")})),
        ("b", _summary("b", per_cat={"poster": 0.5})),
    ))
    spread = comp["per_category_spread"]["poster"]
    assert spread != spread  # NaN pinned as observed value


def test_string_category_value_raises_type_error_observed():
    entries = _entries(
        ("a", _summary("a", per_cat={"poster": "high"})),
        ("b", _summary("b", per_cat={"poster": 0.5})),
    )
    with pytest.raises(TypeError):
        cmp7a.build_comparison(entries)


def test_spread_rounds_to_four_decimals():
    comp = cmp7a.build_comparison(_entries(
        ("a", _summary("a", per_cat={"poster": 0.123456789})),
        ("b", _summary("b", per_cat={"poster": 0.00001})),
    ))
    assert comp["per_category_spread"]["poster"] == 0.1234


def test_three_models_keep_cli_order_and_spread_spans_all():
    comp = cmp7a.build_comparison(_entries(
        ("m1", _summary("m1", per_cat={"poster": 0.9})),
        ("m2", _summary("m2", per_cat={"poster": 0.6})),
        ("m3", _summary("m3", per_cat={"poster": 0.1})),
    ))
    assert [m["label"] for m in comp["models"]] == ["m1", "m2", "m3"]
    assert comp["per_category_spread"]["poster"] == pytest.approx(0.8)


def test_comparison_top_level_and_model_key_sets():
    comp = cmp7a.build_comparison(_entries(
        ("a", _summary("a")), ("b", _summary("b")),
    ))
    assert sorted(comp) == ["categories", "gate_models", "models", "per_category_spread"]
    assert sorted(comp["models"][0]) == [
        "diagnostic_only", "exact_hit_rate", "label",
        "mean_char_recall", "path", "scored", "total",
    ]


# ---------------------------------------------------------------------------
# render_table edges
# ---------------------------------------------------------------------------


def test_render_table_int_rates_format_as_floats():
    comp = cmp7a.build_comparison(_entries(
        ("a", _summary("a", exact=1, recall=0)),
        ("b", _summary("b", exact=0, recall=1)),
    ))
    table = cmp7a.render_table(comp)
    assert "OVERALL(char_recall)  0.0000  1.0000  -" in table
    assert "OVERALL(exact_hit)    1.0000  0.0000  -" in table


def test_render_table_empty_categories_has_header_and_overalls_only():
    comp = cmp7a.build_comparison(_entries(("a", _summary("a")), ("b", _summary("b"))))
    assert cmp7a.render_table(comp) == (
        "category              a       b       spread\n"
        "OVERALL(char_recall)  0.8000  0.8000  -\n"
        "OVERALL(exact_hit)    0.5000  0.5000  -"
    )


def test_render_table_diagnostic_only_footer_exact_form():
    # Stem fallback can also land on an EXPERIMENTAL_MODELS name: a summary
    # with no model field stored as ming-image-design.summary.json is still
    # flagged diagnostic-only and excluded from the gate.
    comp = cmp7a.build_comparison([
        (Path("qwen.summary.json"), _summary("qwen-image-2512")),
        (Path("ming-image-design.summary.json"), _summary(None)),
    ])
    assert comp["gate_models"] == ["qwen-image-2512"]
    assert [m["diagnostic_only"] for m in comp["models"]] == [False, True]
    table = cmp7a.render_table(comp)
    assert table.endswith(
        "diagnostic-only (not in the M7a gate): ming-image-design"
    )


# ---------------------------------------------------------------------------
# CLI edges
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


def test_cli_no_arguments_argparse_exit_2():
    res = _run_cli()
    assert res.returncode == 2
    assert "the following arguments are required: summaries" in res.stderr


def test_cli_single_summary_exact_stderr_and_empty_stdout(tmp_path):
    good = _write_summary(tmp_path, "a.summary.json", _summary("a"))
    res = _run_cli(str(good))
    assert res.returncode == 1
    assert res.stderr == "[error] need at least two summaries to compare\n"
    assert res.stdout == ""


def test_cli_bad_json_exact_message_and_empty_stdout(tmp_path):
    good = _write_summary(tmp_path, "good.summary.json", _summary("a"))
    bad = tmp_path / "bad.summary.json"
    bad.write_text("not json", encoding="utf-8")
    res = _run_cli(str(good), str(bad))
    assert res.returncode == 1
    assert res.stderr == (
        f"[error] {bad}: unreadable summary "
        "(Expecting value: line 1 column 1 (char 0))\n"
    )
    assert res.stdout == ""


def test_cli_stops_at_first_bad_summary(tmp_path):
    bad = tmp_path / "bad.summary.json"
    bad.write_text("not json", encoding="utf-8")
    missing = tmp_path / "nonexistent.summary.json"
    res = _run_cli(str(bad), str(missing))
    assert res.returncode == 1
    # The first input fails before the second is ever read.
    assert str(bad) in res.stderr and str(missing) not in res.stderr


def test_cli_duplicate_label_exact_message(tmp_path):
    d1 = _write_summary(tmp_path, "x1.summary.json", _summary("same"))
    d2 = _write_summary(tmp_path, "x2.summary.json", _summary("same"))
    res = _run_cli(str(d1), str(d2))
    assert res.returncode == 1
    assert res.stderr == f"[error] duplicate model label 'same' ({d2})\n"
    assert res.stdout == ""


def test_cli_out_nested_missing_parent_file_not_found_observed(tmp_path):
    # --out parents are not created; the traceback leaks after the table has
    # already been printed to stdout. Observed behaviour, pinned as-is.
    a = _write_summary(tmp_path, "a.summary.json", _summary("a"))
    b = _write_summary(tmp_path, "b.summary.json", _summary("b"))
    target = tmp_path / "no" / "such" / "dir" / "out.json"
    res = _run_cli(str(a), str(b), "--out", str(target))
    assert res.returncode == 1
    assert "FileNotFoundError" in res.stderr
    assert "OVERALL(char_recall)" in res.stdout  # table printed before the write
    assert not target.exists()


def test_cli_out_pointing_at_directory_is_a_directory_error_observed(tmp_path):
    a = _write_summary(tmp_path, "a.summary.json", _summary("a"))
    b = _write_summary(tmp_path, "b.summary.json", _summary("b"))
    res = _run_cli(str(a), str(b), "--out", str(tmp_path))
    assert res.returncode == 1
    assert "IsADirectoryError" in res.stderr
    assert "OVERALL(char_recall)" in res.stdout


def test_cli_out_overwrites_existing_file_with_ok_stderr(tmp_path):
    a = _write_summary(tmp_path, "a.summary.json", _summary("a"))
    b = _write_summary(tmp_path, "b.summary.json", _summary("b"))
    out = _write_summary(tmp_path, "exist.json", {"old": 1})
    res = _run_cli(str(a), str(b), "--out", str(out))
    assert res.returncode == 0
    assert res.stderr == f"[ok] comparison written to {out}\n"
    assert json.loads(out.read_text(encoding="utf-8"))["models"]


def test_cli_out_unicode_written_raw_with_trailing_newline(tmp_path):
    a = _write_summary(tmp_path, "a.summary.json", _summary("模型甲", per_cat={"海報": 0.9}))
    b = _write_summary(tmp_path, "b.summary.json", _summary("b", per_cat={"海報": 0.6}))
    out = tmp_path / "compare.json"
    res = _run_cli(str(a), str(b), "--out", str(out))
    assert res.returncode == 0
    raw = out.read_text(encoding="utf-8")
    assert "模型甲" in raw and "海報" in raw  # ensure_ascii=False
    assert "\\u" not in raw
    assert raw.endswith("\n")
    comp = json.loads(raw)
    assert comp["per_category_spread"]["海報"] == pytest.approx(0.3)
