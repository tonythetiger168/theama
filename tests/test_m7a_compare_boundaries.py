# SPDX-License-Identifier: Apache-2.0
"""Boundary tests for scripts/compare_m7a_summaries.py (M7a comparator).

The base suite (test_m7a_compare.py) covers the happy paths: labels and
overall rows, category union with None fill, diagnostic-only flagging,
duplicate-label rejection (substring), stem fallback, missing-key rejection
(substring), the CLI table + deterministic --out, and the three structural
exit-1 paths. This file pins the boundary behaviours the base suite leaves
unpinned — every expected value below was first probed against the real
module and CLI (probe-then-write discipline), including the observed quirks
(whitespace-only model labels are kept verbatim, the NaN spread depends on
column order, and a failed --out write still leaves the table on stdout).
"""

import importlib.util
import json
import math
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


def _summary(model, exact=0.1, recall=0.2, per_cat=None):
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


# --- label_for boundaries -------------------------------------------------


def test_label_for_non_string_model_falls_back_to_stem():
    # model=123 is not a str -> isinstance guard rejects it, stem wins.
    assert cmp7a.label_for(Path("zimage.summary.json"), _summary(123)) == "zimage"


def test_label_for_empty_string_model_falls_back_to_stem():
    # model="" is a str but falsy -> stem fallback.
    assert cmp7a.label_for(Path("zimage.summary.json"), _summary("")) == "zimage"


def test_label_for_whitespace_only_model_kept_verbatim():
    # Observed quirk: " " is a truthy str, so it becomes the label as-is.
    assert cmp7a.label_for(Path("zimage.summary.json"), _summary(" ")) == " "


def test_label_for_uppercase_suffix_not_stripped():
    # The ".summary.json" strip is case-sensitive; "X.SUMMARY.JSON" falls to
    # Path.stem, which removes only the final ".JSON".
    assert cmp7a.label_for(Path("X.SUMMARY.JSON"), _summary(None)) == "X.SUMMARY"


# --- load_summary boundaries ----------------------------------------------


@pytest.mark.parametrize("payload", ["[1, 2]", '"hi"', "123"])
def test_load_summary_non_dict_json_exact_reason(tmp_path, payload):
    path = tmp_path / "s.summary.json"
    path.write_text(payload, encoding="utf-8")
    with pytest.raises(ValueError) as excinfo:
        cmp7a.load_summary(path)
    assert str(excinfo.value) == f"{path}: summary is not a JSON object"


def test_load_summary_missing_keys_exact_list_in_required_order(tmp_path):
    # Only "scored" present: the missing list follows REQUIRED_KEYS order,
    # not dict order.
    path = tmp_path / "m.summary.json"
    path.write_text(json.dumps({"scored": 1}), encoding="utf-8")
    with pytest.raises(ValueError) as excinfo:
        cmp7a.load_summary(path)
    assert str(excinfo.value) == (
        f"{path}: missing keys "
        "['total', 'exact_hit_rate', 'mean_char_recall', 'per_category_char_recall']"
    )


def test_load_summary_per_category_not_object_exact_reason(tmp_path):
    path = tmp_path / "pc.summary.json"
    path.write_text(
        json.dumps(_summary("a", per_cat=["poster"])), encoding="utf-8"
    )
    with pytest.raises(ValueError) as excinfo:
        cmp7a.load_summary(path)
    assert str(excinfo.value) == f"{path}: per_category_char_recall is not an object"


def test_load_summary_directory_path_reported_as_unreadable(tmp_path):
    # IsADirectoryError is an OSError, so it is wrapped as "unreadable".
    with pytest.raises(ValueError) as excinfo:
        cmp7a.load_summary(tmp_path)
    assert str(excinfo.value).startswith(f"{tmp_path}: unreadable summary (")
    assert "Is a directory" in str(excinfo.value)


# --- build_comparison boundaries ------------------------------------------


def test_duplicate_label_exact_message_names_second_path():
    entries = [
        (Path("run1/out.summary.json"), _summary("qwen-image-2512")),
        (Path("run2/out.summary.json"), _summary("qwen-image-2512")),
    ]
    with pytest.raises(ValueError) as excinfo:
        cmp7a.build_comparison(entries)
    assert str(excinfo.value) == (
        "duplicate model label 'qwen-image-2512' (run2/out.summary.json)"
    )


def test_duplicate_label_via_stem_fallback():
    # Two model-less summaries sharing the file stem collide too.
    entries = [
        (Path("run1/out.summary.json"), _summary(None)),
        (Path("run2/out.summary.json"), _summary(None)),
    ]
    with pytest.raises(ValueError) as excinfo:
        cmp7a.build_comparison(entries)
    assert str(excinfo.value) == "duplicate model label 'out' (run2/out.summary.json)"


def test_spread_rounded_to_four_decimals_observed_value():
    comp = cmp7a.build_comparison(_entries(
        ("a", _summary("a", per_cat={"poster": 0.12345})),
        ("b", _summary("b", per_cat={"poster": 0.1})),
    ))
    # round(0.12345 - 0.1, 4) on the real float gap lands at 0.0234.
    assert comp["per_category_spread"] == {"poster": 0.0234}


def test_spread_nan_depends_on_column_order_observed_quirk():
    # max/min skip NaN comparisons asymmetrically: NaN in the first column
    # survives to the spread, NaN in a later column is silently dropped.
    nan_first = cmp7a.build_comparison(_entries(
        ("a", _summary("a", per_cat={"poster": float("nan")})),
        ("b", _summary("b", per_cat={"poster": 0.5})),
    ))
    assert math.isnan(nan_first["per_category_spread"]["poster"])
    nan_second = cmp7a.build_comparison(_entries(
        ("a", _summary("a", per_cat={"poster": 0.5})),
        ("b", _summary("b", per_cat={"poster": float("nan")})),
    ))
    assert nan_second["per_category_spread"]["poster"] == 0.0


def test_empty_per_category_yields_empty_categories_and_spread():
    comp = cmp7a.build_comparison(_entries(
        ("a", _summary("a")), ("b", _summary("b")),
    ))
    assert comp["categories"] == {}
    assert comp["per_category_spread"] == {}


def test_gate_models_preserve_cli_order_and_exclude_diagnostic():
    comp = cmp7a.build_comparison(_entries(
        ("ming-image-design", _summary("ming-image-design")),
        ("z-image-turbo", _summary("z-image-turbo")),
        ("qwen-image-2512", _summary("qwen-image-2512")),
    ))
    assert [m["label"] for m in comp["models"]] == [
        "ming-image-design", "z-image-turbo", "qwen-image-2512",
    ]
    assert comp["gate_models"] == ["z-image-turbo", "qwen-image-2512"]


def test_model_path_preserved_as_given_string():
    comp = cmp7a.build_comparison(_entries(
        ("a", _summary("a")), ("b", _summary("b")),
    ))
    assert comp["models"][0"][0] if False else comp["models"][0]["path"] == "a.summary.json"
    assert isinstance(comp["models"][0]["path"], str)


def test_total_scored_values_pass_through_unvalidated():
    # Observed: no type checks on total/scored — a string sails through.
    weird = _summary("a")
    weird["total"] = "100"
    comp = cmp7a.build_comparison([
        (Path("a.summary.json"), weird),
        (Path("b.summary.json"), _summary("b")),
    ])
    assert comp["models"][0]["total"] == "100"


# --- render_table boundaries ----------------------------------------------


def test_render_table_exact_form_with_diagnostic_footer():
    comp = cmp7a.build_comparison(_entries(
        ("alpha", _summary("alpha", 0.5, 0.8, {"poster": 0.9, "sign": 0.7})),
        ("beta", _summary("beta", 0.4, 0.7, {"poster": 0.6})),
        ("ming-image-design", _summary("ming-image-design", 0.3, 0.6, {})),
    ))
    assert cmp7a.render_table(comp) == (
        "category              alpha   beta    ming-image-design  spread\n"
        "OVERALL(char_recall)  0.8000  0.7000  0.6000             -\n"
        "OVERALL(exact_hit)    0.5000  0.4000  0.3000             -\n"
        "poster                0.9000  0.6000  -                  0.3000\n"
        "sign                  0.7000  -       -                  0.0000\n"
        "diagnostic-only (not in the M7a gate): ming-image-design"
    )


def test_render_table_nan_cells_render_as_nan():
    comp = cmp7a.build_comparison(_entries(
        ("alpha", _summary("alpha", float("nan"), 0.8, {"poster": float("nan")})),
        ("beta", _summary("beta", 0.4, 0.7, {"poster": 0.6})),
    ))
    assert cmp7a.render_table(comp) == (
        "category              alpha   beta    spread\n"
        "OVERALL(char_recall)  0.8000  0.7000  -\n"
        "OVERALL(exact_hit)    nan     0.4000  -\n"
        "poster                nan     0.6000  nan"
    )


def test_render_table_no_diagnostic_models_has_no_footer():
    comp = cmp7a.build_comparison(_entries(
        ("alpha", _summary("alpha", 0.5, 0.8, {})),
        ("beta", _summary("beta", 0.4, 0.7, {})),
    ))
    table = cmp7a.render_table(comp)
    assert "diagnostic-only" not in table
    assert table.splitlines()[-1].startswith("OVERALL(exact_hit)")


# --- CLI boundaries --------------------------------------------------------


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


def test_cli_no_args_exit_2_required_summaries():
    res = _run_cli()
    assert res.returncode == 2
    assert "the following arguments are required: summaries" in res.stderr


def test_cli_out_nested_missing_parent_leaves_table_on_stdout(tmp_path):
    # Observed: the table prints before the --out write, so an unhandled
    # FileNotFoundError on a missing parent still leaves the table on stdout.
    a = _write_summary(tmp_path, "a.summary.json", _summary("alpha", 0.5, 0.8))
    b = _write_summary(tmp_path, "b.summary.json", _summary("beta", 0.4, 0.7))
    out = tmp_path / "no" / "such" / "out.json"
    res = _run_cli(str(a), str(b), "--out", str(out))
    assert res.returncode == 1
    assert "OVERALL(char_recall)" in res.stdout
    assert "FileNotFoundError" in res.stderr
    assert not out.exists()


def test_cli_out_json_exact_bytes_and_ok_line(tmp_path):
    a = _write_summary(
        tmp_path, "a.summary.json", _summary("模型甲", 0.5, 0.8, {"海報": 0.9})
    )
    b = _write_summary(
        tmp_path, "b.summary.json", _summary("z-image-turbo", 0.4, 0.7, {"poster": 0.6})
    )
    out = tmp_path / "cmp.json"
    res = _run_cli(str(a), str(b), "--out", str(out))
    assert res.returncode == 0
    assert res.stderr == f"[ok] comparison written to {out}\n"
    raw = out.read_bytes()
    assert raw.endswith(b"\n")  # trailing newline beyond json.dumps
    assert "模型甲".encode("utf-8") in raw  # ensure_ascii=False: no escapes
    text = raw.decode("utf-8")
    assert '\n  "categories"' in text  # indent=2
    # sort_keys=True: top-level keys in alphabetical order
    comp = json.loads(text)
    assert list(comp) == ["categories", "gate_models", "models", "per_category_spread"]


def test_cli_duplicate_label_exact_stderr(tmp_path):
    a = _write_summary(tmp_path, "a.summary.json", _summary("模型甲"))
    dup = _write_summary(tmp_path, "r2.summary.json", _summary("模型甲"))
    res = _run_cli(str(a), str(dup))
    assert res.returncode == 1
    assert res.stderr == f"[error] duplicate model label '模型甲' ({dup})\n"
    assert res.stdout == ""


def test_cli_first_bad_summary_aborts_before_later_reads(tmp_path):
    bad = tmp_path / "bad.summary.json"
    bad.write_text("not json", encoding="utf-8")
    good = _write_summary(tmp_path, "good.summary.json", _summary("alpha"))
    res = _run_cli(str(bad), str(good))
    assert res.returncode == 1
    assert res.stderr == (
        f"[error] {bad}: unreadable summary "
        "(Expecting value: line 1 column 1 (char 0))\n"
    )
    # Same failure when the bad file comes second: the third path is never
    # reported, proving the loop aborts at the first error.
    extra = _write_summary(tmp_path, "extra.summary.json", _summary("beta"))
    res2 = _run_cli(str(good), str(bad), str(extra))
    assert res2.returncode == 1
    assert res2.stderr == res.stderr
    assert res2.stdout == ""
