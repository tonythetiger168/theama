# SPDX-License-Identifier: Apache-2.0
"""Boundary pins for scripts/calibrate_annotations.py and the calibrate()
edge semantics in theama.data.annotation_review.

The base suite (test_m2_annotation_review.py) covers the happy path:
stratified sampling, the review page, ok/insufficient/overlap suggestion
states, the thresholds feedback loop, and both CLIs' success + no-match
exit 1. This suite pins the boundary behaviors observed by probing the real
module and real CLI first (no GPU / no network / no weights):

- suggest_thresholds index math: precision 0.0 raises IndexError, precision
  1.0 picks the extreme scores, lo == hi is reported as overlap, coverage
  counts pairs strictly between lo and hi, min_per_class 0 / negative skip
  the insufficient guard, and a bool score flows through as ``True``.
- calibrate matching: basename fallback, alias-deduplicated unmatched count,
  None accuracy when no heuristic label is decided, missing/non-dict scores
  suppress the suggestion, non-bool human labels are excluded, edited-count
  semantics, duplicate manifest rows count twice.
- CLI: argparse exits, missing/bad inputs, --write-thresholds byte form and
  its failure modes (empty thresholds, missing parent dir), the reviewed==0
  ordering (report still printed before the exit-1 check), and the
  --precision 0.0 crash propagating out of main.
"""

import contextlib
import importlib.util
import io
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from theama.data.annotate import load_sidecar  # noqa: E402
from theama.data.annotation_review import (  # noqa: E402
    calibrate,
    load_annotated_rows,
    suggest_thresholds,
)


def _row(i: int, music: float, *, annotation: bool = True,
         score_dict: bool = True, caption: str | None = None) -> dict:
    row = {
        "video": f"media/v{i}.mp4", "caption": caption or f"clip {i}",
        "has_bgm": True if music >= 0.5 else (False if music <= 0.2 else None),
        "music_only": False, "burned_subtitles": False,
        "audio_caption": caption or f"clip {i}",
    }
    if annotation:
        row["annotation"] = {
            "has_bgm": {"source": "heuristic-v1",
                        "score": {"music": music} if score_dict else music},
        }
    return row


def _manifest(tmp_path: Path, rows: list[dict], name: str = "m.jsonl") -> Path:
    path = tmp_path / name
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    return path


def _ten_row_set(tmp_path: Path):
    """Five low-score (human False) + five high-score (human True) rows."""
    rows = ([_row(i, 0.05 + 0.02 * i) for i in range(5)]
            + [_row(10 + i, 0.95 - 0.02 * i) for i in range(5)])
    manifest = _manifest(tmp_path, rows)
    sidecar = {}
    for i in list(range(5)) + list(range(10, 15)):
        sidecar[f"v{i}.mp4"] = {"has_bgm": i >= 10,
                                "audio_caption": f"clip {i}"}
    return manifest, sidecar


# ---- suggest_thresholds index math -------------------------------------------------


def test_precision_zero_raises_index_error():
    pairs = [(0.1, False)] * 5 + [(0.9, True)] * 5
    with pytest.raises(IndexError):
        suggest_thresholds(pairs, 0.0, 5)


def test_precision_one_picks_extreme_scores():
    pairs = [(0.1, False)] * 5 + [(0.9, True)] * 5
    assert suggest_thresholds(pairs, 1.0, 5) == {
        "status": "ok", "lo": 0.1, "hi": 0.9, "coverage": 1.0}


def test_lo_equal_hi_is_overlap_with_both_values():
    pairs = [(0.5, False)] * 5 + [(0.5, True)] * 5
    assert suggest_thresholds(pairs, 0.9, 5) == {
        "status": "overlap", "lo": 0.5, "hi": 0.5}


def test_coverage_counts_pairs_strictly_between_lo_and_hi():
    # 10 false 0.1..1.0, 10 true 1.1..2.0: lo=0.9 (9th of 10), hi=1.2 (2nd of
    # 10), so 1.0 (false) and 1.1 (true) sit strictly between -> 2 undecided.
    false_scores = [(round(0.1 * (i + 1), 1), False) for i in range(10)]
    true_scores = [(round(1.1 + 0.1 * i, 1), True) for i in range(10)]
    assert suggest_thresholds(false_scores + true_scores, 0.9, 5) == {
        "status": "ok", "lo": 0.9, "hi": 1.2, "coverage": 0.9}


def test_min_per_class_zero_and_negative_skip_the_guard():
    pairs = [(0.1, False), (0.9, True)]
    ok = {"status": "ok", "lo": 0.1, "hi": 0.9, "coverage": 1.0}
    assert suggest_thresholds(pairs, 0.9, 0) == ok
    assert suggest_thresholds(pairs, 0.9, -1) == ok


def test_min_per_class_zero_with_empty_pairs_raises_index_error():
    # calibrate() never reaches this (``if pairs:`` guard); pinned for the
    # module-level contract.
    with pytest.raises(IndexError):
        suggest_thresholds([], 0.9, 0)


def test_bool_score_flows_through_as_true():
    # isinstance(True, (int, float)) is True; sorted() keeps the bool object,
    # so lo comes back as the literal True (JSON would print ``true``).
    result = suggest_thresholds([(True, False)] * 5 + [(0.9, True)] * 5, 0.9, 5)
    assert result["status"] == "overlap"
    assert result["lo"] is True and result["hi"] == 0.9


# ---- calibrate matching / counting -------------------------------------------------


def test_sidecar_basename_fallback_matches(tmp_path):
    manifest, sidecar = _ten_row_set(tmp_path)
    report = calibrate(load_annotated_rows(manifest), sidecar)
    assert report["reviewed"] == 10 and report["unmatched_sidecar"] == 0


def test_unmatched_sidecar_counts_unique_entries_not_aliases(tmp_path):
    manifest, _ = _ten_row_set(tmp_path)
    side = tmp_path / "s.jsonl"
    side.write_text(json.dumps({"video": "/elsewhere/x.mp4", "has_bgm": True}) + "\n",
                    encoding="utf-8")
    sidecar = load_sidecar(side)  # raw + basename alias keys, one entry object
    assert len(sidecar) == 2
    report = calibrate(load_annotated_rows(manifest), sidecar)
    assert report["reviewed"] == 0 and report["unmatched_sidecar"] == 1


def test_accuracy_is_none_when_no_heuristic_label_decided(tmp_path):
    rows = [_row(20 + i, 0.35) for i in range(3)]  # 0.2 < music < 0.5 -> None
    manifest = _manifest(tmp_path, rows, "m2.jsonl")
    sidecar = {f"v{20 + i}.mp4": {"has_bgm": True} for i in range(3)}
    report = calibrate(load_annotated_rows(manifest), sidecar)
    bgm = report["fields"]["has_bgm"]
    assert bgm["heuristic_accuracy"] is None
    assert bgm["confusion"] == {"None->True": 3}


def test_missing_annotation_key_suppresses_suggestion(tmp_path):
    rows = ([_row(30 + i, 0.1, annotation=False) for i in range(5)]
            + [_row(40 + i, 0.9, annotation=False) for i in range(5)])
    manifest = _manifest(tmp_path, rows, "m3.jsonl")
    sidecar = ({f"v{30 + i}.mp4": {"has_bgm": False} for i in range(5)}
               | {f"v{40 + i}.mp4": {"has_bgm": True} for i in range(5)})
    report = calibrate(load_annotated_rows(manifest), sidecar)
    assert "suggestion" not in report["fields"]["has_bgm"]
    assert report["thresholds"] == {}


def test_non_dict_score_is_skipped(tmp_path):
    rows = [_row(i, 0.1 if i < 5 else 0.9, score_dict=False) for i in range(10)]
    manifest = _manifest(tmp_path, rows, "m4.jsonl")
    sidecar = {f"v{i}.mp4": {"has_bgm": i >= 5} for i in range(10)}
    report = calibrate(load_annotated_rows(manifest), sidecar)
    bgm = report["fields"]["has_bgm"]
    assert report["reviewed"] == 10 and bgm["heuristic_accuracy"] == 1.0
    assert "suggestion" not in bgm and report["thresholds"] == {}


def test_non_bool_human_label_is_excluded(tmp_path):
    manifest, _ = _ten_row_set(tmp_path)
    sidecar = {f"v{i}.mp4": {"has_bgm": "yes"} for i in range(5)}
    report = calibrate(load_annotated_rows(manifest), sidecar)
    bgm = report["fields"]["has_bgm"]
    assert report["reviewed"] == 5
    assert bgm["confusion"] == {} and bgm["heuristic_accuracy"] is None


def test_audio_caption_edited_three_states(tmp_path):
    manifest = _manifest(tmp_path, [_row(50, 0.9)], "m5.jsonl")
    loaded = load_annotated_rows(manifest)
    # no audio_caption key -> not counted
    assert calibrate(loaded, {"v50.mp4": {"has_bgm": True}})["audio_caption_edited"] == 0
    # differing string -> counted
    assert calibrate(loaded, {"v50.mp4": {"audio_caption": "rewritten"}})[
        "audio_caption_edited"] == 1
    # non-string value -> not counted
    assert calibrate(loaded, {"v50.mp4": {"audio_caption": 42}})["audio_caption_edited"] == 0


def test_duplicate_manifest_rows_count_twice(tmp_path):
    row = _row(60, 0.9)
    manifest = _manifest(tmp_path, [row, row], "m6.jsonl")
    report = calibrate(load_annotated_rows(manifest), {"v60.mp4": {"has_bgm": True}})
    assert report["reviewed"] == 2


def test_loader_skips_blank_lines_and_resolves_absolute(tmp_path):
    (tmp_path / "media").mkdir(exist_ok=True)
    path = tmp_path / "m7.jsonl"
    path.write_text("\n" + json.dumps(_row(70, 0.9)) + "\n\n", encoding="utf-8")
    rows = load_annotated_rows(path)
    assert len(rows) == 1
    assert rows[0].video_key == str((tmp_path / "media" / "v70.mp4").resolve())


def test_loader_bad_json_raises_json_decode_error(tmp_path):
    path = tmp_path / "m8.jsonl"
    path.write_text("{bad json}\n", encoding="utf-8")
    with pytest.raises(json.JSONDecodeError):
        load_annotated_rows(path)


# ---- CLI ----------------------------------------------------------------------------


def _script(name: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _run(argv: list[str], monkeypatch, argv0: str = "calibrate_annotations"):
    """Run the CLI; returns (exit_code, stdout, stderr). SystemExit exits are
    captured as their code; other exceptions propagate."""
    monkeypatch.setattr(sys, "argv", [argv0, *argv])
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        try:
            rc = _script("calibrate_annotations").main()
        except SystemExit as exc:
            rc = exc.code
    return rc, out.getvalue(), err.getvalue()


def _cli_set(tmp_path: Path):
    manifest, sidecar = _ten_row_set(tmp_path)
    side = tmp_path / "review.jsonl"
    side.write_text("".join(json.dumps({"video": k, **v}) + "\n"
                            for k, v in sidecar.items()), encoding="utf-8")
    return manifest, side


def test_cli_missing_both_required_flags(monkeypatch):
    rc, _, err = _run([], monkeypatch)
    assert rc == 2
    assert "required: --manifest, --sidecar" in err


def test_cli_missing_sidecar_flag(monkeypatch, tmp_path):
    manifest = _manifest(tmp_path, [_row(0, 0.9)])
    rc, _, err = _run(["--manifest", str(manifest)], monkeypatch)
    assert rc == 2 and "required: --sidecar" in err


def test_cli_invalid_precision_and_min_per_class(monkeypatch, tmp_path):
    manifest, side = _cli_set(tmp_path)
    rc, _, err = _run(["--manifest", str(manifest), "--sidecar", str(side),
                       "--precision", "abc"], monkeypatch)
    assert rc == 2 and "invalid float value: 'abc'" in err
    rc, _, err = _run(["--manifest", str(manifest), "--sidecar", str(side),
                       "--min-per-class", "abc"], monkeypatch)
    assert rc == 2 and "invalid int value: 'abc'" in err


def test_cli_missing_input_files_exit_1(monkeypatch, tmp_path):
    manifest, side = _cli_set(tmp_path)
    rc, out, err = _run(["--manifest", str(tmp_path / "nope.jsonl"),
                         "--sidecar", str(side)], monkeypatch)
    assert rc == 1 and out == ""
    assert err.startswith("[Errno 2] No such file or directory:")
    rc, out, err = _run(["--manifest", str(manifest), "--sidecar",
                         str(tmp_path / "nope.jsonl")], monkeypatch)
    assert rc == 1 and out == ""
    assert err.startswith("[Errno 2] No such file or directory:")


def test_cli_bad_sidecar_value_error_exit_1(monkeypatch, tmp_path):
    manifest, _ = _cli_set(tmp_path)
    bad = tmp_path / "bad.jsonl"
    bad.write_text(json.dumps({"has_bgm": True}) + "\n", encoding="utf-8")
    rc, _, err = _run(["--manifest", str(manifest), "--sidecar", str(bad)], monkeypatch)
    assert rc == 1 and err == "sidecar line 1: missing 'video' key\n"


def test_cli_bad_manifest_json_exit_1(monkeypatch, tmp_path):
    _, side = _cli_set(tmp_path)
    bad = tmp_path / "badm.jsonl"
    bad.write_text("{bad}\n", encoding="utf-8")
    rc, _, err = _run(["--manifest", str(bad), "--sidecar", str(side)], monkeypatch)
    assert rc == 1
    assert "Expecting property name enclosed in double quotes" in err


def test_cli_write_thresholds_byte_form(monkeypatch, tmp_path):
    manifest, side = _cli_set(tmp_path)
    out_file = tmp_path / "t.json"
    rc, out, err = _run(["--manifest", str(manifest), "--sidecar", str(side),
                         "--write-thresholds", str(out_file)], monkeypatch)
    assert rc == 0 and err == ""
    report = json.loads(out)
    assert list(report) == ["reviewed", "unmatched_sidecar", "fields",
                            "audio_caption_edited", "thresholds", "written"]
    assert report["written"] == str(out_file)
    # 5 false 0.05..0.13 / 5 true 0.87..0.95 at precision 0.9 -> extremes.
    assert report["thresholds"] == {"audio": {"music_lo": 0.13, "music_hi": 0.87}}
    assert report["fields"]["has_bgm"]["suggestion"] == {
        "status": "ok", "lo": 0.13, "hi": 0.87, "coverage": 1.0}
    # stdout is json.dumps(indent=2) + print newline; file is indent=2 + "\n".
    assert out.endswith("}\n")
    assert out_file.read_bytes() == (
        json.dumps(report["thresholds"], indent=2) + "\n").encode("utf-8")


def test_cli_write_thresholds_skipped_when_thresholds_empty(monkeypatch, tmp_path):
    manifest, side = _cli_set(tmp_path)
    out_file = tmp_path / "t2.json"
    rc, out, err = _run(["--manifest", str(manifest), "--sidecar", str(side),
                         "--min-per-class", "99",
                         "--write-thresholds", str(out_file)], monkeypatch)
    assert rc == 0 and err == ""
    assert not out_file.exists()
    report = json.loads(out)
    assert report["thresholds"] == {} and "written" not in report
    assert report["fields"]["has_bgm"]["suggestion"]["status"] == "insufficient"


def test_cli_write_thresholds_missing_parent_crashes_before_print(monkeypatch, tmp_path):
    manifest, side = _cli_set(tmp_path)
    with pytest.raises(FileNotFoundError):
        _run(["--manifest", str(manifest), "--sidecar", str(side),
              "--write-thresholds", str(tmp_path / "nodir" / "t.json")], monkeypatch)


def test_cli_reviewed_zero_still_prints_report_then_exit_1(monkeypatch, tmp_path, capsys):
    manifest, _ = _cli_set(tmp_path)
    side = tmp_path / "s0.jsonl"
    side.write_text(json.dumps({"video": "/x/y.mp4", "has_bgm": True}) + "\n",
                    encoding="utf-8")
    rc, out, err = _run(["--manifest", str(manifest), "--sidecar", str(side)], monkeypatch)
    assert rc == 1
    assert err == "no sidecar row matches a manifest clip (paths differ?)\n"
    report = json.loads(out)  # stdout still carries the full report
    assert report["reviewed"] == 0 and report["thresholds"] == {}
    assert out.endswith('  "thresholds": {}\n}\n')


def test_cli_precision_zero_crashes_with_index_error(monkeypatch, tmp_path):
    manifest, side = _cli_set(tmp_path)
    with pytest.raises(IndexError):
        _run(["--manifest", str(manifest), "--sidecar", str(side),
              "--precision", "0.0"], monkeypatch)


def test_cli_prog_name_follows_argv0(monkeypatch):
    rc, _, err = _run([], monkeypatch, argv0="__main__.py")
    assert rc == 2 and err.startswith("usage: __main__.py [-h]")
