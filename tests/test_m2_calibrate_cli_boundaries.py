# SPDX-License-Identifier: Apache-2.0
"""Boundary tests for scripts/calibrate_annotations.py (M2 calibration CLI).

The base suite (test_m2_annotation_review.py) covers the happy-path CLI plus
the calibrate()/suggest_thresholds() module contracts. This file pins the CLI
boundary surface — every expectation below was first observed against the
real script with synthetic fixtures (probe-driven, CPU-only, no network):

- argparse exits: missing required flags, invalid float/int values, unknown
  flag (all SystemExit 2 with the exact ``error:`` line).
- input-error funnel: missing manifest/sidecar files, bad JSON in either
  file, and the three sidecar validation messages all land in the single
  ``except (FileNotFoundError, ValueError)`` arm -> exit 1, raw exception
  text on stderr, empty stdout.
- report-before-failure ordering: the JSON report is printed to stdout even
  when zero sidecar rows match (exit 1 + stderr hint come after).
- --write-thresholds: byte-exact file form (indent=2 + trailing newline),
  empty-thresholds report skips the write and the ``written`` key, an empty
  string flag value is falsy and treated as absent, and a missing parent
  directory raises FileNotFoundError *before* the report prints.
- suggest_thresholds index quirks surfacing through the CLI: precision 0.0,
  negative or >1 and --min-per-class 0 with an empty class all raise
  IndexError; precision nan raises ValueError; precision 1.0 is the exact
  working boundary.
- calibration semantics: basename-keyed sidecar lookup, duplicate sidecar
  lines (last wins), blank-line skipping, non-bool manifest labels passing
  raw into confusion keys, audio_caption_edited counting rows whose manifest
  caption is missing, and the min-per-class inclusive boundary.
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


def _main(argv: list[str]) -> int:
    spec = importlib.util.spec_from_file_location(
        "calibrate_annotations", ROOT / "scripts" / "calibrate_annotations.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.main()


def _row(i: int, music: float, text: float, **overrides) -> dict:
    has_bgm = True if music >= 0.55 else (False if music <= 0.25 else None)
    subs = True if text >= 0.4 else (False if text <= 0.1 else None)
    row = {
        "video": f"media/v{i}.mp4", "audio": f"media/a{i}.wav",
        "caption": f"clip {i}", "source": f"pexels:{i}",
        "audio_caption": f"Moderate ambient sound {i}.",
        "has_bgm": has_bgm, "music_only": False, "burned_subtitles": subs,
        "annotation": {
            "has_bgm": {"source": "heuristic-v1", "score": {"music": music}},
            "burned_subtitles": {"source": "heuristic-v1", "score": {"text_frames": text}},
        },
    }
    row.update(overrides)
    return row


def _manifest(path: Path, rows: list[dict]) -> Path:
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    return path


def _sidecar(path: Path, entries: dict) -> Path:
    path.write_text(
        "".join(json.dumps({"video": k, **v}) + "\n" for k, v in entries.items()),
        encoding="utf-8")
    return path


def _key(tmp_path: Path, i: int) -> str:
    return str((tmp_path / "media" / f"v{i}.mp4").resolve())


_SCORES = [0.0, 0.05, 0.1, 0.15, 0.2, 0.42, 0.45, 0.5, 0.7, 0.9]


def _ten_row_set(tmp_path: Path):
    """Ten reviewed rows: 5 bgm-negative (<=0.2), 3 unknown (0.42..0.5), 2 positive."""
    rows = [_row(i, s, 0.0 if i % 2 else 0.6) for i, s in enumerate(_SCORES)]
    manifest = _manifest(tmp_path / "annotated.jsonl", rows)
    entries = {_key(tmp_path, i): {"has_bgm": s >= 0.4, "burned_subtitles": i % 2 == 0}
               for i, s in enumerate(_SCORES)}
    sidecar = _sidecar(tmp_path / "review.jsonl", entries)
    return manifest, sidecar


def _call(argv: list[str], monkeypatch):
    monkeypatch.setattr(sys, "argv", ["calibrate_annotations", *argv])
    return _main(argv)


# ---- argparse exits -----------------------------------------------------------------


def test_argparse_missing_both_required_flags(monkeypatch, capsys):
    with pytest.raises(SystemExit) as exc:
        _call([], monkeypatch)
    assert exc.value.code == 2
    err = capsys.readouterr().err
    assert err.startswith("usage: calibrate_annotations ")
    assert err.endswith(
        "calibrate_annotations: error: the following arguments are required: "
        "--manifest, --sidecar\n")


def test_argparse_missing_sidecar_only(monkeypatch, capsys):
    with pytest.raises(SystemExit) as exc:
        _call(["--manifest", "x.jsonl"], monkeypatch)
    assert exc.value.code == 2
    assert capsys.readouterr().err.endswith(
        "calibrate_annotations: error: the following arguments are required: --sidecar\n")


def test_argparse_invalid_precision_float(monkeypatch, capsys):
    with pytest.raises(SystemExit) as exc:
        _call(["--manifest", "a", "--sidecar", "b", "--precision", "abc"], monkeypatch)
    assert exc.value.code == 2
    assert capsys.readouterr().err.endswith(
        "calibrate_annotations: error: argument --precision: invalid float value: 'abc'\n")


def test_argparse_invalid_min_per_class_int(monkeypatch, capsys):
    with pytest.raises(SystemExit) as exc:
        _call(["--manifest", "a", "--sidecar", "b", "--min-per-class", "abc"], monkeypatch)
    assert exc.value.code == 2
    assert capsys.readouterr().err.endswith(
        "calibrate_annotations: error: argument --min-per-class: invalid int value: 'abc'\n")


def test_argparse_unknown_flag(monkeypatch, capsys):
    with pytest.raises(SystemExit) as exc:
        _call(["--manifest", "a", "--sidecar", "b", "--bogus"], monkeypatch)
    assert exc.value.code == 2
    assert capsys.readouterr().err.endswith(
        "calibrate_annotations: error: unrecognized arguments: --bogus\n")


# ---- input-error funnel (single except arm -> exit 1) --------------------------------


def test_missing_manifest_file_exit1_errno_form(tmp_path, monkeypatch, capsys):
    missing = tmp_path / "nope.jsonl"
    rc = _call(["--manifest", str(missing), "--sidecar", str(tmp_path / "s.jsonl")],
               monkeypatch)
    captured = capsys.readouterr()
    assert rc == 1
    assert captured.out == ""
    assert captured.err == f"[Errno 2] No such file or directory: '{missing}'\n"


def test_manifest_bad_json_exit1_jsondecode_message(tmp_path, monkeypatch, capsys):
    manifest = tmp_path / "bad.jsonl"
    manifest.write_text('{"video": "v.mp4", BROKEN\n', encoding="utf-8")
    rc = _call(["--manifest", str(manifest), "--sidecar", str(tmp_path / "s.jsonl")],
               monkeypatch)
    captured = capsys.readouterr()
    assert rc == 1
    assert captured.out == ""
    assert captured.err == (
        "Expecting property name enclosed in double quotes: line 1 column 20 (char 19)\n")


def test_missing_sidecar_file_exit1(tmp_path, monkeypatch, capsys):
    manifest = _manifest(tmp_path / "m.jsonl", [_row(0, 0.9, 0.6)])
    missing = tmp_path / "nope2.jsonl"
    rc = _call(["--manifest", str(manifest), "--sidecar", str(missing)], monkeypatch)
    captured = capsys.readouterr()
    assert rc == 1
    assert captured.out == ""
    assert captured.err == f"[Errno 2] No such file or directory: '{missing}'\n"


def test_sidecar_bad_json_exit1(tmp_path, monkeypatch, capsys):
    manifest = _manifest(tmp_path / "m.jsonl", [_row(0, 0.9, 0.6)])
    sidecar = tmp_path / "sbad.jsonl"
    sidecar.write_text('{"video": BROKEN\n', encoding="utf-8")
    rc = _call(["--manifest", str(manifest), "--sidecar", str(sidecar)], monkeypatch)
    captured = capsys.readouterr()
    assert rc == 1
    assert captured.err == "Expecting value: line 1 column 11 (char 10)\n"


def test_sidecar_missing_video_key_message(tmp_path, monkeypatch, capsys):
    manifest = _manifest(tmp_path / "m.jsonl", [_row(0, 0.9, 0.6)])
    sidecar = tmp_path / "s.jsonl"
    sidecar.write_text(json.dumps({"has_bgm": True}) + "\n", encoding="utf-8")
    rc = _call(["--manifest", str(manifest), "--sidecar", str(sidecar)], monkeypatch)
    captured = capsys.readouterr()
    assert rc == 1
    assert captured.err == "sidecar line 1: missing 'video' key\n"


def test_sidecar_nonbool_value_message(tmp_path, monkeypatch, capsys):
    manifest = _manifest(tmp_path / "m.jsonl", [_row(0, 0.9, 0.6)])
    sidecar = tmp_path / "s.jsonl"
    sidecar.write_text(json.dumps({"video": "v.mp4", "has_bgm": 1}) + "\n",
                       encoding="utf-8")
    rc = _call(["--manifest", str(manifest), "--sidecar", str(sidecar)], monkeypatch)
    captured = capsys.readouterr()
    assert rc == 1
    assert captured.err == "sidecar line 1: has_bgm must be a JSON boolean\n"


def test_sidecar_empty_audio_caption_message(tmp_path, monkeypatch, capsys):
    manifest = _manifest(tmp_path / "m.jsonl", [_row(0, 0.9, 0.6)])
    sidecar = tmp_path / "s.jsonl"
    sidecar.write_text(json.dumps({"video": "v.mp4", "audio_caption": "  "}) + "\n",
                       encoding="utf-8")
    rc = _call(["--manifest", str(manifest), "--sidecar", str(sidecar)], monkeypatch)
    captured = capsys.readouterr()
    assert rc == 1
    assert captured.err == "sidecar line 1: audio_caption must be a non-empty string\n"


# ---- report-before-failure ordering ---------------------------------------------------


_NO_MATCH_STDOUT = (
    '{\n'
    '  "reviewed": 0,\n'
    '  "unmatched_sidecar": 1,\n'
    '  "fields": {\n'
    '    "has_bgm": {\n'
    '      "confusion": {},\n'
    '      "heuristic_accuracy": null\n'
    '    },\n'
    '    "music_only": {\n'
    '      "confusion": {},\n'
    '      "heuristic_accuracy": null\n'
    '    },\n'
    '    "burned_subtitles": {\n'
    '      "confusion": {},\n'
    '      "heuristic_accuracy": null\n'
    '    }\n'
    '  },\n'
    '  "audio_caption_edited": 0,\n'
    '  "thresholds": {}\n'
    '}\n'
)


def test_no_match_prints_report_then_exit1(tmp_path, monkeypatch, capsys):
    """Zero matched rows: the full JSON report still prints to stdout (byte-exact
    golden), then the stderr hint and exit 1 follow — report precedes failure."""
    manifest = _manifest(tmp_path / "m.jsonl", [_row(0, 0.9, 0.6)])
    sidecar = _sidecar(tmp_path / "s.jsonl", {"/elsewhere/x.mp4": {"has_bgm": True}})
    rc = _call(["--manifest", str(manifest), "--sidecar", str(sidecar)], monkeypatch)
    captured = capsys.readouterr()
    assert rc == 1
    assert captured.out == _NO_MATCH_STDOUT
    assert captured.err == "no sidecar row matches a manifest clip (paths differ?)\n"


def test_unmatched_sidecar_deduped_by_entry_identity(tmp_path, monkeypatch, capsys):
    """One unmatched sidecar line fans out to three alias keys (raw, basename,
    resolved) but counts once in unmatched_sidecar."""
    manifest = _manifest(tmp_path / "m.jsonl", [_row(0, 0.9, 0.6)])
    sidecar = _sidecar(tmp_path / "s.jsonl", {"/elsewhere/x.mp4": {"has_bgm": True}})
    rc = _call(["--manifest", str(manifest), "--sidecar", str(sidecar)], monkeypatch)
    report = json.loads(capsys.readouterr().out)
    assert rc == 1
    assert report["unmatched_sidecar"] == 1


# ---- report shape ---------------------------------------------------------------------


def test_report_top_level_key_order_and_trailing_newline(tmp_path, monkeypatch, capsys):
    manifest, sidecar = _ten_row_set(tmp_path)
    thresholds = tmp_path / "t.json"
    rc = _call(["--manifest", str(manifest), "--sidecar", str(sidecar),
                "--write-thresholds", str(thresholds)], monkeypatch)
    out = capsys.readouterr().out
    assert rc == 0
    report = json.loads(out)
    assert list(report.keys()) == [
        "reviewed", "unmatched_sidecar", "fields",
        "audio_caption_edited", "thresholds", "written"]
    assert list(report["fields"].keys()) == ["has_bgm", "music_only", "burned_subtitles"]
    assert report["written"] == str(thresholds)
    assert out.endswith("}\n")


def test_music_only_field_never_has_suggestion(tmp_path, monkeypatch, capsys):
    """music_only has no SCORE_KEYS entry, so no suggestion key is ever emitted —
    even when humans labeled it."""
    rows = [_row(i, 0.9, 0.6) for i in range(3)]
    manifest = _manifest(tmp_path / "m.jsonl", rows)
    entries = {_key(tmp_path, i): {"music_only": True} for i in range(3)}
    sidecar = _sidecar(tmp_path / "s.jsonl", entries)
    rc = _call(["--manifest", str(manifest), "--sidecar", str(sidecar)], monkeypatch)
    report = json.loads(capsys.readouterr().out)
    assert rc == 0
    field = report["fields"]["music_only"]
    assert field == {"confusion": {"False->True": 3}, "heuristic_accuracy": 0.0}
    assert "suggestion" not in field


def test_confusion_and_thresholds_happy_values(tmp_path, monkeypatch, capsys):
    manifest, sidecar = _ten_row_set(tmp_path)
    rc = _call(["--manifest", str(manifest), "--sidecar", str(sidecar)], monkeypatch)
    report = json.loads(capsys.readouterr().out)
    assert rc == 0
    bgm = report["fields"]["has_bgm"]
    assert bgm["confusion"] == {"False->False": 5, "None->True": 3, "True->True": 2}
    assert bgm["heuristic_accuracy"] == 1.0
    assert bgm["suggestion"] == {"status": "ok", "lo": 0.2, "hi": 0.42, "coverage": 1.0}
    assert report["thresholds"] == {
        "audio": {"music_lo": 0.2, "music_hi": 0.42},
        "subtitles": {"lo": 0.0, "hi": 0.6}}
    assert report["reviewed"] == 10 and report["unmatched_sidecar"] == 0
    assert report["audio_caption_edited"] == 0


# ---- --write-thresholds ---------------------------------------------------------------


def test_thresholds_file_byte_exact_form(tmp_path, monkeypatch, capsys):
    manifest, sidecar = _ten_row_set(tmp_path)
    thresholds = tmp_path / "t.json"
    rc = _call(["--manifest", str(manifest), "--sidecar", str(sidecar),
                "--write-thresholds", str(thresholds)], monkeypatch)
    report = json.loads(capsys.readouterr().out)
    assert rc == 0
    text = thresholds.read_text(encoding="utf-8")
    assert text == json.dumps(report["thresholds"], indent=2) + "\n"
    assert text.endswith('"hi": 0.6\n  }\n}\n')


def test_empty_thresholds_skips_write_and_written_key(tmp_path, monkeypatch, capsys):
    """Every field insufficient -> thresholds {} -> no file written, no 'written'
    key, yet exit 0 (the comparison did run)."""
    rows = [_row(i, 0.5, 0.5) for i in range(3)]  # heuristic labels all None
    manifest = _manifest(tmp_path / "m.jsonl", rows)
    entries = {_key(tmp_path, i): {"has_bgm": True} for i in range(3)}
    sidecar = _sidecar(tmp_path / "s.jsonl", entries)
    thresholds = tmp_path / "t.json"
    rc = _call(["--manifest", str(manifest), "--sidecar", str(sidecar),
                "--write-thresholds", str(thresholds)], monkeypatch)
    report = json.loads(capsys.readouterr().out)
    assert rc == 0
    assert report["thresholds"] == {}
    assert report["fields"]["has_bgm"]["suggestion"] == {
        "status": "insufficient", "false_labels": 0, "true_labels": 3}
    assert "written" not in report
    assert not thresholds.exists()


def test_write_thresholds_empty_string_treated_as_absent(tmp_path, monkeypatch, capsys):
    """--write-thresholds "" is falsy: the write branch is skipped entirely even
    though the report carries thresholds."""
    manifest, sidecar = _ten_row_set(tmp_path)
    rc = _call(["--manifest", str(manifest), "--sidecar", str(sidecar),
                "--write-thresholds", ""], monkeypatch)
    report = json.loads(capsys.readouterr().out)
    assert rc == 0
    assert report["thresholds"] != {}
    assert "written" not in report


def test_write_thresholds_missing_parent_raises_before_report_prints(
        tmp_path, monkeypatch, capsys):
    """The file write happens before print(report): a missing parent propagates
    FileNotFoundError and stdout stays empty."""
    manifest, sidecar = _ten_row_set(tmp_path)
    with pytest.raises(FileNotFoundError) as exc:
        _call(["--manifest", str(manifest), "--sidecar", str(sidecar),
               "--write-thresholds", str(tmp_path / "nodir" / "t.json")], monkeypatch)
    assert "nodir" in str(exc.value)
    assert capsys.readouterr().out == ""


# ---- suggest_thresholds quirks through the CLI ----------------------------------------


def test_min_per_class_zero_with_empty_class_raises_index_error(
        tmp_path, monkeypatch, capsys):
    """--min-per-class 0 defeats the insufficient-labels guard; with zero negative
    labels false_scores[0] then raises IndexError."""
    rows = [_row(i, 0.9, 0.6) for i in range(3)]
    manifest = _manifest(tmp_path / "m.jsonl", rows)
    entries = {_key(tmp_path, i): {"has_bgm": True, "burned_subtitles": True}
               for i in range(3)}
    sidecar = _sidecar(tmp_path / "s.jsonl", entries)
    with pytest.raises(IndexError, match="list index out of range"):
        _call(["--manifest", str(manifest), "--sidecar", str(sidecar),
               "--min-per-class", "0"], monkeypatch)


def test_precision_nan_raises_value_error(tmp_path, monkeypatch, capsys):
    manifest, sidecar = _ten_row_set(tmp_path)
    with pytest.raises(ValueError, match="cannot convert float NaN to integer"):
        _call(["--manifest", str(manifest), "--sidecar", str(sidecar),
               "--precision", "nan"], monkeypatch)


def test_precision_out_of_range_raises_index_error(tmp_path, monkeypatch, capsys):
    """precision 0.0 / -0.5 / 2.0 all index past the sorted class lists."""
    manifest, sidecar = _ten_row_set(tmp_path)
    for bad in ("0.0", "-0.5", "2.0"):
        with pytest.raises(IndexError, match="list index out of range"):
            _call(["--manifest", str(manifest), "--sidecar", str(sidecar),
                   "--precision", bad], monkeypatch)


def test_precision_one_is_exact_working_boundary(tmp_path, monkeypatch, capsys):
    manifest, sidecar = _ten_row_set(tmp_path)
    rc = _call(["--manifest", str(manifest), "--sidecar", str(sidecar),
                "--precision", "1.0"], monkeypatch)
    report = json.loads(capsys.readouterr().out)
    assert rc == 0
    assert report["fields"]["has_bgm"]["suggestion"] == {
        "status": "ok", "lo": 0.2, "hi": 0.42, "coverage": 1.0}
    assert report["thresholds"]["audio"] == {"music_lo": 0.2, "music_hi": 0.42}


# ---- calibration semantics -------------------------------------------------------------


def test_basename_keyed_sidecar_matches_manifest_row(tmp_path, monkeypatch, capsys):
    """annotate-style sidecar keyed by bare basename still matches the manifest
    row whose video_key is the resolved absolute path. Row v3 has music 0.15
    (heuristic has_bgm False); the human True label gives a False->True cell."""
    manifest, _ = _ten_row_set(tmp_path)
    sidecar = _sidecar(tmp_path / "s.jsonl",
                       {"v3.mp4": {"has_bgm": True, "burned_subtitles": False}})
    rc = _call(["--manifest", str(manifest), "--sidecar", str(sidecar)], monkeypatch)
    report = json.loads(capsys.readouterr().out)
    assert rc == 0
    assert report["reviewed"] == 1 and report["unmatched_sidecar"] == 0
    assert report["fields"]["has_bgm"]["confusion"] == {"False->True": 1}
    assert report["fields"]["burned_subtitles"]["confusion"] == {"False->False": 1}


def test_duplicate_sidecar_lines_last_wins(tmp_path, monkeypatch, capsys):
    manifest = _manifest(tmp_path / "m.jsonl", [_row(0, 0.1, 0.2)])
    sidecar = tmp_path / "s.jsonl"
    sidecar.write_text(
        json.dumps({"video": _key(tmp_path, 0), "has_bgm": True}) + "\n"
        + json.dumps({"video": _key(tmp_path, 0), "has_bgm": False}) + "\n",
        encoding="utf-8")
    rc = _call(["--manifest", str(manifest), "--sidecar", str(sidecar)], monkeypatch)
    report = json.loads(capsys.readouterr().out)
    assert rc == 0
    assert report["reviewed"] == 1 and report["unmatched_sidecar"] == 0
    assert report["fields"]["has_bgm"]["confusion"] == {"False->False": 1}
    assert report["fields"]["has_bgm"]["heuristic_accuracy"] == 1.0


def test_blank_lines_skipped_in_both_inputs(tmp_path, monkeypatch, capsys):
    manifest = tmp_path / "m.jsonl"
    manifest.write_text("\n" + json.dumps(_row(0, 0.9, 0.6)) + "\n\n", encoding="utf-8")
    sidecar = tmp_path / "s.jsonl"
    sidecar.write_text(
        "\n" + json.dumps({"video": _key(tmp_path, 0), "has_bgm": True}) + "\n\n",
        encoding="utf-8")
    rc = _call(["--manifest", str(manifest), "--sidecar", str(sidecar)], monkeypatch)
    report = json.loads(capsys.readouterr().out)
    assert rc == 0 and report["reviewed"] == 1


def test_nonbool_manifest_label_passes_raw_into_confusion(tmp_path, monkeypatch, capsys):
    """row.label() returns the raw manifest value: a string label appears verbatim
    in the confusion key and never equals a bool, so accuracy drops to 0.0."""
    manifest = _manifest(tmp_path / "m.jsonl", [_row(0, 0.9, 0.6, has_bgm="yes")])
    sidecar = _sidecar(tmp_path / "s.jsonl", {_key(tmp_path, 0): {"has_bgm": True}})
    rc = _call(["--manifest", str(manifest), "--sidecar", str(sidecar)], monkeypatch)
    report = json.loads(capsys.readouterr().out)
    assert rc == 0
    assert report["fields"]["has_bgm"]["confusion"] == {"yes->True": 1}
    assert report["fields"]["has_bgm"]["heuristic_accuracy"] == 0.0


def test_audio_caption_edited_counts_row_missing_caption(tmp_path, monkeypatch, capsys):
    """A manifest row without audio_caption counts as edited when the sidecar has
    one (None != str); an identical caption does not count."""
    rows = [_row(0, 0.9, 0.6), _row(1, 0.9, 0.6)]
    del rows[1]["audio_caption"]
    manifest = _manifest(tmp_path / "m.jsonl", rows)
    sidecar = tmp_path / "s.jsonl"
    sidecar.write_text(
        json.dumps({"video": _key(tmp_path, 0),
                    "audio_caption": "Moderate ambient sound 0."}) + "\n"
        + json.dumps({"video": _key(tmp_path, 1), "audio_caption": "Anything."}) + "\n",
        encoding="utf-8")
    rc = _call(["--manifest", str(manifest), "--sidecar", str(sidecar)], monkeypatch)
    report = json.loads(capsys.readouterr().out)
    assert rc == 0
    assert report["reviewed"] == 2
    assert report["audio_caption_edited"] == 1


def test_overlap_suggestion_writes_no_thresholds_exit0(tmp_path, monkeypatch, capsys):
    """Classes not separable at the target precision -> status overlap -> no
    thresholds entry, no file, exit 0."""
    rows = [_row(i, 0.3, 0.2) for i in range(10)]
    manifest = _manifest(tmp_path / "m.jsonl", rows)
    entries = {_key(tmp_path, i): {"has_bgm": i % 2 == 0, "burned_subtitles": i % 2 == 0}
               for i in range(10)}
    sidecar = _sidecar(tmp_path / "s.jsonl", entries)
    thresholds = tmp_path / "t.json"
    rc = _call(["--manifest", str(manifest), "--sidecar", str(sidecar),
                "--write-thresholds", str(thresholds)], monkeypatch)
    report = json.loads(capsys.readouterr().out)
    assert rc == 0
    assert report["fields"]["has_bgm"]["suggestion"]["status"] == "overlap"
    assert report["thresholds"] == {}
    assert not thresholds.exists()


def test_min_per_class_inclusive_boundary_ok_vs_insufficient(
        tmp_path, monkeypatch, capsys):
    """Exactly 5 labels per class satisfies the default --min-per-class 5; four
    true labels report insufficient with the exact counts."""
    rows = [_row(i, 0.9 if i < 5 else 0.1, 0.6) for i in range(10)]
    manifest = _manifest(tmp_path / "m.jsonl", rows)
    five = _sidecar(tmp_path / "s5.jsonl",
                    {_key(tmp_path, i): {"has_bgm": i < 5} for i in range(10)})
    rc = _call(["--manifest", str(manifest), "--sidecar", str(five)], monkeypatch)
    report = json.loads(capsys.readouterr().out)
    assert rc == 0
    assert report["fields"]["has_bgm"]["suggestion"]["status"] == "ok"
    assert report["thresholds"] == {"audio": {"music_lo": 0.1, "music_hi": 0.9}}

    four = _sidecar(tmp_path / "s4.jsonl",
                    {_key(tmp_path, i): {"has_bgm": i < 4} for i in range(9)})
    rc = _call(["--manifest", str(manifest), "--sidecar", str(four)], monkeypatch)
    report = json.loads(capsys.readouterr().out)
    assert rc == 0
    assert report["fields"]["has_bgm"]["suggestion"] == {
        "status": "insufficient", "false_labels": 5, "true_labels": 4}
    assert report["thresholds"] == {}
