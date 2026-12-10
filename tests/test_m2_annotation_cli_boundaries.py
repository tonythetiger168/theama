# SPDX-License-Identifier: Apache-2.0
"""CPU boundary tests for the two annotation-review CLIs (P1b data engine).

``scripts/make_review_sheet.py`` and ``scripts/calibrate_annotations.py``
wrap ``theama.data.annotation_review``; the happy paths live in
tests/test_m2_annotation_review.py.  This file pins the boundary behaviour:

make_review_sheet:
  * empty / blank-lines-only manifest -> exit 1 with "manifest has no valid
    rows" on stderr and no JSON on stdout (blank-skip rule of the loader).
  * rows without an ``annotation`` key -> stderr warning but still exit 0
    with a parseable JSON summary.
  * summary JSON shape: exactly {rows, sampled, buckets, page}; bucket keys
    sorted; bucket counts sum to ``sampled``; page ends with review.html.
  * --n larger than the row count is capped at len(rows).
  * same seed twice produces byte-identical stdout.
  * a malformed (non-JSON) manifest row is observed to propagate
    json.JSONDecodeError — main() only guards FileNotFoundError (pinned as
    observed behaviour, not a bug report).
  * argparse rejects a missing --out with SystemExit code 2.

calibrate_annotations:
  * missing manifest -> exit 1 with the OSError text on stderr.
  * sidecar row without a ``video`` key -> exit 1 with
    "sidecar line 1: missing 'video' key" on stderr (ValueError caught by
    main, unlike the review-sheet loader above).
  * fewer labels than --min-per-class -> suggestion stays "insufficient",
    thresholds == {} -> no "written" key and no file even when
    --write-thresholds is given; exit 0 because rows were reviewed.
  * --min-per-class 2 pass-through flips the same dataset to "ok" and the
    thresholds file is actually written (lo/hi values pinned).

All CPU, in-process, synthetic rows only — no media decode, no network.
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


def _script(name: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _run(name: str, argv: list[str], monkeypatch) -> tuple[int, str, str]:
    monkeypatch.setattr(sys, "argv", [name, *argv])
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        rc = _script(name).main()
    return rc, out.getvalue(), err.getvalue()


def _annotated_row(i: int, music: float, text: float, *, with_annotation: bool = True) -> dict:
    row = {
        "video": f"media/v{i}.mp4", "audio": f"media/a{i}.wav",
        "caption": f"clip {i}", "source": f"pexels:{i}",
        "audio_caption": f"Moderate ambient sound {i}.",
        "has_bgm": True if music >= 0.55 else (False if music <= 0.25 else None),
        "music_only": False,
        "burned_subtitles": True if text >= 0.4 else (False if text <= 0.1 else None),
    }
    if with_annotation:
        row["annotation"] = {
            "has_bgm": {"source": "heuristic-v1", "score": {"music": music}},
            "burned_subtitles": {"source": "heuristic-v1", "score": {"text_frames": text}},
        }
    return row


def _manifest(tmp_path: Path, rows: list[dict], name: str = "annotated.jsonl") -> Path:
    path = tmp_path / name
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    return path


def _key(tmp_path: Path, i: int) -> str:
    return str((tmp_path / "media" / f"v{i}.mp4").resolve())


# ---- make_review_sheet boundaries ----------------------------------------------


def test_empty_manifest_exit_1(tmp_path, monkeypatch):
    manifest = tmp_path / "empty.jsonl"
    manifest.write_text("", encoding="utf-8")
    rc, out, err = _run("make_review_sheet",
                        ["--manifest", str(manifest), "--out", str(tmp_path / "rv")],
                        monkeypatch)
    assert rc == 1
    assert out == ""
    assert "manifest has no valid rows" in err


def test_blank_lines_only_manifest_exit_1(tmp_path, monkeypatch):
    manifest = tmp_path / "blank.jsonl"
    manifest.write_text("\n\n   \n", encoding="utf-8")
    rc, out, err = _run("make_review_sheet",
                        ["--manifest", str(manifest), "--out", str(tmp_path / "rv")],
                        monkeypatch)
    assert rc == 1
    assert out == ""
    assert "manifest has no valid rows" in err


def test_rows_without_annotation_warns_but_exit_0(tmp_path, monkeypatch):
    rows = [_annotated_row(i, 0.9 * (i % 2), 0.0, with_annotation=False) for i in range(3)]
    manifest = _manifest(tmp_path, rows)
    rc, out, err = _run("make_review_sheet",
                        ["--manifest", str(manifest), "--out", str(tmp_path / "rv")],
                        monkeypatch)
    assert rc == 0
    assert "warning: rows carry no 'annotation'" in err
    summary = json.loads(out)
    assert summary["rows"] == 3 and summary["sampled"] == 3


def test_summary_json_shape_sorted_buckets_page(tmp_path, monkeypatch):
    rows = [_annotated_row(i, 0.9 * (i % 2), 0.0) for i in range(6)]  # 3 True + 3 False bgm
    manifest = _manifest(tmp_path, rows)
    rc, out, err = _run("make_review_sheet",
                        ["--manifest", str(manifest), "--out", str(tmp_path / "rv")],
                        monkeypatch)
    assert rc == 0 and err == ""
    summary = json.loads(out)
    assert set(summary) == {"rows", "sampled", "buckets", "page"}
    keys = list(summary["buckets"])
    assert keys == sorted(keys)
    assert summary["buckets"] == {"has_bgm=False,subs=False": 3, "has_bgm=True,subs=False": 3}
    assert sum(summary["buckets"].values()) == summary["sampled"] == 6
    assert summary["page"].endswith("review.html")
    assert (tmp_path / "rv" / "review.html").is_file()


def test_n_capped_at_row_count(tmp_path, monkeypatch):
    rows = [_annotated_row(i, 0.9 * (i % 2), 0.0) for i in range(3)]
    manifest = _manifest(tmp_path, rows)
    rc, out, _ = _run("make_review_sheet",
                      ["--manifest", str(manifest), "--out", str(tmp_path / "rv"),
                       "--n", "50"], monkeypatch)
    assert rc == 0
    summary = json.loads(out)
    assert summary["rows"] == 3 and summary["sampled"] == 3


def test_same_seed_byte_identical_stdout(tmp_path, monkeypatch):
    rows = [_annotated_row(i, 0.9 * (i % 2), 0.0) for i in range(6)]
    manifest = _manifest(tmp_path, rows)
    argv = ["--manifest", str(manifest), "--out", str(tmp_path / "rv"),
            "--n", "4", "--seed", "1"]
    rc1, out1, _ = _run("make_review_sheet", argv, monkeypatch)
    rc2, out2, _ = _run("make_review_sheet", argv, monkeypatch)
    assert rc1 == rc2 == 0
    assert out1 == out2


def test_malformed_manifest_row_propagates_json_error(tmp_path, monkeypatch):
    """Observed: main() only guards FileNotFoundError, so a non-JSON row
    raises json.JSONDecodeError out of the CLI (pinned, not a bug report)."""
    manifest = tmp_path / "bad.jsonl"
    manifest.write_text("not json\n", encoding="utf-8")
    monkeypatch.setattr(sys, "argv", ["make_review_sheet", "--manifest", str(manifest),
                                      "--out", str(tmp_path / "rv")])
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        with pytest.raises(json.JSONDecodeError):
            _script("make_review_sheet").main()


def test_argparse_missing_out_exit_2(tmp_path, monkeypatch):
    manifest = _manifest(tmp_path, [_annotated_row(0, 0.9, 0.0)])
    monkeypatch.setattr(sys, "argv", ["make_review_sheet", "--manifest", str(manifest)])
    err = io.StringIO()
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(err):
        with pytest.raises(SystemExit) as excinfo:
            _script("make_review_sheet").main()
    assert excinfo.value.code == 2
    assert "--out" in err.getvalue()


# ---- calibrate_annotations boundaries ------------------------------------------


def _labeled_fixture(tmp_path: Path):
    """4 rows: music scores 0.0/0.1 labelled False, 0.8/0.9 labelled True."""
    scores = [0.0, 0.1, 0.8, 0.9]
    rows = [_annotated_row(i, s, 0.0) for i, s in enumerate(scores)]
    manifest = _manifest(tmp_path, rows)
    sidecar = tmp_path / "review.jsonl"
    sidecar.write_text(
        "".join(json.dumps({"video": _key(tmp_path, i), "has_bgm": s >= 0.4}) + "\n"
                for i, s in enumerate(scores)),
        encoding="utf-8")
    return manifest, sidecar


def test_missing_manifest_exit_1(tmp_path, monkeypatch):
    sidecar = tmp_path / "review.jsonl"
    sidecar.write_text(json.dumps({"video": "/x.mp4", "has_bgm": True}) + "\n", encoding="utf-8")
    rc, out, err = _run("calibrate_annotations",
                        ["--manifest", str(tmp_path / "nope.jsonl"),
                         "--sidecar", str(sidecar)], monkeypatch)
    assert rc == 1
    assert out == ""
    assert err.strip() != ""


def test_sidecar_missing_video_key_exit_1(tmp_path, monkeypatch):
    manifest = _manifest(tmp_path, [_annotated_row(0, 0.9, 0.0)])
    sidecar = tmp_path / "review.jsonl"
    sidecar.write_text(json.dumps({"has_bgm": True}) + "\n", encoding="utf-8")
    rc, out, err = _run("calibrate_annotations",
                        ["--manifest", str(manifest), "--sidecar", str(sidecar)], monkeypatch)
    assert rc == 1
    assert "sidecar line 1: missing 'video' key" in err


def test_insufficient_labels_no_thresholds_no_written_file(tmp_path, monkeypatch):
    manifest, sidecar = _labeled_fixture(tmp_path)
    target = tmp_path / "thresholds.json"
    rc, out, err = _run("calibrate_annotations",
                        ["--manifest", str(manifest), "--sidecar", str(sidecar),
                         "--write-thresholds", str(target)], monkeypatch)
    assert rc == 0  # rows were reviewed, just not enough labels per class
    report = json.loads(out)
    assert report["reviewed"] == 4
    assert report["fields"]["has_bgm"]["suggestion"]["status"] == "insufficient"
    assert report["thresholds"] == {}
    assert "written" not in report
    assert not target.exists()  # nothing written when thresholds is empty


def test_min_per_class_pass_through_writes_thresholds(tmp_path, monkeypatch):
    manifest, sidecar = _labeled_fixture(tmp_path)
    target = tmp_path / "thresholds.json"
    rc, out, err = _run("calibrate_annotations",
                        ["--manifest", str(manifest), "--sidecar", str(sidecar),
                         "--write-thresholds", str(target),
                         "--min-per-class", "2"], monkeypatch)
    assert rc == 0
    report = json.loads(out)
    assert report["thresholds"] == {"audio": {"music_lo": 0.1, "music_hi": 0.8}}
    assert report["written"] == str(target)
    on_disk = json.loads(target.read_text(encoding="utf-8"))
    assert on_disk == report["thresholds"]
