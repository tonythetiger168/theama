# SPDX-License-Identifier: Apache-2.0
"""Boundary pins for the ``make_review_sheet.py`` CLI (M2 annotation loop).

Base suite ``test_m2_annotation_review.py`` covers the happy paths
(stratified sampling, safe page embedding, one CLI success + missing-file
exit 1) and the module-level API. This file pins the CLI boundary layer of
``scripts/make_review_sheet.py`` only — argparse failures, manifest file
failure shapes, the no-annotation warning gate, ``--n``/``--seed`` edges and
``--out`` quirks.

Every expected value below was measured against the real script + real
``theama.data.annotation_review`` module first (probe-driven), then pinned
byte-exact. CPU only: no GPU, no network, no model weights.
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


def _script(argv0: str):
    spec = importlib.util.spec_from_file_location(argv0, ROOT / "scripts" / "make_review_sheet.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _run(argv: list[str], monkeypatch, argv0: str = "make_review_sheet"):
    """Run main(); return (rc_or_exit_code, stdout, stderr)."""
    monkeypatch.setattr(sys, "argv", [argv0, *argv])
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        try:
            rc = _script(argv0).main()
        except SystemExit as exc:  # argparse exit path
            rc = exc.code
    return rc, out.getvalue(), err.getvalue()


def _raises(argv: list[str], monkeypatch):
    """Run main() expecting an uncaught exception; return (exc, stdout, stderr)."""
    monkeypatch.setattr(sys, "argv", ["make_review_sheet", *argv])
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        try:
            _script("make_review_sheet").main()
        except SystemExit:
            raise AssertionError("expected an exception, got SystemExit")
        except BaseException as exc:  # noqa: BLE001 - probe harness
            return exc, out.getvalue(), err.getvalue()
    raise AssertionError("expected an exception, got clean return")


def _row(i: int, music: float, text: float, *, annotation=True) -> dict:
    has_bgm = True if music >= 0.55 else (False if music <= 0.25 else None)
    subs = True if text >= 0.4 else (False if text <= 0.1 else None)
    row = {
        "video": f"media/v{i}.mp4", "audio": f"media/a{i}.wav",
        "caption": f"clip {i}",
        "has_bgm": has_bgm, "music_only": False, "burned_subtitles": subs,
    }
    if annotation:
        row["annotation"] = {
            "has_bgm": {"source": "heuristic-v1", "score": {"music": music}},
            "burned_subtitles": {"source": "heuristic-v1", "score": {"text_frames": text}},
        }
    return row


def _manifest(path: Path, rows: list[dict]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    return path


def _six(tmp_path: Path) -> Path:
    return _manifest(tmp_path / "annotated.jsonl", [_row(i, 0.9 * (i % 2), 0.0) for i in range(6)])


_USAGE = ("usage: make_review_sheet [-h] --manifest MANIFEST --out OUT [--n N]\n"
          "                         [--seed SEED]\n")


# ---- argparse layer ---------------------------------------------------------------


def test_no_args_double_missing_exact(monkeypatch):
    rc, out, err = _run([], monkeypatch)
    assert rc == 2 and out == ""
    assert err == _USAGE + ("make_review_sheet: error: the following arguments are required: "
                            "--manifest, --out\n")


def test_missing_out_single_flag_exact(monkeypatch, tmp_path):
    rc, out, err = _run(["--manifest", str(_six(tmp_path))], monkeypatch)
    assert rc == 2 and out == ""
    assert err == _USAGE + "make_review_sheet: error: the following arguments are required: --out\n"


def test_missing_manifest_single_flag_exact(monkeypatch, tmp_path):
    rc, out, err = _run(["--out", str(tmp_path / "o")], monkeypatch)
    assert rc == 2 and out == ""
    assert err == _USAGE + ("make_review_sheet: error: the following arguments are required: "
                            "--manifest\n")


def test_n_invalid_int_exact(monkeypatch, tmp_path):
    rc, out, err = _run(["--manifest", str(_six(tmp_path)), "--out", str(tmp_path / "o"),
                         "--n", "abc"], monkeypatch)
    assert rc == 2 and out == ""
    assert err == _USAGE + "make_review_sheet: error: argument --n: invalid int value: 'abc'\n"


def test_seed_invalid_int_exact(monkeypatch, tmp_path):
    rc, out, err = _run(["--manifest", str(_six(tmp_path)), "--out", str(tmp_path / "o"),
                         "--seed", "1.5"], monkeypatch)
    assert rc == 2 and out == ""
    assert err == _USAGE + "make_review_sheet: error: argument --seed: invalid int value: '1.5'\n"


def test_unknown_flag_exact(monkeypatch, tmp_path):
    rc, out, err = _run(["--manifest", str(_six(tmp_path)), "--out", str(tmp_path / "o"),
                         "--bogus"], monkeypatch)
    assert rc == 2 and out == ""
    assert err == _USAGE + "make_review_sheet: error: unrecognized arguments: --bogus\n"


def test_prog_name_from_argv0(monkeypatch):
    rc, out, err = _run([], monkeypatch, argv0="__main__.py")
    assert rc == 2 and out == ""
    assert err == ("usage: __main__.py [-h] --manifest MANIFEST --out OUT [--n N] [--seed SEED]\n"
                   "__main__.py: error: the following arguments are required: --manifest, --out\n")


# ---- manifest file failure shapes ---------------------------------------------------


def test_empty_manifest_exact(monkeypatch, tmp_path):
    path = tmp_path / "empty.jsonl"
    path.write_text("")
    rc, out, err = _run(["--manifest", str(path), "--out", str(tmp_path / "o")], monkeypatch)
    assert rc == 1 and out == "" and err == "manifest has no valid rows\n"


def test_whitespace_only_manifest_same_shape(monkeypatch, tmp_path):
    path = tmp_path / "ws.jsonl"
    path.write_text("   \n\n  \n")
    rc, out, err = _run(["--manifest", str(path), "--out", str(tmp_path / "o")], monkeypatch)
    assert rc == 1 and out == "" and err == "manifest has no valid rows\n"


def test_bad_json_line_passthrough(monkeypatch, tmp_path):
    path = tmp_path / "bad.jsonl"
    path.write_text('{"video": "a.mp4"\n')
    exc, out, err = _raises(["--manifest", str(path), "--out", str(tmp_path / "o")], monkeypatch)
    assert isinstance(exc, json.JSONDecodeError)
    assert str(exc) == "Expecting ',' delimiter: line 2 column 1 (char 18)"
    assert out == "" and err == ""


def test_missing_video_key_keyerror_passthrough(monkeypatch, tmp_path):
    path = _manifest(tmp_path / "novid.jsonl", [{"caption": "x"}])
    exc, out, err = _raises(["--manifest", str(path), "--out", str(tmp_path / "o")], monkeypatch)
    assert isinstance(exc, KeyError) and exc.args == ("video",)
    assert out == "" and err == ""


def test_manifest_is_directory_not_caught(monkeypatch, tmp_path):
    """The CLI only catches FileNotFoundError; IsADirectoryError propagates."""
    exc, out, err = _raises(["--manifest", str(tmp_path), "--out", str(tmp_path / "o")],
                            monkeypatch)
    assert isinstance(exc, IsADirectoryError) and exc.errno == 21
    assert out == "" and err == ""


def test_missing_manifest_file_exact(monkeypatch, tmp_path):
    missing = tmp_path / "nope.jsonl"
    rc, out, err = _run(["--manifest", str(missing), "--out", str(tmp_path / "o")], monkeypatch)
    assert rc == 1 and out == ""
    assert err == f"[Errno 2] No such file or directory: '{missing}'\n"


# ---- no-annotation warning gate -----------------------------------------------------


def test_no_annotation_warns_but_succeeds(monkeypatch, tmp_path):
    manifest = _manifest(tmp_path / "m.jsonl", [_row(0, 0.9, 0.0, annotation=False),
                                                _row(1, 0.0, 0.0, annotation=False)])
    rc, out, err = _run(["--manifest", str(manifest), "--out", str(tmp_path / "o"), "--n", "2"],
                        monkeypatch)
    assert rc == 0 and json.loads(out)["rows"] == 2
    assert err == ("warning: rows carry no 'annotation' — run annotate_av_manifest.py first "
                   "so calibration has detector scores\n")


def test_annotation_null_counts_as_missing(monkeypatch, tmp_path):
    row = _row(0, 0.9, 0.0)
    row["annotation"] = None
    manifest = _manifest(tmp_path / "m.jsonl", [row])
    rc, out, err = _run(["--manifest", str(manifest), "--out", str(tmp_path / "o")], monkeypatch)
    assert rc == 0
    assert err.startswith("warning: rows carry no 'annotation'")


def test_mixed_annotation_no_warning(monkeypatch, tmp_path):
    manifest = _manifest(tmp_path / "m.jsonl", [_row(0, 0.9, 0.0),
                                                _row(1, 0.0, 0.0, annotation=False)])
    rc, out, err = _run(["--manifest", str(manifest), "--out", str(tmp_path / "o")], monkeypatch)
    assert rc == 0 and err == ""


# ---- --n / --seed edges --------------------------------------------------------------


def test_n_zero_valueerror_passthrough(monkeypatch, tmp_path):
    exc, out, err = _raises(["--manifest", str(_six(tmp_path)), "--out", str(tmp_path / "o"),
                             "--n", "0"], monkeypatch)
    assert isinstance(exc, ValueError) and str(exc) == "sample size must be positive, got 0"
    assert out == "" and err == ""


def test_n_negative_valueerror_passthrough(monkeypatch, tmp_path):
    exc, out, err = _raises(["--manifest", str(_six(tmp_path)), "--out", str(tmp_path / "o"),
                             "--n", "-3"], monkeypatch)
    assert isinstance(exc, ValueError) and str(exc) == "sample size must be positive, got -3"
    assert out == "" and err == ""


def test_n_larger_than_rows_takes_all(monkeypatch, tmp_path):
    rc, out, err = _run(["--manifest", str(_six(tmp_path)), "--out", str(tmp_path / "o"),
                         "--n", "100"], monkeypatch)
    assert rc == 0 and err == ""
    assert json.loads(out) == {"rows": 6, "sampled": 6,
                               "buckets": {"has_bgm=False,subs=False": 3,
                                           "has_bgm=True,subs=False": 3},
                               "page": str(tmp_path / "o" / "review.html")}


def test_n_equal_rows_takes_all(monkeypatch, tmp_path):
    rc, out, err = _run(["--manifest", str(_six(tmp_path)), "--out", str(tmp_path / "o"),
                         "--n", "6"], monkeypatch)
    assert rc == 0 and json.loads(out)["sampled"] == 6 and err == ""


def test_rerun_byte_identical(monkeypatch, tmp_path):
    manifest = _six(tmp_path)
    argv = ["--manifest", str(manifest), "--out", str(tmp_path / "o"), "--n", "4", "--seed", "7"]
    first = _run(argv, monkeypatch)
    second = _run(argv, monkeypatch)
    assert first == second and first[0] == 0


def test_n_one_picks_single_bucket(monkeypatch, tmp_path):
    manifest = _manifest(tmp_path / "m.jsonl", [_row(0, 0.9, 0.0), _row(1, 0.0, 0.9),
                                                _row(2, 0.0, 0.0)])
    rc, out, err = _run(["--manifest", str(manifest), "--out", str(tmp_path / "o"), "--n", "1"],
                        monkeypatch)
    assert rc == 0 and err == ""
    payload = json.loads(out)
    assert payload["sampled"] == 1 and payload["buckets"] == {"has_bgm=False,subs=False": 1}


def test_seed_negative_accepted(monkeypatch, tmp_path):
    rc, out, err = _run(["--manifest", str(_six(tmp_path)), "--out", str(tmp_path / "o"),
                         "--n", "2", "--seed", "-1"], monkeypatch)
    assert rc == 0 and err == "" and json.loads(out)["sampled"] == 2


# ---- stdout / --out layer ------------------------------------------------------------


def test_stdout_exact_json_shape(monkeypatch, tmp_path):
    out_dir = tmp_path / "rv"
    rc, out, err = _run(["--manifest", str(_six(tmp_path)), "--out", str(out_dir), "--n", "4"],
                        monkeypatch)
    assert rc == 0 and err == ""
    assert out == ('{\n  "rows": 6,\n  "sampled": 4,\n  "buckets": {\n'
                   '    "has_bgm=False,subs=False": 2,\n'
                   '    "has_bgm=True,subs=False": 2\n  },\n'
                   f'  "page": "{out_dir / "review.html"}"\n}}\n')
    assert (out_dir / "review.html").is_file()


def test_bucket_key_renders_none(monkeypatch, tmp_path):
    manifest = _manifest(tmp_path / "m.jsonl", [_row(0, 0.4, 0.0), _row(1, 0.9, 0.0)])
    rc, out, err = _run(["--manifest", str(manifest), "--out", str(tmp_path / "o"), "--n", "2"],
                        monkeypatch)
    assert rc == 0 and err == ""
    assert json.loads(out)["buckets"] == {"has_bgm=None,subs=False": 1,
                                          "has_bgm=True,subs=False": 1}


def test_out_existing_file_fileexists_passthrough(monkeypatch, tmp_path):
    target = tmp_path / "afile"
    target.write_text("x")
    exc, out, err = _raises(["--manifest", str(_six(tmp_path)), "--out", str(target), "--n", "2"],
                            monkeypatch)
    assert isinstance(exc, FileExistsError) and exc.errno == 17
    assert out == "" and err == ""


def test_out_nested_missing_parents_created(monkeypatch, tmp_path):
    out_dir = tmp_path / "deep" / "a" / "b"
    rc, out, err = _run(["--manifest", str(_six(tmp_path)), "--out", str(out_dir), "--n", "2"],
                        monkeypatch)
    assert rc == 0 and err == ""
    assert json.loads(out)["page"] == str(out_dir / "review.html")
    assert (out_dir / "review.html").is_file()


def test_out_empty_string_writes_into_cwd_quirk(monkeypatch, tmp_path):
    """--out "" -> Path("") -> cwd: page reported as bare "review.html" (quirk)."""
    monkeypatch.chdir(tmp_path)
    rc, out, err = _run(["--manifest", str(_six(tmp_path)), "--out", "", "--n", "2"], monkeypatch)
    assert rc == 0 and err == ""
    assert json.loads(out)["page"] == "review.html"
    assert (tmp_path / "review.html").is_file()
    assert (tmp_path / "review_items.json").is_file()


def test_review_items_json_shape(monkeypatch, tmp_path):
    out_dir = tmp_path / "rv"
    rc, _, _ = _run(["--manifest", str(_six(tmp_path)), "--out", str(out_dir), "--n", "4",
                     "--seed", "7"], monkeypatch)
    assert rc == 0
    items = json.loads((out_dir / "review_items.json").read_text(encoding="utf-8"))
    assert len(items) == 4
    assert sorted(items[0]) == ["audio_caption", "suggested", "video_key", "video_src"]
    assert items[0]["video_src"] == "../media/v0.mp4"
    assert items[0]["suggested"] == {"has_bgm": False, "music_only": False,
                                     "burned_subtitles": False}
    # media paths stay relative to --out; absolute video_key is kept for the sidecar
    assert items[0]["video_key"] == str((tmp_path / "media" / "v0.mp4").resolve())
