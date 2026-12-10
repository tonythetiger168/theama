# SPDX-License-Identifier: Apache-2.0
"""Boundary pins for scripts/build_av_manifest.py (P1b data-engine builder).

The base suite (test_m2_build_av_manifest.py) covers the happy path,
sidecar override, unpaired/captionless skips (substring reasons), missing
source, forbidden-source abort, extension priority, bad-JSON sidecar, the
main() round trip, overwrite refusal/--force, and ffprobe absence. This
file pins the boundary behaviour the base suite leaves unpinned — exact
skip-reason strings, sidecar type confusion, caption/source whitespace
semantics, red-line needle precision, _probe_media degenerate inputs, and
CLI-level shapes (argparse, relpath, summary, stderr skip lines).

All values were probed against the real module + real CLI before writing
(先實測後落稿). Pure CPU: no GPU, no network, no real weights; ffprobe is
monkeypatched or neutralized with --no-probe for determinism.
"""

import importlib.util
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

_spec = importlib.util.spec_from_file_location(
    "build_av_manifest", ROOT / "scripts" / "build_av_manifest.py"
)
bam = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(bam)


def _stage(root: Path, stem: str, *, video=True, audio=True, caption=True):
    if video:
        (root / f"{stem}.mp4").write_bytes(b"\x00" * 16)
    if audio:
        (root / f"{stem}.wav").write_bytes(b"\x00" * 16)
    if caption:
        (root / f"{stem}.txt").write_text(f"caption for {stem}", encoding="utf-8")


def _run_main(argv, monkeypatch):
    monkeypatch.setattr(sys, "argv", ["build_av_manifest.py", *argv])
    return bam.main()


# ---------------------------------------------------------------- module layer


def test_uppercase_ext_recognized_and_name_tiebreak(tmp_path):
    """Uppercase media exts count; same-priority clash breaks on filename."""
    (tmp_path / "clip.mp4").write_bytes(b"1")
    (tmp_path / "clip.MP4").write_bytes(b"2")
    (tmp_path / "clip.wav").write_bytes(b"1")
    (tmp_path / "clip.WAV").write_bytes(b"2")
    (tmp_path / "clip.txt").write_text("c", encoding="utf-8")
    rows, skips = bam.build_rows(tmp_path, default_source="pexels", probe=False)
    assert skips == []
    # ASCII uppercase sorts first -> the .MP4/.WAV variants win the tie.
    assert rows[0]["video"] == "clip.MP4"
    assert rows[0]["audio"] == "clip.WAV"


@pytest.mark.parametrize("payload", ["[1,2]", '"hello"', "42"])
def test_sidecar_non_dict_exact_reason(tmp_path, payload):
    """Non-object sidecar JSON skips with the exact reason string."""
    _stage(tmp_path, "clip")
    (tmp_path / "clip.json").write_text(payload, encoding="utf-8")
    rows, skips = bam.build_rows(tmp_path, default_source="pexels", probe=False)
    assert rows == []
    assert skips == [
        {"stem": "clip", "reason": "sidecar clip.json must be a JSON object"}
    ]


def test_sidecar_caption_non_string_skipped_exact(tmp_path):
    _stage(tmp_path, "clip", caption=False)
    (tmp_path / "clip.json").write_text(json.dumps({"caption": 123}),
                                        encoding="utf-8")
    rows, skips = bam.build_rows(tmp_path, default_source="pexels", probe=False)
    assert rows == []
    assert skips == [
        {"stem": "clip", "reason": "no caption (.txt or sidecar)"}
    ]


def test_whitespace_sidecar_caption_blocks_txt_fallback(tmp_path):
    """A whitespace sidecar caption is not None, so the .txt fallback never
    runs and the row is skipped even though a valid .txt exists."""
    _stage(tmp_path, "clip")
    (tmp_path / "clip.json").write_text(json.dumps({"caption": "   "}),
                                        encoding="utf-8")
    rows, skips = bam.build_rows(tmp_path, default_source="pexels", probe=False)
    assert rows == []
    assert skips == [
        {"stem": "clip", "reason": "no caption (.txt or sidecar)"}
    ]


def test_null_sidecar_caption_falls_back_to_txt(tmp_path):
    """Explicit JSON null caption *is* None -> .txt fallback engages."""
    _stage(tmp_path, "clip")
    (tmp_path / "clip.json").write_text(json.dumps({"caption": None}),
                                        encoding="utf-8")
    rows, skips = bam.build_rows(tmp_path, default_source="pexels", probe=False)
    assert skips == []
    assert rows[0]["caption"] == "caption for clip"


def test_bad_sidecar_source_kills_row_despite_default(tmp_path):
    """Non-string or whitespace sidecar source overrides --source and skips."""
    for payload in ({"source": 123}, {"source": "  "}):
        for child in tmp_path.iterdir():
            if child.is_file():
                child.unlink()
        _stage(tmp_path, "clip")
        (tmp_path / "clip.json").write_text(json.dumps(payload),
                                            encoding="utf-8")
        rows, skips = bam.build_rows(tmp_path, default_source="pexels",
                                     probe=False)
        assert rows == []
        assert skips == [
            {"stem": "clip", "reason": "no source (pass --source or sidecar)"}
        ]


def test_source_and_caption_stripped(tmp_path):
    _stage(tmp_path, "clip", caption=False)
    (tmp_path / "clip.txt").write_text("  hello world\n", encoding="utf-8")
    (tmp_path / "clip.json").write_text(json.dumps({"source": " pexels "}),
                                        encoding="utf-8")
    rows, skips = bam.build_rows(tmp_path, default_source=None, probe=False)
    assert skips == []
    assert rows[0]["caption"] == "hello world"
    assert rows[0]["source"] == "pexels"


def test_exact_skip_reason_strings_all_four(tmp_path):
    """Base pins substrings; pin the four exact reason strings."""
    _stage(tmp_path, "s1", audio=False)
    _stage(tmp_path, "s2", video=False)
    _stage(tmp_path, "s3", caption=False)
    _stage(tmp_path, "s4")  # no --source and no sidecar
    rows, skips = bam.build_rows(tmp_path, default_source=None, probe=False)
    assert rows == []
    assert skips == [
        {"stem": "s1", "reason": "video without audio"},
        {"stem": "s2", "reason": "audio without video"},
        {"stem": "s3", "reason": "no caption (.txt or sidecar)"},
        {"stem": "s4", "reason": "no source (pass --source or sidecar)"},
    ]


def test_skips_ordered_by_stem_across_categories(tmp_path):
    _stage(tmp_path, "b_no_video", video=False)
    _stage(tmp_path, "a_no_audio", audio=False)
    _stage(tmp_path, "d_ok")
    _stage(tmp_path, "c_no_caption", caption=False)
    rows, skips = bam.build_rows(tmp_path, default_source="pexels", probe=False)
    assert [r["video"] for r in rows] == ["d_ok.mp4"]
    assert [s["stem"] for s in skips] == ["a_no_audio", "b_no_video",
                                          "c_no_caption"]


def test_non_media_roots_yield_nothing(tmp_path):
    # empty root
    assert bam.build_rows(tmp_path, default_source="pexels", probe=False) == ([], [])
    # subdirectories named like media are not files -> ignored
    (tmp_path / "clip.mp4").mkdir()
    (tmp_path / "clip.wav").mkdir()
    assert bam.build_rows(tmp_path, default_source="pexels", probe=False) == ([], [])
    # lone sidecar/caption/unknown-ext files never register a stem
    (tmp_path / "clip.txt").write_text("c", encoding="utf-8")
    (tmp_path / "clip.json").write_text("{}", encoding="utf-8")
    (tmp_path / "random.xyz").write_text("x", encoding="utf-8")
    assert bam.build_rows(tmp_path, default_source="pexels", probe=False) == ([], [])


def test_stem_case_sensitive_ordering(tmp_path):
    _stage(tmp_path, "b")
    _stage(tmp_path, "A")
    _stage(tmp_path, "a")
    rows, _ = bam.build_rows(tmp_path, default_source="pexels", probe=False)
    assert [r["video"] for r in rows] == ["A.mp4", "a.mp4", "b.mp4"]


def test_redline_precision_pins(tmp_path):
    """The h3- needle needs the dash; lightricks needle fires; case-folded."""
    ok_dir = tmp_path / "ok"
    ok_dir.mkdir()
    _stage(ok_dir, "clip")
    rows, _ = bam.build_rows(ok_dir, default_source="h30cam", probe=False)
    assert [r["source"] for r in rows] == ["h30cam"]  # no dash -> allowed
    for bad in ("my-h3-run", "lightricks-x", "H3-", "qh3-q"):
        bad_dir = tmp_path / f"bad_{bad.replace('-', '_')}"
        bad_dir.mkdir()
        _stage(bad_dir, "clip")
        with pytest.raises(ValueError) as excinfo:
            bam.build_rows(bad_dir, default_source=bad, probe=False)
        assert str(excinfo.value) == (
            f"forbidden training source (license red line): {bad}"
        )


def test_forbidden_row_aborts_whole_build(tmp_path):
    """A forbidden later stem raises; earlier good rows are not returned."""
    _stage(tmp_path, "a_good")
    _stage(tmp_path, "z_bad")
    (tmp_path / "z_bad.json").write_text(json.dumps({"source": "minimax-x"}),
                                         encoding="utf-8")
    with pytest.raises(ValueError, match="forbidden training source"):
        bam.build_rows(tmp_path, default_source="pexels", probe=False)


def test_row_keys_exact_extra_sidecar_keys_ignored(tmp_path):
    _stage(tmp_path, "clip")
    (tmp_path / "clip.json").write_text(
        json.dumps({"license_note": "x", "owner": "y"}), encoding="utf-8"
    )
    rows, _ = bam.build_rows(tmp_path, default_source="pexels", probe=False)
    assert rows == [
        {"video": "clip.mp4", "audio": "clip.wav",
         "caption": "caption for clip", "source": "pexels"}
    ]


class _FakeCompleted:
    def __init__(self, stdout):
        self.stdout = stdout


def _fake_ffprobe(monkeypatch, payload: str):
    monkeypatch.setattr(bam.shutil, "which", lambda _: "/usr/bin/ffprobe")
    monkeypatch.setattr(
        bam.subprocess, "run", lambda *a, **k: _FakeCompleted(payload)
    )


def test_probe_media_full_metadata(monkeypatch, tmp_path):
    _fake_ffprobe(monkeypatch, json.dumps({
        "streams": [{"width": 1920, "height": 1080,
                     "avg_frame_rate": "30000/1001"}],
        "format": {"duration": "5.12345"},
    }))
    assert bam._probe_media(tmp_path / "x.mp4") == {
        "width": 1920, "height": 1080, "fps": 29.97, "duration_s": 5.123,
    }


def test_probe_media_degenerate_inputs(monkeypatch, tmp_path):
    # "0/0" rate drops fps but keeps dimensions
    _fake_ffprobe(monkeypatch, json.dumps({
        "streams": [{"width": 640, "height": 360, "avg_frame_rate": "0/0"}],
        "format": {},
    }))
    assert bam._probe_media(tmp_path / "x.mp4") == {"width": 640, "height": 360}
    # empty payload / bad JSON -> {}
    _fake_ffprobe(monkeypatch, "{}")
    assert bam._probe_media(tmp_path / "x.mp4") == {}
    _fake_ffprobe(monkeypatch, "not json{")
    assert bam._probe_media(tmp_path / "x.mp4") == {}
    # unparseable duration drops duration_s but keeps fps
    _fake_ffprobe(monkeypatch, json.dumps({
        "streams": [{"avg_frame_rate": "24/1"}], "format": {"duration": "abc"},
    }))
    assert bam._probe_media(tmp_path / "x.mp4") == {"fps": 24.0}
    # rate without "/" drops fps but keeps dimensions (ValueError caught late)
    _fake_ffprobe(monkeypatch, json.dumps({
        "streams": [{"width": "800", "height": "600", "avg_frame_rate": "24"}],
        "format": {},
    }))
    assert bam._probe_media(tmp_path / "x.mp4") == {"width": 800, "height": 600}


# ---------------------------------------------------------------- CLI layer


def test_argparse_missing_required_exit_2(tmp_path, monkeypatch, capsys):
    with pytest.raises(SystemExit) as excinfo:
        _run_main([], monkeypatch)
    assert excinfo.value.code == 2
    assert "required: --root, --output" in capsys.readouterr().err
    with pytest.raises(SystemExit) as excinfo:
        _run_main(["--root", str(tmp_path)], monkeypatch)
    assert excinfo.value.code == 2
    assert "required: --output" in capsys.readouterr().err
    with pytest.raises(SystemExit) as excinfo:
        _run_main(["--output", str(tmp_path / "m.jsonl")], monkeypatch)
    assert excinfo.value.code == 2
    assert "required: --root" in capsys.readouterr().err


def test_root_is_file_exit_1(tmp_path, monkeypatch, capsys):
    f = tmp_path / "afile"
    f.write_text("x", encoding="utf-8")
    rc = _run_main(["--root", str(f), "--output", str(tmp_path / "m.jsonl"),
                    "--no-probe"], monkeypatch)
    assert rc == 1
    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err == f"root not found: {f}\n"


def test_empty_root_cli_exit_0_empty_manifest(tmp_path, monkeypatch, capsys):
    staged = tmp_path / "empty"
    staged.mkdir()
    out = tmp_path / "e.jsonl"
    rc = _run_main(["--root", str(staged), "--output", str(out), "--no-probe"],
                   monkeypatch)
    assert rc == 0
    assert out.exists()
    assert out.read_bytes() == b""
    summary = json.loads(capsys.readouterr().out)
    assert summary == {"rows": 0, "skipped": 0, "output": str(out),
                       "sources": [], "probed": False}


def test_nested_output_parent_created(tmp_path, monkeypatch):
    staged = tmp_path / "staged"
    staged.mkdir()
    _stage(staged, "clip")
    out = tmp_path / "n1" / "n2" / "m.jsonl"
    rc = _run_main(["--root", str(staged), "--source", "pexels",
                    "--output", str(out), "--no-probe"], monkeypatch)
    assert rc == 0
    assert out.is_file()


def test_relpath_sibling_dir_exact(tmp_path, monkeypatch):
    staged = tmp_path / "st4"
    staged.mkdir()
    _stage(staged, "clip")
    out = tmp_path / "outdir" / "m.jsonl"
    rc = _run_main(["--root", str(staged), "--source", "pexels",
                    "--output", str(out), "--no-probe"], monkeypatch)
    assert rc == 0
    assert out.read_text(encoding="utf-8") == (
        '{"video": "../st4/clip.mp4", "audio": "../st4/clip.wav", '
        '"caption": "caption for clip", "source": "pexels"}\n'
    )


def test_manifest_line_exact_unicode_raw(tmp_path, monkeypatch):
    staged = tmp_path / "st6"
    staged.mkdir()
    _stage(staged, "clip", caption=False)
    (staged / "clip.txt").write_text("中文 caption 測試", encoding="utf-8")
    out = tmp_path / "m6.jsonl"
    rc = _run_main(["--root", str(staged), "--source", "pexels",
                    "--output", str(out), "--no-probe"], monkeypatch)
    assert rc == 0
    # ensure_ascii=False: the caption is written raw, not \u-escaped.
    assert out.read_text(encoding="utf-8") == (
        '{"video": "st6/clip.mp4", "audio": "st6/clip.wav", '
        '"caption": "中文 caption 測試", "source": "pexels"}\n'
    )


def test_summary_shape_and_skips_stderr_exact(tmp_path, monkeypatch, capsys):
    staged = tmp_path / "st7"
    staged.mkdir()
    _stage(staged, "好clip", audio=False)
    _stage(staged, "ok")
    out = tmp_path / "m7.jsonl"
    rc = _run_main(["--root", str(staged), "--source", "pexels",
                    "--output", str(out), "--no-probe"], monkeypatch)
    assert rc == 0
    captured = capsys.readouterr()
    assert json.loads(captured.out) == {
        "rows": 1, "skipped": 1, "output": str(out),
        "sources": ["pexels"], "probed": False,
    }
    # skip lines go to stderr as raw-unicode JSON, one per line
    assert captured.err == (
        '{"stem": "好clip", "reason": "video without audio"}\n'
    )


def test_probed_true_when_ffprobe_present(tmp_path, monkeypatch, capsys):
    """probed reflects which('ffprobe') only; garbage media yields no keys."""
    monkeypatch.setattr(bam.shutil, "which", lambda _: "/usr/bin/ffprobe")
    staged = tmp_path / "st9"
    staged.mkdir()
    _stage(staged, "clip")
    out = tmp_path / "m9.jsonl"
    rc = _run_main(["--root", str(staged), "--source", "pexels",
                    "--output", str(out)], monkeypatch)
    assert rc == 0
    summary = json.loads(capsys.readouterr().out)
    assert summary["probed"] is True
    record = json.loads(out.read_text(encoding="utf-8").splitlines()[0])
    assert record == {
        "video": "st9/clip.mp4", "audio": "st9/clip.wav",
        "caption": "caption for clip", "source": "pexels",
    }


def test_forbidden_after_good_row_cli_no_output(tmp_path, monkeypatch, capsys):
    staged = tmp_path / "st10"
    staged.mkdir()
    _stage(staged, "a_good")
    _stage(staged, "z_bad")
    (staged / "z_bad.json").write_text(json.dumps({"source": "ltx-x"}),
                                       encoding="utf-8")
    out = tmp_path / "m10.jsonl"
    rc = _run_main(["--root", str(staged), "--source", "pexels",
                    "--output", str(out), "--no-probe"], monkeypatch)
    assert rc == 1
    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err == (
        "FATAL: forbidden training source (license red line): ltx-x\n"
    )
    assert not out.exists()
