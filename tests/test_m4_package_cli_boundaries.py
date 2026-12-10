# SPDX-License-Identifier: Apache-2.0
"""Boundary pins for the M4 packager CLIs (package_hls.py / package_dash.py).

Covers the edges the happy-path suites (test_m4_hls.py / test_m4_dash.py)
leave unpinned: both argparse surfaces (required flags, invalid choices,
invalid int, extra positional), the exact two-line stdout shape with the
double-space separator, --json-out byte shape (indent-2 JSON ending in a
newline, exact key sets), the unhandled FileNotFoundError when --json-out
points into a missing parent dir (stdout already flushed, bundle complete),
the --hls-time 0 pass-through quirk vs the --hls-time -1 MuxError arm, and
package_dash's file-as-hls_dir guard pinned byte-exact. All CPU — real
ffmpeg/ffprobe like the base suites, no GPU, no network, no weights.
"""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

from theama.inference.hls import package_hls as package_hls_mod  # noqa: E402
import package_dash as package_dash_cli  # noqa: E402
import package_hls as package_hls_cli  # noqa: E402

FFMPEG = shutil.which("ffmpeg")
needs_ffmpeg = pytest.mark.skipif(
    FFMPEG is None or shutil.which("ffprobe") is None,
    reason="ffmpeg/ffprobe not installed",
)


def _make_clip(path: Path, width: int, height: int, seconds: float = 1.0) -> None:
    subprocess.run(
        [FFMPEG, "-y", "-v", "error",
         "-f", "lavfi", "-i", f"testsrc=size={width}x{height}:rate=24",
         "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=44100",
         "-t", str(seconds), "-c:v", "libx264", "-pix_fmt", "yuv420p",
         "-c:a", "aac", "-shortest", str(path)],
        check=True, capture_output=True, text=True,
    )


def _last_line(text: str) -> str:
    return text.strip().splitlines()[-1]


# ---------- package_hls argparse surface ----------
# argparse derives prog from sys.argv[0]; seed it to the script name so the
# error-line prefix is deterministic ("package_hls: error: ..."), matching
# the real invocation shape.

def _argv_main(monkeypatch, name: str, argv: list[str], capsys):
    monkeypatch.setattr(sys, "argv", [name, *argv])
    import package_hls as hls_mod
    import package_dash as dash_mod
    cli = {"package_hls": hls_mod, "package_dash": dash_mod}[name]
    with pytest.raises(SystemExit) as exc:
        cli.main()
    assert exc.value.code == 2
    return capsys.readouterr().err


def test_hls_argparse_requires_out_dir(monkeypatch, capsys):
    err = _argv_main(monkeypatch, "package_hls", ["in.mp4"], capsys)
    assert _last_line(err) == (
        "package_hls: error: the following arguments are required: --out-dir")


def test_hls_argparse_hdr_invalid_choice(monkeypatch, capsys):
    err = _argv_main(monkeypatch, "package_hls",
                     ["in.mp4", "--out-dir", "o", "--hdr", "bad"], capsys)
    assert _last_line(err) == (
        "package_hls: error: argument --hdr: invalid choice: 'bad' "
        "(choose from hdr10, hlg)")


def test_hls_argparse_hls_time_invalid_int(monkeypatch, capsys):
    err = _argv_main(monkeypatch, "package_hls",
                     ["in.mp4", "--out-dir", "o", "--hls-time", "abc"], capsys)
    assert _last_line(err) == (
        "package_hls: error: argument --hls-time: invalid int value: 'abc'")


def test_hls_argparse_requires_input(monkeypatch, capsys):
    err = _argv_main(monkeypatch, "package_hls", ["--out-dir", "o"], capsys)
    assert _last_line(err) == (
        "package_hls: error: the following arguments are required: input")


# ---------- package_dash argparse surface ----------

def test_dash_argparse_requires_hls_dir(monkeypatch, capsys):
    err = _argv_main(monkeypatch, "package_dash", [], capsys)
    assert _last_line(err) == (
        "package_dash: error: the following arguments are required: hls_dir")


def test_dash_argparse_extra_positional(tmp_path, monkeypatch, capsys):
    err = _argv_main(monkeypatch, "package_dash", [str(tmp_path), "extra"], capsys)
    assert _last_line(err) == (
        "package_dash: error: unrecognized arguments: extra")


# ---------- package_hls stdout / --json-out byte shape ----------

@needs_ffmpeg
def test_hls_stdout_exact_two_lines(tmp_path, capsys):
    src = tmp_path / "clip.mp4"
    _make_clip(src, 640, 360)
    out_dir = tmp_path / "b"
    rc = package_hls_cli.main([str(src), "--out-dir", str(out_dir)])
    assert rc == 0
    # two-space indent on the variant line, double space before "verified"
    assert capsys.readouterr().out == (
        "  360p: 640x360 h264 bw=1328000 segments=1\n"
        f"master: {out_dir}/master.m3u8  verified: True\n")


@needs_ffmpeg
def test_hls_json_out_bytes_end_newline(tmp_path, capsys):
    src = tmp_path / "clip.mp4"
    _make_clip(src, 640, 360)
    json_out = tmp_path / "summary.json"
    rc = package_hls_cli.main([str(src), "--out-dir", str(tmp_path / "b"),
                               "--json-out", str(json_out)])
    assert rc == 0
    raw = json_out.read_bytes()
    assert raw.endswith(b'\n')  # summary_json terminates with a newline
    assert raw[-36:] == b'640\n    }\n  ],\n  "verified": true\n}\n'
    parsed = json.loads(raw)
    assert sorted(parsed) == ["hdr", "hls_time", "input", "master", "source",
                              "variants", "verified"]
    assert parsed["verified"] is True
    # the JSON summary is NOT what stdout printed (different payload shapes)
    assert raw.decode("utf-8") != capsys.readouterr().out


@needs_ffmpeg
def test_hls_json_out_missing_parent_unhandled(tmp_path, capsys):
    src = tmp_path / "clip.mp4"
    _make_clip(src, 640, 360)
    out_dir = tmp_path / "b"
    missing = tmp_path / "no" / "dir" / "x.json"
    # packaging succeeds and BOTH stdout lines flush before write_text raises
    with pytest.raises(FileNotFoundError):
        package_hls_cli.main([str(src), "--out-dir", str(out_dir),
                              "--json-out", str(missing)])
    assert capsys.readouterr().out == (
        "  360p: 640x360 h264 bw=1328000 segments=1\n"
        f"master: {out_dir}/master.m3u8  verified: True\n")
    assert (out_dir / "master.m3u8").exists()  # bundle itself is complete
    assert not missing.exists()


# ---------- --hls-time edges ----------

@needs_ffmpeg
def test_hls_time_zero_pass_through_quirk(tmp_path, capsys):
    # hls_time is handed straight to ffmpeg: 0 is accepted and yields a
    # single-segment variant (observed quirk, pinned as-is)
    src = tmp_path / "clip.mp4"
    _make_clip(src, 640, 360)
    out_dir = tmp_path / "b"
    rc = package_hls_cli.main([str(src), "--out-dir", str(out_dir),
                               "--hls-time", "0"])
    assert rc == 0
    assert "segments=1\n" in capsys.readouterr().out


@needs_ffmpeg
def test_hls_time_negative_mux_error(tmp_path, capsys):
    src = tmp_path / "clip.mp4"
    _make_clip(src, 640, 360)
    rc = package_hls_cli.main([str(src), "--out-dir", str(tmp_path / "b"),
                               "--hls-time", "-1"])
    assert rc == 1
    err = capsys.readouterr().err
    # ffmpeg's own text carries a pointer address; pin only stable fragments
    assert err.startswith("error: ffmpeg failed for rung 360p (1): ")
    assert "for parameter 'hls_time' out of range" in err
    assert not (tmp_path / "b" / "master.m3u8").exists()


# ---------- package_dash stdout / --json-out byte shape ----------

def _bake_hls_bundle(tmp_path: Path) -> Path:
    src = tmp_path / "clip.mp4"
    _make_clip(src, 640, 360)
    out_dir = tmp_path / "hls"
    package_hls_mod(src, out_dir)  # module call keeps this test ffmpeg-only
    return out_dir


@needs_ffmpeg
def test_dash_stdout_exact_two_lines(tmp_path, capsys):
    out_dir = _bake_hls_bundle(tmp_path)
    rc = package_dash_cli.main([str(out_dir)])
    assert rc == 0
    assert capsys.readouterr().out == (
        "  360p: 640x360 h264 bw=1328000 segments=1\n"
        f"manifest: {out_dir}/manifest.mpd  verified: True\n")


@needs_ffmpeg
def test_dash_json_out_bytes_end_newline(tmp_path, capsys):
    out_dir = _bake_hls_bundle(tmp_path)
    json_out = tmp_path / "dash.json"
    rc = package_dash_cli.main([str(out_dir), "--json-out", str(json_out)])
    assert rc == 0
    raw = json_out.read_bytes()
    assert raw.endswith(b'\n')
    assert raw[-36:] == b'640\n    }\n  ],\n  "verified": true\n}\n'
    parsed = json.loads(raw)
    assert sorted(parsed) == ["duration", "hls_dir", "manifest",
                              "representations", "verified"]
    assert parsed["verified"] is True


@needs_ffmpeg
def test_dash_json_out_missing_parent_unhandled(tmp_path, capsys):
    out_dir = _bake_hls_bundle(tmp_path)
    missing = tmp_path / "no" / "dir" / "d.json"
    # stdout flushes the two lines before write_text raises (observed)
    with pytest.raises(FileNotFoundError):
        package_dash_cli.main([str(out_dir), "--json-out", str(missing)])
    assert capsys.readouterr().out == (
        "  360p: 640x360 h264 bw=1328000 segments=1\n"
        f"manifest: {out_dir}/manifest.mpd  verified: True\n")
    assert (out_dir / "manifest.mpd").exists()
    assert not missing.exists()


# ---------- package_dash input-type guard ----------

def test_dash_file_as_hls_dir_exact_message(tmp_path, capsys):
    # hls_dir pointing at a regular file hits the same master guard as an
    # empty dir; pin the full message byte-exact (em-dash included)
    f = tmp_path / "bundle.mp4"
    f.write_bytes(b"x")
    rc = package_dash_cli.main([str(f)])
    assert rc == 1
    assert capsys.readouterr().err == (
        f"error: {f}: master.m3u8 not found — run package_hls first\n")
