# SPDX-License-Identifier: Apache-2.0
"""Second-layer edge pins for theama.inference.mux.

The first boundary file pins the public happy-path contract (validation
order, exact base commands, roundtrip-shaped probe parsing).  These tests
pin the remaining implementation edges that callers can observe without
running ffmpeg: module face, signature stringification, truthiness quirks,
non-standard argument types, frame-glob boundaries, subprocess call shape,
and malformed ffprobe JSON behavior.  All values were first probed against
the real module on the pass-338 main snapshot; subprocess and PATH lookup
are mocked, so the suite remains CPU-only and codec-free.
"""

from __future__ import annotations

import inspect
import json
import subprocess
import sys
from pathlib import Path
from unittest import mock

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from theama.inference import mux  # noqa: E402
from theama.inference.mux import (  # noqa: E402
    HDR_FORMATS,
    VCODECS,
    MuxError,
    _require,
    mux_mp4,
    probe_mp4,
)


# ---------------------------------------------------------------------------
# module face


def test_no_all_and_module_name():
    assert not hasattr(mux, "__all__")
    assert mux.__name__ == "theama.inference.mux"


def test_public_names_golden():
    assert sorted(name for name in vars(mux) if not name.startswith("_")) == [
        "HDR_FORMATS",
        "MuxError",
        "Path",
        "VCODECS",
        "annotations",
        "json",
        "mux_mp4",
        "probe_mp4",
        "shutil",
        "subprocess",
    ]


def test_stdlib_reexport_identity():
    import json as std_json
    import shutil as std_shutil
    import subprocess as std_subprocess

    assert mux.json is std_json
    assert mux.shutil is std_shutil
    assert mux.subprocess is std_subprocess
    assert mux.Path is Path


def test_no_torch_or_diffusers_module_attrs():
    assert not hasattr(mux, "torch")
    assert not hasattr(mux, "diffusers")


def test_constant_key_order_and_value_types():
    assert list(VCODECS) == ["h264", "hevc", "av1"]
    assert list(HDR_FORMATS) == ["hdr10", "hlg"]
    assert all(type(value) is list for value in VCODECS.values())
    assert all(type(value) is list for value in HDR_FORMATS.values())


def test_muxerror_exact_base_and_args():
    assert MuxError.__bases__ == (RuntimeError,)
    err = MuxError("boom")
    assert err.args == ("boom",)
    assert str(err) == "boom"


@pytest.mark.parametrize(
    ("func", "expected"),
    [
        (mux._require, "(tool: 'str') -> 'str'"),
        (
            mux.mux_mp4,
            "(frames_dir: 'str | Path', out_path: 'str | Path', fps: 'int' = 24, "
            "audio_path: 'str | Path | None' = None, crf: 'int' = 18, "
            "preset: 'str' = 'medium', vcodec: 'str' = 'h264', "
            "hdr: 'str | None' = None) -> 'Path'",
        ),
        (mux.probe_mp4, "(path: 'str | Path') -> 'dict'"),
    ],
)
def test_signature_strings(func, expected):
    assert str(inspect.signature(func)) == expected


# ---------------------------------------------------------------------------
# _require and validation edges


def test_require_empty_string_is_not_missing():
    with mock.patch.object(mux.shutil, "which", return_value="") as which:
        assert _require("tool") == ""
    which.assert_called_once_with("tool")


def test_require_none_only_is_missing():
    with mock.patch.object(mux.shutil, "which", return_value=None):
        with pytest.raises(MuxError, match="^tool not found on PATH$"):
            _require("tool")


@pytest.mark.parametrize(
    ("vcodec", "message"),
    [
        (None, "unknown vcodec None; expected one of ['av1', 'h264', 'hevc']"),
        ("H264", "unknown vcodec 'H264'; expected one of ['av1', 'h264', 'hevc']"),
        ("", "unknown vcodec ''; expected one of ['av1', 'h264', 'hevc']"),
    ],
)
def test_vcodec_none_empty_and_case_sensitive(vcodec, message):
    with pytest.raises(MuxError) as excinfo:
        mux_mp4("/tmp/x", "/tmp/y.mp4", vcodec=vcodec)
    assert str(excinfo.value) == message


def test_unhashable_vcodec_typeerror():
    with pytest.raises(TypeError, match="unhashable type: 'list'"):
        mux_mp4("/tmp/x", "/tmp/y.mp4", vcodec=["h264"])


@pytest.mark.parametrize(
    ("hdr", "message"),
    [
        (False, "unknown hdr False; expected one of ['hdr10', 'hlg']"),
        ("", "unknown hdr ''; expected one of ['hdr10', 'hlg']"),
        ("HDR10", "unknown hdr 'HDR10'; expected one of ['hdr10', 'hlg']"),
    ],
)
def test_hdr_false_empty_and_case_sensitive(hdr, message):
    with pytest.raises(MuxError) as excinfo:
        mux_mp4("/tmp/x", "/tmp/y.mp4", hdr=hdr)
    assert str(excinfo.value) == message


# ---------------------------------------------------------------------------
# mux_mp4 frame and command edges


def _run_mux(tmp_path: Path, rc: int | None = 0, stderr: str | None = "", **kwargs):
    box: dict[str, object] = {}

    def fake_run(cmd, capture_output, text):
        box["cmd"] = list(cmd)
        box["kwargs"] = {"capture_output": capture_output, "text": text}
        return subprocess.CompletedProcess(cmd, rc, stdout="", stderr=stderr)

    with mock.patch.object(mux, "_require", return_value="/tool/ffmpeg") as require:
        with mock.patch.object(mux.subprocess, "run", fake_run):
            try:
                box["result"] = mux_mp4(tmp_path, kwargs.pop("out_path", "o.mp4"), **kwargs)
            except Exception as exc:
                box["exception"] = exc
    box["require"] = require
    return box


def test_missing_frames_dir_is_no_png_error(tmp_path):
    missing = tmp_path / "nope"
    with mock.patch.object(mux, "_require", return_value="/tool/ffmpeg"):
        with pytest.raises(MuxError) as excinfo:
            mux_mp4(missing, "o.mp4")
    assert str(excinfo.value) == f"no PNG frames in {missing}"


def test_uppercase_png_extension_does_not_count(tmp_path):
    (tmp_path / "0001.PNG").write_bytes(b"not really a png")
    with mock.patch.object(mux, "_require", return_value="/tool/ffmpeg"):
        with pytest.raises(MuxError) as excinfo:
            mux_mp4(tmp_path, "o.mp4")
    assert str(excinfo.value) == f"no PNG frames in {tmp_path}"


def test_nested_png_does_not_count(tmp_path):
    nested = tmp_path / "nested"
    nested.mkdir()
    (nested / "0001.png").write_bytes(b"x")
    with mock.patch.object(mux, "_require", return_value="/tool/ffmpeg"):
        with pytest.raises(MuxError, match="no PNG frames"):
            mux_mp4(tmp_path, "o.mp4")


def test_any_top_level_png_unlocks_fixed_0001_pattern(tmp_path):
    (tmp_path / "9999.png").write_bytes(b"junk")
    box = _run_mux(tmp_path)
    assert isinstance(box["result"], Path)
    assert box["cmd"][box["cmd"].index("-i") + 1] == str(tmp_path / "%04d.png")


def test_audio_path_empty_string_is_still_external_audio(tmp_path):
    (tmp_path / "0001.png").write_bytes(b"x")
    box = _run_mux(tmp_path, audio_path="")
    cmd = box["cmd"]
    assert "lavfi" not in cmd
    assert cmd[cmd.index("-i", cmd.index("-i") + 1) + 1] == ""


def test_audio_path_with_spaces_and_numeric_encoder_args(tmp_path):
    (tmp_path / "0001.png").write_bytes(b"x")
    box = _run_mux(
        tmp_path,
        out_path=Path("nested/o.mp4"),
        fps="23.976",
        crf=19.5,
        preset=8,
        audio_path=Path("a b.wav"),
    )
    cmd = box["cmd"]
    assert box["result"] == Path("nested/o.mp4")
    assert cmd[cmd.index("-framerate") + 1] == "23.976"
    assert cmd[cmd.index("-i", cmd.index("-i") + 1) + 1] == "a b.wav"
    assert cmd[cmd.index("-crf") + 1] == "19.5"
    assert cmd[cmd.index("-preset") + 1] == 8  # preset is passed through raw
    assert box["kwargs"] == {"capture_output": True, "text": True}
    assert not Path("nested").exists()  # mux does not create output parents


def test_av1_hdr10_full_command_golden(tmp_path):
    (tmp_path / "0001.png").write_bytes(b"x")
    box = _run_mux(tmp_path, out_path=Path("/tmp/out.mp4"), vcodec="av1", hdr="hdr10")
    assert box["result"] == Path("/tmp/out.mp4")
    assert box["cmd"] == [
        "/tool/ffmpeg",
        "-y",
        "-framerate",
        "24",
        "-start_number",
        "1",
        "-i",
        str(tmp_path / "%04d.png"),
        "-f",
        "lavfi",
        "-i",
        "anullsrc=channel_layout=stereo:sample_rate=44100",
        "-c:v",
        "libsvtav1",
        "-pix_fmt",
        "yuv420p10le",
        "-crf",
        "18",
        "-preset",
        "medium",
        "-color_primaries",
        "bt2020",
        "-color_trc",
        "smpte2084",
        "-colorspace",
        "bt2020nc",
        "-c:a",
        "aac",
        "-b:a",
        "192k",
        "-shortest",
        "-movflags",
        "+faststart",
        "/tmp/out.mp4",
    ]


def test_ffmpeg_none_returncode_is_failure(tmp_path):
    (tmp_path / "0001.png").write_bytes(b"x")
    box = _run_mux(tmp_path, rc=None, stderr="x")
    assert type(box["exception"]) is MuxError
    assert str(box["exception"]) == "ffmpeg failed (None): x"


def test_ffmpeg_none_stderr_typeerror(tmp_path):
    (tmp_path / "0001.png").write_bytes(b"x")
    box = _run_mux(tmp_path, rc=1, stderr=None)
    assert type(box["exception"]) is TypeError
    assert str(box["exception"]) == "'NoneType' object is not subscriptable"


def test_subprocess_exception_propagates_unwrapped(tmp_path):
    (tmp_path / "0001.png").write_bytes(b"x")

    def fake_run(cmd, capture_output, text):
        raise FileNotFoundError("tool vanished")

    with mock.patch.object(mux, "_require", return_value="/tool/ffmpeg"):
        with mock.patch.object(mux.subprocess, "run", fake_run):
            with pytest.raises(FileNotFoundError, match="tool vanished"):
                mux_mp4(tmp_path, "o.mp4")


# ---------------------------------------------------------------------------
# probe_mp4 subprocess shape and malformed JSON edges


def _run_probe(payload=None, *, raw: str | None = None, rc: int = 0, stderr: str = "", path="x.mp4"):
    box: dict[str, object] = {}

    def fake_run(cmd, capture_output, text):
        box["cmd"] = list(cmd)
        box["kwargs"] = {"capture_output": capture_output, "text": text}
        return subprocess.CompletedProcess(
            cmd,
            rc,
            stdout=raw if raw is not None else json.dumps(payload),
            stderr=stderr,
        )

    with mock.patch.object(mux, "_require", return_value="/tool/ffprobe") as require:
        with mock.patch.object(mux.subprocess, "run", fake_run):
            try:
                box["result"] = probe_mp4(path)
            except Exception as exc:
                box["exception"] = exc
    box["require"] = require
    return box


def test_probe_command_and_path_stringification():
    box = _run_probe({"streams": [], "format": {}}, path=Path("x y.mp4"))
    assert box["cmd"] == [
        "/tool/ffprobe",
        "-v",
        "error",
        "-print_format",
        "json",
        "-show_streams",
        "-show_format",
        "x y.mp4",
    ]
    assert box["kwargs"] == {"capture_output": True, "text": True}
    box["require"].assert_called_once_with("ffprobe")


def test_probe_top_level_empty_object_defaults():
    assert _run_probe({})["result"] == {
        "video_codec": None,
        "width": None,
        "height": None,
        "fps": 0.0,
        "pix_fmt": None,
        "color_space": None,
        "color_transfer": None,
        "color_primaries": None,
        "duration": 0.0,
        "has_audio": False,
        "audio_codec": None,
        "audio_sample_rate": 0,
        "audio_channels": 0,
    }


def test_probe_streams_none_typeerror():
    box = _run_probe({"streams": None, "format": {}})
    assert type(box["exception"]) is TypeError
    assert str(box["exception"]) == "'NoneType' object is not iterable"


def test_probe_duplicate_streams_first_wins_and_audio_channel_string():
    payload = {
        "streams": [
            {"codec_type": "audio", "codec_name": "aac", "sample_rate": "44100", "channels": "2"},
            {"codec_type": "video", "codec_name": "first", "width": 1, "avg_frame_rate": "24/1"},
            {"codec_type": "video", "codec_name": "second", "width": 2, "avg_frame_rate": "30/1"},
            {"codec_type": "audio", "codec_name": "opus", "sample_rate": "48000", "channels": 6},
        ],
        "format": {"duration": 5},
    }
    result = _run_probe(payload)["result"]
    assert result["video_codec"] == "first"
    assert result["width"] == 1
    assert result["fps"] == 24.0
    assert result["audio_codec"] == "aac"
    assert result["audio_sample_rate"] == 44100
    assert result["audio_channels"] == "2"  # channels are passed through raw


@pytest.mark.parametrize(
    ("rate", "expected"),
    [
        ("30000", 0.0),
        ("30000/0", 0.0),
        ("-24/1", -24.0),
        ("24", 0.0),
        (24, 0.0),
        ("", 0.0),
    ],
)
def test_probe_framerate_edge_values(rate, expected):
    payload = {"streams": [{"codec_type": "video", "avg_frame_rate": rate}], "format": {}}
    assert _run_probe(payload)["result"]["fps"] == expected


@pytest.mark.parametrize("rate", ["30000/1001x", " / "])
def test_probe_framerate_invalid_values_raise(rate):
    payload = {"streams": [{"codec_type": "video", "avg_frame_rate": rate}], "format": {}}
    box = _run_probe(payload)
    assert type(box["exception"]) is ValueError
    assert "could not convert string to float" in str(box["exception"])


@pytest.mark.parametrize(("duration", "expected"), [(5, 5.0), ("5.25", 5.25)])
def test_probe_duration_numeric_and_string(duration, expected):
    payload = {"streams": [], "format": {"duration": duration}}
    assert _run_probe(payload)["result"]["duration"] == expected


@pytest.mark.parametrize(
    ("duration", "exc_type", "message"),
    [
        ("bad", ValueError, "could not convert string to float: 'bad'"),
        (None, TypeError, "float() argument must be a string or a real number, not 'NoneType'"),
    ],
)
def test_probe_duration_bad_values(duration, exc_type, message):
    payload = {"streams": [], "format": {"duration": duration}}
    box = _run_probe(payload)
    assert type(box["exception"]) is exc_type
    assert str(box["exception"]) == message


def test_probe_format_none_attributeerror():
    box = _run_probe({"streams": [], "format": None})
    assert type(box["exception"]) is AttributeError
    assert str(box["exception"]) == "'NoneType' object has no attribute 'get'"


@pytest.mark.parametrize(
    ("sample_rate", "expected"),
    [("48000", 48000), (48000, 48000), (44100.9, 44100), (None, 0)],
)
def test_probe_audio_sample_rate_coercions(sample_rate, expected):
    payload = {"streams": [{"codec_type": "audio", "sample_rate": sample_rate, "channels": None}], "format": {}}
    result = _run_probe(payload)["result"]
    assert result["audio_sample_rate"] == expected
    assert result["audio_channels"] is None


def test_probe_audio_sample_rate_bad_string():
    payload = {"streams": [{"codec_type": "audio", "sample_rate": "bad"}], "format": {}}
    box = _run_probe(payload)
    assert type(box["exception"]) is ValueError
    assert str(box["exception"]) == "invalid literal for int() with base 10: 'bad'"


def test_probe_ffprobe_stderr_truncated_to_2000():
    box = _run_probe(raw="ignored", rc=1, stderr="E" * 2005)
    assert type(box["exception"]) is MuxError
    assert str(box["exception"]) == "ffprobe failed (1): " + "E" * 2000


def test_probe_ffprobe_none_returncode_is_failure():
    box = _run_probe(raw="ignored", rc=None, stderr="x")
    assert type(box["exception"]) is MuxError
    assert str(box["exception"]) == "ffprobe failed (None): x"
