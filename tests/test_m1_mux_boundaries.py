# SPDX-License-Identifier: Apache-2.0
"""Boundary pins for theama.inference.mux (MP4 mux / ffprobe wrapper).

All values in this file were probed against the real module first
(probe script: /tmp/wl323_1403b/probe_mux.py). ffmpeg/ffprobe are faked
via mock so the suite stays CPU-only with no codec dependence; what is
pinned is command assembly, validation order, error text, and the
probe_mp4 JSON parsing contract.
"""

from __future__ import annotations

import json
import shutil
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


def _ok_run(box):
    def fake_run(cmd, capture_output, text):
        box["cmd"] = list(cmd)
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")
    return fake_run


def _run_mux(tmp_path, box, **kw):
    (tmp_path / "0001.png").write_bytes(b"x")
    with mock.patch.object(mux, "_require", return_value="/usr/bin/ffmpeg"), \
         mock.patch.object(subprocess, "run", _ok_run(box)):
        return mux_mp4(tmp_path, kw.pop("out", "out.mp4"), **kw)


# ---------------------------------------------------------------- constants


def test_vcodecs_exact_table():
    assert VCODECS == {
        "h264": ["-c:v", "libx264"],
        "hevc": ["-c:v", "libx265", "-tag:v", "hvc1"],
        "av1": ["-c:v", "libsvtav1"],
    }


def test_hdr_formats_exact_table():
    assert HDR_FORMATS == {
        "hdr10": ["-color_primaries", "bt2020",
                  "-color_trc", "smpte2084",
                  "-colorspace", "bt2020nc"],
        "hlg": ["-color_primaries", "bt2020",
                "-color_trc", "arib-std-b67",
                "-colorspace", "bt2020nc"],
    }


def test_muxerror_is_runtimeerror():
    assert issubclass(MuxError, RuntimeError)


# -------------------------------------------------------------- validation


def test_unknown_vcodec_verbatim():
    with pytest.raises(MuxError) as ei:
        mux_mp4("/tmp/x", "/tmp/y.mp4", vcodec="vp9")
    assert str(ei.value) == "unknown vcodec 'vp9'; expected one of ['av1', 'h264', 'hevc']"


def test_unknown_hdr_verbatim():
    with pytest.raises(MuxError) as ei:
        mux_mp4("/tmp/x", "/tmp/y.mp4", hdr="dolby")
    assert str(ei.value) == "unknown hdr 'dolby'; expected one of ['hdr10', 'hlg']"


def test_both_bad_vcodec_wins():
    # validation order: vcodec is checked before hdr
    with pytest.raises(MuxError) as ei:
        mux_mp4("/tmp/x", "/tmp/y.mp4", vcodec="vp9", hdr="dolby")
    assert str(ei.value).startswith("unknown vcodec")


def test_vcodec_checked_before_ffmpeg_require():
    with mock.patch.object(mux, "_require") as req:
        with pytest.raises(MuxError):
            mux_mp4("/tmp/x", "/tmp/y.mp4", vcodec="vp9")
    req.assert_not_called()


def test_hdr_checked_before_ffmpeg_require():
    with mock.patch.object(mux, "_require") as req:
        with pytest.raises(MuxError):
            mux_mp4("/tmp/x", "/tmp/y.mp4", hdr="dolby")
    req.assert_not_called()


def test_hdr10_with_h264_not_rejected(tmp_path):
    # docstring says HDR pairs with hevc/av1, but nothing enforces it
    box = {}
    _run_mux(tmp_path, box, vcodec="h264", hdr="hdr10")
    assert "-tag:v" not in box["cmd"]
    assert "smpte2084" in box["cmd"]


# ---------------------------------------------------------------- _require


def test_require_missing_tool_verbatim():
    with pytest.raises(MuxError) as ei:
        _require("definitely_not_a_tool_xyz")
    assert str(ei.value) == "definitely_not_a_tool_xyz not found on PATH"


def test_require_found_returns_which():
    assert _require("python3") == shutil.which("python3")


# -------------------------------------------------------------- frames gate


def test_no_png_frames_verbatim(tmp_path):
    with mock.patch.object(mux, "_require", return_value="/usr/bin/ffmpeg"):
        with pytest.raises(MuxError) as ei:
            mux_mp4(tmp_path, "o.mp4")
    assert str(ei.value) == f"no PNG frames in {tmp_path}"


def test_uppercase_extension_does_not_count(tmp_path):
    (tmp_path / "0001.JPG").write_bytes(b"x")  # glob("*.png") is case-sensitive
    with mock.patch.object(mux, "_require", return_value="/usr/bin/ffmpeg"):
        with pytest.raises(MuxError) as ei:
            mux_mp4(tmp_path, "o.mp4")
    assert "no PNG frames" in str(ei.value)


def test_ffmpeg_require_precedes_frames_gate(tmp_path):
    # empty dir + missing ffmpeg -> the _require error wins
    with mock.patch.object(mux, "_require", side_effect=MuxError("ffmpeg not found on PATH")):
        with pytest.raises(MuxError) as ei:
            mux_mp4(tmp_path, "o.mp4")
    assert str(ei.value) == "ffmpeg not found on PATH"


# --------------------------------------------------------- command assembly


def test_default_cmd_golden(tmp_path):
    box = {}
    _run_mux(tmp_path, box)
    assert box["cmd"] == [
        "/usr/bin/ffmpeg", "-y",
        "-framerate", "24",
        "-start_number", "1",
        "-i", str(tmp_path / "%04d.png"),
        "-f", "lavfi", "-i", "anullsrc=channel_layout=stereo:sample_rate=44100",
        "-c:v", "libx264",
        "-pix_fmt", "yuv420p",
        "-crf", "18", "-preset", "medium",
        "-c:a", "aac", "-b:a", "192k",
        "-shortest",
        "-movflags", "+faststart",
        "out.mp4",
    ]


def test_silent_track_is_stereo_44100(tmp_path):
    # M1 contract: every MP4 carries a silent stereo AAC track
    box = {}
    _run_mux(tmp_path, box)
    assert "anullsrc=channel_layout=stereo:sample_rate=44100" in box["cmd"]


def test_audio_path_replaces_lavfi(tmp_path):
    box = {}
    _run_mux(tmp_path, box, audio_path="a.wav")
    assert "lavfi" not in box["cmd"]
    i = box["cmd"].index("-i", box["cmd"].index("-i") + 1)  # second -i
    assert box["cmd"][i + 1] == "a.wav"


def test_hevc_cmd_carries_hvc1_tag(tmp_path):
    box = {}
    _run_mux(tmp_path, box, vcodec="hevc")
    assert box["cmd"][box["cmd"].index("-c:v") + 1] == "libx265"
    assert box["cmd"][box["cmd"].index("-tag:v") + 1] == "hvc1"


def test_av1_cmd_uses_svtav1(tmp_path):
    box = {}
    _run_mux(tmp_path, box, vcodec="av1")
    assert box["cmd"][box["cmd"].index("-c:v") + 1] == "libsvtav1"


def test_hdr_forces_10bit_pix_fmt_and_tags_after_preset(tmp_path):
    box = {}
    _run_mux(tmp_path, box, hdr="hlg")
    assert box["cmd"][box["cmd"].index("-pix_fmt") + 1] == "yuv420p10le"
    assert box["cmd"].index("-color_primaries") > box["cmd"].index("-preset")
    assert "arib-std-b67" in box["cmd"]


def test_sdr_has_no_color_tags(tmp_path):
    box = {}
    _run_mux(tmp_path, box)
    assert box["cmd"][box["cmd"].index("-pix_fmt") + 1] == "yuv420p"
    assert "-color_primaries" not in box["cmd"]


def test_fps_passthrough_variants(tmp_path):
    for fps, want in [(16, "16"), (23.976, "23.976"), (-1, "-1")]:
        box = {}
        (tmp_path / "0001.png").write_bytes(b"x")
        _run_mux(tmp_path, box, fps=fps)
        assert box["cmd"][box["cmd"].index("-framerate") + 1] == want
        (tmp_path / "0001.png").unlink()


def test_crf_preset_passthrough(tmp_path):
    box = {}
    _run_mux(tmp_path, box, crf=23, preset="slow")
    assert box["cmd"][box["cmd"].index("-crf") + 1] == "23"
    assert box["cmd"][box["cmd"].index("-preset") + 1] == "slow"


def test_returns_out_path_as_path(tmp_path):
    box = {}
    r = _run_mux(tmp_path, box, out="o.mp4")
    assert isinstance(r, Path)
    assert r == Path("o.mp4")


# ------------------------------------------------------------ ffmpeg failure


def test_ffmpeg_failure_message_prefix(tmp_path):
    (tmp_path / "0001.png").write_bytes(b"x")

    def fail_run(cmd, capture_output, text):
        return subprocess.CompletedProcess(cmd, 1, stdout="", stderr="boom")

    with mock.patch.object(mux, "_require", return_value="/usr/bin/ffmpeg"), \
         mock.patch.object(subprocess, "run", fail_run):
        with pytest.raises(MuxError) as ei:
            mux_mp4(tmp_path, "o.mp4")
    assert str(ei.value) == "ffmpeg failed (1): boom"


def test_ffmpeg_failure_stderr_truncated_to_2000(tmp_path):
    (tmp_path / "0001.png").write_bytes(b"x")

    def fail_run(cmd, capture_output, text):
        return subprocess.CompletedProcess(cmd, 1, stdout="", stderr="E" * 2500)

    with mock.patch.object(mux, "_require", return_value="/usr/bin/ffmpeg"), \
         mock.patch.object(subprocess, "run", fail_run):
        with pytest.raises(MuxError) as ei:
            mux_mp4(tmp_path, "o.mp4")
    assert str(ei.value) == "ffmpeg failed (1): " + "E" * 2000


# ---------------------------------------------------------------- probe_mp4


def _probe_with(payload, rc=0, stderr=""):
    def fake_run(cmd, capture_output, text):
        return subprocess.CompletedProcess(cmd, rc, stdout=payload, stderr=stderr)
    with mock.patch.object(mux, "_require", return_value="/usr/bin/ffprobe"), \
         mock.patch.object(subprocess, "run", fake_run):
        return probe_mp4("x.mp4")


def test_probe_full_golden():
    payload = {"streams": [
        {"codec_type": "video", "codec_name": "h264", "width": 1280, "height": 720,
         "avg_frame_rate": "30000/1001", "pix_fmt": "yuv420p",
         "color_space": "bt709", "color_transfer": "bt709", "color_primaries": "bt709"},
        {"codec_type": "audio", "codec_name": "aac", "sample_rate": "44100", "channels": 2}],
        "format": {"duration": "5.06"}}
    assert _probe_with(json.dumps(payload)) == {
        "video_codec": "h264", "width": 1280, "height": 720,
        "fps": 30000 / 1001, "pix_fmt": "yuv420p",
        "color_space": "bt709", "color_transfer": "bt709", "color_primaries": "bt709",
        "duration": 5.06, "has_audio": True,
        "audio_codec": "aac", "audio_sample_rate": 44100, "audio_channels": 2,
    }


def test_probe_fps_zero_denominator_guarded():
    p = {"streams": [{"codec_type": "video", "avg_frame_rate": "0/0"}], "format": {}}
    assert _probe_with(json.dumps(p))["fps"] == 0.0


def test_probe_fps_integer_fraction():
    p = {"streams": [{"codec_type": "video", "avg_frame_rate": "24/1"}], "format": {}}
    assert _probe_with(json.dumps(p))["fps"] == 24.0


def test_probe_missing_framerate_defaults_zero():
    p = {"streams": [{"codec_type": "video"}], "format": {}}
    assert _probe_with(json.dumps(p))["fps"] == 0.0


def test_probe_empty_streams_all_defaults():
    assert _probe_with(json.dumps({"streams": [], "format": {}})) == {
        "video_codec": None, "width": None, "height": None, "fps": 0.0,
        "pix_fmt": None, "color_space": None, "color_transfer": None,
        "color_primaries": None, "duration": 0.0, "has_audio": False,
        "audio_codec": None, "audio_sample_rate": 0, "audio_channels": 0,
    }


def test_probe_audio_only_stream():
    p = {"streams": [{"codec_type": "audio", "codec_name": "aac"}], "format": {}}
    r = _probe_with(json.dumps(p))
    assert r["has_audio"] is True
    assert r["video_codec"] is None
    assert r["audio_sample_rate"] == 0  # sample_rate key missing -> int(0 or 0)


def test_probe_ffprobe_failure_verbatim():
    with pytest.raises(MuxError) as ei:
        _probe_with("garbage", rc=1, stderr="boom")
    assert str(ei.value) == "ffprobe failed (1): boom"


def test_probe_bad_json_propagates():
    with pytest.raises(json.JSONDecodeError):
        _probe_with("not json")
