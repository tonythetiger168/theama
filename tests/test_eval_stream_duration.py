# SPDX-License-Identifier: Apache-2.0
"""Real CPU ffmpeg/ffprobe fixtures for per-stream eval media validation."""
import importlib.util
from pathlib import Path
import shutil
import subprocess

import pytest

from theama.inference.mux import probe_mp4

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "gen_eval_set.py"
spec = importlib.util.spec_from_file_location("stream_eval", SCRIPT)
ge = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ge)


@pytest.mark.parametrize("video_seconds,audio_seconds,accepted", [
    (5, 5, True), (1, 5, False), (5, 1, False), (1, 1, False),
    (5, 8, False), (8, 5, False), (5, 5.25, False), (5, 5.08, True),
])
def test_real_stream_duration(tmp_path, video_seconds, audio_seconds, accepted):
    if not shutil.which("ffmpeg") or not shutil.which("ffprobe"):
        pytest.skip("system ffmpeg and ffprobe required")
    path = tmp_path / "synthetic.mp4"
    subprocess.run([
        "ffmpeg", "-v", "error", "-y",
        "-f", "lavfi", "-i", f"color=c=black:s=64x64:r=24:d={video_seconds}",
        "-f", "lavfi", "-i", f"anullsrc=r=44100:cl=stereo:d={audio_seconds}",
        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", str(path)
    ], check=True, timeout=30)
    info = probe_mp4(path)
    assert info["video_duration"] == pytest.approx(video_seconds, abs=0.1)
    assert info["audio_duration"] == pytest.approx(audio_seconds, abs=0.1)
    assert ge.probe_ok(info, 24, 4.5) is accepted


@pytest.mark.parametrize("bad", [None, float("nan"), float("inf"), -1, True, "5"])
def test_invalid_stream_duration(bad):
    info = dict(video_codec="h264", fps=24, duration=5, has_audio=True,
                audio_codec="aac", video_duration=5, audio_duration=5)
    for key in ("video_duration", "audio_duration"):
        assert not ge.probe_ok(dict(info, **{key: bad}), 24, 4.5)


def test_container_duration_must_match_streams():
    info = dict(video_codec="h264", fps=24, duration=8, has_audio=True,
                audio_codec="aac", video_duration=5, audio_duration=5)
    assert not ge.probe_ok(info, 24, 4.5)
