# SPDX-License-Identifier: Apache-2.0
"""Real CPU media fixtures: the eval gate must bind geometry and duration."""
import importlib.util
from pathlib import Path
import shutil
import subprocess

import pytest

from theama.inference.config import MODELS
from theama.inference.mux import probe_mp4

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "gen_eval_set.py"
loader = importlib.util.spec_from_file_location("model_media_eval", SCRIPT)
ge = importlib.util.module_from_spec(loader)
loader.loader.exec_module(ge)


@pytest.mark.parametrize("model,width,height,frames,accepted", [
    ("ti2v-5b", 1280, 704, 121, True),
    ("ti2v-5b", 1280, 704, 118, False),
    ("ti2v-5b", 1280, 704, 120, False),
    ("ti2v-5b", 1280, 704, 122, False),
    ("ti2v-5b", 1280, 704, 124, False),
    ("ti2v-5b", 640, 352, 121, False),
    ("ti2v-5b", 1280, 704, 192, False),
    ("ti2v-5b", 1280, 704, 110, False),
    ("t2v-a14b", 1280, 720, 81, True),
    ("t2v-a14b", 1280, 704, 81, False),
])
def test_model_geometry_and_duration(tmp_path, model, width, height, frames, accepted):
    if not shutil.which("ffmpeg") or not shutil.which("ffprobe"):
        pytest.skip("system ffmpeg and ffprobe required")
    spec = MODELS[model]
    duration = frames / spec.fps
    path = tmp_path / "synthetic.mp4"
    subprocess.run([
        "ffmpeg", "-v", "error", "-y",
        "-f", "lavfi", "-i", f"color=black:s={width}x{height}:r={spec.fps}:d={duration:.8f}",
        "-f", "lavfi", "-i", f"anullsrc=r=44100:cl=stereo:d={duration:.8f}",
        "-frames:v", str(frames), "-c:v", "libx264", "-threads", "2", "-preset", "ultrafast",
        "-pix_fmt", "yuv420p", "-c:a", "aac", str(path),
    ], check=True, timeout=30)
    info = probe_mp4(path)
    assert info["video_frame_count"] == frames
    assert ge.probe_ok(info, spec.fps, spec.native_seconds - 0.5)
    assert ge.probe_model_ok(info, spec) is accepted


@pytest.mark.parametrize("bad", [None, True, 1280.0, "1280", -1])
def test_unverified_geometry_rejected(bad):
    spec = MODELS["ti2v-5b"]
    info = dict(video_codec="h264", fps=24, width=1280, height=704, video_frame_count=121,
                duration=5, video_duration=5, audio_duration=5,
                has_audio=True, audio_codec="aac")
    assert not ge.probe_model_ok(dict(info, width=bad), spec)


@pytest.mark.parametrize("bad", [None, True, 121.0, "121", 120, 122, -1])
def test_unverified_frame_count_rejected(bad):
    spec = MODELS["ti2v-5b"]
    info = dict(video_codec="h264", fps=24, width=1280, height=704,
                duration=5, video_duration=5, audio_duration=5,
                has_audio=True, audio_codec="aac")
    assert not ge.probe_model_ok(info, spec)
    assert not ge.probe_model_ok(dict(info, video_frame_count=bad), spec)
