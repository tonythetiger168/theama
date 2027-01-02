# SPDX-License-Identifier: Apache-2.0
"""Real CPU media regression: a complete header is not a complete file."""
import shutil
import subprocess

import pytest

from theama.inference.config import MODELS
from theama.inference.mux import probe_mp4
from scripts import gen_eval_set as ge


@pytest.mark.skipif(not shutil.which("ffmpeg") or not shutil.which("ffprobe"),
                    reason="requires local FFmpeg/FFprobe")
def test_eval_requires_decodable_frame_count(tmp_path):
    good = tmp_path / "good.mp4"
    incomplete = tmp_path / "incomplete.mp4"
    spec = MODELS["ti2v-5b"]
    subprocess.run([
        "ffmpeg", "-v", "error", "-f", "lavfi", "-i",
        f"testsrc2=size={spec.width}x{spec.height}:rate={spec.fps}",
        "-f", "lavfi", "-i", "anullsrc=channel_layout=stereo:sample_rate=44100",
        "-t", str(spec.num_frames / spec.fps), "-c:v", "libx264", "-preset",
        "ultrafast", "-threads", "2", "-c:a", "aac", "-movflags", "+faststart",
        str(good),
    ], check=True, capture_output=True)
    data = good.read_bytes()
    incomplete.write_bytes(data[:len(data) * 9 // 10])

    assert ge.probe_model_ok(probe_mp4(good, decode_frames=True), spec)
    assert ge.probe_model_ok(probe_mp4(incomplete), spec)
    assert not ge.probe_model_ok(probe_mp4(incomplete, decode_frames=True), spec)

    # Even matching content/request digests must not resume unreadable media.
    receipt = {"request_sha256": "fixture", "media_sha256": ge.file_sha256(incomplete),
               "audio_source": "synthetic_silence", "av_sync_verified": False}
    assert not ge.resume_ok(incomplete, receipt, "fixture", spec)
    receipt["media_sha256"] = ge.file_sha256(good)
    assert ge.resume_ok(good, receipt, "fixture", spec)
