# SPDX-License-Identifier: Apache-2.0
"""CPU synthetic fixtures: physical checks are never a real GPU acceptance."""
import hashlib
import importlib.util
import shutil
import subprocess
from pathlib import Path

import pytest

SPEC = importlib.util.spec_from_file_location(
    "check_real_av_media", Path(__file__).resolve().parents[1] / "scripts/check_real_av_media.py")
assert SPEC and SPEC.loader
m = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(m)
pytestmark = pytest.mark.skipif(not shutil.which("ffmpeg") or not shutil.which("ffprobe"),
                                reason="FFmpeg/ffprobe required")


def make_fixture(path, silence=False, seconds=5):
    audio = "anullsrc=r=44100:cl=mono" if silence else "sine=frequency=440:sample_rate=44100"
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i",
                    "testsrc2=size=64x64:rate=24", "-f", "lavfi", "-i", audio,
                    "-t", str(seconds), "-c:v", "libx264", "-c:a", "aac", str(path)],
                   check=True, capture_output=True)
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check(path, digest, **kw):
    return m.validate_media(path, **({"sha256": digest, "width": 64,
                                     "height": 64, "fps": 24} | kw))


def test_physical_check_never_approves_production(tmp_path):
    p = tmp_path / "fixture.mp4"
    receipt = check(p, make_fixture(p))
    assert receipt["status"] == "MEDIA_EVIDENCE_VALIDATED"
    assert receipt["decoded_frames"] == 120
    assert receipt["production_eligible"] is False
    assert receipt["pending"]


def test_reject_wrong_digest_geometry_cadence(tmp_path):
    p = tmp_path / "fixture.mp4"
    digest = make_fixture(p)
    for override in ({"sha256": "0" * 64}, {"width": 128}, {"fps": 25}):
        with pytest.raises(m.EvidenceError):
            check(p, digest, **override)


def test_reject_silent_and_truncated(tmp_path):
    p = tmp_path / "silent.mp4"
    with pytest.raises(m.EvidenceError, match="silent"):
        check(p, make_fixture(p, silence=True))
    p = tmp_path / "short.mp4"
    with pytest.raises(m.EvidenceError, match="duration"):
        check(p, make_fixture(p, seconds=2))
