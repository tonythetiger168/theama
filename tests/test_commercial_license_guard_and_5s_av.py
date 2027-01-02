# SPDX-License-Identifier: Apache-2.0
"""CPU unit tests for commercial license_guard.py, expanded FORBIDDEN_SOURCES,
and the 5-second both-lines (Film + Avatar) Video+Audio generator smoke.
"""

from __future__ import annotations

import json
import subprocess
import sys
import wave
from pathlib import Path

import pytest

from theama.data.dataset import FORBIDDEN_SOURCES, check_source
from theama.license_guard import audit_commercial_stack
from theama.model.speech import SPEECH_REGISTRY

ROOT = Path(__file__).resolve().parents[1]


def test_commercial_license_audit_passes_and_has_no_external_lipsync():
    report = audit_commercial_stack(raise_on_violation=True)
    assert report.ok is True
    assert report.violations == ()
    assert "theama_audio_drive" in SPEECH_REGISTRY
    assert "latentsync_fallback" not in SPEECH_REGISTRY
    assert report.forbidden_source_count == len(FORBIDDEN_SOURCES)


def test_expanded_forbidden_sources_block_all_closed_and_nc_platforms():
    for bad in (
        "seedance-2.5-clip",
        "hyperflow-8step",
        "stable-audio-open",
        "fish-speech-v1",
        "f5-tts-voice",
        "xtts-clone",
        "sora-output",
        "veo-3",
        "kling-1.6",
        "runway-gen4",
    ):
        with pytest.raises(ValueError):
            check_source(bad)
    check_source("pexels:99999")
    check_source("self-recorded-studio-tw")


def test_5s_av_generator_both_lines_cpu_dry_run(tmp_path):
    out_dir = tmp_path / "av_5s_test"
    res = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts" / "gen_5s_av_test.py"),
            "--line", "both",
            "--seconds", "5",
            "--resolution", "1080p",
            "--dry-run",
            "--out", str(out_dir),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0, f"stderr:\n{res.stderr}\nstdout:\n{res.stdout}"
    assert "THEAMA_5S_AV_CONTRACT_PASS" in res.stdout
    assert "THEAMA_5S_AV_TEST_OK" not in res.stdout

    report = json.loads((out_dir / "av_5s_report.json").read_text())
    assert report["license_audit"]["ok"] is True
    assert report["acceptance"] == "CONTRACT_PASS"
    assert report["production_eligible"] is False
    assert all(v["fixture"] and not v["production_eligible"] for v in report["lines"].values())

    film = report["lines"]["film"]
    assert film["num_frames"] == 121 and film["fps"] == 24
    assert film["audio_duration_sec"] >= 5.0
    film_wav = Path(film["wav_path"])
    assert film_wav.is_file()
    with wave.open(str(film_wav), "rb") as wf:
        assert wf.getnchannels() == 2 and wf.getframerate() == 44100
        assert wf.getnframes() / wf.getframerate() >= 5.0

    avatar = report["lines"]["avatar"]
    assert avatar["total_frames"] == 125 and avatar["fps"] == 25
    assert avatar["output_target"] == "1920x1088"
    assert avatar["audio_duration_sec"] >= 5.0
    avatar_wav = Path(avatar["wav_path"])
    assert avatar_wav.is_file()

@pytest.mark.parametrize("line", ["film", "avatar", "both"])
def test_real_av_refused_without_real_pipeline(tmp_path, line):
    out = tmp_path / "not_created"
    res = subprocess.run(
        [sys.executable, str(ROOT / "scripts/gen_5s_av_test.py"),
         "--line", line, "--out", str(out)],
        capture_output=True, text=True, check=False,
    )
    assert res.returncode == 2
    assert "NOT_RUN" in res.stderr
    assert "THEAMA_5S_AV_TEST_OK" not in res.stdout
    assert not out.exists()


def test_dry_run_refuses_stale_output(tmp_path):
    previous = tmp_path / "av_5s_report.json"
    previous.write_text("older evidence")
    res = subprocess.run(
        [sys.executable, str(ROOT / "scripts/gen_5s_av_test.py"),
         "--dry-run", "--out", str(tmp_path)],
        capture_output=True, text=True, check=False,
    )
    assert res.returncode == 2
    assert previous.read_text() == "older evidence"
