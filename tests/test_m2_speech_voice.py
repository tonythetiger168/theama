# SPDX-License-Identifier: Apache-2.0
"""CPU unit tests for clean-commercial Speech/Voice architecture (speech.py)
and time-aligned, locally windowed AudioDrive lip-sync (audio_drive.py).
"""

from __future__ import annotations

import pytest
import torch

from theama.avatar.audio_drive import AudioDrive
from theama.model.speech import (
    ALLOWED_SPEECH_LICENSES,
    SPEECH_REGISTRY,
    SpeakerBank,
    SpeakerConditioner,
    SpeechBackboneSpec,
    get_speech_spec,
    speech_stages_for_target,
)


def test_speech_license_whitelist_blocks_noncommercial_voice_models():
    for name, spec in SPEECH_REGISTRY.items():
        assert spec.license in ALLOWED_SPEECH_LICENSES
        assert get_speech_spec(name) is spec

    for bad_name, bad_license in (
        ("fish_speech", "CC-BY-NC-SA-4.0"),
        ("f5_tts", "CC-BY-NC-4.0"),
        ("xtts_v2", "CPML"),
        ("stable_audio_voice", "Stability Community"),
    ):
        with pytest.raises(ValueError, match="disallowed license"):
            SpeechBackboneSpec(
                name=bad_name,
                role="tts_base",
                repo_id=f"thirdparty/{bad_name}",
                license=bad_license,
                sample_rate=24000,
            )


def test_progressive_speech_fidelity_ladder_16k_to_48k():
    assert [s.name for s in speech_stages_for_target("16k")] == ["stream_16k"]
    assert [s.name for s in speech_stages_for_target("24K")] == ["stream_16k", "studio_24k"]
    assert [s.name for s in speech_stages_for_target("44k")] == [
        "stream_16k", "studio_24k", "hifi_44k"
    ]
    stages_48 = speech_stages_for_target("48K")
    assert [s.name for s in stages_48] == [
        "stream_16k", "studio_24k", "hifi_44k", "master_48k"
    ]
    assert [s.sample_rate for s in stages_48] == [16000, 24000, 44100, 48000]
    assert [s.channels for s in stages_48] == [1, 1, 2, 2]
    with pytest.raises(ValueError, match="unknown speech target"):
        speech_stages_for_target("96k")


def test_speaker_bank_rights_gate_and_zero_init_conditioner():
    bank = SpeakerBank()
    emb = torch.randn(32)
    profile = bank.register("narrator_tw", emb, rights_verified=True,
                            license_note="synthetic unit-test fixture",
                            rights_evidence_ref="test-fixture:consent-record")
    assert profile.rights_verified is True
    assert bank.swap("narrator_tw") is emb

    with pytest.raises(ValueError, match="verified commercial voice rights"):
        bank.register("unverified_clone", emb, rights_verified=False)

    with pytest.raises(ValueError, match="verified commercial voice rights"):
        bank.register("implicit_rights", emb)
    with pytest.raises(ValueError, match="verified commercial voice rights"):
        bank.register("missing_evidence", emb, rights_verified=True)
    assert profile.rights_evidence_ref == "test-fixture:consent-record"

    torch.manual_seed(0)
    cond_mod = SpeakerConditioner(speaker_dim=32, cond_dim=64)
    cond = torch.randn(2, 64)
    spk = torch.randn(2, 32)
    # Zero-init guarantees exact step-0 identity on pretrained AudioDiT
    out0 = cond_mod(cond, spk)
    assert torch.equal(out0, cond)

    # Gradients flow into fc2 on step 1
    out0.pow(2).mean().backward()
    assert cond_mod.fc2.weight.grad is not None
    assert cond_mod.fc2.weight.grad.abs().max().item() > 0

    # After weights move off zero, CFG drop_mask zeroes out dropped rows only
    with torch.no_grad():
        cond_mod.fc2.weight.fill_(0.1)
    drop = torch.tensor([True, False])
    out_cfg = cond_mod(cond, spk, drop_mask=drop)
    assert torch.equal(out_cfg[0], cond[0]), "dropped CFG row must stay unconditioned"
    assert not torch.allclose(out_cfg[1], cond[1]), "kept row must receive speaker timbre"


def test_audio_drive_is_time_aligned_and_locally_windowed():
    torch.manual_seed(1)
    drive = AudioDrive(audio_dim=32, motion_dim=16, window=6).eval()
    audio = torch.randn(1, 60, 32)
    motion = drive(audio, n_video_frames=12)
    assert motion.shape == (1, 12, 16)
    # Distinct video frames must produce distinct motion tokens (not a time-blind constant)
    assert not torch.allclose(motion[:, 0], motion[:, -1]), (
        "time-aligned AudioDrive must distinguish start vs end frames for lip-sync"
    )

    # Perturbing far-away audio tokens (end of clip) must NOT affect video frame 0
    audio_perturbed = audio.clone()
    audio_perturbed[:, -10:, :] += 50.0
    motion_perturbed = drive(audio_perturbed, n_video_frames=12)
    assert torch.allclose(motion[:, 0], motion_perturbed[:, 0], atol=1e-6), (
        "local temporal window must isolate frame 0 from distant audio tokens"
    )
    assert not torch.allclose(motion[:, -1], motion_perturbed[:, -1]), (
        "final video frame must respond to audio at the end of the clip"
    )
