# SPDX-License-Identifier: Apache-2.0
"""Clean-room commercial Speech / Voice architecture, license gate, and fidelity ladder.

Enforces Theama's commercial red line across both Film (dialogue) and Avatar
(streaming voice) lines:
  * **License whitelist**: only ``MIT`` and ``Apache-2.0`` speech/voice
    components may enter the stack (blocks CC-BY-NC / CPML / Stability
    Community models such as Fish-Speech, F5-TTS, XTTS, ChatTTS, Stable Audio).
  * **Progressive fidelity ladder** (mirrors the video 1080p -> 2K -> 4K -> 8K
    ladder): ``stream_16k`` (low-latency Avatar) -> ``studio_24k`` (clean
    dialogue) -> ``hifi_44k`` (44.1 kHz stereo MIT-DAC Film/Avatar) ->
    ``master_48k`` (48 kHz broadcast mastering).
  * **Speaker / Voice Identity conditioning**: :class:`SpeakerBank` (with
    explicit voice-rights provenance check) and zero-init gated
    :class:`SpeakerConditioner` that injects timbre conditioning into
    :class:`~theama.model.audio_dit.AudioDiT` with exact step-0 identity.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn

ALLOWED_SPEECH_LICENSES: frozenset[str] = frozenset({"MIT", "Apache-2.0"})

__all__ = [
    "ALLOWED_SPEECH_LICENSES",
    "SpeechBackboneSpec",
    "SPEECH_REGISTRY",
    "get_speech_spec",
    "SpeechStage",
    "SPEECH_STAGES_16K",
    "SPEECH_STAGES_24K",
    "SPEECH_STAGES_44K",
    "SPEECH_STAGES_48K",
    "SPEECH_TARGETS",
    "speech_stages_for_target",
    "SpeakerProfile",
    "SpeakerBank",
    "SpeakerConditioner",
]


# ---- Commercial license gate & registry --------------------------------------


@dataclass(frozen=True)
class SpeechBackboneSpec:
    """Verified commercial-license specification for a speech/voice component."""

    name: str
    role: str          # "native_speech_dit" | "asr_align" | "lip_sync" | "tts_base"
    repo_id: str
    license: str
    sample_rate: int
    channels: int = 1
    streaming: bool = False

    def __post_init__(self) -> None:
        if self.license not in ALLOWED_SPEECH_LICENSES:
            raise ValueError(
                f"speech component {self.name!r} has disallowed license {self.license!r}; "
                f"commercial route allows only {sorted(ALLOWED_SPEECH_LICENSES)}"
            )
        if self.sample_rate < 8000 or self.channels not in {1, 2}:
            raise ValueError(
                f"invalid audio spec for {self.name!r}: sr={self.sample_rate}, ch={self.channels}"
            )


THEAMA_SPEECH_DIT = SpeechBackboneSpec(
    name="theama_speech_dit",
    role="native_speech_dit",
    repo_id="theama/audio-dit-dac44k",
    license="Apache-2.0",
    sample_rate=44100,
    channels=2,
    streaming=False,
)

WHISPER_ALIGN = SpeechBackboneSpec(
    name="whisper_align",
    role="asr_align",
    repo_id="openai/whisper-large-v3-turbo",
    license="MIT",
    sample_rate=16000,
    channels=1,
    streaming=True,
)

THEAMA_AUDIO_DRIVE = SpeechBackboneSpec(
    name="theama_audio_drive",
    role="lip_sync",
    repo_id="theama/audio-drive-lipsync",
    license="Apache-2.0",
    sample_rate=44100,
    channels=2,
    streaming=True,
)

SPEECH_REGISTRY: dict[str, SpeechBackboneSpec] = {
    spec.name: spec for spec in (THEAMA_SPEECH_DIT, WHISPER_ALIGN, THEAMA_AUDIO_DRIVE)
}


def get_speech_spec(name: str) -> SpeechBackboneSpec:
    """Return a registered clean-commercial speech spec."""
    try:
        return SPEECH_REGISTRY[name]
    except KeyError:
        raise ValueError(
            f"unknown speech spec {name!r}; registered: {sorted(SPEECH_REGISTRY)}"
        ) from None


# ---- Progressive clean-room speech fidelity ladder ---------------------------


@dataclass(frozen=True)
class SpeechStage:
    """One fidelity rung on Theama's progressive clean-room speech ladder."""

    name: str
    sample_rate: int
    channels: int
    codec: str
    latency_ms: int
    notes: str = ""


_STAGE_16K = SpeechStage(
    "stream_16k", 16000, 1, codec="dac_44k", latency_ms=40,
    notes="Low-latency streaming Avatar driving & intelligible speech draft",
)
_STAGE_24K = SpeechStage(
    "studio_24k", 24000, 1, codec="dac_44k", latency_ms=80,
    notes="Clean mono dialogue & expressive voice synthesis",
)
_STAGE_44K = SpeechStage(
    "hifi_44k", 44100, 2, codec="dac_44k", latency_ms=200,
    notes="Full-band 44.1 kHz stereo Film dialogue + SFX + ambience (MIT DAC)",
)
_STAGE_48K = SpeechStage(
    "master_48k", 48000, 2, codec="dac_44k", latency_ms=250,
    notes="48 kHz broadcast/HLS/DASH stereo mastering stage",
)

SPEECH_STAGES_16K = [_STAGE_16K]
SPEECH_STAGES_24K = [_STAGE_16K, _STAGE_24K]
SPEECH_STAGES_44K = [_STAGE_16K, _STAGE_24K, _STAGE_44K]
SPEECH_STAGES_48K = [_STAGE_16K, _STAGE_24K, _STAGE_44K, _STAGE_48K]

SPEECH_TARGETS: dict[str, list[SpeechStage]] = {
    "16k": SPEECH_STAGES_16K,
    "24k": SPEECH_STAGES_24K,
    "44k": SPEECH_STAGES_44K,
    "48k": SPEECH_STAGES_48K,
}


def speech_stages_for_target(target: str) -> list[SpeechStage]:
    """Return the progressive clean-room speech stages up to ``target`` (16k/24k/44k/48k)."""
    key = str(target).strip().lower()
    if key not in SPEECH_TARGETS:
        raise ValueError(
            f"unknown speech target {target!r}; expected one of {sorted(SPEECH_TARGETS)}"
        )
    return list(SPEECH_TARGETS[key])


# ---- Clean-room Speaker / Voice Identity Bank & Zero-Init Conditioner --------


@dataclass(frozen=True)
class SpeakerProfile:
    """Registered voice identity with mandatory commercial rights provenance."""

    name: str
    embedding: torch.Tensor
    rights_verified: bool = False
    license_note: str = ""
    rights_evidence_ref: str = ""


class SpeakerBank:
    """Hot-swappable speaker timbre bank for Film multi-speaker & Avatar voice lines.

    Requires an explicit rights attestation and external evidence reference.
    This checks presence, not authenticity or legal sufficiency of evidence.
    """

    def __init__(self) -> None:
        self.entries: dict[str, SpeakerProfile] = {}

    def register(
        self,
        name: str,
        embedding: torch.Tensor,
        *,
        rights_verified: bool = False,
        license_note: str = "",
        rights_evidence_ref: str = "",
    ) -> SpeakerProfile:
        if (rights_verified is not True or not isinstance(license_note, str)
                or not license_note.strip() or not isinstance(rights_evidence_ref, str)
                or not rights_evidence_ref.strip()):
            raise ValueError(
                f"refusing to register speaker {name!r} without verified commercial voice rights"
            )
        if embedding.ndim not in {1, 2}:
            raise ValueError(
                f"speaker embedding must be 1-D or 2-D, got {tuple(embedding.shape)}"
            )
        profile = SpeakerProfile(
            name=name,
            embedding=embedding,
            rights_verified=True,
            license_note=license_note,
            rights_evidence_ref=rights_evidence_ref,
        )
        self.entries[name] = profile
        return profile

    def swap(self, name: str) -> torch.Tensor:
        """Hot-swap active speaker timbre embedding by name."""
        if name not in self.entries:
            raise KeyError(f"unknown speaker: {name}")
        return self.entries[name].embedding


class SpeakerConditioner(nn.Module):
    """Zero-initialized speaker timbre conditioner for :class:`AudioDiT`.

    Projects a speaker embedding ``(B, speaker_dim)`` into the audio DiT
    conditioning space ``(B, cond_dim)`` with a zero-initialized output layer,
    so attaching speaker conditioning to a pretrained AudioDiT is an exact
    step-0 identity and preserves CFG (passing ``speaker_emb=None`` or zeroed
    rows on CFG drop leaves ``cond`` untouched).
    """

    def __init__(self, speaker_dim: int = 256, cond_dim: int = 1024):
        super().__init__()
        self.speaker_dim = int(speaker_dim)
        self.cond_dim = int(cond_dim)
        self.norm = nn.LayerNorm(self.speaker_dim)
        self.fc1 = nn.Linear(self.speaker_dim, self.cond_dim)
        self.act = nn.SiLU()
        self.fc2 = nn.Linear(self.cond_dim, self.cond_dim)
        nn.init.zeros_(self.fc2.weight)
        nn.init.zeros_(self.fc2.bias)

    def forward(
        self,
        cond: torch.Tensor,
        speaker_emb: torch.Tensor | None = None,
        *,
        drop_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Add projected speaker timbre onto ``cond`` ``(B, cond_dim)``."""
        if speaker_emb is None:
            return cond
        if speaker_emb.ndim == 1:
            speaker_emb = speaker_emb[None, :].expand(cond.shape[0], -1)
        if speaker_emb.shape != (cond.shape[0], self.speaker_dim):
            raise ValueError(
                f"expected speaker_emb ({cond.shape[0]}, {self.speaker_dim}), "
                f"got {tuple(speaker_emb.shape)}"
            )
        delta = self.fc2(self.act(self.fc1(self.norm(speaker_emb.to(dtype=cond.dtype)))))
        if drop_mask is not None and bool(drop_mask.any()):
            mask = (~drop_mask.to(device=cond.device)).to(dtype=delta.dtype)[:, None]
            delta = delta * mask
        return cond + delta
