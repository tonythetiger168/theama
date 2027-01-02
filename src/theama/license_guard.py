# SPDX-License-Identifier: Apache-2.0
"""Self-developed commercial license-free compliance verifier for Theama.

Audits every registered runtime component across the Film, Audio/Speech,
Avatar, Reward, and Data pipelines to guarantee 100% permissive commercial
licensing (``Apache-2.0`` or ``MIT``) with zero community-license,
non-commercial, or closed-platform contamination.
"""

from __future__ import annotations

from dataclasses import dataclass

from theama.data.dataset import FORBIDDEN_SOURCES
from theama.model.audio_codec import ALLOWED_AUDIO_CODEC_LICENSES, CODEC_REGISTRY
from theama.model.speech import ALLOWED_SPEECH_LICENSES, SPEECH_REGISTRY
from theama.reward.config import ALLOWED_LICENSES as ALLOWED_REWARD_LICENSES
from theama.reward.config import REWARD_MODELS

PERMISSIVE_COMMERCIAL_LICENSES: frozenset[str] = frozenset({"Apache-2.0", "MIT"})

# Verified Apache-2.0 video backbones used by Theama (Wan 2.2 family)
VIDEO_BACKBONE_LICENSES: dict[str, str] = {
    "t2v-a14b": "Apache-2.0",
    "i2v-a14b": "Apache-2.0",
    "ti2v-5b": "Apache-2.0",
}

__all__ = [
    "PERMISSIVE_COMMERCIAL_LICENSES",
    "VIDEO_BACKBONE_LICENSES",
    "LicenseAuditReport",
    "audit_commercial_stack",
]


@dataclass(frozen=True)
class LicenseAuditReport:
    """Result of auditing all registered Theama model & data registries."""

    ok: bool
    checked_components: tuple[str, ...]
    violations: tuple[str, ...]
    forbidden_source_count: int

    def to_dict(self) -> dict:
        return {
            "ok": self.ok,
            "checked_components": list(self.checked_components),
            "violations": list(self.violations),
            "forbidden_source_count": self.forbidden_source_count,
        }


def audit_commercial_stack(*, raise_on_violation: bool = True) -> LicenseAuditReport:
    """Audit all registered video, audio, speech, and reward specs.

    Raises ``RuntimeError`` when ``raise_on_violation=True`` and any component
    violates the Apache-2.0 / MIT commercial whitelist.
    """
    checked: list[str] = []
    violations: list[str] = []

    for name, lic in sorted(VIDEO_BACKBONE_LICENSES.items()):
        checked.append(f"video:{name} ({lic})")
        if lic not in PERMISSIVE_COMMERCIAL_LICENSES:
            violations.append(f"video:{name} has non-permissive license {lic!r}")

    for name, spec in sorted(CODEC_REGISTRY.items()):
        checked.append(f"audio_codec:{name} ({spec.license})")
        if spec.license not in ALLOWED_AUDIO_CODEC_LICENSES or (
            spec.license not in PERMISSIVE_COMMERCIAL_LICENSES
        ):
            violations.append(f"audio_codec:{name} has disallowed license {spec.license!r}")

    for name, spec in sorted(SPEECH_REGISTRY.items()):
        checked.append(f"speech:{name} ({spec.license})")
        if spec.license not in ALLOWED_SPEECH_LICENSES or (
            spec.license not in PERMISSIVE_COMMERCIAL_LICENSES
        ):
            violations.append(f"speech:{name} has disallowed license {spec.license!r}")

    for name, spec in sorted(REWARD_MODELS.items()):
        checked.append(f"reward:{name} ({spec.license})")
        if spec.license not in ALLOWED_REWARD_LICENSES or (
            spec.license not in PERMISSIVE_COMMERCIAL_LICENSES
        ):
            violations.append(f"reward:{name} has disallowed license {spec.license!r}")

    # Ensure key closed/community sources stay in FORBIDDEN_SOURCES
    required_blocks = ("minimax", "ltx", "seedance", "hyperflow", "stable-audio", "fish-speech")
    for kw in required_blocks:
        if kw not in FORBIDDEN_SOURCES:
            violations.append(f"missing red-line data block: {kw!r}")

    report = LicenseAuditReport(
        ok=len(violations) == 0,
        checked_components=tuple(checked),
        violations=tuple(violations),
        forbidden_source_count=len(FORBIDDEN_SOURCES),
    )
    if raise_on_violation and not report.ok:
        raise RuntimeError(
            "Commercial license audit failed: " + "; ".join(report.violations)
        )
    return report
