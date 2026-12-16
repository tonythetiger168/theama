# SPDX-License-Identifier: Apache-2.0
"""Filtered-manifest writer for the Seedance-lesson P0-3 quality flags.

``scripts/check_av_manifest.py --drop-burned-subtitles --drop-bgm
[--drop-music-only] [--drop-unknown] [--annotate-no-bgm] --write-filtered OUT``
drops flagged rows before encoding so hard-coded subtitles / background music
never reach training, and optionally appends the no-BGM marker to the audio
caption of rows flagged ``has_bgm: false``. All options are opt-in; with
default options every valid row is kept and only relocated paths are written.

Safety (docs/adult-content-survey-2026-12.md): rows flagged ``nsfw`` or
``minor_present`` true never get here (the loader rejects them as a red
line). ``--require-safety-flags`` additionally drops every row that was not
screened ``false`` on both flags (``safety_unscreened``). Safety drops are
never converted into a down-weight: they are excised, not softened.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

from theama.data.dataset import SAFETY_FLAGS, load_manifest

NO_BGM_MARKER = "No background music."

# Drop precedence: a row is counted under the first matching flag only.
FLAG_ORDER = ("burned_subtitles", "has_bgm", "music_only")


@dataclass(frozen=True)
class FilterOptions:
    """Opt-in quality-flag filtering (docs/seedance-lessons.md P0-3)."""

    drop_burned_subtitles: bool = False
    drop_bgm: bool = False
    drop_music_only: bool = False
    drop_unknown: bool = False
    annotate_no_bgm: bool = False
    # Down-weight alternative to dropping (docs/seedance-lessons.md): keep the
    # flagged rows but stamp them with this weight in (0, 1] so training can
    # soften instead of excise them. Requires at least one --drop-* flag to
    # define which rows are flagged; converts every drop into keep+weight.
    down_weight: float | None = None
    # Fail-closed safety gate: drop rows not screened False on every
    # SAFETY_FLAGS entry. Never down-weighted.
    require_safety: bool = False


@dataclass
class FilterReport:
    kept: int = 0
    invalid: int = 0
    duplicates: int = 0
    dropped: dict = field(default_factory=dict)
    annotated_no_bgm: int = 0
    down_weighted: int = 0

    def as_dict(self) -> dict:
        result = {
            "kept": self.kept,
            "invalid": self.invalid,
            "duplicates": self.duplicates,
            "dropped": self.dropped,
            "annotated_no_bgm": self.annotated_no_bgm,
        }
        # Absent (not zero) when unused: the default-options report keeps its
        # long-standing exact shape for gate snapshots.
        if self.down_weighted:
            result["down_weighted"] = self.down_weighted
        return result


def _annotate_no_bgm(row: dict) -> bool:
    """Append the no-BGM marker to the audio caption (idempotent)."""
    base = row.get("audio_caption") or row["caption"]
    if base.endswith(NO_BGM_MARKER):
        return False
    row["audio_caption"] = f"{base} {NO_BGM_MARKER}"
    return True


def filter_manifest(
    manifest_path: str | Path,
    out_path: str | Path | None,
    options: FilterOptions,
) -> FilterReport:
    """Apply ``options`` to a manifest, optionally writing the kept rows.

    ``out_path=None`` is a dry run (counts only). Media paths are written
    relocated (absolute) so the filtered manifest is valid from any directory;
    feed the filtered manifest to *every* downstream encode script so row
    indices stay aligned with the caches.
    """
    src, out = Path(manifest_path), Path(out_path) if out_path is not None else None
    if out is not None and src.resolve() == out.resolve():
        raise ValueError("refusing to filter a manifest in place; choose a new out path")

    if options.down_weight is not None:
        w = float(options.down_weight)
        if isinstance(options.down_weight, bool) or not 0.0 < w <= 1.0:
            raise ValueError(f"down_weight must be in (0, 1], got {options.down_weight!r}")
        if not (options.drop_burned_subtitles or options.drop_bgm
                or options.drop_music_only):
            raise ValueError(
                "down_weight needs at least one --drop-* flag to define which "
                "rows are flagged; without one it would weight nothing"
            )
        down_weight = w
    else:
        down_weight = None

    report_src = load_manifest(src)  # tolerant: bad rows counted, red lines rejected
    report = FilterReport(invalid=len(report_src.errors),
                          duplicates=report_src.duplicates)

    drop_flags = {
        "burned_subtitles": options.drop_burned_subtitles,
        "has_bgm": options.drop_bgm,
        "music_only": options.drop_music_only,
    }

    kept_rows: list[dict] = []
    for sample in report_src.samples:
        if options.require_safety and not sample.safety_cleared:
            report.dropped["safety_unscreened"] = (
                report.dropped.get("safety_unscreened", 0) + 1
            )
            continue
        drop_reason = None
        for name in FLAG_ORDER:
            if drop_flags[name] and getattr(sample, name) is True:
                drop_reason = name
                break
        if drop_reason is None and options.drop_unknown:
            for name in FLAG_ORDER:
                if drop_flags[name] and getattr(sample, name) is None:
                    drop_reason = f"{name}_unknown"
                    break
        if drop_reason is not None:
            if down_weight is None:
                report.dropped[drop_reason] = report.dropped.get(drop_reason, 0) + 1
                continue
            report.down_weighted += 1

        row = {
            "video": str(sample.video_path),
            "audio": str(sample.audio_path),
            "caption": sample.caption,
            "source": sample.source,
        }
        if sample.audio_caption:
            row["audio_caption"] = sample.audio_caption
        for name in FLAG_ORDER:
            if getattr(sample, name) is not None:
                row[name] = getattr(sample, name)
        for name in SAFETY_FLAGS:
            if getattr(sample, name) is not None:
                row[name] = getattr(sample, name)
        if sample.weight is not None:
            row["weight"] = sample.weight  # keep a stamp from an earlier pass
        if down_weight is not None and drop_reason is not None:
            row["weight"] = down_weight
        if options.annotate_no_bgm and sample.has_bgm is False:
            if _annotate_no_bgm(row):
                report.annotated_no_bgm += 1
        kept_rows.append(row)

    report.kept = len(kept_rows)
    if out is not None:
        out.parent.mkdir(parents=True, exist_ok=True)
        with out.open("w", encoding="utf-8") as fh:
            for row in kept_rows:
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    return report
