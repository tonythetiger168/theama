#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Validate an A/V data-card manifest against schema + license red lines (CPU).

    python scripts/check_av_manifest.py --manifest data/av_manifest.jsonl

Exit code 0 when every row is usable, 1 otherwise (schema violations, bad
JSON, or forbidden sources such as MiniMax H3 / LTX). Prints a JSON summary
and, with ``--show-errors``, every rejected row. Intended for CI gating and
pre-launch checks; the training dataset loader applies the same rules.

Quality-flag filtering (opt-in, docs/seedance-lessons.md P0-3)::

    python scripts/check_av_manifest.py --manifest data/av_manifest.jsonl \
        --drop-burned-subtitles --drop-bgm --annotate-no-bgm \
        --write-filtered data/av_manifest.filtered.jsonl

Safety gate (docs/adult-content-survey-2026-12.md; run before real-data
training)::

    python scripts/check_av_manifest.py --manifest data/av_manifest.jsonl \
        --require-safety-flags --write-filtered data/av_manifest.safe.jsonl

Rows flagged ``nsfw``/``minor_present`` true are always rejected (exit 1).
With ``--require-safety-flags`` every row must also be screened ``false`` on
both flags: unscreened rows fail the check, or are dropped from the
``--write-filtered`` output (which then contains only cleared rows).

Without ``--write-filtered`` the drop options are a dry run (counts only).
Feed the filtered manifest to *every* encode script so indices stay aligned.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from theama.data.dataset import load_manifest  # noqa: E402
from theama.data.manifest_filter import FilterOptions, filter_manifest  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True, help="jsonl data-card manifest")
    ap.add_argument(
        "--show-errors",
        action="store_true",
        help="print every rejected row (lineno/kind/message/raw)",
    )
    ap.add_argument("--drop-burned-subtitles", action="store_true",
                    help="drop rows flagged burned_subtitles: true")
    ap.add_argument("--drop-bgm", action="store_true",
                    help="drop rows flagged has_bgm: true")
    ap.add_argument("--drop-music-only", action="store_true",
                    help="drop rows flagged music_only: true")
    ap.add_argument("--drop-unknown", action="store_true",
                    help="with a --drop-* option, also drop rows where that "
                         "flag is unannotated (null/missing)")
    ap.add_argument("--annotate-no-bgm", action="store_true",
                    help='append "No background music." to the audio caption '
                         "of rows flagged has_bgm: false")
    ap.add_argument("--write-filtered", metavar="PATH", default=None,
                    help="write the kept rows to a new manifest")
    ap.add_argument("--down-weight", metavar="W", type=float, default=None,
                    help="instead of dropping, keep flagged rows with this "
                         "weight in (0, 1] stamped into the row (requires at "
                         "least one --drop-* flag; the joint trainer applies "
                         "it per-row to the losses)")
    ap.add_argument("--require-safety-flags", action="store_true",
                    help="fail-closed safety gate: every row must be screened "
                         "nsfw: false and minor_present: false; unscreened "
                         "rows fail the check, or are dropped from "
                         "--write-filtered output")
    args = ap.parse_args()

    try:
        report = load_manifest(args.manifest, strict=False)
    except FileNotFoundError as exc:
        print(str(exc), file=sys.stderr)
        return 1

    summary = report.summary()
    options = FilterOptions(
        drop_burned_subtitles=args.drop_burned_subtitles,
        drop_bgm=args.drop_bgm,
        drop_music_only=args.drop_music_only,
        drop_unknown=args.drop_unknown,
        annotate_no_bgm=args.annotate_no_bgm,
        down_weight=args.down_weight,
        require_safety=args.require_safety_flags,
    )
    filtering = args.write_filtered is not None or options != FilterOptions()
    if filtering:
        try:
            filter_report = filter_manifest(args.manifest, args.write_filtered, options)
        except ValueError as exc:
            print(str(exc), file=sys.stderr)
            return 1
        summary["filter"] = filter_report.as_dict()
        if args.write_filtered:
            summary["filter"]["written"] = args.write_filtered
    print(json.dumps(summary, indent=2))
    if args.show_errors:
        for err in report.errors:
            print(json.dumps(err.as_dict()), file=sys.stderr)

    unscreened = 0
    if args.require_safety_flags:
        unscreened = sum(1 for s in report.samples if not s.safety_cleared)
    if report.errors:
        forbidden = sum(1 for e in report.errors if e.kind == "forbidden_source")
        unsafe = sum(1 for e in report.errors if e.kind == "safety_red_line")
        print(
            f"manifest rejected {len(report.errors)} row(s)"
            + (f" incl. {forbidden} license-red-line source(s)" if forbidden else "")
            + (f" incl. {unsafe} safety-red-line row(s)" if unsafe else ""),
            file=sys.stderr,
        )
        return 1
    if unscreened and args.write_filtered is None:
        print(
            f"safety gate: {unscreened} row(s) not screened nsfw/minor_present "
            "false; annotate them (scripts/annotate_safety.py) or write a "
            "filtered manifest with --write-filtered",
            file=sys.stderr,
        )
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
