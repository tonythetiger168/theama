#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Fill audio_caption / has_bgm / music_only / burned_subtitles on a manifest (CPU).

    python scripts/annotate_av_manifest.py --manifest data/av/manifest.jsonl \\
        --out data/av/manifest.annotated.jsonl [--sidecar data/av/review.jsonl]

Precedence per field: sidecar (human review) > value already in the manifest
> CPU heuristic (theama.data.annotate, numpy + ffmpeg decode, no weights, no
GPU). Ambiguous heuristic scores stay null (unknown). Each row gets an
``annotation`` object with the source and detector scores per field.

Never feed another model's generated output (Seedance, MiniMax H3, LTX, ...)
into this pipeline; the license red lines in CLAUDE.md still apply and
red-line rows are dropped exactly as in check_av_manifest.py.

Typical chain afterwards (docs/gpu-acceptance-runbook.md §5.3)::

    python scripts/check_av_manifest.py --manifest data/av/manifest.annotated.jsonl \\
        --drop-burned-subtitles --drop-bgm --write-filtered data/av/manifest.filtered.jsonl

Prints a JSON summary; exit 1 only if the manifest is missing or yields no
valid rows.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from theama.data.annotate import FIELDS, annotate_manifest, load_sidecar  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--manifest", required=True, help="input jsonl data-card manifest")
    ap.add_argument("--out", required=True, help="annotated manifest to write")
    ap.add_argument("--sidecar", default=None,
                    help="human-reviewed jsonl ({video, <fields>}); overrides everything")
    ap.add_argument("--fields", default=",".join(FIELDS),
                    help=f"comma-separated subset of {','.join(FIELDS)}")
    ap.add_argument("--thresholds", default=None,
                    help="calibrated thresholds JSON from calibrate_annotations.py")
    ap.add_argument("--seconds", type=float, default=5.0,
                    help="seconds of each clip to analyse (default 5, the training length)")
    args = ap.parse_args()

    fields = tuple(f.strip() for f in args.fields.split(",") if f.strip())
    try:
        sidecar = load_sidecar(args.sidecar) if args.sidecar else None
        report = annotate_manifest(
            args.manifest, args.out, fields=fields, sidecar=sidecar,
            seconds=args.seconds, thresholds=args.thresholds, progress=lambda m: print(m, file=sys.stderr, flush=True),
        )
    except (FileNotFoundError, ValueError, OSError) as exc:
        print(str(exc), file=sys.stderr)
        return 1
    summary = report.as_dict()
    summary["written"] = args.out
    print(json.dumps(summary, indent=2))
    if report.rows == 0:
        print("manifest yielded zero valid rows", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
