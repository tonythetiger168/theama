#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Compare human review labels with the CPU annotator; propose thresholds.

    python scripts/calibrate_annotations.py \
        --manifest data/av/manifest.annotated.jsonl \
        --sidecar data/av/review/review.jsonl \
        --write-thresholds data/av/annotate_thresholds.json

--manifest must be the annotator output *without* a sidecar (its rows hold
the heuristic labels and detector scores). Prints per-field confusion
tables (heuristic->human), heuristic accuracy, and lo/hi suggestions that
reach --precision on the reviewed clips. Only fields with status "ok" are
written; pass the file to annotate_av_manifest.py --thresholds.

Exit 0 when the comparison ran (even if a field had too few labels), 1 on
missing inputs or when no sidecar row matches the manifest.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from theama.data.annotate import load_sidecar  # noqa: E402
from theama.data.annotation_review import calibrate, load_annotated_rows  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--sidecar", required=True, help="review.jsonl from review.html")
    ap.add_argument("--precision", type=float, default=0.9,
                    help="target precision for both lo and hi (default 0.9)")
    ap.add_argument("--min-per-class", type=int, default=5,
                    help="human labels needed per class before suggesting (default 5)")
    ap.add_argument("--write-thresholds", default=None, metavar="PATH")
    args = ap.parse_args()
    try:
        rows = load_annotated_rows(args.manifest)
        sidecar = load_sidecar(args.sidecar)
    except (FileNotFoundError, ValueError) as exc:
        print(str(exc), file=sys.stderr)
        return 1
    report = calibrate(rows, sidecar, precision=args.precision,
                       min_per_class=args.min_per_class)
    if args.write_thresholds and report["thresholds"]:
        Path(args.write_thresholds).write_text(
            json.dumps(report["thresholds"], indent=2) + "\n", encoding="utf-8")
        report["written"] = args.write_thresholds
    print(json.dumps(report, indent=2, ensure_ascii=False))
    if report["reviewed"] == 0:
        print("no sidecar row matches a manifest clip (paths differ?)", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
