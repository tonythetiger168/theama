#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Screen an A/V manifest on the two safety gates: adult content + minors (CPU).

    python scripts/annotate_safety.py --manifest data/av_manifest.jsonl \
        --out data/av_manifest.safety.jsonl \
        --quarantine data/av_manifest.quarantine.jsonl \
        [--sidecar data/safety_labels.jsonl] \
        [--classifier my_pkg.safety:build --classifier-name my-clf-v1] \
        [--thresholds configs/safety_thresholds.json]

Fills ``nsfw`` / ``minor_present`` per row with provenance (see
:mod:`theama.data.safety`). Rows flagged true go to ``--quarantine`` (never
to ``--out``). Then gate the result before real-data training::

    python scripts/check_av_manifest.py --manifest data/av_manifest.safety.jsonl \
        --require-safety-flags --write-filtered data/av_manifest.safe.jsonl

Prints a JSON report. Exit code 0 on success, 1 on bad input.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from theama.data.safety import (  # noqa: E402
    annotate_safety,
    load_classifier,
    load_sidecar,
    load_thresholds,
)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--out", required=True, help="screened manifest (no flagged rows)")
    ap.add_argument("--quarantine", default=None,
                    help="where rows flagged nsfw/minor_present true are written "
                         "for human review (omitted: counted only)")
    ap.add_argument("--sidecar", default=None,
                    help="human labels jsonl: source, nsfw, minor_present, reviewer")
    ap.add_argument("--classifier", default=None,
                    help="optional plug-in 'module:factory' returning a callable "
                         "sample -> {'nsfw': p, 'minor_present': p}")
    ap.add_argument("--classifier-name", default="classifier",
                    help="name recorded in safety_provenance")
    ap.add_argument("--thresholds", default=None,
                    help="JSON {flag: {lo, hi}}; may only be stricter than defaults")
    args = ap.parse_args()

    try:
        sidecar = load_sidecar(args.sidecar) if args.sidecar else None
        thresholds = load_thresholds(args.thresholds)
        classifier = load_classifier(args.classifier) if args.classifier else None
        report = annotate_safety(
            args.manifest,
            args.out,
            quarantine_path=args.quarantine,
            sidecar=sidecar,
            classifier=classifier,
            classifier_name=args.classifier_name,
            thresholds=thresholds,
        )
    except (ValueError, FileNotFoundError, ImportError, AttributeError) as exc:
        print(str(exc), file=sys.stderr)
        return 1
    summary = report.as_dict()
    summary["written"] = args.out
    if args.quarantine:
        summary["quarantine"] = args.quarantine
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
