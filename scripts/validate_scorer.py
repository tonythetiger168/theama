#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Check a scorer against human A/B choices (CPU). Exit 0 only when it passes.

    python scripts/validate_scorer.py --scores scores.vjepa.jsonl \
        --labels labels.jsonl --manifest compare.manifest.json --out vjepa_validation.json

The report is a record for people. make_pref_pairs.py does not trust it: give it
the same three files and it repeats this check itself.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from theama.reward.human_pairs import validate_text  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scores", required=True)
    ap.add_argument("--labels", required=True)
    ap.add_argument("--manifest", required=True, help="compare.manifest.json")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    try:
        report = validate_text(
            Path(args.scores).read_text(encoding="utf-8"),
            Path(args.labels).read_text(encoding="utf-8"),
            Path(args.manifest).read_text(encoding="utf-8"),
        )
    except (OSError, ValueError, KeyError) as exc:
        print(f"{type(exc).__name__}: {exc}", file=sys.stderr)
        return 2
    Path(args.out).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
