#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Check a scorer against human A/B choices (CPU). Exit 0 only when it passes.

    python scripts/validate_scorer.py --scores scores.vjepa.jsonl \
        --labels labels.jsonl --out vjepa_validation.json

Pass the report to make_pref_pairs.py --validation to use V-JEPA scores there.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from theama.reward.human_pairs import evaluate, parse_labels  # noqa: E402
from theama.reward.score_check import validate_scores  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scores", required=True)
    ap.add_argument("--labels", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    try:
        rows = validate_scores(Path(args.scores).read_text(encoding="utf-8"))["usable_rows"]
        labels = parse_labels(Path(args.labels).read_text(encoding="utf-8"))
        tags = {r.get("reward") for r in rows}
        if len(tags) != 1:
            raise ValueError(f"scores must come from exactly one scorer, found {len(tags)}")
        report = evaluate(rows, labels, tags.pop())
    except (OSError, ValueError, KeyError) as exc:
        print(f"{type(exc).__name__}: {exc}", file=sys.stderr)
        return 2
    Path(args.out).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
