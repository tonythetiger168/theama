#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Compare two scores.jsonl files clip by clip: before vs after training (CPU).

    python scripts/compare_scores.py --before eval/base/scores.jsonl \
        --after eval/theama/scores.jsonl --out eval/compare.json

Rows are matched by prompt id. This is the reward model grading a model that
was trained to please it, so a win here is necessary, not sufficient: the
acceptance test in docs/training-plan.md is a blind human comparison.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def load(path: str) -> dict[str, dict]:
    rows = [json.loads(x) for x in Path(path).read_text(encoding="utf-8").splitlines() if x.strip()]
    return {r["prompt_id"]: r for r in rows if isinstance(r.get("overall"), (int, float))}


def compare(before: dict[str, dict], after: dict[str, dict]) -> dict:
    ids = sorted(before.keys() & after.keys())
    if not ids:
        raise ValueError("no prompt was scored on both sides")
    diffs = {i: after[i]["overall"] - before[i]["overall"] for i in ids}
    dims = sorted(set.intersection(*(set(r[i].get("dims") or {}) for r in (before, after) for i in ids)))
    return {
        "prompts": len(ids),
        "unmatched": sorted(before.keys() ^ after.keys()),
        "after_wins": sum(d > 0 for d in diffs.values()),
        "mean_overall_change": sum(diffs.values()) / len(ids),
        "mean_dim_change": {
            d: sum(after[i]["dims"][d] - before[i]["dims"][d] for i in ids) / len(ids) for d in dims
        },
        "per_prompt": diffs,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--before", required=True)
    ap.add_argument("--after", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    try:
        report = compare(load(args.before), load(args.after))
    except (OSError, ValueError) as exc:
        print(str(exc), file=sys.stderr)
        return 1
    Path(args.out).write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({k: v for k, v in report.items() if k != "per_prompt"}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
