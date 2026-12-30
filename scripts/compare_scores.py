#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Compare two scores.jsonl files clip by clip: before vs after training (CPU).

    python scripts/compare_scores.py --before eval/base/scores.jsonl \
        --after eval/theama/scores.jsonl \\
        --prompts eval/t2v_v1.jsonl --limit 12 --out eval/compare.json

The prompts are fixed in advance: every one needs exactly one finite score per
side, from the same reward model and a clip with the same seed (manifest.jsonl
next to the clip). Anything else makes the result "inconclusive" and the exit
status 1; there is no average over whatever happened to work.

This is the reward model grading a model that was trained to please it, so a
win here is necessary, not sufficient: the acceptance test in
docs/training-plan.md is a blind human comparison.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path


def read_jsonl(path: str | Path) -> list[dict]:
    return [json.loads(x) for x in Path(path).read_text(encoding="utf-8").splitlines() if x.strip()]


def clip_seed(video: str) -> int | None:
    """Seed recorded by gen_candidates.py for .../<prompt_id>/cand_<k>.mp4."""
    clip = Path(video)
    try:
        rows = read_jsonl(clip.parent / "manifest.jsonl")
    except OSError:
        return None
    seeds = [r["seed"] for r in rows if f"cand_{r['candidate']}" == clip.stem]
    return seeds[-1] if seeds else None


def _finite(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def check(expected: dict[str, str], before: list[dict], after: list[dict]) -> list[str]:
    """Reasons why the two score files are not a complete matched comparison."""
    problems, sides = [], {}
    for side, rows in (("before", before), ("after", after)):
        sides[side] = {}
        for pid in sorted({r.get("prompt_id") for r in rows} - expected.keys(), key=str):
            problems.append(f"{side}: unexpected prompt {pid}")
        for pid, prompt in expected.items():
            found = [r for r in rows if r.get("prompt_id") == pid]
            if len(found) != 1:
                problems.append(f"{side}: {pid} has {len(found)} rows, expected 1")
                continue
            row = found[0]
            dims = row.get("dims") or {}
            if not dims or not all(map(_finite, [row.get("overall"), *dims.values()])):
                problems.append(f"{side}: {pid} has a missing or non-finite score")
                continue
            if row.get("prompt") != prompt:
                problems.append(f"{side}: {pid} was scored against another prompt text")
            sides[side][pid] = row
    for pid in sides["before"].keys() & sides["after"].keys():
        b, a = sides["before"][pid], sides["after"][pid]
        if b.get("reward") != a.get("reward") or b["dims"].keys() != a["dims"].keys():
            problems.append(f"{pid}: the two sides were scored differently")
        seeds = clip_seed(b["video"]), clip_seed(a["video"])
        if None in seeds or seeds[0] != seeds[1]:
            problems.append(f"{pid}: seeds do not match: {seeds}")
    return problems


def compare(expected: dict[str, str], before: list[dict], after: list[dict]) -> dict:
    problems = check(expected, before, after)
    if problems or not expected:
        return {"status": "inconclusive", "problems": problems or ["no prompts"]}
    b, a = ({r["prompt_id"]: r for r in rows} for rows in (before, after))
    diffs = {i: a[i]["overall"] - b[i]["overall"] for i in expected}
    dims = sorted(next(iter(b.values()))["dims"])
    return {
        "status": "complete",
        "meaning": "reward-model scores only; not a quality or A/V-sync acceptance",
        "prompts": len(expected),
        "after_wins": sum(d > 0 for d in diffs.values()),
        "mean_overall_change": sum(diffs.values()) / len(diffs),
        "mean_dim_change": {
            d: sum(a[i]["dims"][d] - b[i]["dims"][d] for i in expected) / len(diffs) for d in dims
        },
        "per_prompt": diffs,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--before", required=True)
    ap.add_argument("--after", required=True)
    ap.add_argument("--prompts", required=True)
    ap.add_argument("--limit", type=int, required=True, help="the first N prompts are expected")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    expected = {r["id"]: r["prompt"] for r in read_jsonl(args.prompts)[: args.limit]}
    try:
        report = compare(expected, read_jsonl(args.before), read_jsonl(args.after))
    except (OSError, ValueError) as exc:
        report = {"status": "inconclusive", "problems": [str(exc)]}
    Path(args.out).write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({k: v for k, v in report.items() if k != "per_prompt"}, indent=2))
    return 0 if report["status"] == "complete" else 1


if __name__ == "__main__":
    raise SystemExit(main())
