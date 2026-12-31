#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""How many training prompts fit in the time left, from the smoke's timings.

    python scripts/plan_v0_run.py --smoke DIR --minutes-left 700 ...

Prints one integer. Exits 1 when fewer than --min-prompts fit, so a pod that
turns out too slow stops before the expensive part.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def prompts_that_fit(clip_s: float, micro_s: float, seconds_left: float, *, candidates: int,
                     eval_prompts: int, micro_steps: int, max_prompts: int) -> int:
    """Per clip: render plus a 15 s allowance for scoring and encoding. 15% spare."""
    budget = seconds_left * 0.85 - micro_steps * micro_s - 2 * eval_prompts * (clip_s + 15)
    return max(0, min(max_prompts, int(budget // (candidates * (clip_s + 15)))))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", required=True, help="smoke output directory")
    ap.add_argument("--minutes-left", type=float, required=True)
    ap.add_argument("--candidates", type=int, required=True)
    ap.add_argument("--eval-prompts", type=int, required=True)
    ap.add_argument("--micro-steps", type=int, required=True)
    ap.add_argument("--max-prompts", type=int, required=True)
    ap.add_argument("--min-prompts", type=int, default=16)
    args = ap.parse_args()

    smoke = Path(args.smoke)
    # The first clip includes the model load; the fastest one does not.
    clips = [json.loads(x)["seconds"] for p in smoke.glob("candidates/*/manifest.jsonl")
             for x in p.read_text().splitlines() if x.strip()]
    curve = json.loads((smoke / "run" / "dpo_metrics.json").read_text())["curve"]
    clip_s = min(clips)
    micro_s = min(c["seconds"] for c in curve) / 4  # grad_accum in dpo_theama_v0.yaml
    n = prompts_that_fit(clip_s, micro_s, args.minutes_left * 60, candidates=args.candidates,
                         eval_prompts=args.eval_prompts, micro_steps=args.micro_steps,
                         max_prompts=args.max_prompts)
    print(f"clip {clip_s:.0f} s, training pair {micro_s:.1f} s, "
          f"{args.minutes_left:.0f} min left -> {n} prompts", file=sys.stderr)
    if n < args.min_prompts:
        print(f"fewer than {args.min_prompts} prompts fit; stopping", file=sys.stderr)
        return 1
    print(n)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
