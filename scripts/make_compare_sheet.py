#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Build an offline A/B page for blind human comparisons (CPU).

    python scripts/make_compare_sheet.py --videos dpo_out/candidates --count 120

Writes <videos>/compare.html; keep it next to the clips and open it in a
browser. Its download button saves labels.jsonl for validate_scorer.py. The
default of 120 leaves room for ties above the 100-pair gate.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path
from urllib.parse import quote

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from score_eval_set import collect  # noqa: E402

from theama.reward.human_pairs import add_repeats, render_page, sample_pairs  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--videos", required=True)
    ap.add_argument("--prompts", default=str(ROOT / "eval" / "t2v_v1.jsonl"))
    ap.add_argument("--count", type=int, default=120)
    ap.add_argument("--repeats", type=int, default=10,
                    help="pairs shown again with sides swapped (consistency check)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=None, help="default: <videos>/compare.html")
    args = ap.parse_args()

    lines = Path(args.prompts).read_text(encoding="utf-8").splitlines()
    prompts = {r["id"]: r["prompt"] for r in map(json.loads, filter(str.strip, lines))}
    pairs = sample_pairs(collect(Path(args.videos), prompts), args.count, args.seed)
    if not pairs:
        print("no prompt has two or more clips to compare", file=sys.stderr)
        return 1
    found = len(pairs)
    pairs = add_repeats(pairs, args.repeats, args.seed)
    out = Path(args.out) if args.out else Path(args.videos) / "compare.html"
    for pair in pairs:
        for side in "ab":
            rel = os.path.relpath(pair[f"video_{side}"], out.parent)
            pair[f"src_{side}"] = quote(Path(rel).as_posix())
    key = hashlib.sha256(json.dumps(pairs).encode()).hexdigest()[:12]
    out.write_text(render_page(pairs, key), encoding="utf-8")
    print(f"wrote {len(pairs)} pairs -> {out}")
    if found < args.count:
        print(f"only {found} of {args.count} pairs available", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
