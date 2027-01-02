#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Build an offline A/B page for blind human comparisons (CPU).

    python scripts/make_compare_sheet.py --videos dpo_out/candidates --count 120

Writes three things that belong together:

  compare.html           the page; its download button saves labels.jsonl
  compare_media/         the clips it plays, copied and named by SHA-256
  compare.manifest.json  the frozen list of pairs; labels are tied to its digest

An existing manifest is never overwritten. The default of 120 pairs leaves room
for ties above the 100-pair gate.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from score_eval_set import collect  # noqa: E402

from theama.reward.human_pairs import (  # noqa: E402
    add_repeats,
    render_page,
    sample_pairs,
    text_sha256,
)
from theama.reward.media import freeze  # noqa: E402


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
    out = Path(args.out) if args.out else Path(args.videos) / "compare.html"
    manifest = out.with_name(out.stem + ".manifest.json")
    if manifest.exists() or out.exists():
        print(f"{manifest} is frozen; use another --out for a new comparison", file=sys.stderr)
        return 1
    media = out.with_name(out.stem + "_media")
    items = [
        (prompt_id, video, prompt, freeze(video, media))
        for prompt_id, video, prompt in collect(Path(args.videos), prompts)
    ]
    pairs = sample_pairs(items, args.count, args.seed)
    if not pairs:
        print("no prompt has two or more different clips to compare", file=sys.stderr)
        return 1
    found = len(pairs)
    pairs = add_repeats(pairs, args.repeats, args.seed)
    text = json.dumps({"seed": args.seed, "pairs": pairs}, ensure_ascii=False, indent=1) + "\n"
    revision = text_sha256(text)
    manifest.write_text(text, encoding="utf-8", newline="\n")
    out.write_text(render_page(pairs, revision, media.name), encoding="utf-8")
    print(f"wrote {len(pairs)} pairs -> {out}")
    print(f"holdout manifest {manifest} sha256 {revision}")
    if found < args.count:
        print(f"only {found} of {args.count} pairs available", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
