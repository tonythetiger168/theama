#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Build an offline review page for ~50 annotated clips (CPU, no network).

    python scripts/make_review_sheet.py --manifest data/av/manifest.annotated.jsonl \
        --out data/av/review --n 50

Open ``<out>/review.html`` in a browser on the machine that has the media
(paths are relative to --out; nothing is copied or uploaded). For each clip:
play video+audio together, answer has_bgm / music_only / burned_subtitles,
fix the suggested English audio caption, then click "下載 review.jsonl".
That file is the sidecar for calibrate_annotations.py and
annotate_av_manifest.py --sidecar. Answers autosave in the browser.

The sample is stratified over the heuristic (has_bgm, burned_subtitles)
labels so rare positives and unknowns are covered.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from theama.data.annotation_review import (  # noqa: E402
    load_annotated_rows,
    select_review_sample,
    write_review_page,
)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--manifest", required=True,
                    help="annotated manifest (annotate_av_manifest.py output)")
    ap.add_argument("--out", required=True, help="directory for review.html")
    ap.add_argument("--n", type=int, default=50, help="clips to review (default 50)")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    try:
        rows = load_annotated_rows(args.manifest)
    except FileNotFoundError as exc:
        print(str(exc), file=sys.stderr)
        return 1
    if not rows:
        print("manifest has no valid rows", file=sys.stderr)
        return 1
    if not any((r.row.get("annotation") or {}) for r in rows):
        print("warning: rows carry no 'annotation' — run annotate_av_manifest.py first "
              "so calibration has detector scores", file=sys.stderr)
    sample = select_review_sample(rows, n=args.n, seed=args.seed)
    page = write_review_page(sample, args.out)
    buckets: dict[str, int] = {}
    for r in sample:
        key = f"has_bgm={r.label('has_bgm')},subs={r.label('burned_subtitles')}"
        buckets[key] = buckets.get(key, 0) + 1
    print(json.dumps({"rows": len(rows), "sampled": len(sample),
                      "buckets": dict(sorted(buckets.items())), "page": str(page)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
