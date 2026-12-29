#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Score generated clips with V-JEPA 2.1 predictive surprise (GPU).

    git clone https://github.com/facebookresearch/vjepa2 /workspace/vjepa2
    git -C /workspace/vjepa2 checkout 204698b45b3712590f06245fbfba32d3be539812
    python scripts/score_vjepa.py --videos dpo_out/candidates \
        --vjepa-repo /workspace/vjepa2 --checkpoint /workspace/vjepa2_1_vitg_384.pt

Writes <videos>/scores.vjepa.jsonl in the scores.jsonl row format. Scored
clips are skipped on a re-run while their bytes and prompt are unchanged; rows
for replaced clips move to scores.vjepa.stale.jsonl. Failed clips are retried.
Exit code 1 when any clip failed. The scores are diagnostic until validate_scorer.py passes.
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

from theama.reward.media import file_sha256  # noqa: E402
from theama.reward.score import load_successful_scores, summarize_scores  # noqa: E402
from theama.reward.vjepa import (  # noqa: E402
    VARIANTS,
    VJEPAConfig,
    VJEPAScorer,
    reward_tag,
)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--videos", required=True)
    ap.add_argument("--prompts", default=str(ROOT / "eval" / "t2v_v1.jsonl"))
    ap.add_argument("--vjepa-repo", required=True)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--variant", choices=sorted(VARIANTS), default="giant")
    ap.add_argument("--fps", type=int, default=VJEPAConfig.fps)
    ap.add_argument("--context-frames", type=int, default=VJEPAConfig.context_frames)
    ap.add_argument("--target-frames", type=int, default=VJEPAConfig.target_frames)
    ap.add_argument("--stride", type=int, default=VJEPAConfig.stride)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--out", default=None, help="default: <videos>/scores.vjepa.jsonl")
    args = ap.parse_args()

    try:
        config = VJEPAConfig(
            args.variant, args.fps, args.context_frames, args.target_frames, args.stride
        )
    except ValueError as exc:
        ap.error(str(exc))
    if not Path(args.checkpoint).is_file():
        ap.error(f"checkpoint not found: {args.checkpoint}")
    tag = reward_tag(config, args.checkpoint)
    lines = Path(args.prompts).read_text(encoding="utf-8").splitlines()
    prompts = {r["id"]: r["prompt"] for r in map(json.loads, filter(str.strip, lines))}
    items = collect(Path(args.videos), prompts)[: args.limit]
    if not items:
        print("no MP4s matched to eval prompts", file=sys.stderr)
        return 1

    out = Path(args.out) if args.out else Path(args.videos) / "scores.vjepa.jsonl"
    kept = load_successful_scores(out, reward=tag)
    if out.exists():
        others = [
            line for line in out.read_text(encoding="utf-8").splitlines()
            if line.strip() and json.loads(line).get("reward") != tag
        ]
        if others:
            print(f"{out} holds scores from other settings, weights or code; use another --out",
                  file=sys.stderr)
            return 1
    # A stored score counts only for the same bytes and the same prompt.
    digests = {}
    for _, video, _ in items:
        digests[video] = file_sha256(video)
    current = {(pid, video, prompt, digests[video]) for pid, video, prompt in items}
    stale = {
        video: row for video, row in kept.items()
        if video in digests
        and (row["prompt_id"], video, row["prompt"], row.get("video_sha256")) not in current
    }
    if stale:
        history = out.with_name(out.stem + ".stale.jsonl")
        with history.open("a", encoding="utf-8") as fh:
            for row in stale.values():
                fh.write(json.dumps(row) + "\n")
        print(f"{len(stale)} clip(s) or prompt(s) changed, scoring again; old rows -> {history}")
        kept = {video: row for video, row in kept.items() if video not in stale}
    todo = [item for item in items if item[1] not in kept]
    print(f"{len(items)} clips matched, {len(todo)} to score, tag {tag}")

    rows = list(kept.values())
    if todo:
        scorer = VJEPAScorer(args.vjepa_repo, args.checkpoint, config, args.device)
        scorer.load()
        with out.open("w", encoding="utf-8") as fh:
            for row in rows:
                fh.write(json.dumps(row) + "\n")
            for prompt_id, video, prompt in todo:
                row = {"prompt_id": prompt_id, "prompt": prompt, "video": video,
                       "video_sha256": digests[video], "reward": tag}
                try:
                    result = scorer.score(video, prompt).as_dict()
                    if file_sha256(video) != digests[video]:
                        raise RuntimeError("clip changed while it was being scored")
                    row.update(result)
                    print(f"{prompt_id} {Path(video).name}: {row['overall']:.4f}", flush=True)
                except Exception as exc:  # one bad clip must not lose the run
                    row["error"] = f"{type(exc).__name__}: {exc}"
                    print(f"{prompt_id} {Path(video).name}: FAILED ({row['error']})",
                          file=sys.stderr, flush=True)
                fh.write(json.dumps(row) + "\n")
                fh.flush()
                rows.append(row)

    summary = {"reward": tag, **summarize_scores(rows)}
    out.with_name(out.stem + ".summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary))
    return 1 if summary["failed"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
