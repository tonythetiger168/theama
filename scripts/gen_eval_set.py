#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""M1 GPU one-click: generate the fixed 50-prompt eval set to MP4.

Local GPU usage:

    pip install -e ".[dev]"
    python scripts/gen_eval_set.py --model ti2v-5b --out eval_out/ti2v-5b
    python scripts/gen_eval_set.py --model t2v-a14b --out eval_out/t2v-a14b

Resumable: only receipt-bound, probe-valid MP4s are skipped.
Unverified existing outputs are preserved; use a fresh output directory.
Run one writer per output directory.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from theama.inference.config import DEFAULT_NEGATIVE_PROMPT, MODELS  # noqa: E402
from theama.inference.mux import mux_mp4, probe_mp4  # noqa: E402


def load_eval_set(path: Path) -> list[dict]:
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows


def _valid_duration(value, min_seconds: float) -> bool:
    return (isinstance(value, (int, float)) and not isinstance(value, bool)
            and math.isfinite(value) and value >= min_seconds)


def probe_ok(info: dict, fps: float, min_seconds: float) -> bool:
    return (
        info["video_codec"] == "h264"
        and abs(info["fps"] - fps) < 0.5
        and _valid_duration(info.get("duration"), min_seconds)
        and _valid_duration(info.get("video_duration"), min_seconds)
        and _valid_duration(info.get("audio_duration"), min_seconds)
        # Match Aevum mux QA: allow frame/AAC rounding, not truncated streams.
        and max(info["duration"], info["video_duration"], info["audio_duration"])
            - min(info["duration"], info["video_duration"], info["audio_duration"]) <= 0.15
        and info["has_audio"]
        and info["audio_codec"] == "aac"
    )


def probe_model_ok(info: dict, spec) -> bool:
    """Bind the media gate to the selected model's geometry and frame budget."""
    expected_seconds = spec.num_frames / spec.fps
    return (
        probe_ok(info, spec.fps, spec.native_seconds - 0.5)
        and type(info.get("width")) is int and info["width"] == spec.width
        and type(info.get("height")) is int and info["height"] == spec.height
        and type(info.get("video_frame_count")) is int
        and info["video_frame_count"] == spec.num_frames
        # Container and both streams must match the intended frame budget,
        # not merely each other; allow frame/AAC rounding at the mux boundary.
        and all(abs(info[key] - expected_seconds) <= 0.15
                for key in ("duration", "video_duration", "audio_duration"))
    )


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def request_sha256(row: dict, args: argparse.Namespace, spec) -> str:
    # Version 2 binds all ModelSpec fields and the default negative prompt.
    # Older receipts intentionally fail closed; their media is preserved.
    payload = {"schema": "theama.eval-request.v2", "id": row["id"],
               "prompt": row["prompt"], "model": args.model, "seed": args.seed,
               "model_path": args.model_path, "no_offload": args.no_offload,
               "spec": vars(spec), "negative_prompt": DEFAULT_NEGATIVE_PROMPT}
    return hashlib.sha256(json.dumps(payload, ensure_ascii=False, sort_keys=True,
                                      allow_nan=False, separators=(",", ":")).encode("utf-8")).hexdigest()


def resume_ok(target, receipt, request_hash, spec):
    if not isinstance(receipt, dict) or receipt.get("request_sha256") != request_hash:
        return False
    if (receipt.get("audio_source") != "synthetic_silence"
            or receipt.get("av_sync_verified") is not False):
        return False
    try:
        return (receipt.get("media_sha256") == file_sha256(target)
                and probe_model_ok(probe_mp4(target, decode_frames=True), spec))
    except Exception:
        return False


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="ti2v-5b", choices=sorted(MODELS))
    ap.add_argument("--eval-set", default=str(ROOT / "eval" / "t2v_v1.jsonl"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=None, help="only first N prompts")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--model-path", default=None,
                    help="local Diffusers checkout; default resolves the HF repo id")
    ap.add_argument("--no-offload", action="store_true",
                    help="keep the whole pipeline on GPU (fast, needs 40GB+ for A14B)")
    args = ap.parse_args()

    spec = MODELS[args.model]
    if spec.task == "i2v":
        raise SystemExit(
            "I2V eval needs conditioning frames; T2V eval set is text-only. "
            "Use --model ti2v-5b (its TI2V weights run text-only) for now."
        )
    rows = load_eval_set(Path(args.eval_set))
    if args.limit:
        rows = rows[: args.limit]
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    manifest_path = out_dir / "manifest.jsonl"
    receipts = {}
    if manifest_path.exists():
        for rec in load_eval_set(manifest_path):
            if rec["id"] in receipts:
                raise SystemExit("Duplicate manifest ID; use a fresh output directory.")
            receipts[rec["id"]] = rec
    if not rows or len({row["id"] for row in rows}) != len(rows):
        raise SystemExit("Empty eval set or duplicate case ID.")

    pending = []
    for row in rows:
        target = out_dir / f"{row['id']}.mp4"
        if target.exists() or row["id"] in receipts:
            if resume_ok(target, receipts.get(row["id"]),
                         request_sha256(row, args, spec), spec):
                print(f"[skip] {row['id']} already OK")
                continue
            raise SystemExit(f"Unverified existing output for {row['id']}; "
                             "preserved; use a fresh output directory.")
        pending.append(row)

    pipe = None
    if pending:
        from theama.inference.t2v import generate_frames, load_pipeline, save_frames

        pipe, _ = load_pipeline(
            args.model, offload=not args.no_offload, model_path=args.model_path
        )

    for row in pending:
        t0 = time.time()
        print(f"[gen ] {row['id']} ({row['category']}): {row['prompt'][:60]}...")
        frames = generate_frames(pipe, spec, row["prompt"], seed=args.seed)
        with tempfile.TemporaryDirectory() as tmp:
            save_frames(frames, tmp)
            target = out_dir / f"{row['id']}.mp4"
            mux_mp4(tmp, target, fps=spec.fps)
        # Do not issue a receipt or spend on the next case until this media passes.
        probe = probe_mp4(target, decode_frames=True)
        if not probe_model_ok(probe, spec):
            raise SystemExit(f"Generated output for {row['id']} failed media validation; "
                             "preserved; use a fresh output directory.")
        rec = {
            "id": row["id"],
            "model": args.model,
            "seed": args.seed,
            "request_sha256": request_sha256(row, args, spec),
            "media_sha256": file_sha256(target),
            # M1 mux creates silent AAC; a valid container is not event-level AV sync.
            "audio_source": "synthetic_silence",
            "av_sync_verified": False,
            "seconds_wall": round(time.time() - t0, 1),
            "probe": probe,
        }
        with manifest_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
        receipts[row["id"]] = rec
        print(f"[ ok ] {row['id']} -> {target.name} "
              f"({rec['seconds_wall']}s, {rec['probe']['duration']:.2f}s)")

    # Final gate: every row must have a probe-valid MP4.
    failed = []
    for row in rows:
        target = out_dir / f"{row['id']}.mp4"
        if not resume_ok(target, receipts.get(row["id"]),
                         request_sha256(row, args, spec), spec):
            failed.append(row["id"])
    summary = {
        "model": args.model,
        "total": len(rows),
        "ok": len(rows) - len(failed),
        "failed": failed,
        "validation_scope": "media_format_only",
        "av_sync_verified": False,
    }
    (out_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False))
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
