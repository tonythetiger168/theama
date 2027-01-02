#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""M1 GPU one-click: generate the fixed 50-prompt eval set to MP4.

Local GPU usage:

    pip install -e ".[dev]"
    python scripts/gen_eval_set.py --model ti2v-5b --out eval_out/ti2v-5b
    python scripts/gen_eval_set.py --model t2v-a14b --out eval_out/t2v-a14b

Resumable: only receipt-bound, probe-valid MP4s are skipped.
Receipt-bound staging can be recovered; ambiguous outputs are preserved.
Staging retains a separate media copy; one writer per output directory.
Concurrent writers to the same output directory are rejected.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import stat
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from theama.inference.config import DEFAULT_NEGATIVE_PROMPT, MODELS  # noqa: E402
from theama.inference.mux import mux_mp4, probe_mp4  # noqa: E402
from theama.inference.eval_commit import (  # noqa: E402
    atomic_jsonl, case_stage, recover_stage, write_stage_receipt,
    output_writer, OutputWriterBusy,
)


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


def model_snapshot_sha256(root: Path) -> str:
    """Hash local Diffusers files (including file symlinks in HF snapshots)."""
    root = root.resolve(strict=True)
    if not root.is_dir() or not (root / "model_index.json").is_file():
        raise ValueError("Expected a local Diffusers model directory")
    files = []

    def fail_walk(exc):
        raise exc

    for directory, dirs, names in os.walk(root, onerror=fail_walk):
        dirs[:] = sorted(d for d in dirs if d != ".git")
        for name in dirs:
            if (Path(directory) / name).is_symlink():
                raise ValueError("Directory symlinks are not supported in model snapshots")
        for name in sorted(names):
            if name == ".git":
                continue
            path = Path(directory) / name
            before = path.stat()
            if not stat.S_ISREG(before.st_mode):
                raise ValueError("Model snapshot contains a non-regular file")
            digest = file_sha256(path)
            after = path.stat()
            def identity(st):
                return st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns
            if identity(before) != identity(after):
                raise ValueError("Model file changed during hashing")
            files.append((path.relative_to(root).as_posix(), before.st_size, digest))
    if not any(name.endswith((".safetensors", ".bin")) for name, _, _ in files):
        raise ValueError("No model weights found in local snapshot")
    payload = {"schema": "theama.model-snapshot.v1", "files": sorted(files)}
    return hashlib.sha256(json.dumps(payload, ensure_ascii=False, sort_keys=True,
                                      separators=(",", ":")).encode("utf-8")).hexdigest()


def resolve_model_snapshot(args, spec):
    """Resolve a single local snapshot; never download during eval preflight."""
    try:
        if args.model_path is None:
            from huggingface_hub import snapshot_download
            source = snapshot_download(repo_id=spec.repo_id, local_files_only=True)
        else:
            source = args.model_path
        path = Path(source).resolve(strict=True)
        return path, model_snapshot_sha256(path)
    except Exception as exc:
        raise SystemExit(f"Cannot verify local model snapshot: {exc}. "
                         "Prepare a complete local model before running eval.") from exc


def request_sha256(row: dict, args: argparse.Namespace, spec, model_snapshot: str) -> str:
    # Version 3 binds the entire eval row and the local model contents.
    # Older receipts intentionally fail closed; their media is preserved.
    payload = {"schema": "theama.eval-request.v3", "row": row,
               "model": args.model, "seed": args.seed, "model_snapshot_sha256": model_snapshot,
               "model_path": args.model_path, "no_offload": args.no_offload,
               "spec": vars(spec), "negative_prompt": DEFAULT_NEGATIVE_PROMPT}
    return hashlib.sha256(json.dumps(payload, ensure_ascii=False, sort_keys=True,
                                      allow_nan=False, separators=(",", ":")).encode("utf-8")).hexdigest()


def resume_ok(target, receipt, request_hash, spec, *, expected_model_snapshot=None):
    if not isinstance(receipt, dict) or receipt.get("request_sha256") != request_hash:
        return False
    if (expected_model_snapshot is not None
            and receipt.get("model_snapshot_sha256") != expected_model_snapshot):
        return False
    if (receipt.get("audio_source") != "synthetic_silence"
            or receipt.get("av_sync_verified") is not False):
        return False
    try:
        return (receipt.get("media_sha256") == file_sha256(target)
                and probe_model_ok(probe_mp4(target, decode_frames=True), spec))
    except Exception:
        return False


def validate_eval_rows(rows, limit):
    """Reject invalid generation requests before allocating an output or loading a model."""
    if limit is not None and (type(limit) is not int or limit <= 0):
        raise ValueError('--limit must be a positive integer')
    selected = rows if limit is None else rows[:limit]
    if not selected:
        raise ValueError('Empty eval set')
    seen = set()
    for index, row in enumerate(selected, 1):
        if not isinstance(row, dict):
            raise ValueError(f'Invalid eval row {index}')
        case_id = row.get('id')
        case_stage(Path('.'), case_id)
        if case_id in seen:
            raise ValueError('Duplicate eval case ID')
        seen.add(case_id)
        for field in ('prompt', 'category'):
            if not isinstance(row.get(field), str) or not row[field].strip():
                raise ValueError(f'Invalid eval row {index}: {field}')
        # request_sha256 serializes the full row with allow_nan=False.
        json.dumps(row, ensure_ascii=False, sort_keys=True, allow_nan=False)
    return selected


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="ti2v-5b", choices=sorted(MODELS))
    ap.add_argument("--eval-set", default=str(ROOT / "eval" / "t2v_v1.jsonl"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=None, help="only first N prompts")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--model-path", default=None,
                    help="local Diffusers checkout; default uses an already cached HF snapshot")
    ap.add_argument("--no-offload", action="store_true",
                    help="keep the whole pipeline on GPU (fast, needs 40GB+ for A14B)")
    args = ap.parse_args()

    spec = MODELS[args.model]
    if spec.task == "i2v":
        raise SystemExit(
            "I2V eval needs conditioning frames; T2V eval set is text-only. "
            "Use --model ti2v-5b (its TI2V weights run text-only) for now."
        )
    try:
        rows = validate_eval_rows(load_eval_set(Path(args.eval_set)), args.limit)
    except (ValueError, TypeError, OSError) as exc:
        raise SystemExit(f"Invalid eval set: {exc}") from exc
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    try:
        with output_writer(out_dir):
            return _run_eval(args, spec, rows, out_dir)
    except OutputWriterBusy as exc:
        raise SystemExit(str(exc)) from exc


def _run_eval(args, spec, rows, out_dir) -> int:
    manifest_path = out_dir / "manifest.jsonl"
    receipts = {}
    if manifest_path.exists():
        for rec in load_eval_set(manifest_path):
            if rec["id"] in receipts:
                raise SystemExit("Duplicate manifest ID; use a fresh output directory.")
            receipts[rec["id"]] = rec
    if not rows or len({row["id"] for row in rows}) != len(rows):
        raise SystemExit("Empty eval set or duplicate case ID.")

    for row in rows:
        case_stage(out_dir, row["id"])

    model_path, model_snapshot = resolve_model_snapshot(args, spec)

    def validate(path, record, row):
        return resume_ok(path, record, request_sha256(row, args, spec, model_snapshot),
                         spec, expected_model_snapshot=model_snapshot)

    def commit(record):
        case_id = record["id"]
        if case_id in receipts:
            raise ValueError("Cannot replace existing eval receipt")
        updated = {**receipts, case_id: record}
        atomic_jsonl(manifest_path, updated.values())
        receipts[case_id] = record

    pending = []
    blocked = []
    for row in rows:
        target = out_dir / f"{row['id']}.mp4"
        stage = case_stage(out_dir, row["id"])
        if validate(target, receipts.get(row["id"]), row):
            print(f"[skip] {row['id']} already OK")
            continue
        if row["id"] not in receipts and stage.exists():
            if recover_stage(stage, target, row["id"],
                             lambda path, rec: validate(path, rec, row), commit):
                print(f"[recover] {row['id']} verified staging")
                continue
        if target.exists() or row["id"] in receipts or stage.exists():
            print(f"[blocked] {row['id']} unverified output preserved")
            blocked.append(row["id"])
            continue
        pending.append(row)

    pipe = None
    if pending:
        from theama.inference.t2v import generate_frames, load_pipeline, save_frames

        pipe, _ = load_pipeline(
            args.model, offload=not args.no_offload, model_path=str(model_path)
        )
        if model_snapshot_sha256(model_path) != model_snapshot:
            raise SystemExit("Model snapshot changed during pipeline load; no receipt issued.")

    for row in pending:
        t0 = time.time()
        print(f"[gen ] {row['id']} ({row['category']}): {row['prompt'][:60]}...")
        stage = case_stage(out_dir, row["id"])
        stage.mkdir(parents=True, exist_ok=False)
        media = stage / "media.mp4"
        frames = generate_frames(pipe, spec, row["prompt"], seed=args.seed)
        with tempfile.TemporaryDirectory() as tmp:
            save_frames(frames, tmp)
            mux_mp4(tmp, media, fps=spec.fps)
        # Do not issue a receipt or spend on the next case until this media passes.
        probe = probe_mp4(media, decode_frames=True)
        if not probe_model_ok(probe, spec):
            raise SystemExit(f"Generated output for {row['id']} failed media validation; "
                             "preserved; use a fresh output directory.")
        rec = {
            "id": row["id"],
            "model": args.model,
            "seed": args.seed,
            "request_sha256": request_sha256(row, args, spec, model_snapshot),
            "model_snapshot_sha256": model_snapshot,
            "media_sha256": file_sha256(media),
            # M1 mux creates silent AAC; a valid container is not event-level AV sync.
            "audio_source": "synthetic_silence",
            "av_sync_verified": False,
            "seconds_wall": round(time.time() - t0, 1),
            "probe": probe,
        }
        write_stage_receipt(stage, rec)
        target = out_dir / f"{row['id']}.mp4"
        if not recover_stage(stage, target, row["id"],
                             lambda path, receipt: validate(path, receipt, row), commit):
            raise SystemExit(f"Cannot publish verified stage for {row['id']}; preserved.")
        print(f"[ ok ] {row['id']} -> {target.name} "
              f"({rec['seconds_wall']}s, {rec['probe']['duration']:.2f}s)")

    # Final gate: every row must have a probe-valid MP4.
    failed = []
    for row in rows:
        target = out_dir / f"{row['id']}.mp4"
        if not resume_ok(target, receipts.get(row["id"]),
                         request_sha256(row, args, spec, model_snapshot), spec,
                         expected_model_snapshot=model_snapshot):
            failed.append(row["id"])
    summary = {
        "model": args.model,
        "total": len(rows),
        "ok": len(rows) - len(failed),
        "failed": failed,
        "blocked": blocked,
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
