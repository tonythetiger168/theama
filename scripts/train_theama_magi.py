#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Train Theama-MAGI, the in-house single-stream A/V MoE model (docs/theama-magi.md).

CPU/GPU smoke on synthetic latents (tiny model, ~1 min on CPU; checks
training, MoE balancing, checkpoint resume and the joint sampler):

    python scripts/train_theama_magi.py --smoke --out runs/magi_smoke

Success prints THEAMA_MAGI_SMOKE_OK.

Real run on the existing joint latent caches (same caches as M2/P1b, see
docs/gpu-acceptance-runbook.md section 5):

    python scripts/train_theama_magi.py --config configs/theama_magi_xs.yaml \
        --av-cache av_cache/ --text-cache text_cache/ --out runs/magi_xs \
        --rights-approval approvals/run1.json --rights-sha256 <hex> \
        --steps 2000 --batch-size 1 --dtype bf16

Real caches fail closed without a training-rights approval file and its
SHA-256; the check runs before any cache read or model init.

Synthetic memory/throughput probe at real latent shapes (no caches needed),
useful to size a pod before paying for data encoding:

    python scripts/train_theama_magi.py --config configs/theama_magi_s.yaml \
        --synthetic --frames 9 --height 30 --width 52 --audio-len 172 \
        --steps 5 --out runs/magi_s_probe --dtype bf16

``--resume auto`` continues from ``<out>/ckpt_latest.pt``.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

SMOKE_MODEL = dict(
    dim=64, layers=4, heads=4, dense_boundary=1, ffn_hidden=128, moe_heads=4,
    moe_head_dim=16, moe_experts=8, moe_top_k=2, moe_hidden=32, video_channels=8,
    audio_channels=12, text_dim=24, time_embed_dim=32,
)


def synthetic_batches(n: int, *, batch_size: int, channels: int, frames: int, height: int,
                      width: int, audio_len: int, audio_channels: int, text_len: int,
                      text_dim: int, seed: int = 0) -> list[dict]:
    import torch

    gen = torch.Generator().manual_seed(seed)
    out = []
    for _ in range(n):
        lens = torch.randint(1, text_len + 1, (batch_size,), generator=gen)
        out.append({
            "video_tokens": torch.randn(batch_size, channels, frames, height, width, generator=gen),
            "audio_latent": torch.randn(batch_size, audio_len, audio_channels, generator=gen),
            "video_cond": torch.randn(batch_size, text_len, text_dim, generator=gen),
            "text_mask": torch.arange(text_len)[None] < lens[:, None],
        })
    return out


def train_loop(trainer, batches, *, out_dir: Path, steps: int, log_every: int,
               save_every: int, resume: str | None) -> dict:
    import torch

    out_dir.mkdir(parents=True, exist_ok=True)
    latest = out_dir / "ckpt_latest.pt"
    resumed_from = 0
    if resume:
        path = latest if resume == "auto" else Path(resume)
        if path.exists():
            trainer.load_state_dict(torch.load(path, map_location="cpu", weights_only=False))
            resumed_from = trainer.step_count
    metrics_path = out_dir / "metrics.jsonl"
    last: dict = {}
    t0 = time.time()
    device = next(trainer.model.parameters()).device
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    while trainer.step_count < steps:
        for batch in batches:
            if trainer.step_count >= steps:
                break
            last = trainer.train_step(batch)
            last["step"] = trainer.step_count
            if not all(math.isfinite(v) for v in last.values() if isinstance(v, float)):
                raise FloatingPointError(f"non-finite metrics at step {trainer.step_count}: {last}")
            if trainer.step_count % log_every == 0 or trainer.step_count == steps:
                with metrics_path.open("a") as fh:
                    fh.write(json.dumps(last) + "\n")
                print(json.dumps(last), flush=True)
            if trainer.step_count % save_every == 0 or trainer.step_count == steps:
                torch.save(trainer.state_dict(), latest)
    summary = {
        "steps_completed": trainer.step_count,
        "resumed_from": resumed_from,
        "final_metrics": last,
        "seconds": round(time.time() - t0, 2),
        "params": trainer.model.param_report(),
    }
    if device.type == "cuda":
        summary["peak_mem_gib"] = round(torch.cuda.max_memory_allocated(device) / 2**30, 3)
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    return summary


def _device_dtype(args):
    import torch

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    # Weights and optimizer state stay fp32; --dtype bf16 turns on autocast.
    return device, torch.float32


def _smoke(args) -> int:
    import torch

    from theama.model.theama_magi import TheamaMagi
    from theama.train.train_theama_magi import TheamaMagiTrainer, sample_euler

    device, dtype = _device_dtype(args)
    torch.manual_seed(args.seed)
    batches = synthetic_batches(
        2, batch_size=2, channels=8, frames=3, height=4, width=4, audio_len=10,
        audio_channels=12, text_len=6, text_dim=24, seed=args.seed,
    )
    tcfg = {"lr": 3e-3, "cfg_dropout": 0.2, "task_seed": args.seed,
            "amp_bf16": args.dtype == "bf16",
            "task_mix": {"t2va": 1, "i2va": 1, "v2a": 1, "a2v": 1}}
    out = Path(args.out)
    model = TheamaMagi(SMOKE_MODEL).to(device, dtype)
    s1 = train_loop(TheamaMagiTrainer(model, tcfg), batches, out_dir=out, steps=8,
                    log_every=1, save_every=4, resume=None)
    model2 = TheamaMagi(SMOKE_MODEL).to(device, dtype)
    s2 = train_loop(TheamaMagiTrainer(model2, tcfg), batches, out_dir=out, steps=10,
                    log_every=1, save_every=2, resume="auto")
    assert s2["resumed_from"] == 8 and s2["steps_completed"] == 10, s2
    b = batches[0]
    v, a = sample_euler(model2, b["video_cond"].to(device, dtype), b["text_mask"].to(device),
                        tuple(b["video_tokens"].shape), tuple(b["audio_latent"].shape), steps=3)
    assert torch.isfinite(v).all() and torch.isfinite(a).all()
    print(json.dumps({"smoke": s1["final_metrics"], "resumed_from": s2["resumed_from"],
                      "params": s1["params"]}))
    print("THEAMA_MAGI_SMOKE_OK")
    return 0


def _build(args):
    import torch
    import yaml

    from theama.model.theama_magi import TheamaMagi
    from theama.train.train_theama_magi import TheamaMagiTrainer

    cfg = yaml.safe_load(Path(args.config).read_text())
    device, dtype = _device_dtype(args)
    torch.manual_seed(args.seed)
    model = TheamaMagi(cfg["model"]).to(device, dtype)
    tcfg = dict(cfg.get("training", {}))
    tcfg["task_seed"] = args.seed
    tcfg["amp_bf16"] = args.dtype == "bf16"
    return cfg, TheamaMagiTrainer(model, tcfg)


def _synthetic(args) -> int:
    cfg, trainer = _build(args)
    m = cfg["model"]
    batches = synthetic_batches(
        2, batch_size=args.batch_size, channels=m.get("video_channels", 48), frames=args.frames,
        height=args.height, width=args.width, audio_len=args.audio_len,
        audio_channels=m.get("audio_channels", 2048), text_len=args.text_len,
        text_dim=m.get("text_dim", 4096), seed=args.seed,
    )
    summary = train_loop(trainer, batches, out_dir=Path(args.out), steps=args.steps,
                         log_every=args.log_every, save_every=args.save_every, resume=args.resume)
    print(json.dumps(summary, indent=2))
    print("THEAMA_MAGI_SYNTHETIC_OK")
    return 0


def verify_rights_approval(path: str | None, digest: str | None) -> str:
    """Fail closed before any real-cache training: an approval file and its SHA-256.

    This is only an integrity gate (the file the operator approved is the file
    on disk). The rights decision itself lives outside the repo; the full
    training-rights verifier discussed on PR #12 is not on main yet, and
    until it lands this script refuses real caches without explicit approval.
    """
    import hashlib

    if not path or not digest:
        raise SystemExit(
            "refusing real-cache training: pass --rights-approval PATH and "
            "--rights-sha256 HEX (training-rights approval, checked before any "
            "model or cache is loaded); use --smoke/--synthetic for CPU checks"
        )
    p = Path(path)
    if not p.is_file():
        raise SystemExit(f"rights approval file not found: {p}")
    actual = hashlib.sha256(p.read_bytes()).hexdigest()
    if actual != digest.strip().lower():
        raise SystemExit(f"rights approval digest mismatch: expected {digest}, got {actual}")
    return actual


def _real(args) -> int:
    if not (args.av_cache and args.text_cache):
        raise SystemExit("--av-cache and --text-cache are required (or use --smoke/--synthetic)")
    # Rights gate runs before any cache read, model init or GPU allocation.
    approval = verify_rights_approval(args.rights_approval, args.rights_sha256)

    from theama.data.joint_latent_loader import (
        build_joint_latent_dataloader,
        load_joint_latent_records,
        manifest_texts,
    )

    join_kwargs = {}
    if args.manifest:
        join_kwargs["texts"] = manifest_texts(args.manifest)
    records = load_joint_latent_records(args.av_cache, args.text_cache, **join_kwargs)
    print(f"joint cache: {len(records)} samples (dropped: {records.dropped})", flush=True)
    _, trainer = _build(args)
    loader = build_joint_latent_dataloader(
        records, batch_size=args.batch_size, num_workers=args.num_workers
    )
    summary = train_loop(trainer, loader, out_dir=Path(args.out), steps=args.steps,
                         log_every=args.log_every, save_every=args.save_every, resume=args.resume)
    summary["rights_approval_sha256"] = approval
    (Path(args.out) / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", default=str(ROOT / "configs" / "theama_magi_xs.yaml"))
    ap.add_argument("--out", required=True)
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--smoke", action="store_true", help="tiny synthetic end-to-end check")
    mode.add_argument("--synthetic", action="store_true",
                      help="config-sized model on random latents (memory/throughput probe)")
    ap.add_argument("--av-cache")
    ap.add_argument("--text-cache")
    ap.add_argument("--manifest", default=None)
    ap.add_argument("--rights-approval", default=None,
                    help="real caches only: training-rights approval file (required)")
    ap.add_argument("--rights-sha256", default=None,
                    help="expected SHA-256 of --rights-approval (required)")
    ap.add_argument("--steps", type=int, default=1000)
    ap.add_argument("--batch-size", type=int, default=1)
    ap.add_argument("--num-workers", type=int, default=0)
    ap.add_argument("--log-every", type=int, default=10)
    ap.add_argument("--save-every", type=int, default=200)
    ap.add_argument("--device", default=None)
    ap.add_argument("--dtype", choices=["fp32", "bf16"], default="fp32",
                    help="bf16 = autocast compute; weights/optimizer stay fp32")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--resume", default=None)
    ap.add_argument("--frames", type=int, default=9, help="--synthetic: latent frames")
    ap.add_argument("--height", type=int, default=30, help="--synthetic: latent height")
    ap.add_argument("--width", type=int, default=52, help="--synthetic: latent width")
    ap.add_argument("--audio-len", type=int, default=172, help="--synthetic: audio tokens")
    ap.add_argument("--text-len", type=int, default=64, help="--synthetic: text tokens")
    args = ap.parse_args(argv)
    if args.smoke:
        return _smoke(args)
    if args.synthetic:
        return _synthetic(args)
    return _real(args)


if __name__ == "__main__":
    raise SystemExit(main())
