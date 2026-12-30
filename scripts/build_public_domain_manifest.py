#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Build a CC0 / public-domain video manifest for Theama-MAGI (rights lane public-domain-v1).

Only Wikimedia Commons and Internet Archive assets whose own metadata says
CC0-1.0, PDM-1.0 or Commons public domain are accepted; every file is checked
against the source's SHA-1. See src/theama/data/public_domain.py.

    # 1. candidates (metadata only, no media download)
    python scripts/build_public_domain_manifest.py search --source commons \
        --query "nature" --limit 200 --out data/pd/candidates.jsonl
    python scripts/build_public_domain_manifest.py search --source ia \
        --query "" --limit 200 --out data/pd/candidates_ia.jsonl --append
    # 2. download + verify + write the dataset manifest
    python scripts/build_public_domain_manifest.py download \
        --candidates data/pd/candidates.jsonl --media data/pd/media \
        --manifest data/pd/manifest.jsonl --max-bytes 200000000
    # 3. re-verify (what the trainer runs before training)
    python scripts/build_public_domain_manifest.py verify --manifest data/pd/manifest.jsonl

Captions are placeholders from the source title/description; run the
annotator before real training if you want better text conditioning.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def _search(args) -> int:
    from theama.data import public_domain as pd

    fn = pd.search_commons if args.source == "commons" else pd.search_ia
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    reasons: dict[str, int] = {}
    kept = 0
    with out.open("a" if args.append else "w", encoding="utf-8") as fh:
        for asset, reason, _ in fn(args.query, args.limit):
            reasons[reason] = reasons.get(reason, 0) + 1
            if asset is not None:
                fh.write(json.dumps(pd.asset_to_json(asset), ensure_ascii=False) + "\n")
                kept += 1
    print(json.dumps({"kept": kept, "reasons": reasons, "out": str(out)}))
    return 0


def _download(args) -> int:
    from theama.data import public_domain as pd

    manifest = Path(args.manifest)
    base = manifest.parent
    base.mkdir(parents=True, exist_ok=True)
    rows, failed, skipped, seen = [], {}, 0, set()
    deadline = time.monotonic() + args.time_budget if args.time_budget else None
    lines = [ln for ln in Path(args.candidates).read_text(encoding="utf-8").splitlines()
             if ln.strip()]
    assets = [pd.PDAsset(**json.loads(ln)) for ln in lines]
    if args.source_order:
        rank = {s: i for i, s in enumerate(args.source_order.split(","))}
        assets.sort(key=lambda a: rank.get(a.source, len(rank)))
    # Rows are appended as each file verifies, so a killed or timed-out run
    # still leaves a usable manifest (2026-12-30 run lost progress this way).
    fh = manifest.open("w", encoding="utf-8")
    for asset in assets:
        if deadline is not None and time.monotonic() > deadline:
            failed[asset.asset_id] = "time_budget_exhausted"
            continue
        if asset.sha1 in seen:
            continue
        seen.add(asset.sha1)
        if args.max_bytes and asset.size > args.max_bytes:
            skipped += 1
            continue
        try:
            path = pd.download_asset(asset, args.media, require_audio=not args.allow_silent)
        except (OSError, ValueError, pd.SourceAPIError) as e:  # keep going; report all
            failed[asset.asset_id] = f"{type(e).__name__}: {e}"
            continue
        row = pd.manifest_row(asset, path.resolve(), base.resolve())
        rows.append(row)
        fh.write(json.dumps(row, ensure_ascii=False) + "\n")
        fh.flush()
        if args.limit and len(rows) >= args.limit:
            break
    fh.close()
    n = len(rows)
    report = pd.verify_public_domain_manifest(manifest) if n else None
    print(json.dumps({"written": n, "skipped_too_large": skipped, "failed": failed,
                      "verify": report.summary() if report else None}, ensure_ascii=False))
    return 0 if n else 1


def _verify(args) -> int:
    from theama.data.public_domain import PublicDomainError, verify_public_domain_manifest

    try:
        report = verify_public_domain_manifest(args.manifest)
    except PublicDomainError as e:
        print(f"PUBLIC_DOMAIN_MANIFEST_REJECTED: {e}", file=sys.stderr)
        return 2
    print(json.dumps(report.summary()))
    print("PUBLIC_DOMAIN_MANIFEST_OK")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("search")
    s.add_argument("--source", choices=["commons", "ia"], required=True)
    s.add_argument("--query", default="")
    s.add_argument("--limit", type=int, default=100)
    s.add_argument("--out", required=True)
    s.add_argument("--append", action="store_true")
    d = sub.add_parser("download")
    d.add_argument("--candidates", required=True)
    d.add_argument("--media", required=True)
    d.add_argument("--manifest", required=True)
    d.add_argument("--max-bytes", type=int, default=200_000_000)
    d.add_argument("--limit", type=int, default=0)
    d.add_argument("--time-budget", type=float, default=0,
                   help="seconds; remaining rows are reported as failed, manifest still written")
    d.add_argument("--source-order", default="",
                   help="comma list, e.g. internet-archive,wikimedia-commons")
    d.add_argument("--allow-silent", action="store_true",
                   help="keep files without an audio stream (default: reject)")
    v = sub.add_parser("verify")
    v.add_argument("--manifest", required=True)
    args = ap.parse_args(argv)
    return {"search": _search, "download": _download, "verify": _verify}[args.cmd](args)


if __name__ == "__main__":
    raise SystemExit(main())
