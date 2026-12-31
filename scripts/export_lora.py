#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Export a trained adapter as one ComfyUI LoRA file for Aevum (CPU).

    python scripts/export_lora.py --adapter dpo_out/run1/lora_step00150 \
        --name theama_wan22_5b_v0 --out dpo_out/export \
        --training-data "self-generated with Wan 2.2 TI2V-5B"
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter", required=True, help="PEFT adapter directory")
    ap.add_argument("--name", required=True)
    ap.add_argument("--out", required=True, help="output directory")
    ap.add_argument("--training-data", required=True,
                    help="one line on where the training clips came from; stored in the file")
    args = ap.parse_args()

    from theama.inference.config import TI2V_5B
    from theama.model.comfy_lora import export_lora

    dest = Path(args.out) / f"{args.name}.safetensors"
    n = export_lora(args.adapter, dest, {
        "name": args.name,
        "base_model": TI2V_5B,
        "license": "Apache-2.0",
        "training_data": args.training_data,
    })
    print(f"wrote {dest} ({n} LoRA modules)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
