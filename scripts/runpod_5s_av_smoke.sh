#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# One-click RunPod GPU 5-second Video + Audio generation smoke (Film + Avatar).
# Usage on a RunPod RTX 4090 / A40 pod:
#   bash scripts/runpod_5s_av_smoke.sh /workspace [1080p|2k|4k|8k]

set -euo pipefail

WORKSPACE="${1:-/workspace}"
RESOLUTION="${2:-1080p}"
OUT_DIR="${WORKSPACE}/av_5s_out"

mkdir -p "${OUT_DIR}"

python3 -c "import torch; assert torch.cuda.is_available(), 'CUDA GPU required for RunPod 5s A/V smoke'"
python3 scripts/gen_5s_av_test.py \
  --line both \
  --model ti2v-5b \
  --seconds 5 \
  --resolution "${RESOLUTION}" \
  --device cuda \
  --out "${OUT_DIR}"
