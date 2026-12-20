#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# MAGI-2 Preview inference probe on an 8x Hopper RunPod pod (phase 1 of
# docs/magi-2-commercial-plan.md). Measures seconds per 10 s clip, peak GPU
# memory and output quality on the same prompts as the Wan 2.2 M1 eval, so the
# two backbones can be compared blind. Inference only: no training, and no
# MAGI-2 output enters any Theama training set.
#
#   bash scripts/runpod_magi2_probe.sh [/workspace] [n_eval_prompts]
#
# Pod: image sandai/magi-2-preview:2712106 (official, deps only), 8x H100 SXM
# (or H200), pod volume >= 400 GB mounted at /workspace. The image has no code,
# so this script clones MAGI-2-preview at a pinned commit.
#
# Weights: sand-ai/MAGI-2-preview (~307 GB). Licences: transformers Apache-2.0,
# Qwen3.5-27B Apache-2.0, Wan2.2 VAE Apache-2.0, Stable Audio Open 1.0 VAE =
# Stability AI Community License (see docs/magi-2-commercial-plan.md). Weights
# stay on the pod volume and are never committed.
#
# Batch, in priority order (one model load; clips are written as they finish):
#   1. Two of Sand.ai's own PE-enhanced demo prompts (1 I2V + the enhanced
#      T2V JSON) = best-case quality reference.
#   2. The first N prompts of eval/t2v_v1.jsonl, raw (no prompt enhancement;
#      PE needs an external LLM API, which this probe does not call).
#
# Cost guards (all on by default):
#   MAGI2_MAX_WALL_MIN (120): the generation step is killed so that the whole
#     run, setup included, ends by this many minutes after start.
#   MAGI2_GRACE_MIN (20): after results are archived, the pod serves
#     /workspace/pub on port 8000 for this long so the controller can fetch
#     magi2_probe.tgz, then deletes ITSELF via the RunPod API (pod-scoped
#     RUNPOD_API_KEY + RUNPOD_POD_ID that RunPod injects). The controller
#     should delete the pod as soon as the download is verified.
#   If the archive fails, the pod is LEFT RUNNING with an ERROR so evidence is
#   not lost; the controller must then copy and delete it manually.
#   MAGI2_PROBE_DRY_RUN=1: CPU-only plumbing check (no GPU, no download).
#
# Prints MAGI2_PROBE_OK when at least one clip is a probe-valid MP4.
set -uo pipefail

WORKSPACE="${1:-/workspace}"
N_EVAL="${2:-10}"
MAX_WALL_MIN="${MAGI2_MAX_WALL_MIN:-120}"
GRACE_MIN="${MAGI2_GRACE_MIN:-20}"
DRY_RUN="${MAGI2_PROBE_DRY_RUN:-0}"
MAGI2_COMMIT="f68a0f9bbccbea56e0177a9bd912abc3b18ffe61"
START_EPOCH="$(date +%s)"
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"

mkdir -p "$WORKSPACE"
WORKSPACE="$(cd "$WORKSPACE" && pwd)"
OUT_DIR="$WORKSPACE/magi2_out"
LOG_DIR="$OUT_DIR/logs"
PUB_DIR="$WORKSPACE/pub"
MAGI_DIR="$WORKSPACE/MAGI-2-preview"
CKPT_DIR="$WORKSPACE/magi2_ckpt"
mkdir -p "$OUT_DIR/clips" "$LOG_DIR" "$PUB_DIR"
exec > >(tee -a "$LOG_DIR/terminal.log") 2>&1

log() { echo "[$(date -u +%H:%M:%S)] $*"; }
elapsed_min() { echo $(( ($(date +%s) - START_EPOCH) / 60 )); }

delete_self() {
  [[ "$DRY_RUN" == "1" ]] && { log "dry run: would delete pod ${RUNPOD_POD_ID:-<none>}"; return 0; }
  if [[ -z "${RUNPOD_POD_ID:-}" || -z "${RUNPOD_API_KEY:-}" ]]; then
    log "WARNING: RUNPOD_POD_ID/RUNPOD_API_KEY missing; pod NOT deleted — controller must delete it"
    return 0
  fi
  log "deleting pod $RUNPOD_POD_ID"
  python3 - <<'PY' || log "WARNING: self-delete failed; controller must delete the pod"
import json, os, urllib.request
q = {"query": 'mutation { podTerminate(input: {podId: "%s"}) }' % os.environ["RUNPOD_POD_ID"]}
req = urllib.request.Request(
    "https://api.runpod.io/graphql?api_key=" + os.environ["RUNPOD_API_KEY"],
    data=json.dumps(q).encode(),
    headers={"Content-Type": "application/json"},
)
body = urllib.request.urlopen(req, timeout=60).read().decode()
print(body)
if '"errors"' in body:
    raise SystemExit(1)
PY
}

finish() {
  local status=$?
  trap - EXIT
  log "finishing (status $status, elapsed $(elapsed_min) min)"
  [[ -n "${SMI_PID:-}" ]] && kill "$SMI_PID" 2>/dev/null
  if ! tar -czf "$PUB_DIR/magi2_probe.tgz" -C "$WORKSPACE" magi2_out; then
    log "ERROR: archive failed; pod LEFT RUNNING — copy $OUT_DIR out and delete the pod manually"
    exit "$status"
  fi
  sha256sum "$PUB_DIR/magi2_probe.tgz" | tee "$PUB_DIR/magi2_probe.tgz.sha256"
  touch "$PUB_DIR/READY"
  log "archive ready: GET /magi2_probe.tgz on port 8000; self-delete in $GRACE_MIN min"
  [[ "$DRY_RUN" == "1" ]] || sleep $(( GRACE_MIN * 60 ))
  delete_self
  exit "$status"
}
trap finish EXIT

# Serve pub/ from the start so the controller can watch progress.txt.
if [[ "$DRY_RUN" != "1" ]]; then
  (cd "$PUB_DIR" && nohup python3 -m http.server 8000 >/dev/null 2>&1 &)
fi
progress() { echo "$(date -u +%FT%TZ) $*" > "$PUB_DIR/progress.txt"; log "$*"; }

progress "start workspace=$WORKSPACE n_eval=$N_EVAL max_wall=${MAX_WALL_MIN}min theama=$(git -C "$REPO_ROOT" rev-parse --short HEAD 2>/dev/null || echo unknown)"

# ---------------------------------------------------------------- environment
python3 - "$OUT_DIR/runpod_environment.json" "$DRY_RUN" <<'PY'
import json, os, sys
rep = {"dry_run": sys.argv[2] == "1", "pod_id": os.environ.get("RUNPOD_POD_ID"),
       "build_info": open("/etc/magi2-build-info").read().strip() if os.path.exists("/etc/magi2-build-info") else None}
try:
    import torch
    rep.update(torch=torch.__version__, cuda=torch.version.cuda,
               gpus=[torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())],
               gpu_mem_gib=[round(torch.cuda.get_device_properties(i).total_memory / 2**30, 1)
                            for i in range(torch.cuda.device_count())])
except Exception as e:  # dry run on a CPU box
    rep["torch_error"] = repr(e)
rep["cpu_ram_gib"] = round(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 2**30, 1)
json.dump(rep, open(sys.argv[1], "w"), indent=2)
print(rep)
PY
if [[ "$DRY_RUN" != "1" ]]; then
  ngpu=$(nvidia-smi -L | wc -l)
  [[ "$ngpu" -ge 8 ]] || { log "ERROR: need 8 GPUs, found $ngpu"; exit 3; }
fi

# ------------------------------------------------------------------ code
if [[ "$DRY_RUN" == "1" && -n "${MAGI2_SRC:-}" ]]; then
  MAGI_DIR="$MAGI2_SRC"
elif [[ ! -d "$MAGI_DIR/.git" ]]; then
  progress "cloning MAGI-2-preview@${MAGI2_COMMIT:0:7}"
  git clone -q https://github.com/SandAI-org/MAGI-2-preview.git "$MAGI_DIR" || exit 4
fi
if [[ -d "$MAGI_DIR/.git" && "$DRY_RUN" != "1" ]]; then
  git -C "$MAGI_DIR" checkout -q "$MAGI2_COMMIT" || exit 4
fi

# --------------------------------------------------------------- samples
python3 - "$REPO_ROOT/eval/t2v_v1.jsonl" "$N_EVAL" "$MAGI_DIR/assets/demo_samples.json" \
  "$OUT_DIR/samples.json" "$OUT_DIR/sample_index.json" <<'PY'
import json, sys
eval_path, n, demo_path, out_path, index_path = sys.argv[1], int(sys.argv[2]), sys.argv[3], sys.argv[4], sys.argv[5]
demo = json.load(open(demo_path))
# Keep 1 I2V + the enhanced T2V JSON as best-case reference; spend the rest on eval prompts.
picked = [demo[0], demo[4]]
index = [{"source": "sandai_demo", "id": f"demo_{i}", **d} for i, d in enumerate(picked)]
rows = [json.loads(l) for l in open(eval_path, encoding="utf-8") if l.strip()][:n]
for r in rows:
    index.append({"source": "theama_t2v_v1_raw", "id": r["id"], "prompt": r["prompt"]})
samples = [{k: v for k, v in e.items() if k in ("prompt", "prompt_file", "image")} for e in index]
json.dump(samples, open(out_path, "w"), indent=1, ensure_ascii=False)
json.dump(index, open(index_path, "w"), indent=1, ensure_ascii=False)
print(f"{len(samples)} samples ({len(picked)} demo + {len(rows)} eval)")
PY
[[ -s "$OUT_DIR/samples.json" ]] || { log "ERROR: samples.json not written"; exit 5; }

if [[ "$DRY_RUN" == "1" ]]; then
  echo '{"dry_run": true}' > "$OUT_DIR/magi2_probe_report.json"
  progress "dry run complete"
  echo "MAGI2_PROBE_DRY_RUN_OK"
  exit 0
fi

# --------------------------------------------------------------- weights
progress "downloading sand-ai/MAGI-2-preview (~307 GB) to $CKPT_DIR"
python3 -m pip install -q "huggingface_hub[hf_transfer]>=0.34" || exit 6
free_gb=$(df -BG --output=avail "$WORKSPACE" | tail -1 | tr -dc 0-9)
[[ "$free_gb" -ge 320 ]] || { log "ERROR: need >=320 GB free on $WORKSPACE, have ${free_gb} GB"; exit 6; }
dl_start=$(date +%s)
HF_HUB_ENABLE_HF_TRANSFER=1 hf download sand-ai/MAGI-2-preview --local-dir "$CKPT_DIR" \
  > "$LOG_DIR/download.log" 2>&1 || { tail -20 "$LOG_DIR/download.log"; exit 7; }
DL_SEC=$(( $(date +%s) - dl_start ))
progress "download done in ${DL_SEC}s ($(du -sh "$CKPT_DIR" | cut -f1))"

# ------------------------------------------------------------- generation
nvidia-smi --query-gpu=timestamp,index,memory.used,utilization.gpu --format=csv -l 10 \
  > "$LOG_DIR/nvidia_smi.csv" 2>/dev/null &
SMI_PID=$!
budget_min=$(( MAX_WALL_MIN - $(elapsed_min) - 5 ))
[[ "$budget_min" -ge 15 ]] || { log "ERROR: only ${budget_min} min left for generation; aborting"; exit 8; }
progress "generating $(python3 -c "import json;print(len(json.load(open('$OUT_DIR/samples.json'))))") clips at 1080p, budget ${budget_min} min"
gen_start=$(date +%s)
(
  cd "$MAGI_DIR" && \
  MAGI2_CKPT_ROOT="$CKPT_DIR" SAMPLES="$OUT_DIR/samples.json" OUTPUT_DIR="$OUT_DIR/clips" SEED=42 \
  timeout --signal=TERM --kill-after=60 "${budget_min}m" bash scripts/run_demo.sh
) > "$LOG_DIR/generate.log" 2>&1
GEN_STATUS=$?
GEN_SEC=$(( $(date +%s) - gen_start ))
progress "generation exit $GEN_STATUS after ${GEN_SEC}s (124 = hit time budget)"
kill "$SMI_PID" 2>/dev/null; SMI_PID=""

# ----------------------------------------------------------------- report
python3 - "$OUT_DIR" "$GEN_STATUS" "$GEN_SEC" "$DL_SEC" "$gen_start" <<'PY'
import csv, json, os, subprocess, sys
from pathlib import Path
out, status, gen_sec, dl_sec, gen_start = Path(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5])
index = json.load(open(out / "sample_index.json"))
clips, prev = [], gen_start
for i, e in enumerate(index):
    p = out / "clips" / f"sample_{i:03d}.mp4"
    row = {"i": i, "id": e["id"], "source": e["source"], "exists": p.exists()}
    if p.exists():
        mt = int(p.stat().st_mtime)
        row["finished_after_s"] = mt - gen_start
        row["delta_s"] = mt - prev
        prev = mt
        pr = subprocess.run(["ffprobe", "-v", "error", "-show_entries",
                             "stream=codec_type,width,height,duration", "-of", "json", str(p)],
                            capture_output=True, text=True)
        try:
            streams = json.loads(pr.stdout).get("streams", [])
        except json.JSONDecodeError:
            streams = []
        row["streams"] = streams
        row["valid"] = any(s.get("codec_type") == "video" for s in streams)
        row["has_audio"] = any(s.get("codec_type") == "audio" for s in streams)
        row["bytes"] = p.stat().st_size
    clips.append(row)
peak = {}
smi = out / "logs" / "nvidia_smi.csv"
if smi.exists():
    for r in csv.DictReader(open(smi), skipinitialspace=True):
        try:
            idx = r["index"]; mem = int(r["memory.used [MiB]"].split()[0])
            peak[idx] = max(peak.get(idx, 0), mem)
        except (KeyError, ValueError):
            pass
done = [c for c in clips if c.get("valid")]
deltas = [c["delta_s"] for c in done[1:]]  # first clip includes model load/compile
rep = {"generation_exit": status, "hit_time_budget": status == 124,
       "download_s": dl_sec, "generation_s": gen_sec,
       "clips_requested": len(clips), "clips_valid": len(done),
       "first_clip_s_incl_load": done[0]["finished_after_s"] if done else None,
       "steady_s_per_clip": round(sum(deltas) / len(deltas), 1) if deltas else None,
       "peak_gpu_mib": peak, "clips": clips,
       "note": "Raw eval prompts are not prompt-enhanced; MAGI-2 expects long structured captions."}
json.dump(rep, open(out / "magi2_probe_report.json", "w"), indent=2)
print(json.dumps({k: v for k, v in rep.items() if k != "clips"}, indent=2))
sys.exit(0 if done else 1)
PY
REPORT_STATUS=$?
if [[ "$REPORT_STATUS" -eq 0 ]]; then
  progress "MAGI2_PROBE_OK"
  echo "MAGI2_PROBE_OK"
else
  progress "MAGI2_PROBE_FAILED (no valid clip)"
  echo "MAGI2_PROBE_FAILED"
  tail -60 "$LOG_DIR/generate.log"
  exit 9
fi
