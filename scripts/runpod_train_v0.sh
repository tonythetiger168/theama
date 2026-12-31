#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# First Theama model, start to finish on one RunPod GPU (A40 48GB):
# a preference LoRA on Wan 2.2 TI2V-5B, exported as one file for Aevum.
#
#   THEAMA_TRAIN_APPROVED=1 bash scripts/runpod_train_v0.sh [/workspace]
#
#   1. smoke   the whole chain once on 1 prompt, 2 clips, 2 training steps
#   2. plan    measured speed -> how many prompts fit in the time left
#   3. train   4 clips per prompt, VideoReward ranks them, LoRA-DPO
#   4. compare 12 held-out prompts, same seeds, before vs after
#
# All training clips are rendered here by Wan 2.2 itself (Apache-2.0); no
# outside footage is used. Prompts: eval/dpo_train_v0.jsonl. The 50 prompts in
# eval/t2v_v1.jsonl are only used for the comparison.
#
# Results: $WORKSPACE/theama_v0/run-<commit>/, archived with a SHA-256 to
# $WORKSPACE/theama_v0_pub/theama_v0-<commit>.tgz. A re-run of the same code skips
# finished stages. Any change to the code, config, prompts or pinned weights gets
# its own directory, so old clips are never mixed in and nothing is overwritten.
#
# Cost control: the pod deletes itself when the script ends, pass or fail, and
# at THEAMA_MAX_MINUTES (default 780) whatever is running; that limit survives a
# container restart. Also set `terminateAfter` when creating the pod, because
# this script can only act while its container is alive.
# To score saved checkpoints of an earlier run instead of training, set
#   THEAMA_COMPARE_RUN=run-<commit> THEAMA_COMPARE_STEPS="50 75"
# It reuses that run's "before" clips and writes to this run's own directory.
# With THEAMA_FETCH_TOKEN set, a finished run first serves the archive for
# THEAMA_SERVE_MINUTES (default 30) at port 8000: /<token>/theama_v0.tgz
set -euo pipefail

WORKSPACE="${1:-/workspace}"
[[ "${THEAMA_TRAIN_APPROVED:-0}" == "1" ]] \
  || { echo "ERROR: this run costs money; set THEAMA_TRAIN_APPROVED=1 once Tony approved it" >&2; exit 2; }
MAX_MINUTES="${THEAMA_MAX_MINUTES:-780}"
NAME="theama_wan22_5b_v0"
CANDIDATES=4 EVAL_PROMPTS=12 STEPS=150 GRAD_ACCUM=4 MAX_PROMPTS=40
# Pinned downloads, "<repo> <revision>".
WAN_REV="Wan-AI/Wan2.2-TI2V-5B-Diffusers b8fff7315c768468a5333511427288870b2e9635"
REWARD_REV="KlingTeam/VideoReward 4f26600130683e6f1de9f5d463887f28e8ef995c"
QWEN_REV="Qwen/Qwen2-VL-2B-Instruct 1860c46f12b7449d0f5b426a7474ab715342bc65"
VIDEOALIGN_REV="219ab9db64c045e5181a2202d11f686439351292"
CLIP=(--width 832 --height 480 --seconds 3.3 --steps 30)

mkdir -p "$WORKSPACE"
WORKSPACE="$(cd "$WORKSPACE" && pwd)"
REPO_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
# This script holds every setting and pin, so the commit identifies the run.
# Uncommitted edits add a hash of the diff.
RUN_ID="$(git -C "$REPO_ROOT" rev-parse --short=12 HEAD 2>/dev/null || true)"
RUN_ID="${RUN_ID:-unknown}"
DIFF="$(git -C "$REPO_ROOT" diff HEAD 2>/dev/null || true)"
[[ -z "$DIFF" ]] || RUN_ID="$RUN_ID-dirty$(sha256sum <<<"$DIFF" | cut -c1-8)"
BASE="$WORKSPACE/theama_v0"
OUT="$BASE/run-$RUN_ID"
TGZ="$WORKSPACE/theama_v0_pub/theama_v0-$RUN_ID.tgz"
LOGS="$OUT/logs"
WAN="$WORKSPACE/checkpoints/wan2.2/ti2v-5b"
REWARD="${THEAMA_REWARD_DIR:-/root/videoreward}"   # container disk: 12 GB, not worth volume space
ENVS="${THEAMA_ENV_DIR:-/root/theama-envs}"
PY="$ENVS/train/bin/python"
mkdir -p "$LOGS" "$WAN" "$REWARD" "$ENVS"
cd "$REPO_ROOT"
log() { echo "==> $(date -u +%FT%TZ) $*" | tee -a "$LOGS/lifecycle.log"; }

delete_pod() {
  log "deleting pod: $1"
  if [[ "${THEAMA_KEEP_POD:-0}" == "1" || -z "${RUNPOD_POD_ID:-}" ]]; then
    echo "pod NOT deleted (THEAMA_KEEP_POD=1 or not on RunPod)" >&2
    return 0
  fi
  sync
  # Success kills this container, so reaching the sleep means it did not work yet.
  while true; do
    runpodctl remove pod "$RUNPOD_POD_ID" || runpodctl pod delete "$RUNPOD_POD_ID" \
      || curl -sS -m 30 https://api.runpod.io/graphql \
        -H 'content-type: application/json' \
        -H "Authorization: Bearer ${RUNPOD_API_KEY:-}" \
        -d "{\"query\":\"mutation{podTerminate(input:{podId:\\\"$RUNPOD_POD_ID\\\"})}\"}" \
      || true
    sleep 30
    echo "WARNING: pod still running after a delete request; retrying" >&2
  done
}

# End everything the script is running, but not this watchdog.
stop_job() {
  local child
  for child in $(pgrep -P "$1"); do
    [[ "$child" == "$BASHPID" ]] || { stop_job "$child"; kill -TERM "$child" 2>/dev/null || true; }
  done
}

archive() {
  mkdir -p "$(dirname "$TGZ")"
  # An archive from an earlier attempt must not pass for this one.
  local old
  for old in "$TGZ" "$TGZ.sha256"; do [[ ! -f "$old" ]] || mv "$old" "$old.previous"; done
  # Latents are large and can be rebuilt. The originals stay on the volume, so
  # a failed archive must not keep a billed pod alive. Renamed only once it
  # reads back, so a partial file never replaces a good one.
  if tar -czf "$TGZ.tmp" -C "$BASE" --exclude='latents' "run-$RUN_ID" \
      && tar -tzf "$TGZ.tmp" >/dev/null && mv "$TGZ.tmp" "$TGZ"; then
    (cd "$(dirname "$TGZ")" && sha256sum "$(basename "$TGZ")" > "$TGZ.sha256")
    log "archive: $(cat "$TGZ.sha256")"
  else
    log "WARNING: archive failed; results are in $OUT on the volume"
  fi
}

serve() {
  [[ -n "${THEAMA_FETCH_TOKEN:-}" && -f "$TGZ" ]] || return 0
  local web
  web="$(mktemp -d)"
  mkdir "$web/$THEAMA_FETCH_TOKEN"
  ln -s "$TGZ" "$web/$THEAMA_FETCH_TOKEN/theama_v0.tgz"
  echo ok > "$web/index.html"   # no directory listing, so the token is not shown
  log "serving the archive for ${THEAMA_SERVE_MINUTES:-30} min"
  timeout "$(( ${THEAMA_SERVE_MINUTES:-30} * 60 ))" \
    python3 -m http.server 8000 --directory "$web" >/dev/null 2>&1 || true
}

# Per pod, not per run: new code on the same pod does not get a new budget.
STAMP="$BASE/.started-${RUNPOD_POD_ID:-local-$$}"
[[ -f "$STAMP" ]] || date +%s > "$STAMP"
DEADLINE=$(( $(cat "$STAMP") + MAX_MINUTES * 60 ))

# Started before any install or download, so a stuck one is covered too.
MAIN_PID=$$
(
  trap - EXIT
  while (( $(date +%s) < DEADLINE )); do sleep 15; done
  log "time limit of $MAX_MINUTES min reached"
  stop_job "$MAIN_PID"   # first: delete_pod only returns when nothing can be deleted
  delete_pod "time limit"
) &
WATCHDOG_PID=$!

finish() {
  local status=$?
  trap - EXIT
  set +e
  if [[ "$status" == 0 ]]; then log "THEAMA_V0_OK"; else log "THEAMA_V0_FAILED status=$status"; fi
  archive
  serve
  kill "$WATCHDOG_PID" 2>/dev/null
  delete_pod "script ended with status $status"
  exit "$status"
}
trap finish EXIT
trap 'exit 143' TERM INT

# stage <name> <command...>: run once, log to its own file, stop the run on failure.
stage() {
  local name="$1"; shift
  if [[ -f "$OUT/.done-$name" ]]; then log "$name: already done"; return 0; fi
  log "$name: start"
  "$@" 2>&1 | tee -a "$LOGS/$name.log"
  touch "$OUT/.done-$name"
  log "$name: done"
}

install() {
  if ! command -v ffmpeg >/dev/null || ! command -v ffprobe >/dev/null; then
    apt-get update -qq && DEBIAN_FRONTEND=noninteractive apt-get install -y -qq ffmpeg >/dev/null
  fi
  # Two pinned environments: VideoReward needs a much older transformers.
  python3 -m venv "$ENVS/train"
  "$PY" -m pip install -q -r requirements/train_v0.txt -e .
  "$PY" -c 'import torch; assert torch.cuda.is_available(), "CUDA is unavailable"; print(torch.cuda.get_device_name(0), torch.__version__)'
  python3 -m venv "$ENVS/reward"
  "$ENVS/reward/bin/python" -m pip install -q -r requirements/videoreward.txt
  [[ -d "$REWARD/VideoAlign/.git" ]] \
    || git clone -q https://github.com/KwaiVGI/VideoAlign "$REWARD/VideoAlign"
  git -C "$REWARD/VideoAlign" checkout -q "$VIDEOALIGN_REV"
}

fetch() { "$ENVS/train/bin/hf" download "$1" --revision "$2" --local-dir "$3"; }

weights() {
  # shellcheck disable=SC2086  # "<repo> <revision>" is split on purpose
  fetch $WAN_REV "$WAN" && fetch $REWARD_REV "$REWARD/ckpt" && fetch $QWEN_REV "$REWARD/qwen"
}

render() { "$PY" scripts/gen_candidates.py --model ti2v-5b --model-path "$WAN" "${CLIP[@]}" "$@"; }

score() {
  THEAMA_VIDEOALIGN_REPO="$REWARD/VideoAlign" THEAMA_VIDEOREWARD_PATH="$REWARD/ckpt" \
  THEAMA_QWEN2VL_PATH="$REWARD/qwen" PYTHONPATH="$REPO_ROOT/src" \
    "$ENVS/reward/bin/python" scripts/score_eval_set.py --strict "$@"
}

# train_chain <dir> <pair margin> <steps>: score -> pairs -> latents -> LoRA -> file
train_chain() {
  local dir="$1" margin="$2" steps="$3"
  score --videos "$dir/candidates" --prompts eval/dpo_train_v0.jsonl
  "$PY" scripts/make_pref_pairs.py --scores "$dir/candidates/scores.jsonl" \
    --margin "$margin" --max-per-prompt 2 --out "$dir/pairs.jsonl"
  "$PY" scripts/encode_pairs.py --pairs "$dir/pairs.jsonl" --model ti2v-5b \
    --model-path "$WAN" --out "$dir/latents" --strict
  "$PY" scripts/train_dpo.py --config configs/dpo_theama_v0.yaml --model-path "$WAN" \
    --pairs "$dir/latents/pairs_latents.jsonl" --steps "$steps" --out "$dir/run"
  "$PY" scripts/export_lora.py --adapter "$dir/run/$(printf 'lora_step%05d' "$steps")" \
    --name "$NAME" --out "$dir/export" \
    --training-data "clips self-generated with Wan 2.2 TI2V-5B, ranked by VideoReward"
}

smoke() {
  render --prompts eval/dpo_train_v0.jsonl --limit 1 --candidates 2 --out "$OUT/smoke/candidates"
  train_chain "$OUT/smoke" 0 2
  # The exported file, not the training adapter, must load and render.
  render --prompts eval/t2v_v1.jsonl --limit 1 --candidates 1 \
    --lora "$OUT/smoke/export/$NAME.safetensors" --out "$OUT/smoke/with_lora"
}

plan() {
  "$PY" scripts/plan_v0_run.py --smoke "$OUT/smoke" \
    --minutes-left "$(( (DEADLINE - $(date +%s)) / 60 ))" --candidates "$CANDIDATES" \
    --eval-prompts "$EVAL_PROMPTS" --micro-steps "$(( STEPS * GRAD_ACCUM ))" \
    --max-prompts "$MAX_PROMPTS" > "$OUT/prompts.txt"
}

candidates() {
  local args=(--prompts eval/dpo_train_v0.jsonl --limit "$(cat "$OUT/prompts.txt")"
    --candidates "$CANDIDATES" --out "$OUT/candidates")
  render "${args[@]}" || render "${args[@]}"   # finished clips are kept; retry the rest once
}

compare() {
  local side
  render --prompts eval/t2v_v1.jsonl --limit "$EVAL_PROMPTS" --candidates 1 --out "$OUT/eval/base"
  render --prompts eval/t2v_v1.jsonl --limit "$EVAL_PROMPTS" --candidates 1 \
    --lora "$OUT/export/$NAME.safetensors" --out "$OUT/eval/theama"
  for side in base theama; do score --videos "$OUT/eval/$side"; done
  "$PY" scripts/compare_scores.py --before "$OUT/eval/base/scores.jsonl" \
    --after "$OUT/eval/theama/scores.jsonl" \
    --prompts eval/t2v_v1.jsonl --limit "$EVAL_PROMPTS" --out "$OUT/eval/compare.json"
}

# checkpoint <step>: export one saved adapter of $FROM, render, score, compare.
checkpoint() {
  local step="$1" dir="$OUT/step$1"
  "$PY" scripts/export_lora.py --adapter "$FROM/run/$(printf 'lora_step%05d' "$step")" \
    --name "${NAME}_step$step" --out "$dir" \
    --training-data "clips self-generated with Wan 2.2 TI2V-5B, ranked by VideoReward"
  render --prompts eval/t2v_v1.jsonl --limit "$EVAL_PROMPTS" --candidates 1 \
    --lora "$dir/${NAME}_step$step.safetensors" --out "$dir/clips"
  score --videos "$dir/clips"
  "$PY" scripts/compare_scores.py --before "$FROM/eval/base/scores.jsonl" \
    --after "$dir/clips/scores.jsonl" \
    --prompts eval/t2v_v1.jsonl --limit "$EVAL_PROMPTS" --out "$dir/compare.json"
}

export HF_HOME="$WORKSPACE/hf_cache"
log "run $RUN_ID, pod ${RUNPOD_POD_ID:-none}, limit $MAX_MINUTES min"
log "pins: $WAN_REV | $REWARD_REV | $QWEN_REV | KwaiVGI/VideoAlign $VIDEOALIGN_REV"
if [[ -n "${THEAMA_COMPARE_RUN:-}" ]]; then  # fail before the downloads
  FROM="$BASE/$THEAMA_COMPARE_RUN"
  [[ -f "$FROM/eval/base/scores.jsonl" && -n "${THEAMA_COMPARE_STEPS:-}" ]]
  for step in $THEAMA_COMPARE_STEPS; do [[ -d "$FROM/run/$(printf 'lora_step%05d' "$step")" ]]; done
fi
# Not staged: both live on the container disk and are gone after a restart.
install 2>&1 | tee -a "$LOGS/install.log"
weights 2>&1 | tee -a "$LOGS/weights.log"
if [[ -n "${THEAMA_COMPARE_RUN:-}" ]]; then
  for step in $THEAMA_COMPARE_STEPS; do stage "step$step" checkpoint "$step"; done
  exit 0
fi
stage smoke smoke
stage plan plan
stage candidates candidates
stage train train_chain "$OUT" 0.5 "$STEPS"
stage compare compare
