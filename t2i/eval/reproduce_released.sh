#!/usr/bin/env bash
# The text-to-image part of "Reproducing the paper's numbers" (README) in one command: render the six released
# checkpoints and the base model on the test prompts (t2i/sample.py), score them with the four training rewards
# (t2i/score.py, with HPSv3 servers started and stopped here) and the five held-out rewards (t2i/eval/evaluate.sh),
# and print the tables (t2i/eval/summarize.py).
#
#   bash t2i/eval/reproduce_released.sh [GPUS]          (default 0,1,2,3,4,5,6,7; any number of GPUs)
#
#   Environment: ENV_ROOT    ./envs: t2i and hpsv3 (t2i/install.sh), eval-* (t2i/eval/install.sh)
#                THIRD_PARTY ./third_party (t2i/setup.sh): the test prompts and the training reward code
#                OUT         ./renders/released: <checkpoint>/it0500 (base model: base_ocr/it0000, base_general/it0000)
#                N_PROMPTS   only the first N test prompts of each task: a quick check of the whole pipeline
#                HPSV3_PORT  18109: the HPSv3 servers listen on HPSV3_PORT, HPSV3_PORT + 1, ... (pick another base
#                            when a training run's HPSv3 server already uses 18109 on this machine)
#
# Every stage resumes: rendered images and complete score files are kept, so after a failure, rerun the same command.
# On 8 A100s it takes about 45 minutes (rendering 24 min, training rewards 9 min, held-out rewards 10 min), the first
# time longer for the downloads (about 90 GB). With N_PROMPTS=16, about 10 minutes. Logs: $OUT/logs.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(dirname "$(dirname "$HERE")")"
cd "$ROOT"   # relative paths (ENV_ROOT, OUT) are taken from the root of the repository
IFS=, read -ra GPUS <<< "${1:-0,1,2,3,4,5,6,7}"
G=${#GPUS[@]}
ENV_ROOT="${ENV_ROOT:-envs}"; export ENV_ROOT
THIRD_PARTY="${THIRD_PARTY:-$ROOT/third_party}"; export THIRD_PARTY
OUT="${OUT:-renders/released}"
PORT0="${HPSV3_PORT:-18109}"
PY="$ENV_ROOT/t2i/bin/python"
for p in "$PY" "$ENV_ROOT/hpsv3/bin/python"; do
  [ -x "$p" ] || { echo "missing $p: run bash t2i/install.sh all $ENV_ROOT" >&2; exit 2; }
done
for d in DiffusionNFT/flow_grpo flow_grpo/dataset; do
  [ -d "$THIRD_PARTY/$d" ] || { echo "missing $THIRD_PARTY/$d: run bash t2i/setup.sh" >&2; exit 2; }
done
mkdir -p "$OUT/logs"
log() { echo "[$(date +%H:%M:%S)] $*"; }

P_OCR="$THIRD_PARTY/DiffusionNFT/dataset/ocr/test.txt"
P_GEN="$THIRD_PARTY/flow_grpo/dataset/pickscore_sfw/test.txt"   # also in DiffusionNFT/dataset (t2i/setup.sh)
if [ -n "${N_PROMPTS:-}" ]; then
  head -n "$N_PROMPTS" "$P_OCR" > "$OUT/prompts_ocr.txt"; P_OCR="$OUT/prompts_ocr.txt"
  head -n "$N_PROMPTS" "$P_GEN" > "$OUT/prompts_general.txt"; P_GEN="$OUT/prompts_general.txt"
fi
prompts() { [ "$1" = ocr ] && echo "$P_OCR" || echo "$P_GEN"; }
n_prompts() { grep -c . "$(prompts "$1")"; }
n_images() { find "$1" -maxdepth 1 -name '[0-9]*.png' 2>/dev/null | wc -l; }

# name, task, LoRA (empty: the base model)
JOBS=("base_ocr ocr -" "base_general general -"
      "ocr_diffusionnft ocr ma-xu/Harmony-SD3.5M/ocr_diffusionnft"
      "ocr_flowgrpofast ocr ma-xu/Harmony-SD3.5M/ocr_flowgrpofast"
      "ocr_diffusionnft_lambda ocr ma-xu/Harmony-SD3.5M/ocr_diffusionnft_lambda"
      "ocr_flowgrpofast_lambda ocr ma-xu/Harmony-SD3.5M/ocr_flowgrpofast_lambda"
      "general_diffusionnft general ma-xu/Harmony-SD3.5M/general_diffusionnft"
      "general_flowgrpofast general ma-xu/Harmony-SD3.5M/general_flowgrpofast")
dir_of() { case "$1" in base_*) echo "$OUT/$1/it0000" ;; *) echo "$OUT/$1/it0500" ;; esac; }

# run_on_gpus <function>: job k runs as `<function> <gpu> <job>` on GPU k mod G; the jobs of one GPU run in turn
run_on_gpus() {
  local fn=$1 g pids=() rc=0
  for ((g = 0; g < G; g++)); do
    ( for ((k = g; k < ${#JOBS[@]}; k += G)); do "$fn" "${GPUS[g]}" ${JOBS[k]} || exit 1; done ) &
    pids+=($!)
  done
  for p in "${pids[@]}"; do wait "$p" || rc=1; done
  return $rc
}

# complete scores: as many as images, and an image for every prompt
scored() {  # name task
  local d; d="$(dir_of "$1")"
  [ -f "$d/scores.jsonl" ] && [ "$(wc -l < "$d/scores.jsonl")" -ge "$(n_images "$d")" ] \
    && [ "$(n_images "$d")" -ge "$(n_prompts "$2")" ]
}
# stage 2 starts HPSv3 servers on ports PORT0 .. PORT0 + H - 1: check them now rather than after rendering, since
# another server there would answer our health checks and take our load
H=$(( (G + 1) / 2 )); [ $H -gt 4 ] && H=4
todo=0; for j in "${JOBS[@]}"; do set -- $j; scored "$1" "$2" || todo=1; done
if [ $todo = 1 ]; then
  for ((h = 0; h < H; h++)); do
    curl -s -o /dev/null "http://127.0.0.1:$((PORT0 + h))/" 2> /dev/null \
      && { echo "port $((PORT0 + h)) is in use (an HPSv3 server of a training run?): set HPSV3_PORT to a free base port" >&2; exit 2; }
  done
fi

# ---- 1. render -------------------------------------------------------------------------------------------------
render() {  # gpu name task lora
  local d; d="$(dir_of "$2")"
  [ "$(n_images "$d")" -ge "$(n_prompts "$3")" ] && return 0
  local lora=(); [ "$4" != - ] && lora=(--lora "$4")
  CUDA_VISIBLE_DEVICES=$1 "$PY" "$ROOT/t2i/sample.py" "${lora[@]}" --prompts "$(prompts "$3")" --out "$d" \
    --skip_existing > "$OUT/logs/render_$2.log" 2>&1 || { echo "render $2 failed: $OUT/logs/render_$2.log" >&2; return 1; }
  log "rendered $2"
}
log "1/4 render ${#JOBS[@]} evaluation directories on $G GPU(s)"
run_on_gpus render

# ---- 2. training rewards (OCR, PickScore, HPSv3, CLIPScore) ----------------------------------------------------
todo=0; for j in "${JOBS[@]}"; do set -- $j; scored "$1" "$2" || todo=1; done
if [ $todo = 1 ]; then
  # PaddleOCR downloads its models on first use; one process here, so that the parallel scorers below do not collide
  "$PY" -c "from paddleocr import PaddleOCR; PaddleOCR(use_angle_cls=False, lang='en', use_gpu=False, show_log=False)" \
    > /dev/null
  SERVERS=(); URLS=()
  stop_servers() { for p in "${SERVERS[@]}"; do kill "$p" 2>/dev/null || true; done; }
  trap stop_servers EXIT
  for ((h = 0; h < H; h++)); do
    CUDA_VISIBLE_DEVICES=${GPUS[h]} "$ENV_ROOT/hpsv3/bin/python" "$ROOT/rewards/hpsv3_server.py" --port $((PORT0 + h)) \
      > "$OUT/logs/hpsv3_$((PORT0 + h)).log" 2>&1 &
    SERVERS+=($!); URLS+=("http://127.0.0.1:$((PORT0 + h))")
  done
  export HPSV3_URL; HPSV3_URL=$(IFS=,; echo "${URLS[*]}")
  log "2/4 training rewards: waiting for $H HPSv3 server(s) ($HPSV3_URL)"
  for ((h = 0; h < H; h++)); do   # up to 30 minutes: the first start downloads HPSv3 and Qwen2-VL-7B
    for ((t = 0; t < 180; t++)); do
      curl -sf "${URLS[h]}/health" > /dev/null && break
      kill -0 "${SERVERS[h]}" 2> /dev/null || break
      sleep 10
    done
    curl -sf "${URLS[h]}/health" > /dev/null \
      || { echo "HPSv3 server ${URLS[h]} did not start: $OUT/logs/hpsv3_$((PORT0 + h)).log" >&2; exit 1; }
  done
  score() {  # gpu name task lora
    scored "$2" "$3" && return 0
    CUDA_VISIBLE_DEVICES=$1 "$PY" "$ROOT/t2i/score.py" --task "$3" --images "$(dir_of "$2")" --prompts "$(prompts "$3")" \
      > "$OUT/logs/score_$2.log" 2>&1 || { echo "score $2 failed: $OUT/logs/score_$2.log" >&2; return 1; }
    log "scored $2"
  }
  run_on_gpus score
  stop_servers; trap - EXIT
else
  log "2/4 training rewards: every directory is scored"
fi

# ---- 3. held-out rewards (OCR-VL, ImageReward, Aesthetic, UnifiedReward) ----------------------------------------
heldout() {  # gpu name task lora
  GPU=$1 SKIP_DONE=1 bash "$HERE/evaluate.sh" "$3" "$(prompts "$3")" "$(dir_of "$2")" > "$OUT/logs/heldout_$2.log" 2>&1 \
    || { echo "held-out rewards of $2 failed: $OUT/logs/heldout_$2.log" >&2; return 1; }
  log "held-out rewards of $2 done"
}
log "3/4 held-out rewards"
run_on_gpus heldout

# ---- 4. tables ---------------------------------------------------------------------------------------------------
log "4/4 tables (raw units; compare with the README)"
for task in ocr general; do
  runs=(); for j in "${JOBS[@]}"; do set -- $j; [ "$2" = $task ] && [ "$3" != - ] && runs+=(--run "$1=$(dir_of "$1")"); done
  "$PY" "$HERE/summarize.py" --task $task --base "$(dir_of base_$task)" "${runs[@]}" | tee "$OUT/table_$task.txt"
done
