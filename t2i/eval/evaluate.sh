#!/usr/bin/env bash
# Every held-out reward of the paper for one or more evaluation directories (rendered by t2i/sample.py).
#
#   bash t2i/eval/evaluate.sh <task: ocr | general> <prompt file> <dir> [<dir> ...]
#
#   ocr      OCR-VL, ImageReward, Aesthetic, UnifiedReward (+ UniRwd-A)
#   general  ImageReward, Aesthetic, UnifiedReward (+ UniRwd-A)
#   Environment: ENV_ROOT (./envs, from t2i/eval/install.sh), GPU (the GPU to use, default 0),
#                SKIP_DONE=1 (run each evaluator only on the directories that lack its complete scores, to resume)
#
# Each model is loaded once for all directories. Writes <dir>/scores_<name>.jsonl; the training rewards come from
# t2i/score.py (<dir>/scores.jsonl), and t2i/eval/summarize.py turns both into the rows of Tab. 2.
# A failing evaluator does not stop the others; the script lists the failures at the end and then exits with 1.
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
USAGE="usage: bash t2i/eval/evaluate.sh <ocr | general> <prompt file> <dir> [<dir> ...]"
TASK="${1:?$USAGE}"; PROMPTS="${2:?$USAGE}"; shift 2
[ $# -gt 0 ] || { echo "$USAGE" >&2; exit 2; }
DIRS=("$@")
ENV_ROOT="${ENV_ROOT:-envs}"
export CUDA_VISIBLE_DEVICES="${GPU:-0}"
case "$TASK" in ocr|general) ;; *) echo "unknown task $TASK (ocr | general)" >&2; exit 2 ;; esac
NEED=(imagereward aesthetic vllm); [ "$TASK" = ocr ] && NEED+=(paddle)
for e in "${NEED[@]}"; do
  [ -x "$ENV_ROOT/eval-$e/bin/python" ] || { echo "missing $ENV_ROOT/eval-$e: run bash t2i/eval/install.sh all $ENV_ROOT" >&2; exit 2; }
done

FAILED=()
# the directories whose <file> is missing or has fewer lines than the directory has images (all with SKIP_DONE unset)
pending() {
  local d n
  for d in "${DIRS[@]}"; do
    n=$(find "$d" -maxdepth 1 -name '[0-9]*.png' | wc -l)
    if [ "${SKIP_DONE:-0}" != 1 ] || [ ! -f "$d/$1" ] || [ "$(wc -l < "$d/$1")" -lt "$n" ]; then echo "$d"; fi
  done
}
# run <name> <output file> <env> <script> [args...] on the pending directories
run() {
  local name=$1 out=$2 env=$3; shift 3
  local todo; mapfile -t todo < <(pending "$out")
  if [ ${#todo[@]} -eq 0 ]; then echo "[evaluate] $name: done in every directory (SKIP_DONE=1)"; return 0; fi
  echo "[evaluate] $name: ${#todo[@]} director$([ ${#todo[@]} = 1 ] && echo y || echo ies)"
  if ! "$ENV_ROOT/eval-$env/bin/python" "$@" --prompts "$PROMPTS" --images "${todo[@]}"; then
    echo "[evaluate] $name FAILED (see above)" >&2; FAILED+=("$name"); return 1
  fi
}

run imagereward scores_imagereward.jsonl imagereward "$HERE/imagereward.py"
run aesthetic scores_aesthetic.jsonl aesthetic "$HERE/aesthetic.py"
run unifiedreward scores_unifiedreward.jsonl vllm "$HERE/unifiedreward.py"
if [ "$TASK" = ocr ]; then
  ok=1
  run ocr_vl/paddle ocr_paddle.jsonl paddle "$HERE/ocr_vl.py" paddle || ok=0
  run ocr_vl/vlm ocr_vlm.jsonl vllm "$HERE/ocr_vl.py" vlm || ok=0
  if [ $ok = 1 ]; then run ocr_vl/fuse scores_ocr_vl.jsonl vllm "$HERE/ocr_vl.py" fuse
  else echo "[evaluate] ocr_vl/fuse skipped: it needs both readers" >&2; FAILED+=("ocr_vl/fuse"); fi
fi

if [ ${#FAILED[@]} -gt 0 ]; then
  echo "[evaluate] failed: ${FAILED[*]}. Fix the cause and rerun with SKIP_DONE=1 to keep the finished scores." >&2
  exit 1
fi
echo "[evaluate] all evaluators done"
