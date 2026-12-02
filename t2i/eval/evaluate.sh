#!/usr/bin/env bash
# Every held-out reward of the paper for one or more evaluation directories (rendered by t2i/sample.py).
#
#   bash t2i/eval/evaluate.sh <task: ocr | general> <prompt file> <dir> [<dir> ...]
#
#   ocr      OCR-VL, ImageReward, Aesthetic, UnifiedReward (+ UniRwd-A)
#   general  ImageReward, Aesthetic, UnifiedReward (+ UniRwd-A)
#   Environment: ENV_ROOT (./envs, from t2i/eval/install.sh), GPU (the GPU to use, default 0)
#
# Each model is loaded once for all directories. Writes <dir>/scores_<name>.jsonl; the training rewards come from
# t2i/score.py (<dir>/scores.jsonl), and t2i/eval/summarize.py turns both into the rows of Tab. 2.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TASK="$1"; PROMPTS="$2"; shift 2
ENV_ROOT="${ENV_ROOT:-envs}"
export CUDA_VISIBLE_DEVICES="${GPU:-0}"
py() { "$ENV_ROOT/eval-$1/bin/python" "${@:2}"; }

py imagereward "$HERE/imagereward.py" --prompts "$PROMPTS" --images "$@"
py aesthetic "$HERE/aesthetic.py" --prompts "$PROMPTS" --images "$@"
py vllm "$HERE/unifiedreward.py" --prompts "$PROMPTS" --images "$@"
if [ "$TASK" = ocr ]; then
  py paddle "$HERE/ocr_vl.py" paddle --prompts "$PROMPTS" --images "$@"
  py vllm "$HERE/ocr_vl.py" vlm --prompts "$PROMPTS" --images "$@"
  py vllm "$HERE/ocr_vl.py" fuse --prompts "$PROMPTS" --images "$@"
fi
