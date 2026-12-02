#!/usr/bin/env bash
# Environments of the held-out evaluators, one uv venv each, with the versions of the paper's evaluation:
#
#   bash t2i/eval/install.sh <vllm | paddle | imagereward | aesthetic | all> [ENV_ROOT]     (default ./envs)
#
#   vllm         UnifiedReward 2.0 and the VLM reader of OCR-VL (Qwen3-VL-8B): vLLM 0.30.0, Python 3.12
#   paddle       the PaddleOCR reader of OCR-VL (PP-OCRv5, GPU): paddlepaddle-gpu 3.4.0 (CUDA 12.9), PaddleOCR 3.7.0
#   imagereward  ImageReward v1.0: image-reward 1.5, torch 2.6, transformers 4.40 (its BLIP code needs this version)
#   aesthetic    Aesthetic Predictor V2.5 (SigLIP so400m): torch 2.6, transformers 4.46.3
#
# Needs uv (pip install uv). The four cannot share one environment: paddlepaddle-gpu and vLLM pin different CUDA
# libraries, and ImageReward breaks on newer transformers.
set -euo pipefail
NAME="$1"
ROOT="${2:-envs}"
mkdir -p "$ROOT"
mk() { [ -x "$ROOT/eval-$1/bin/python" ] || uv venv --seed -q -p "$2" "$ROOT/eval-$1"; }
pipi() { local e=$1; shift; uv pip install --python "$ROOT/eval-$e/bin/python" "$@"; }

install() {
  case "$1" in
    vllm)
      mk vllm 3.12
      pipi vllm "vllm==0.30.0" pillow numpy ;;
    paddle)
      mk paddle 3.12
      pipi paddle "paddlepaddle-gpu==3.4.0" --index-url https://www.paddlepaddle.org.cn/packages/stable/cu129/ \
           --extra-index-url https://pypi.org/simple --index-strategy unsafe-best-match
      pipi paddle "paddleocr==3.7.0" "paddlex==3.7.2" python-Levenshtein numpy pillow ;;
    imagereward)
      mk imagereward 3.10
      pipi imagereward torch==2.6.0 torchvision==0.21.0 transformers==4.40.0 tokenizers==0.19.1 \
           huggingface-hub==0.29.1 numpy==1.26.4 pillow==10.4.0 image-reward==1.5 timm==0.6.13 fairscale==0.4.13 \
           ftfy regex "setuptools<70" wheel pyarrow==14.0.2
      # ImageReward imports OpenAI's clip, whose setup.py needs pkg_resources: build without isolation
      pipi imagereward --no-build-isolation \
           "clip @ git+https://github.com/openai/CLIP.git@dcba3cb2e2827b402d2701e7e1c7d9fed8a20ef1" ;;
    aesthetic)
      mk aesthetic 3.11
      pipi aesthetic torch==2.6.0 torchvision==0.21.0 transformers==4.46.3 accelerate numpy==1.26.4 safetensors \
           sentencepiece protobuf pillow
      pipi aesthetic --no-deps aesthetic-predictor-v2-5==2024.12.18.1 ;;
    *) echo "unknown environment $1 (vllm | paddle | imagereward | aesthetic | all)" >&2; exit 2 ;;
  esac
  echo "installed $ROOT/eval-$1"
}

if [ "$NAME" = all ]; then
  for n in vllm paddle imagereward aesthetic; do install "$n"; done
else
  install "$NAME"
fi
