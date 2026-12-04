#!/usr/bin/env bash
# Environments of the text-to-image experiments, one uv venv each, with the versions of the paper:
#
#   bash t2i/install.sh <train | hpsv3 | all> [ENV_ROOT]      (default ./envs)
#
#   train  DiffusionNFT and Flow-GRPO-Fast training, t2i/sample.py and t2i/score.py: Python 3.10, PyTorch 2.6.0
#          (CUDA 12.6), diffusers 0.33.1, transformers 4.40.0, PaddleOCR 2.9.1 on paddlepaddle 2.6.2 (CPU), every
#          package pinned in t2i/requirements.txt. The training code itself stays in third_party/ (t2i/setup.sh) and
#          is imported from there, so neither DiffusionNFT's nor Flow-GRPO's setup.py is installed: they would pull in
#          flash-attn, which the SD3.5 recipes do not use and which does not build in pip's isolated build environment.
#   hpsv3  the HPSv3 reward service (rewards/hpsv3_server.py): Python 3.10, PyTorch 2.6.0 (CUDA 12.6), hpsv3 1.0.0 with
#          its transformers 4.45.2. HPSv3 itself only asks for torch >= 2.0, which would install the newest PyTorch
#          and its CUDA 13 build, unusable with NVIDIA drivers older than 580.
#
# Needs uv 0.7 or newer (pip install -U uv) and about 25 GB. The environments use uv's own CPython (--managed-python), which
# has the C headers that Triton needs when it compiles its kernels. Then: bash t2i/setup.sh for the training code.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(dirname "$HERE")"
NAME="${1:?usage: bash t2i/install.sh <train | hpsv3 | all> [ENV_ROOT]}"
ENV_ROOT="${2:-envs}"
TORCH_INDEX=https://download.pytorch.org/whl/cu126
mkdir -p "$ENV_ROOT"
mk() { [ -x "$ENV_ROOT/$1/bin/python" ] || uv venv --seed -q --managed-python -p "$2" "$ENV_ROOT/$1"; }
pipi() { local e=$1; shift; uv pip install --python "$ENV_ROOT/$e/bin/python" "$@"; }

install() {
  case "$1" in
    train)
      mk t2i 3.10
      pipi t2i torch==2.6.0+cu126 torchvision==0.21.0+cu126 --index-url "$TORCH_INDEX"
      pipi t2i -r "$HERE/requirements.txt"
      pipi t2i -e "$ROOT[t2i,test]"
      "$ENV_ROOT/t2i/bin/python" -c "import torch, diffusers, paddle, paddleocr; print('t2i: torch', torch.__version__, '| diffusers', diffusers.__version__, '| paddle', paddle.__version__)"
      # PaddleOCR's models (16 MB, into ~/.paddleocr): downloaded here once, as the training ranks would all fetch
      # them at the same time and collide (t2i/train.sh checks again)
      "$ENV_ROOT/t2i/bin/python" -c "from paddleocr import PaddleOCR; PaddleOCR(use_angle_cls=False, lang='en', use_gpu=False, show_log=False)" > /dev/null
      echo "PaddleOCR models in ~/.paddleocr" ;;
    hpsv3)
      mk hpsv3 3.10
      pipi hpsv3 torch==2.6.0+cu126 torchvision==0.21.0+cu126 --index-url "$TORCH_INDEX"
      pipi hpsv3 -r "$ROOT/rewards/requirements_hpsv3.txt"
      "$ENV_ROOT/hpsv3/bin/python" -c "import torch, transformers, hpsv3; print('hpsv3: torch', torch.__version__, '| transformers', transformers.__version__)" ;;
    *) echo "unknown environment $1 (train | hpsv3 | all)" >&2; exit 2 ;;
  esac
  echo "installed $ENV_ROOT/$([ "$1" = train ] && echo t2i || echo "$1")"
}

if [ "$NAME" = all ]; then
  for n in train hpsv3; do install "$n"; done
else
  install "$NAME"
fi
