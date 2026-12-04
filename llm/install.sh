#!/usr/bin/env bash
# The language-model environment of the paper (verl training, llm/rm_server.py, llm/eval_safe.py), then CorrGRPO's
# verl with our patch (llm/setup.sh):
#
#   bash llm/install.sh [ENV]      (default ./envs/llm)
#
# Python 3.12 (uv's own CPython), PyTorch 2.10.0 with CUDA 12.8, vLLM 0.19.1, transformers 5.10.4, TransferQueue 0.1.8
# and every other package as pinned in llm/requirements.txt, plus flash-attn 2.8.3.post1, which verl uses for
# attention (attn_implementation flash_attention_2) and padding removal.
#
# flash-attn has no prebuilt wheel for PyTorch 2.10 with CUDA 12, so it is compiled from source: this needs nvcc of a
# CUDA 12 toolkit (12.3 or newer; 12.8 or newer also builds the Blackwell kernels) and about 9 GB of memory per
# parallel job (flash-attn picks MAX_JOBS from the cores and the free memory). It took about 18 minutes with 48 jobs
# for the four default GPU generations; with fewer cores it takes longer. To compile only for your GPUs, set
# FLASH_ATTN_CUDA_ARCHS: 80 for A100, 90 for H100 / H200 (default 80;90;100;120); with 80 on 96 cores, the whole
# environment took 10 minutes. To skip the build, set FLASH_ATTN_WHEEL to a flash-attn 2.8.3.post1 wheel built for
# this PyTorch before. uv keeps the wheel it builds in its cache, so a second environment installs it at once.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(dirname "$HERE")"
ENV="${1:-envs/llm}"
PY="$ENV/bin/python"

if [ -z "${FLASH_ATTN_WHEEL:-}" ]; then
  NVCC="$(command -v nvcc || true)"; [ -n "$NVCC" ] || NVCC="${CUDA_HOME:-/usr/local/cuda}/bin/nvcc"
  if [ ! -x "$NVCC" ]; then
    echo "nvcc not found (PATH, CUDA_HOME): flash-attn 2.8.3.post1 must be compiled for PyTorch 2.10 + CUDA 12. Install a CUDA 12 toolkit (12.3 or newer) or set FLASH_ATTN_WHEEL." >&2
    exit 2
  fi
  CUDA_VER="$("$NVCC" --version | sed -n 's/.*release \([0-9.]*\),.*/\1/p')"
  case "$CUDA_VER" in 12.*) ;; *) echo "nvcc $NVCC is CUDA $CUDA_VER; PyTorch 2.10.0 from PyPI is built with CUDA 12.8, so flash-attn needs a CUDA 12 nvcc (set CUDA_HOME)." >&2; exit 2 ;; esac
  export CUDA_HOME="$(dirname "$(dirname "$NVCC")")"
  echo "flash-attn will be compiled with $NVCC (CUDA $CUDA_VER) for archs ${FLASH_ATTN_CUDA_ARCHS:-80;90;100;120}"
fi

[ -x "$PY" ] || uv venv --seed -q --managed-python -p 3.12 "$ENV"
uv pip install --python "$PY" -r "$HERE/requirements.txt"
uv pip install --python "$PY" wheel   # flash-attn's setup.py imports it
if [ -n "${FLASH_ATTN_WHEEL:-}" ]; then
  uv pip install --python "$PY" "$FLASH_ATTN_WHEEL"
else
  uv pip install --python "$PY" --no-build-isolation flash-attn==2.8.3.post1
fi

# CorrGRPO's verl at the commit we used, with our patch, installed into this environment
(source "$ENV/bin/activate" && bash "$HERE/setup.sh")
uv pip install --python "$PY" -e "$ROOT[test]"
"$PY" -c "import torch, vllm, transformers, flash_attn, transfer_queue, verl, harmony; print('llm: torch', torch.__version__, '| vllm', vllm.__version__, '| transformers', transformers.__version__, '| flash-attn', flash_attn.__version__)"
echo "installed $ENV"
