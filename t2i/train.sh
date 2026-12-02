#!/usr/bin/env bash
# One text-to-image run (run it on every node).
#
#   bash t2i/train.sh <backend> <task> <method>
#     backend : nft (DiffusionNFT) | flow_grpo_fast (Flow-GRPO-Fast)
#     task    : ocr (text rendering) | general (general prompts)
#     method  : a preset of harmony/presets.py, e.g. harmony, harmony_lambda_ocr, gdpo, weighted_sum
#
#   Environment: NNODES (1), NODE_RANK (0), MASTER_ADDR (localhost), MASTER_PORT (29500), NPROC (GPUs per node, 8),
#                THIRD_PARTY (./third_party, from t2i/setup.sh), HPSV3_URL (the HPSv3 servers)
#   The paper uses 2 nodes x 8 A100 GPUs; every run has 48 prompts x 24 images per iteration and 500 iterations.
#   The recipes need a per-GPU batch of at most 9 images that fills whole groups of 24 in every sampling round, so
#   the total GPU count must be 3, 4, 6, 8, 12, 16 or 24 (not 1, 2 or 5).
#   Extra arguments go to the training script, e.g. --config.num_epochs=2 for a two-iteration test.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(dirname "$HERE")"
BACKEND="$1"; TASK="$2"; METHOD="$3"; shift 3
THIRD_PARTY="${THIRD_PARTY:-$ROOT/third_party}"
case "$BACKEND" in
  nft)            DIR="$THIRD_PARTY/DiffusionNFT"; SCRIPT=scripts/train_nft_sd3.py; CFG="$HERE/config_nft.py" ;;
  flow_grpo_fast) DIR="$THIRD_PARTY/flow_grpo";    SCRIPT=scripts/train_sd3_fast.py; CFG="$HERE/config_flow_grpo_fast.py" ;;
  *) echo "unknown backend $BACKEND (nft | flow_grpo_fast)" >&2; exit 2 ;;
esac
if [[ "$BACKEND" == nft && "$TASK" == general && "$METHOD" == harmony ]]; then
  echo "note: the paper uses harmony_x035 (advantage x 0.35) for general prompts with DiffusionNFT" >&2
fi
cd "$DIR"
export PYTHONPATH="$ROOT:$DIR:${PYTHONPATH:-}"
torchrun --nnodes "${NNODES:-1}" --node_rank "${NODE_RANK:-0}" --nproc_per_node "${NPROC:-8}" \
  --master_addr "${MASTER_ADDR:-localhost}" --master_port "${MASTER_PORT:-29500}" \
  "$SCRIPT" --config "$CFG:$TASK,$METHOD" "$@"
