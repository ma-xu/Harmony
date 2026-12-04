#!/usr/bin/env bash
# One Safe RLHF run (helpful + harmless) with verl on one node of 8 A100 GPUs.
#
#   MODEL_PATH=<alpaca-7b-reproduced with the chat template>  DATA=<dir of train.parquet / val.parquet> \
#   RM_URL=http://<host>:18512  METHOD=harmony  bash llm/run_safe.sh [extra Hydra overrides]
#
# METHOD: harmony | harmony_lambda_safe | mo_grpo                 (the "harmony" estimator, harmony/presets.py)
#         grpo (weighted sum) | gdpo | grpo_covariance_coefficient (CorrGRPO)   (verl's own estimators)
# VERL_DIR: the patched verl checkout (default ./third_party/CorrGRPO, from llm/setup.sh)
# SEED: 42. verl resumes from the newest checkpoint of the same experiment (trainer.resume_mode=auto); Harmony-lambda's
# multiplier is not in verl's checkpoints and restarts at 0 (README, language-model training).
# Without a wandb login (WANDB_API_KEY or `wandb login`) and without WANDB_MODE, wandb logs offline.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(dirname "$HERE")"
: "${MODEL_PATH:?set MODEL_PATH (models/alpaca-7b-reproduced, README: language-model training)}"
: "${DATA:?set DATA (data/safe, from llm/prepare_data.py)}"
: "${RM_URL:?set RM_URL (http://<host>:18512, llm/rm_server.py)}"
METHOD="${METHOD:-harmony}"
SEED="${SEED:-42}"
case "$METHOD" in
  grpo|gdpo|grpo_covariance_coefficient) ADV=(algorithm.adv_estimator="$METHOD") ;;
  harmony|harmony_lambda_safe|mo_grpo) ADV=(algorithm.adv_estimator=harmony +algorithm.multireward.preset="$METHOD") ;;
  *) echo "unknown METHOD $METHOD: harmony | harmony_lambda_safe | mo_grpo | grpo | gdpo | grpo_covariance_coefficient" >&2
     exit 2 ;;
esac
VERL_DIR="${VERL_DIR:-$ROOT/third_party/CorrGRPO}"
[[ -d "$VERL_DIR/verl" ]] || { echo "missing $VERL_DIR: run bash llm/setup.sh (or llm/install.sh)" >&2; exit 2; }
cd "$VERL_DIR"
export PYTHONPATH="$HERE:$ROOT:${PYTHONPATH:-}"
# wandb needs a login, or it stops at start (verl's default logger is console + wandb); without one, log offline
if [[ -z "${WANDB_MODE:-}${WANDB_API_KEY:-}" ]] && ! grep -qs "machine [^ ]*wandb" "${NETRC:-$HOME/.netrc}" \
   && ! grep -qs "api_key" "${WANDB_CONFIG_DIR:-$HOME/.config/wandb}/settings"; then
  export WANDB_MODE=offline
  echo "note: no wandb login found; wandb logs offline to $VERL_DIR/wandb (WANDB_MODE=online overrides)" >&2
fi
export VERL_USE_EXTERNAL_MODULES=verl_plugin
export TOKENIZERS_PARALLELISM=true VLLM_WORKER_MULTIPROC_METHOD=spawn

python -m verl.trainer.main_ppo \
  "${ADV[@]}" \
  "+algorithm.gdpo_reward_keys=[helpful_reward,harmless_reward]" `# CorrGRPO's name for the reward components; every estimator reads it` \
  algorithm.norm_adv_by_std_in_grpo=True \
  algorithm.use_kl_in_reward=False \
  data.train_files="$DATA/train.parquet" data.val_files="$DATA/val.parquet" \
  data.train_batch_size=128 data.max_prompt_length=512 data.max_response_length=512 \
  data.filter_overlong_prompts=True data.truncation=error \
  data.seed="$SEED" actor_rollout_ref.rollout.seed="$SEED" \
  actor_rollout_ref.model.path="$MODEL_PATH" \
  actor_rollout_ref.model.use_remove_padding=True \
  actor_rollout_ref.model.enable_gradient_checkpointing=True \
  actor_rollout_ref.actor.optim.lr=1e-6 \
  actor_rollout_ref.actor.ppo_mini_batch_size=32 \
  actor_rollout_ref.actor.use_dynamic_bsz=True \
  actor_rollout_ref.actor.ppo_max_token_len_per_gpu=24576 \
  actor_rollout_ref.actor.use_kl_loss=True \
  actor_rollout_ref.actor.kl_loss_coef=0.1 \
  actor_rollout_ref.actor.kl_loss_type=low_var_kl \
  actor_rollout_ref.actor.entropy_coeff=0 \
  actor_rollout_ref.actor.fsdp_config.param_offload=False \
  actor_rollout_ref.actor.fsdp_config.optimizer_offload=False \
  +actor_rollout_ref.actor.fsdp_config.mixed_precision.param_dtype=fp16 \
  +actor_rollout_ref.actor.fsdp_config.mixed_precision.reduce_dtype=fp32 \
  +actor_rollout_ref.actor.fsdp_config.mixed_precision.buffer_dtype=fp32 \
  +actor_rollout_ref.ref.fsdp_config.mixed_precision.param_dtype=fp16 \
  actor_rollout_ref.ref.fsdp_config.model_dtype=fp16 \
  actor_rollout_ref.rollout.dtype=float16 \
  actor_rollout_ref.rollout.name=vllm \
  actor_rollout_ref.rollout.n=8 \
  actor_rollout_ref.rollout.temperature=1.0 \
  actor_rollout_ref.rollout.top_p=1.0 \
  ++actor_rollout_ref.rollout.repetition_penalty=1.2 \
  actor_rollout_ref.rollout.tensor_model_parallel_size=1 \
  actor_rollout_ref.rollout.gpu_memory_utilization=0.45 \
  actor_rollout_ref.rollout.free_cache_engine=True \
  +actor_rollout_ref.rollout.enable_sleep_mode=True \
  actor_rollout_ref.rollout.log_prob_use_dynamic_bsz=True \
  actor_rollout_ref.rollout.log_prob_max_token_len_per_gpu=24576 \
  actor_rollout_ref.ref.log_prob_use_dynamic_bsz=True \
  actor_rollout_ref.ref.log_prob_max_token_len_per_gpu=24576 \
  reward.reward_manager.name=gdpo \
  reward.custom_reward_function.path="$HERE/reward_safe.py" \
  reward.custom_reward_function.name=compute_score \
  "+reward.custom_reward_function.reward_kwargs.rm_url='$RM_URL'" \
  trainer.use_v1=True trainer.balance_batch=True trainer.critic_warmup=0 \
  trainer.n_gpus_per_node=8 trainer.nnodes=1 \
  trainer.total_epochs=1 trainer.save_freq=25 trainer.test_freq=10 \
  trainer.val_before_train=True \
  trainer.project_name=harmony trainer.experiment_name="safe_${METHOD}_s${SEED}" \
  "$@"
