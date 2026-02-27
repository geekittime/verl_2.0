#!/usr/bin/env bash
set -xeuo pipefail

SCRIPT_DIR=$(cd "$(dirname "$0")" && pwd)
VERL_ROOT=$(cd "${SCRIPT_DIR}/../.." && pwd)
PYTHON_BIN=${PYTHON_BIN:-/home/kangshijia/miniconda3/envs/verl/bin/python3}

export PYTHONPATH="${VERL_ROOT}:${PYTHONPATH:-}"
export TORCH_CUDA_ARCH_LIST="8.0"
export WANDB_API_KEY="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"
export WANDB_ENTITY="MuLab-RL"
export WANDB_PROJECT="ppo_baseline"

export RAY_TMPDIR=${RAY_TMPDIR:-$HOME/data/ray_tmp}
mkdir -p "$RAY_TMPDIR"

TRAIN_FILES=${TRAIN_FILES:-/data/kangshijia/zhaolekun/ppo_dapo_verl/data/dapo_train.parquet}
VAL_FILES=${VAL_FILES:-/data/kangshijia/zhaolekun/ppo_dapo_verl/data/aime24_val.parquet}
MODEL_PATH=${MODEL_PATH:-/data/kangshijia/models/Qwen2.5-Math-7B-Instruct}
NUM_GPUS=${NUM_GPUS:-4}

"${PYTHON_BIN}" -m verl.trainer.main_ppo \
    algorithm.adv_estimator=gae \
    reward_model.reward_manager=dapo \
    trainer.val_before_train=False \
    data.train_files="$TRAIN_FILES" \
    data.val_files="$VAL_FILES" \
    data.train_batch_size=16 \
    data.max_prompt_length=512 \
    data.max_response_length=4096 \
    data.filter_overlong_prompts=True \
    data.truncation='error' \
    data.shuffle=False \
    actor_rollout_ref.model.path="$MODEL_PATH" \
    actor_rollout_ref.actor.optim.lr=1e-6 \
    actor_rollout_ref.model.use_remove_padding=True \
    actor_rollout_ref.actor.ppo_mini_batch_size=4 \
    actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=1 \
    actor_rollout_ref.actor.use_kl_loss=True \
    actor_rollout_ref.actor.kl_loss_coef=0.0 \
    actor_rollout_ref.actor.kl_loss_type=low_var_kl \
    actor_rollout_ref.actor.entropy_coeff=0 \
    actor_rollout_ref.model.enable_gradient_checkpointing=True \
    actor_rollout_ref.actor.fsdp_config.param_offload=False \
    actor_rollout_ref.actor.fsdp_config.optimizer_offload=False \
    actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=16 \
    actor_rollout_ref.rollout.tensor_model_parallel_size=1 \
    actor_rollout_ref.rollout.name=vllm \
    actor_rollout_ref.rollout.gpu_memory_utilization=0.4 \
    actor_rollout_ref.rollout.n=4 \
    actor_rollout_ref.rollout.load_format=safetensors \
    actor_rollout_ref.rollout.layered_summon=True \
    actor_rollout_ref.rollout.checkpoint_engine.update_weights_bucket_megabytes=4096 \
    actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=2 \
    actor_rollout_ref.ref.fsdp_config.param_offload=True \
    critic.optim.lr=1e-5 \
    critic.model.use_remove_padding=True \
    critic.model.path="$MODEL_PATH" \
    critic.model.enable_gradient_checkpointing=False \
    critic.ppo_micro_batch_size_per_gpu=1 \
    critic.model.fsdp_config.param_offload=False \
    critic.model.fsdp_config.optimizer_offload=False \
    algorithm.use_kl_in_reward=False \
    trainer.critic_warmup=0 \
    trainer.logger='["console","wandb"]' \
    trainer.project_name='ppo_baseline' \
    trainer.experiment_name='ppo' \
    trainer.n_gpus_per_node="$NUM_GPUS" \
    trainer.nnodes=1 \
    trainer.save_freq=10000 \
    trainer.test_freq=10 \
    trainer.total_epochs=15 "$@"
