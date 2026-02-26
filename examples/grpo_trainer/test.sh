set -x

export PYTHONPATH=$PYTHONPATH:$(pwd)
export TORCH_CUDA_ARCH_LIST="8.0"

# 清理环境，防止残留进程
pkill -u kangshijia -f vllm
rm -rf /tmp/ray/*

/home/kangshijia/miniconda3/envs/verl/bin/python -m verl.trainer.main_ppo \
    algorithm.adv_estimator=grpo \
    trainer.project_name='grpo_v2.0' \
    trainer.experiment_name='qwen-2.5-grpo-inverse-baseline' \
    trainer.total_epochs=1 \
    trainer.val_before_train=False \
    trainer.n_gpus_per_node=2 \
    data.train_files=$HOME/data/gsm8k/train.parquet \
    data.val_files=$HOME/data/gsm8k/test.parquet \
    data.train_batch_size=4 \
    data.max_prompt_length=256 \
    data.max_response_length=256 \
    data.filter_overlong_prompts=True \
    data.truncation='error' \
    data.shuffle=False \
    actor_rollout_ref.model.path=/data/kangshijia/models/Qwen3-0.6B \
    actor_rollout_ref.model.lora_rank=64 \
    actor_rollout_ref.model.lora_alpha=32 \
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
    actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=1 \
    actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=1 \
    actor_rollout_ref.rollout.tensor_model_parallel_size=1 \
    actor_rollout_ref.rollout.name=vllm \
    actor_rollout_ref.rollout.n=4 \
    algorithm.norm_adv_by_std_in_grpo=False \
    reward_model.enable=False
    reward_model.rollout.name=vllm