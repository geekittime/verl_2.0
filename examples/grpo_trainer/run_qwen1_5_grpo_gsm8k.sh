set -x

export PYTHONPATH=$PYTHONPATH:$(pwd)
# 针对 A100 优化编译速度
export TORCH_CUDA_ARCH_LIST="8.0"

# ---------------------------------------------------
# [关键修改 1] 设置 WandB 的 Team (Entity)
# ---------------------------------------------------
export WANDB_ENTITY="MuLab-RL"
export WANDB_PROJECT="grpo_v2.0"  # 也可以设在这里，或者下面参数里

# ---------------------------------------------------
# [关键修改 2] 解决磁盘空间报警问题 (/tmp 满了)
# 请确保 /data/kangshijia/ray_tmp 所在的磁盘空间充足
# ---------------------------------------------------
export RAY_TMPDIR=$HOME/data/ray_tmp
mkdir -p $RAY_TMPDIR

# 启动指令
# 注意：如果你想用两张卡，请修改 trainer.n_gpus_per_node=2
python3 -m verl.trainer.main_ppo \
    algorithm.adv_estimator=grpo \
    algorithm.norm_adv_by_std_in_grpo=False \
    +custom_reward_function.path=/home/kangshijia/wangbinyu/verl/examples/grpo_trainer/custom_gsm8k_reward.py \
    ++custom_reward_function.name=compute_score \
    trainer.val_before_train=False \
    data.train_files=$HOME/data/gsm8k/train.parquet \
    data.val_files=$HOME/data/gsm8k/test.parquet \
    data.train_batch_size=16 \
    data.max_prompt_length=512 \
    data.max_response_length=512 \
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
    actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=16 \
    actor_rollout_ref.rollout.tensor_model_parallel_size=1 \
    actor_rollout_ref.rollout.name=vllm \
    actor_rollout_ref.rollout.gpu_memory_utilization=0.2 \
    actor_rollout_ref.rollout.n=1 \
    actor_rollout_ref.rollout.load_format=safetensors \
    actor_rollout_ref.rollout.layered_summon=True \
    actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=2 \
    actor_rollout_ref.ref.fsdp_config.param_offload=True \
    algorithm.use_kl_in_reward=False \
    trainer.critic_warmup=0 \
    trainer.logger='["console","wandb"]' \
    trainer.project_name='grpo_v2.0' \
    trainer.experiment_name='qwen0.6b-baseline-grpo' \
    trainer.n_gpus_per_node=2 \
    trainer.nnodes=1 \
    trainer.save_freq=10000 \
    trainer.test_freq=5 \
    trainer.total_epochs=15 $@