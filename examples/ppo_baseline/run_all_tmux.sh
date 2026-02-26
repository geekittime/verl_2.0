#!/usr/bin/env bash
set -xeuo pipefail

REPO_ROOT=/home/kangshijia/wangbinyu/verl
SESSION_NAME=ppo_baseline
LOG_DIR=${REPO_ROOT}/examples/ppo_baseline/logs

GPU_DAPO=${GPU_DAPO:-0}
GPU_GRPO=${GPU_GRPO:-1}
GPU_PPO=${GPU_PPO:-2}

mkdir -p "$LOG_DIR"

if tmux has-session -t "$SESSION_NAME" 2>/dev/null; then
    tmux kill-session -t "$SESSION_NAME"
fi

tmux new-session -d -s "$SESSION_NAME" -n dapo
tmux new-window -t "$SESSION_NAME": -n grpo
tmux new-window -t "$SESSION_NAME": -n ppo

tmux send-keys -t "$SESSION_NAME":dapo "cd ${REPO_ROOT} && CUDA_VISIBLE_DEVICES=${GPU_DAPO} NUM_GPUS=1 bash examples/ppo_baseline/run_dapo.sh > ${LOG_DIR}/dapo.log 2>&1" C-m
tmux send-keys -t "$SESSION_NAME":grpo "cd ${REPO_ROOT} && CUDA_VISIBLE_DEVICES=${GPU_GRPO} NUM_GPUS=1 bash examples/ppo_baseline/run_grpo.sh > ${LOG_DIR}/grpo.log 2>&1" C-m
tmux send-keys -t "$SESSION_NAME":ppo "cd ${REPO_ROOT} && CUDA_VISIBLE_DEVICES=${GPU_PPO} NUM_GPUS=1 bash examples/ppo_baseline/run_ppo.sh > ${LOG_DIR}/ppo.log 2>&1" C-m

echo "tmux session created: ${SESSION_NAME}"
echo "Attach with: tmux attach -t ${SESSION_NAME}"
echo "Window/GPU mapping: dapo->${GPU_DAPO}, grpo->${GPU_GRPO}, ppo->${GPU_PPO}"
