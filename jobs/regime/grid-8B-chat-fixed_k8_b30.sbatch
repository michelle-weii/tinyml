#!/bin/bash
#SBATCH --job-name=grid-8B-chat-fixed_k8_b30
#SBATCH --partition=long,standard
#SBATCH --gres=gpu:a100:1
#SBATCH --exclude=collie
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=6:00:00
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --output=/data/cl/u/mjwei/tinyml/jobs/logs/%x.out
set -eo pipefail
cd /data/cl/u/mjwei/tinyml
source engine/env.sh
echo "host $(hostname)  arch $CUDA_ARCH  job $SLURM_JOB_ID  restart $SLURM_RESTART_COUNT"
[ -f "results_grid/Qwen3-8B/chat/fixed_k8_b30/seed0/test/DONE" ] && echo "already done: results_grid/Qwen3-8B/chat/fixed_k8_b30/seed0/test" || \
python -m engine.run --model Qwen3-8B --model_id Qwen/Qwen3-8B --workload chat --split test \
    --prompts data/chat_test.jsonl --k 8 --b 0.3 --seed 0 --batch_size 16 --merge_batches 1 \
    --max_new_tokens 16384 --max_prompts 0 --out results_grid/Qwen3-8B/chat/fixed_k8_b30/seed0/test || echo "FAILED: results_grid/Qwen3-8B/chat/fixed_k8_b30/seed0/test"
if [ -f results_grid/Qwen3-8B/chat/fixed_k8_b30/seed0/test/hidden.npz ]; then python -m predictor.reduce_hidden results_grid/Qwen3-8B/chat/fixed_k8_b30/seed0/test/hidden.npz; fi
