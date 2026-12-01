#!/bin/bash
#SBATCH --job-name=bb32-chat-fixed_dev-s0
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
[ -f "results_bs32/Qwen3-1.7B/chat/fixed_k4_b10/seed0/test/DONE" ] && echo "already done: results_bs32/Qwen3-1.7B/chat/fixed_k4_b10/seed0/test" || \
python -m engine.run --k 4 --b 0.1 --model Qwen3-1.7B --model_id Qwen/Qwen3-1.7B --workload chat --split test \
    --prompts data/chat_test.jsonl --seed 0 --batch_size 32 --merge_batches 2 --max_new_tokens 16384 --max_prompts 0 --out results_bs32/Qwen3-1.7B/chat/fixed_k4_b10/seed0/test
