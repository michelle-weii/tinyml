#!/bin/bash
#SBATCH --job-name=rep-rule-a100-chat-s1
#SBATCH --partition=long,standard
#SBATCH --gres=gpu:a100:1
#SBATCH --exclude=collie
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=2:00:00
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --output=/data/cl/u/mjwei/tinyml/jobs/logs/%x.out
set -eo pipefail
cd /data/cl/u/mjwei/tinyml
source engine/env.sh
echo "host $(hostname)  arch $CUDA_ARCH  job $SLURM_JOB_ID  restart $SLURM_RESTART_COUNT"
[ -f "a100/results_live/Qwen3-1.7B/chat/live_rule_k4_b10_ctx16384_v2/seed1/test/DONE" ] && echo "already done: a100/results_live/Qwen3-1.7B/chat/live_rule_k4_b10_ctx16384_v2/seed1/test" || \
python -m engine.run --live rule --cost cost_a100/Qwen3-1.7B.json --live_v2 --live_k 4 --live_b 0.1 --rule_ctx 16384 --model Qwen3-1.7B --model_id Qwen/Qwen3-1.7B --workload chat --split test \
    --prompts data/chat_test.jsonl --seed 1 --batch_size 16 --merge_batches 1 --max_new_tokens 16384 --max_prompts 0 --out a100/results_live/Qwen3-1.7B/chat/live_rule_k4_b10_ctx16384_v2/seed1/test
