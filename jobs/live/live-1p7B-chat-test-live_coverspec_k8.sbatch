#!/bin/bash
#SBATCH --job-name=live-1p7B-chat-test-live_coverspec_k8
#SBATCH --partition=long,standard
#SBATCH --gres=gpu:a6000:1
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
[ -f cost/Qwen3-1.7B.json ] || python -m engine.live_cost --results results --model Qwen3-1.7B --out cost/Qwen3-1.7B.json
[ -f "results_live/Qwen3-1.7B/chat/live_coverspec_k8/seed0/test/DONE" ] && echo "already done: results_live/Qwen3-1.7B/chat/live_coverspec_k8/seed0/test" || \
python -m engine.run --live coverspec --live_k 8 --no_k0 --model Qwen3-1.7B --model_id Qwen/Qwen3-1.7B --workload chat --split test \
    --prompts data/chat_test.jsonl --seed 0 --batch_size 16 --max_new_tokens 16384 \
    --max_prompts 0 --out results_live/Qwen3-1.7B/chat/live_coverspec_k8/seed0/test
