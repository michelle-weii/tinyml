#!/bin/bash
#SBATCH --job-name=live-8B-math-test_unseen-live_online_alpha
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
[ -f cost/Qwen3-8B.json ] || python -m engine.live_cost --results results --model Qwen3-8B --out cost/Qwen3-8B.json
[ -f "results_live/Qwen3-8B/math/live_online_alpha/seed0/test_unseen/DONE" ] && echo "already done: results_live/Qwen3-8B/math/live_online_alpha/seed0/test_unseen" || \
python -m engine.run --live online_alpha --model Qwen3-8B --model_id Qwen/Qwen3-8B --workload math --split test_unseen \
    --prompts data/math_test_unseen.jsonl --seed 0 --batch_size 16 --max_new_tokens 16384 \
    --max_prompts 0 --out results_live/Qwen3-8B/math/live_online_alpha/seed0/test_unseen
