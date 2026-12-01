#!/bin/bash
#SBATCH --job-name=v2-8B-math-test_unseen-live_coverspec_k0-4-8_b10_v2-s0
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
echo "host $(hostname)  job $SLURM_JOB_ID  restart $SLURM_RESTART_COUNT"
[ -f "results_live/Qwen3-8B/math/live_coverspec_k0-4-8_b10_v2/seed0/test_unseen/DONE" ] && echo "already done: results_live/Qwen3-8B/math/live_coverspec_k0-4-8_b10_v2/seed0/test_unseen" || \
python -m engine.run --live coverspec --live_k 4 8 --live_b 0.10 --live_v2 --cost cost_v2/Qwen3-8B.json --model Qwen3-8B --model_id Qwen/Qwen3-8B --workload math --split test_unseen \
    --prompts data/math_test_unseen.jsonl --seed 0 --batch_size 16 --max_new_tokens 16384 --max_prompts 0 --out results_live/Qwen3-8B/math/live_coverspec_k0-4-8_b10_v2/seed0/test_unseen
