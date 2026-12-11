#!/bin/bash
#SBATCH --job-name=rep-sq-bs128-math-s2
#SBATCH --partition=long,standard
#SBATCH --gres=gpu:a100:1
#SBATCH --exclude=collie
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=1:00:00
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --output=/data/cl/u/mjwei/tinyml/jobs/logs/%x.out
set -eo pipefail
cd /data/cl/u/mjwei/tinyml
source engine/env.sh
echo "host $(hostname)  arch $CUDA_ARCH  job $SLURM_JOB_ID  restart $SLURM_RESTART_COUNT"
[ -f "a100/results_bs128/Qwen3-1.7B/math/live_coverspec_k0-4-8_v2_costsq/seed2/test/DONE" ] && echo "already done: a100/results_bs128/Qwen3-1.7B/math/live_coverspec_k0-4-8_v2_costsq/seed2/test" || \
python -m engine.run --live coverspec --cost cost_a100/Qwen3-1.7B_sq.json --live_k 4 8 --live_v2 --predictor a100/predictors/Qwen3-1.7B/full.npz --model Qwen3-1.7B --model_id Qwen/Qwen3-1.7B --workload math --split test \
    --prompts data/math_test.jsonl --seed 2 --batch_size 128 --merge_batches 8 --max_new_tokens 3072 --max_prompts 0 --out a100/results_bs128/Qwen3-1.7B/math/live_coverspec_k0-4-8_v2_costsq/seed2/test
