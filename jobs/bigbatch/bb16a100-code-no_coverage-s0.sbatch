#!/bin/bash
#SBATCH --job-name=bb16a100-code-no_coverage-s0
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
[ -f "results_bs16_a100/Qwen3-1.7B/code/live_coverspec_k0-4-8_no_coverage_v2/seed0/test/DONE" ] && echo "already done: results_bs16_a100/Qwen3-1.7B/code/live_coverspec_k0-4-8_no_coverage_v2/seed0/test" || \
python -m engine.run --live coverspec --cost cost_a100/Qwen3-1.7B.json --live_k 4 8 --live_v2 --predictor predictors/Qwen3-1.7B/no_coverage.npz --model Qwen3-1.7B --model_id Qwen/Qwen3-1.7B --workload code --split test \
    --prompts data/code_test.jsonl --seed 0 --batch_size 16 --merge_batches 1 --max_new_tokens 16384 --max_prompts 0 --out results_bs16_a100/Qwen3-1.7B/code/live_coverspec_k0-4-8_no_coverage_v2/seed0/test
