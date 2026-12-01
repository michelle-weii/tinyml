#!/bin/bash
#SBATCH --job-name=control-1p7B-aime26-fixed_k4_b10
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
# control (runner): today's engine, same prompts/seed as last night's fixed runs
[ -f "results_control/Qwen3-1.7B/math/fixed_k4_b10/seed0/test_unseen/DONE" ] || python -m engine.run --policy fixed_k4_b10 --k 4 --b 0.10 --model Qwen3-1.7B --model_id Qwen/Qwen3-1.7B --workload math --split test_unseen --prompts data/math_test_unseen.jsonl --seed 0 --batch_size 16 --max_new_tokens 16384 --max_prompts 0 --out results_control/Qwen3-1.7B/math/fixed_k4_b10/seed0/test_unseen
