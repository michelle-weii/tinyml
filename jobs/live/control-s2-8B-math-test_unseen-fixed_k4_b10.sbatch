#!/bin/bash
#SBATCH --job-name=control-s2-8B-math-test_unseen-fixed_k4_b10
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
[ -f "results_control/Qwen3-8B/math/fixed_k4_b10/seed2/test_unseen/DONE" ] || python -m engine.run --policy fixed_k4_b10 --k 4 --b 0.1 --model Qwen3-8B --model_id Qwen/Qwen3-8B --workload math --split test_unseen --prompts data/math_test_unseen.jsonl --seed 2 --batch_size 16 --max_new_tokens 16384 --max_prompts 0 --out results_control/Qwen3-8B/math/fixed_k4_b10/seed2/test_unseen
