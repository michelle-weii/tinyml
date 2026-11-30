#!/bin/bash
#SBATCH --job-name=smoke-Qwen3-8B-math-dev-fixed_k16_b10-s0
#SBATCH --partition=long,standard
#SBATCH --gres=gpu:a100:1
#SBATCH --exclude=collie
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=6:00:00
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --output=/data/cl/u/mjwei/tinyml/jobs/logs/%x.out
[ -f "results_smoke/Qwen3-8B/math/fixed_k16_b10/seed0/dev/DONE" ] && { echo "already done: results_smoke/Qwen3-8B/math/fixed_k16_b10/seed0/dev"; exit 0; }
# Filled in by analysis/make_jobs.py (Python str.format: no bash braces here).
# Resumable: engine.run skips finished batches in results_smoke/Qwen3-8B/math/fixed_k16_b10/seed0/dev/parts/; requeue/resubmit is safe.
set -eo pipefail
cd /data/cl/u/mjwei/tinyml
source engine/env.sh
echo "host $(hostname)  arch $CUDA_ARCH  job $SLURM_JOB_ID  restart $SLURM_RESTART_COUNT"
python -m engine.run --model Qwen3-8B --model_id Qwen/Qwen3-8B --gpu a100 --workload math \
    --split dev --prompts data/math_dev.jsonl --policy fixed_k16_b10 --k 16 --b 0.1 --seed 0 \
    --batch_size 16 --max_new_tokens 2048 --max_prompts 5 --out results_smoke/Qwen3-8B/math/fixed_k16_b10/seed0/dev
# shrink hidden states to 256-d before anyone syncs them (no-op if already reduced)
if [ -f results_smoke/Qwen3-8B/math/fixed_k16_b10/seed0/dev/hidden.npz ]; then python -m predictor.reduce_hidden results_smoke/Qwen3-8B/math/fixed_k16_b10/seed0/dev/hidden.npz; fi
