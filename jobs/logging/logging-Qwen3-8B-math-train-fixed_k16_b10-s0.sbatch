#!/bin/bash
#SBATCH --job-name=logging-Qwen3-8B-math-train-fixed_k16_b10-s0
#SBATCH --partition=long,standard
#SBATCH --gres=gpu:a100:1
#SBATCH --exclude=collie
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=6:00:00
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --output=/data/cl/u/mjwei/tinyml/jobs/logs/%x.out
[ -f "results/Qwen3-8B/math/fixed_k16_b10/seed0/train/DONE" ] && { echo "already done: results/Qwen3-8B/math/fixed_k16_b10/seed0/train"; exit 0; }
# Filled in by analysis/make_jobs.py (Python str.format: no bash braces here).
# Resumable: engine.run skips finished batches in results/Qwen3-8B/math/fixed_k16_b10/seed0/train/parts/; requeue/resubmit is safe.
set -eo pipefail
cd /data/cl/u/mjwei/tinyml
source engine/env.sh
echo "host $(hostname)  arch $CUDA_ARCH  job $SLURM_JOB_ID  restart $SLURM_RESTART_COUNT"
python -m engine.run --model Qwen3-8B --model_id Qwen/Qwen3-8B --gpu a100 --workload math \
    --split train --prompts data/math_train.jsonl --policy fixed_k16_b10 --k 16 --b 0.1 --seed 0 \
    --batch_size 16 --max_new_tokens 16384 --max_prompts 0 --out results/Qwen3-8B/math/fixed_k16_b10/seed0/train
# shrink hidden states to 256-d before anyone syncs them (no-op if already reduced)
if [ -f results/Qwen3-8B/math/fixed_k16_b10/seed0/train/hidden.npz ]; then python -m predictor.reduce_hidden results/Qwen3-8B/math/fixed_k16_b10/seed0/train/hidden.npz; fi
