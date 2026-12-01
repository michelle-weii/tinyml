#!/bin/bash
#SBATCH --job-name=seed1-8B-code-test-vanilla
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
[ -f "results/Qwen3-8B/code/vanilla/seed1/test/DONE" ] && echo "already done: results/Qwen3-8B/code/vanilla/seed1/test" || \
python -m engine.run --policy vanilla --k 0 --b 0.0 --model Qwen3-8B --model_id Qwen/Qwen3-8B --workload code --split test \
    --prompts data/code_test.jsonl --seed 1 --batch_size 16 --max_new_tokens 16384 \
    --max_prompts 0 --out results/Qwen3-8B/code/vanilla/seed1/test
