#!/bin/bash
#SBATCH --job-name=rep-refit-sq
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
python -m engine.live_cost --results results_cost_a100 --model Qwen3-1.7B \
    --splits train_bs16 train_bs32 train_bs64 train_bs128 --batch_squared --out cost_a100/Qwen3-1.7B_sq.json
python analysis/cost_by_batch.py cost_a100/Qwen3-1.7B.json
python analysis/cost_by_batch.py cost_a100/Qwen3-1.7B_sq.json
echo REFIT SQ DONE
