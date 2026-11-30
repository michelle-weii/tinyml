#!/bin/bash
#SBATCH --job-name=cs-prewarm-a6000
#SBATCH --partition=long,standard
#SBATCH --gres=gpu:a6000:1
#SBATCH --exclude=collie
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=1:30:00
#SBATCH --output=/data/cl/u/mjwei/tinyml/jobs/logs/prewarm_a6000.out
# Compile the stage-1-shaped JIT kernels once (batch 16, 16K cap) so the first wave of stage-1
# jobs loads them instead of building the same .so concurrently on NFS (-> SIGBUS).
set -eo pipefail
cd /data/cl/u/mjwei/tinyml
source engine/env.sh
export WANDB_MODE=disabled
for k in 0 4 8 16; do
  python -m engine.run --model Qwen3-1.7B --workload chat --split dev --prompts data/chat_dev.jsonl \
    --k $k --b 0.05 --seed 0 --batch_size 16 --max_new_tokens 16384 --max_prompts 16 --warmup_tokens 0 \
    --out results_prewarm/Qwen3-1.7B/k$k
  echo "PREWARM k=$k OK"
done
echo PREWARM ALL OK
