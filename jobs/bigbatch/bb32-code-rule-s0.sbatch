#!/bin/bash
#SBATCH --job-name=bb32-code-rule-s0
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
[ -f "results_bs32/Qwen3-1.7B/code/live_rule_k4_b10_ctx32768_v2/seed0/test/DONE" ] && echo "already done: results_bs32/Qwen3-1.7B/code/live_rule_k4_b10_ctx32768_v2/seed0/test" || \
python -m engine.run --live rule --cost cost_a100/Qwen3-1.7B.json --live_v2 --live_k 4 --live_b 0.1 --rule_ctx 32768 --model Qwen3-1.7B --model_id Qwen/Qwen3-1.7B --workload code --split test \
    --prompts data/code_test.jsonl --seed 0 --batch_size 32 --merge_batches 2 --max_new_tokens 16384 --max_prompts 0 --out results_bs32/Qwen3-1.7B/code/live_rule_k4_b10_ctx32768_v2/seed0/test
