#!/bin/bash
#SBATCH --job-name=rep-rule-a6000-code-s2
#SBATCH --partition=long,standard
#SBATCH --gres=gpu:a6000:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=2:00:00
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --output=/data/cl/u/mjwei/tinyml/jobs/logs/%x.out
set -eo pipefail
cd /data/cl/u/mjwei/tinyml
source engine/env.sh
echo "host $(hostname)  arch $CUDA_ARCH  job $SLURM_JOB_ID  restart $SLURM_RESTART_COUNT"
[ -f "results_live/Qwen3-1.7B/code/live_rule_k4_b10_ctx65536_v2/seed2/test/DONE" ] && echo "already done: results_live/Qwen3-1.7B/code/live_rule_k4_b10_ctx65536_v2/seed2/test" || \
python -m engine.run --live rule --cost cost_v2/Qwen3-1.7B.json --live_v2 --live_k 4 --live_b 0.1 --rule_ctx 65536 --model Qwen3-1.7B --model_id Qwen/Qwen3-1.7B --workload code --split test \
    --prompts data/code_test.jsonl --seed 2 --batch_size 16 --merge_batches 1 --max_new_tokens 16384 --max_prompts 0 --out results_live/Qwen3-1.7B/code/live_rule_k4_b10_ctx65536_v2/seed2/test
