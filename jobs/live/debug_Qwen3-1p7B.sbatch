#!/bin/bash
#SBATCH --job-name=live-debug
#SBATCH --partition=long,standard
#SBATCH --gres=gpu:a6000:1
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
[ -f cost/Qwen3-1.7B.json ] || python -m engine.live_cost --results results --model Qwen3-1.7B --out cost/Qwen3-1.7B.json
[ -f "results_live_debug/Qwen3-1.7B/math/live_coverspec_k0-8/seed0/test/DONE" ] && echo "already done: results_live_debug/Qwen3-1.7B/math/live_coverspec_k0-8/seed0/test" || \
python -m engine.run --live coverspec --live_k 8 --model Qwen3-1.7B --model_id Qwen/Qwen3-1.7B --workload math --split test \
    --prompts data/math_test.jsonl --seed 0 --batch_size 16 --max_new_tokens 1024 \
    --max_prompts 4 --out results_live_debug/Qwen3-1.7B/math/live_coverspec_k0-8/seed0/test
[ -f "results_live_debug/Qwen3-1.7B/math/live_coverspec/seed0/test/DONE" ] && echo "already done: results_live_debug/Qwen3-1.7B/math/live_coverspec/seed0/test" || \
python -m engine.run --live coverspec --model Qwen3-1.7B --model_id Qwen/Qwen3-1.7B --workload math --split test \
    --prompts data/math_test.jsonl --seed 0 --batch_size 16 --max_new_tokens 1024 \
    --max_prompts 4 --out results_live_debug/Qwen3-1.7B/math/live_coverspec/seed0/test
[ -f "results_live_debug/Qwen3-1.7B/math/live_online_alpha/seed0/test/DONE" ] && echo "already done: results_live_debug/Qwen3-1.7B/math/live_online_alpha/seed0/test" || \
python -m engine.run --live online_alpha --model Qwen3-1.7B --model_id Qwen/Qwen3-1.7B --workload math --split test \
    --prompts data/math_test.jsonl --seed 0 --batch_size 16 --max_new_tokens 1024 \
    --max_prompts 4 --out results_live_debug/Qwen3-1.7B/math/live_online_alpha/seed0/test
(cd analysis && python watch_logs.py --results ../results_live_debug --out ../results_live_debug/processed --once)
cat results_live_debug/processed/STATUS.md
