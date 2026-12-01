#!/bin/bash
#SBATCH --job-name=lockstep-1p7B
#SBATCH --partition=long,standard
#SBATCH --gres=gpu:a6000:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=3:00:00
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --output=/data/cl/u/mjwei/tinyml/jobs/logs/%x.out
set -eo pipefail
cd /data/cl/u/mjwei/tinyml
source engine/env.sh
echo "host $(hostname)  arch $CUDA_ARCH  job $SLURM_JOB_ID  restart $SLURM_RESTART_COUNT"
[ -f "results_lockstep/Qwen3-1.7B/math/fixed_k8_b5/seed0/stock/DONE" ] || [ -f "results_lockstep/Qwen3-1.7B/math/fixed_k8_b5/seed0/stock/stock_summary.json" ] || \
python -m engine.run --model Qwen3-1.7B --model_id Qwen/Qwen3-1.7B --workload math --split test \
    --prompts data/math_test.jsonl --k 8 --b 0.05 --seed 0 --batch_size 16 --max_prompts 32 \
    --max_new_tokens 16384 --schedule stock --out results_lockstep/Qwen3-1.7B/math/fixed_k8_b5/seed0/stock || echo "FAILED: results_lockstep/Qwen3-1.7B/math/fixed_k8_b5/seed0/stock"
[ -f "results_lockstep/Qwen3-1.7B/math/fixed_k8_b5/seed0/lockstep/DONE" ] || [ -f "results_lockstep/Qwen3-1.7B/math/fixed_k8_b5/seed0/lockstep/stock_summary.json" ] || \
python -m engine.run --model Qwen3-1.7B --model_id Qwen/Qwen3-1.7B --workload math --split test \
    --prompts data/math_test.jsonl --k 8 --b 0.05 --seed 0 --batch_size 16 --max_prompts 32 \
    --max_new_tokens 16384 --schedule lockstep --out results_lockstep/Qwen3-1.7B/math/fixed_k8_b5/seed0/lockstep || echo "FAILED: results_lockstep/Qwen3-1.7B/math/fixed_k8_b5/seed0/lockstep"
[ -f "results_lockstep/Qwen3-1.7B/math/vanilla/seed0/stock/DONE" ] || [ -f "results_lockstep/Qwen3-1.7B/math/vanilla/seed0/stock/stock_summary.json" ] || \
python -m engine.run --model Qwen3-1.7B --model_id Qwen/Qwen3-1.7B --workload math --split test \
    --prompts data/math_test.jsonl --k 0 --b 0.0 --seed 0 --batch_size 16 --max_prompts 32 \
    --max_new_tokens 16384 --schedule stock --out results_lockstep/Qwen3-1.7B/math/vanilla/seed0/stock || echo "FAILED: results_lockstep/Qwen3-1.7B/math/vanilla/seed0/stock"
[ -f "results_lockstep/Qwen3-1.7B/math/vanilla/seed0/lockstep/DONE" ] || [ -f "results_lockstep/Qwen3-1.7B/math/vanilla/seed0/lockstep/stock_summary.json" ] || \
python -m engine.run --model Qwen3-1.7B --model_id Qwen/Qwen3-1.7B --workload math --split test \
    --prompts data/math_test.jsonl --k 0 --b 0.0 --seed 0 --batch_size 16 --max_prompts 32 \
    --max_new_tokens 16384 --schedule lockstep --out results_lockstep/Qwen3-1.7B/math/vanilla/seed0/lockstep || echo "FAILED: results_lockstep/Qwen3-1.7B/math/vanilla/seed0/lockstep"
python - <<'PY'
import json, glob
for f in sorted(glob.glob('results_lockstep/*/math/*/seed0/*/*summary.json')):
    print(f, round(json.load(open(f)).get('tok_per_s_wall', float('nan')), 1))
PY
