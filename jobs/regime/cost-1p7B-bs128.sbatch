#!/bin/bash
#SBATCH --job-name=cost-1p7B-bs128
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
[ -f "results_cost/Qwen3-1.7B/math/vanilla/seed0/train_bs128/DONE" ] && echo "already done: results_cost/Qwen3-1.7B/math/vanilla/seed0/train_bs128" || \
python -m engine.run --model Qwen3-1.7B --model_id Qwen/Qwen3-1.7B --workload math --split train_bs128 \
    --prompts data/math_train.jsonl --k 0 --b 0.0 --seed 0 --batch_size 128 --merge_batches 8 \
    --max_new_tokens 1024 --max_prompts 128 --out results_cost/Qwen3-1.7B/math/vanilla/seed0/train_bs128 || echo "FAILED: results_cost/Qwen3-1.7B/math/vanilla/seed0/train_bs128"
[ -f "results_cost/Qwen3-1.7B/math/fixed_k4_b2/seed0/train_bs128/DONE" ] && echo "already done: results_cost/Qwen3-1.7B/math/fixed_k4_b2/seed0/train_bs128" || \
python -m engine.run --model Qwen3-1.7B --model_id Qwen/Qwen3-1.7B --workload math --split train_bs128 \
    --prompts data/math_train.jsonl --k 4 --b 0.02 --seed 0 --batch_size 128 --merge_batches 8 \
    --max_new_tokens 1024 --max_prompts 128 --out results_cost/Qwen3-1.7B/math/fixed_k4_b2/seed0/train_bs128 || echo "FAILED: results_cost/Qwen3-1.7B/math/fixed_k4_b2/seed0/train_bs128"
[ -f "results_cost/Qwen3-1.7B/math/fixed_k4_b10/seed0/train_bs128/DONE" ] && echo "already done: results_cost/Qwen3-1.7B/math/fixed_k4_b10/seed0/train_bs128" || \
python -m engine.run --model Qwen3-1.7B --model_id Qwen/Qwen3-1.7B --workload math --split train_bs128 \
    --prompts data/math_train.jsonl --k 4 --b 0.1 --seed 0 --batch_size 128 --merge_batches 8 \
    --max_new_tokens 1024 --max_prompts 128 --out results_cost/Qwen3-1.7B/math/fixed_k4_b10/seed0/train_bs128 || echo "FAILED: results_cost/Qwen3-1.7B/math/fixed_k4_b10/seed0/train_bs128"
[ -f "results_cost/Qwen3-1.7B/math/fixed_k8_b2/seed0/train_bs128/DONE" ] && echo "already done: results_cost/Qwen3-1.7B/math/fixed_k8_b2/seed0/train_bs128" || \
python -m engine.run --model Qwen3-1.7B --model_id Qwen/Qwen3-1.7B --workload math --split train_bs128 \
    --prompts data/math_train.jsonl --k 8 --b 0.02 --seed 0 --batch_size 128 --merge_batches 8 \
    --max_new_tokens 1024 --max_prompts 128 --out results_cost/Qwen3-1.7B/math/fixed_k8_b2/seed0/train_bs128 || echo "FAILED: results_cost/Qwen3-1.7B/math/fixed_k8_b2/seed0/train_bs128"
[ -f "results_cost/Qwen3-1.7B/math/fixed_k8_b10/seed0/train_bs128/DONE" ] && echo "already done: results_cost/Qwen3-1.7B/math/fixed_k8_b10/seed0/train_bs128" || \
python -m engine.run --model Qwen3-1.7B --model_id Qwen/Qwen3-1.7B --workload math --split train_bs128 \
    --prompts data/math_train.jsonl --k 8 --b 0.1 --seed 0 --batch_size 128 --merge_batches 8 \
    --max_new_tokens 1024 --max_prompts 128 --out results_cost/Qwen3-1.7B/math/fixed_k8_b10/seed0/train_bs128 || echo "FAILED: results_cost/Qwen3-1.7B/math/fixed_k8_b10/seed0/train_bs128"
[ -f "results_cost/Qwen3-1.7B/math/fixed_k16_b2/seed0/train_bs128/DONE" ] && echo "already done: results_cost/Qwen3-1.7B/math/fixed_k16_b2/seed0/train_bs128" || \
python -m engine.run --model Qwen3-1.7B --model_id Qwen/Qwen3-1.7B --workload math --split train_bs128 \
    --prompts data/math_train.jsonl --k 16 --b 0.02 --seed 0 --batch_size 128 --merge_batches 8 \
    --max_new_tokens 1024 --max_prompts 128 --out results_cost/Qwen3-1.7B/math/fixed_k16_b2/seed0/train_bs128 || echo "FAILED: results_cost/Qwen3-1.7B/math/fixed_k16_b2/seed0/train_bs128"
[ -f "results_cost/Qwen3-1.7B/math/fixed_k16_b10/seed0/train_bs128/DONE" ] && echo "already done: results_cost/Qwen3-1.7B/math/fixed_k16_b10/seed0/train_bs128" || \
python -m engine.run --model Qwen3-1.7B --model_id Qwen/Qwen3-1.7B --workload math --split train_bs128 \
    --prompts data/math_train.jsonl --k 16 --b 0.1 --seed 0 --batch_size 128 --merge_batches 8 \
    --max_new_tokens 1024 --max_prompts 128 --out results_cost/Qwen3-1.7B/math/fixed_k16_b10/seed0/train_bs128 || echo "FAILED: results_cost/Qwen3-1.7B/math/fixed_k16_b10/seed0/train_bs128"
