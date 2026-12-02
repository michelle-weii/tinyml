#!/bin/bash
#SBATCH --job-name=bb-debug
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
[ -f "results_bigbatch_debug/Qwen3-1.7B/math/live_rule_k4_b10_ctx32768_v2/seed0/test/DONE" ] && echo "already done: results_bigbatch_debug/Qwen3-1.7B/math/live_rule_k4_b10_ctx32768_v2/seed0/test" || \
python -m engine.run --live rule --cost cost_v2/Qwen3-1.7B.json --live_v2 --live_k 4 --live_b 0.1 --rule_ctx 32768 --model Qwen3-1.7B --model_id Qwen/Qwen3-1.7B --workload math --split test \
    --prompts data/math_test.jsonl --seed 0 --batch_size 16 --merge_batches 1 --max_new_tokens 512 --max_prompts 4 --out results_bigbatch_debug/Qwen3-1.7B/math/live_rule_k4_b10_ctx32768_v2/seed0/test
[ -f "results_bigbatch_debug/Qwen3-1.7B/math/live_coverspec_k0-4-8_no_coverage_v2/seed0/test/DONE" ] && echo "already done: results_bigbatch_debug/Qwen3-1.7B/math/live_coverspec_k0-4-8_no_coverage_v2/seed0/test" || \
python -m engine.run --live coverspec --cost cost_v2/Qwen3-1.7B.json --live_k 4 8 --live_v2 --predictor predictors/Qwen3-1.7B/no_coverage.npz --model Qwen3-1.7B --model_id Qwen/Qwen3-1.7B --workload math --split test \
    --prompts data/math_test.jsonl --seed 0 --batch_size 16 --merge_batches 1 --max_new_tokens 512 --max_prompts 4 --out results_bigbatch_debug/Qwen3-1.7B/math/live_coverspec_k0-4-8_no_coverage_v2/seed0/test
[ -f "results_bigbatch_debug/Qwen3-1.7B/code/fixed_k4_b10/seed0/test/DONE" ] && echo "already done: results_bigbatch_debug/Qwen3-1.7B/code/fixed_k4_b10/seed0/test" || \
python -m engine.run --k 4 --b 0.10 --model Qwen3-1.7B --model_id Qwen/Qwen3-1.7B --workload code --split test \
    --prompts data/code_test.jsonl --seed 0 --batch_size 64 --merge_batches 4 --max_new_tokens 8192 --max_prompts 64 --out results_bigbatch_debug/Qwen3-1.7B/code/fixed_k4_b10/seed0/test
[ -f "results_bigbatch_debug/Qwen3-1.7B/math/fixed_k4_b10/seed0/test/DONE" ] && echo "already done: results_bigbatch_debug/Qwen3-1.7B/math/fixed_k4_b10/seed0/test" || \
python -m engine.run --k 4 --b 0.10 --model Qwen3-1.7B --model_id Qwen/Qwen3-1.7B --workload math --split test \
    --prompts data/math_test.jsonl --seed 0 --batch_size 128 --merge_batches 8 --max_new_tokens 3072 --max_prompts 128 --out results_bigbatch_debug/Qwen3-1.7B/math/fixed_k4_b10/seed0/test
(cd analysis && python watch_logs.py --results ../results_bigbatch_debug --out ../results_bigbatch_debug/processed --once) || true
[ $(ls results_bigbatch_debug/*/*/*/seed0/test/DONE | wc -l) -eq 4 ] && echo BIGBATCH DEBUG OK
