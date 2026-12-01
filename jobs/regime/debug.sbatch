#!/bin/bash
#SBATCH --job-name=regime-debug
#SBATCH --partition=long,standard
#SBATCH --gres=gpu:a6000:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=0:45:00
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --output=/data/cl/u/mjwei/tinyml/jobs/logs/%x.out
set -eo pipefail
cd /data/cl/u/mjwei/tinyml
source engine/env.sh
echo "host $(hostname)  arch $CUDA_ARCH  job $SLURM_JOB_ID  restart $SLURM_RESTART_COUNT"
[ -f "results_regime_debug/grid/DONE" ] && echo "already done: results_regime_debug/grid" || \
python -m engine.run --model Qwen3-1.7B --model_id Qwen/Qwen3-1.7B --workload math --split test \
    --prompts data/math_test.jsonl --k 8 --b 0.3 --seed 0 --batch_size 16 --merge_batches 1 \
    --max_new_tokens 512 --max_prompts 4 --out results_regime_debug/grid || echo "FAILED: results_regime_debug/grid"
[ -f "results_regime_debug/cost/DONE" ] && echo "already done: results_regime_debug/cost" || \
python -m engine.run --model Qwen3-1.7B --model_id Qwen/Qwen3-1.7B --workload math --split train_bs32 \
    --prompts data/math_train.jsonl --k 8 --b 0.1 --seed 0 --batch_size 32 --merge_batches 2 \
    --max_new_tokens 256 --max_prompts 32 --out results_regime_debug/cost || echo "FAILED: results_regime_debug/cost"
(cd analysis && python watch_logs.py --results ../results_regime_debug --out ../results_regime_debug/processed --once) || true
ls results_regime_debug/*/DONE && echo REGIME DEBUG OK
