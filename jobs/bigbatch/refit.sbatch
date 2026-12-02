#!/bin/bash
#SBATCH --job-name=bb-refit
#SBATCH --partition=long,standard
#SBATCH --gres=gpu:a100:1
#SBATCH --exclude=collie
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=0:30:00
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --output=/data/cl/u/mjwei/tinyml/jobs/logs/%x.out
set -eo pipefail
cd /data/cl/u/mjwei/tinyml
source engine/env.sh
echo "host $(hostname)  arch $CUDA_ARCH  job $SLURM_JOB_ID  restart $SLURM_RESTART_COUNT"
mkdir -p cost_a100
python -m engine.live_cost --results results_cost_a100 --model Qwen3-1.7B --splits train_bs16 train_bs32 train_bs64 train_bs128 --out cost_a100/Qwen3-1.7B.json
python - <<'PY'
import json
n = json.load(open("cost_a100/Qwen3-1.7B.json")); o = json.load(open("cost_v2/Qwen3-1.7B.json"))
print("A100 vs A6000 (cost_v2) coefficients [c0 ms, per verify token, per draft token, per request]:")
for k in sorted(n["coefficients"], key=int):
    print("  k", k, "A100", [round(x, 5) for x in n["coefficients"][k]], "A6000", [round(x, 5) for x in o["coefficients"].get(k, [])])
print("fit error", n["fit_error"])
PY
echo REFIT DONE
