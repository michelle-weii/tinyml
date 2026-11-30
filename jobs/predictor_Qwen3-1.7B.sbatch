#!/bin/bash
#SBATCH --job-name=cs-predictor-1p7B
#SBATCH --partition=standard,long
#SBATCH --gres=gpu:a6000:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --time=4:00:00
#SBATCH --output=/data/cl/u/mjwei/tinyml/jobs/logs/predictor_Qwen3-1.7B.out
# Plan stage 3 for Qwen3-1.7B: train the predictor + 3 ablation variants on train/dev logs,
# checkpoints selected by simulated dev throughput (sim.dev_scorer). CPU work; the GPU slot is idle.
set -eo pipefail
cd /data/cl/u/mjwei/tinyml
source engine/env.sh
until [ "$(ls processed/labels | grep -c 'Qwen3-1.7B.*__\(train\|dev\)')" -ge 54 ]; do sleep 60; done
export SIM_RESULTS=results SIM_MODEL=Qwen3-1.7B
python -m predictor.train --results results --processed processed --model Qwen3-1.7B \
    --out predictors/Qwen3-1.7B --dev-scorer sim.dev_scorer:score
echo PREDICTOR DONE
