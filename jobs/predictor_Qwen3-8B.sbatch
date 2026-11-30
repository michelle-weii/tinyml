#!/bin/bash
#SBATCH --job-name=cs-predictor-8B
#SBATCH --partition=standard,long
#SBATCH --gres=gpu:a6000:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --time=10:00:00
#SBATCH --output=/data/cl/u/mjwei/tinyml/jobs/logs/predictor_Qwen3-8B.out
# Plan stage 3 for Qwen3-8B. Waits for all 54 train/dev logs, then their labels (the watchdog's
# checker; runs the checker itself if labels lag 20 min). CPU work on an idle A6000 slot.
set -eo pipefail
cd /data/cl/u/mjwei/tinyml
source engine/env.sh
need=$(grep -c "Qwen3-8B" jobs/logging/jobs.csv)
until [ "$(ls results/Qwen3-8B/*/*/seed0/{train,dev}/DONE 2>/dev/null | wc -l)" -ge "$need" ]; do sleep 120; done
for i in $(seq 20); do
  [ "$(ls processed/labels | grep -c 'Qwen3-8B.*__\(train\|dev\)')" -ge "$need" ] && break; sleep 60
done
[ "$(ls processed/labels | grep -c 'Qwen3-8B.*__\(train\|dev\)')" -ge "$need" ] || (cd analysis && python watch_logs.py --results ../results --out ../processed --once)
export SIM_RESULTS=results SIM_MODEL=Qwen3-8B
python -m predictor.train --results results --processed processed --model Qwen3-8B \
    --out predictors/Qwen3-8B --dev-scorer sim.dev_scorer:score
echo PREDICTOR DONE
