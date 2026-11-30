#!/bin/bash
#SBATCH --job-name=cs-sim-all
#SBATCH --partition=standard,long
#SBATCH --gres=gpu:a6000:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=12:00:00
#SBATCH --output=/data/cl/u/mjwei/tinyml/jobs/logs/sim_all.out
# Plan stage 4, both models: waits for every Qwen3-8B test sweep and its predictor, then all policies,
# ablations and figures for both models in figures/sim/.
set -eo pipefail
cd /data/cl/u/mjwei/tinyml
source engine/env.sh
need=$(grep -c "Qwen3-8B" jobs/test_sweep/jobs.csv)
until [ "$(ls results/Qwen3-8B/*/*/seed0/test*/DONE 2>/dev/null | wc -l)" -ge "$need" ] && [ -f predictors/Qwen3-8B/full.npz ] && grep -q "PREDICTOR DONE" jobs/logs/predictor_Qwen3-8B.out 2>/dev/null; do sleep 120; done
python -m sim.run_all --results results --out figures/sim --split test test_unseen --predictors predictors
echo SIM DONE
