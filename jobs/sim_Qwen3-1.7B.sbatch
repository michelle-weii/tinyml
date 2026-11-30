#!/bin/bash
#SBATCH --job-name=cs-sim-1p7B
#SBATCH --partition=standard,long
#SBATCH --gres=gpu:a6000:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --time=4:00:00
#SBATCH --output=/data/cl/u/mjwei/tinyml/jobs/logs/sim_Qwen3-1.7B.out
# Plan stage 4 for Qwen3-1.7B: every policy + ablation in the simulator, all figures.
# Waits for the last two 1.7B test sweeps. CPU work.
set -eo pipefail
cd /data/cl/u/mjwei/tinyml
source engine/env.sh
for d in results/Qwen3-1.7B/math/fixed_k16_b2/seed0/test results/Qwen3-1.7B/math/fixed_k16_b5/seed0/test; do
  until [ -f $d/DONE ]; do sleep 60; done
done
python -m sim.run_all --results results --out figures/sim_Qwen3-1.7B --split test test_unseen \
    --models Qwen3-1.7B --predictors predictors
echo SIM DONE
