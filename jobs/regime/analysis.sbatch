#!/bin/bash
#SBATCH --job-name=cs-regime
#SBATCH --partition=standard,long
#SBATCH --gres=gpu:a6000:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=8:00:00
#SBATCH --output=/data/cl/u/mjwei/tinyml/jobs/logs/regime_analysis.out
# "When does adapting pay off?" analyses (CPU). Uses results/ and, if present, results_grid/ and results_cost/.
set -eo pipefail
cd /data/cl/u/mjwei/tinyml
source engine/env.sh
W=${SLURM_CPUS_PER_TASK:-8}
python -m sim.acceptance_structure --results results --workers $W --out figures/acceptance_structure   # exp. 6
python -m sim.crossover --results results --cost-results results_cost --out figures/crossover             # exp. 2
python -m sim.granularity --results results --extra-results results_grid --predictors predictors \
    --workers $W --out figures/granularity                                                               # exp. 1 + 5
python -m sim.batch_regime --results results --extra-results results_grid --cost-results results_cost \
    --predictors predictors --workers $W --out figures/batch_regime                                      # exp. 3 + 4
echo REGIME ANALYSIS DONE
