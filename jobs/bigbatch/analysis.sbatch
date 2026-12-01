#!/bin/bash
#SBATCH --job-name=cs-headroom
#SBATCH --partition=standard,long
#SBATCH --gres=gpu:a6000:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=8:00:00
#SBATCH --output=/data/cl/u/mjwei/tinyml/jobs/logs/headroom_kb_analysis.out
# New CPU analyses (jobs/bigbatch/README.md): how much of the oracle's gain is predictable (sim.headroom) and
# when adapting b as well as k pays off (sim.kb_regime). Needs only the existing logs; ~2-4 h with 16 cores.
set -eo pipefail
cd /data/cl/u/mjwei/tinyml
source engine/env.sh
W=${SLURM_CPUS_PER_TASK:-8}
python -m sim.kb_regime --results results --cost-results results_cost --predictors predictors \
    --workers $W --out figures/kb_regime
python -m sim.headroom --results results --predictors predictors --workers $W --out figures/headroom
echo HEADROOM KB ANALYSIS DONE
