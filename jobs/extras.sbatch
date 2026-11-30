#!/bin/bash
#SBATCH --job-name=cs-extras
#SBATCH --partition=standard,long
#SBATCH --gres=gpu:a6000:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=8:00:00
#SBATCH --output=/data/cl/u/mjwei/tinyml/jobs/logs/extras.out
# Extra analyses on the existing test logs (CPU work; header copied from sim_all.sbatch).
#   1. figures/latency/     per-token latency mean / p99 per policy (from figures/sim, seconds)
#   2. figures/whatif/      KV-read cost x1,2,4,8 counterfactual: when does coverage matter?  (~1-2 h)
#   3. figures/robustness/  no repetition loops; other reference runs                         (~1-1.5 h)
#   4. figures/analysis/    Person 3's signal figures (coverage vs acceptance, by context length)
set -eo pipefail
cd /data/cl/u/mjwei/tinyml
source engine/env.sh
python -m sim.latency --summary figures/sim/summary.csv --per-run figures/sim/per_run.csv --out figures/latency
python -m sim.whatif_kv --results results --predictors predictors --out figures/whatif
python -m sim.robustness --results results --predictors predictors --out figures/robustness
(cd analysis && python figures.py --results ../results --processed ../processed --data ../data --out ../figures/analysis) \
    || echo "analysis/figures.py failed (needs processed/labels on this drive); skipped"
echo EXTRAS DONE
