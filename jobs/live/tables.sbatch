#!/bin/bash
#SBATCH --job-name=live-tables
#SBATCH --partition=long,standard
#SBATCH --gres=gpu:a6000:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=1:00:00
#SBATCH --output=/data/cl/u/mjwei/tinyml/jobs/logs/%x.out
# Morning tables (CPU): Maureen's live-vs-sim table, demo figures, checker on all live runs.
set -o pipefail
cd /data/cl/u/mjwei/tinyml
source engine/env.sh
python -m engine.compare_live --live results_live --sim figures/sim --out figures/live
python -m engine.demo_live results_live/Qwen3-1.7B/math/live_coverspec/seed0/test --out figures/live
python -m engine.demo_live results_live/Qwen3-1.7B/chat/live_coverspec/seed0/test --out figures/live
(cd analysis && python watch_logs.py --results ../results_live --out ../results_live/processed --once)
echo TABLES DONE
