#!/bin/bash
#SBATCH --job-name=cs-install-a6000
#SBATCH --partition=standard,long
#SBATCH --gres=gpu:a6000:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --time=3:00:00
#SBATCH --output=/data/cl/u/mjwei/tinyml/jobs/logs/install_a6000.out
cd /data/cl/u/mjwei/tinyml
MAX_JOBS=16 bash engine/install.sh --selftest
