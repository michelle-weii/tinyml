#!/bin/bash
#SBATCH --job-name=cs-install-a100
#SBATCH --partition=standard,long
#SBATCH --gres=gpu:a100:1
#SBATCH --exclude=collie
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --time=2:00:00
#SBATCH --output=/data/cl/u/mjwei/tinyml/jobs/logs/install_a100.out
cd /data/cl/u/mjwei/tinyml
MAX_JOBS=16 bash engine/install.sh --models Qwen/Qwen3-8B --selftest
