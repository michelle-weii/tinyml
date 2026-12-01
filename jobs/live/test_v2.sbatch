#!/bin/bash
#SBATCH --job-name=live-test-v2
#SBATCH --partition=debug,long,standard
#SBATCH --gres=gpu:a6000:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=0:45:00
#SBATCH --output=/data/cl/u/mjwei/tinyml/jobs/logs/%x.out
# v2 live fixes: speed vs v1/vanilla on 16 chat prompts x 512 (all k = 0, identical text expected),
# and correctness on long math outputs (speculation switches off and on), then the checker.
set -eo pipefail
cd /data/cl/u/mjwei/tinyml
source engine/env.sh
R=results_live_test_v2
chat="--model Qwen3-1.7B --model_id Qwen/Qwen3-1.7B --workload chat --split test --prompts data/chat_test.jsonl --seed 0 --batch_size 16 --max_new_tokens 512 --max_prompts 16"
math="--model Qwen3-1.7B --model_id Qwen/Qwen3-1.7B --workload math --split test --prompts data/math_test.jsonl --seed 0 --batch_size 16 --max_new_tokens 6144 --max_prompts 4"
python -m engine.run --live online_alpha --live_v2 $chat --out $R/Qwen3-1.7B/chat/live_online_alpha_v2/seed0/test
python -m engine.run --live coverspec --live_v2 $chat --out $R/Qwen3-1.7B/chat/live_coverspec_v2/seed0/test
python -m engine.run --live coverspec --live_v2 $math --out $R/Qwen3-1.7B/math/live_coverspec_v2/seed0/test
python -m engine.run --live coverspec --live_v2 --live_b 0.10 $math --out $R/Qwen3-1.7B/math/live_coverspec_b10_v2/seed0/test
(cd analysis && python watch_logs.py --results ../$R --out ../$R/processed --once)
cat $R/processed/STATUS.md
for d in $R/Qwen3-1.7B/*/*/seed0/test; do python -c "import json;s=json.load(open('$d/summary.json'));print('$d', round(s['tok_per_s_cycles']), s['output_tokens'])"; done
echo "reference (v1 profile, same chat prompts): vanilla 1449, v1 online_alpha 1180, v1 coverspec 1159, 6972 tokens"
echo TEST V2 DONE
