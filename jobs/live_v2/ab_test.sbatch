#!/bin/bash
#SBATCH --job-name=live-ab-v1v2
#SBATCH --partition=debug,long,standard
#SBATCH --gres=gpu:a6000:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=1:00:00
#SBATCH --output=/data/cl/u/mjwei/tinyml/jobs/logs/%x.out
# Same-GPU A/B of the v2 live fixes: v1, v2, v1, v2 on chat (16 x 512, batch 16) and long math (4 x 6144),
# plus vanilla on chat. Cross-job comparisons are confounded by ~10% node-to-node variation.
set -eo pipefail
cd /data/cl/u/mjwei/tinyml
source engine/env.sh
R=results_ab; rm -rf $R
chat="--model Qwen3-1.7B --model_id Qwen/Qwen3-1.7B --workload chat --split test --prompts data/chat_test.jsonl --seed 0 --batch_size 16 --max_new_tokens 512 --max_prompts 16"
math="--model Qwen3-1.7B --model_id Qwen/Qwen3-1.7B --workload math --split test --prompts data/math_test.jsonl --seed 0 --batch_size 16 --max_new_tokens 6144 --max_prompts 4"
python -m engine.run --policy vanilla --k 0 --b 0.0 $chat --out $R/chat_vanilla/Qwen3-1.7B/chat/vanilla/seed0/test
for rep in 1 2; do
  python -m engine.run --live coverspec $chat --out $R/chat_v1_$rep/Qwen3-1.7B/chat/live_coverspec/seed0/test
  python -m engine.run --live coverspec --live_v2 $chat --out $R/chat_v2_$rep/Qwen3-1.7B/chat/live_coverspec_v2/seed0/test
  python -m engine.run --live coverspec $math --out $R/math_v1_$rep/Qwen3-1.7B/math/live_coverspec/seed0/test
  python -m engine.run --live coverspec --live_v2 $math --out $R/math_v2_$rep/Qwen3-1.7B/math/live_coverspec_v2/seed0/test
done
echo "host $(hostname)"
for d in $R/*/Qwen3-1.7B/*/*/seed0/test; do python -c "import json;s=json.load(open('$d/summary.json'));print('$d'.split('/')[1], round(s['tok_per_s_cycles'],1), s['output_tokens'])"; done
echo AB DONE
