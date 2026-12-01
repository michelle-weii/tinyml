#!/bin/bash
#SBATCH --job-name=live-profile
#SBATCH --partition=debug,long,standard
#SBATCH --gres=gpu:a6000:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=0:45:00
#SBATCH --output=/data/cl/u/mjwei/tinyml/jobs/logs/%x.out
# Where does live mode's per-cycle overhead go? cProfile of 16 chat prompts x 512 tokens (all k = 0 on chat),
# live CoverSpec vs live online alpha vs vanilla, same prompts and seed.
set -eo pipefail
cd /data/cl/u/mjwei/tinyml
source engine/env.sh
P=results_profile; mkdir -p $P
common="--model Qwen3-1.7B --model_id Qwen/Qwen3-1.7B --workload chat --split test --prompts data/chat_test.jsonl --seed 0 --batch_size 16 --max_new_tokens 512 --max_prompts 16"
python -m cProfile -o $P/vanilla.prof -m engine.run --policy vanilla --k 0 --b 0.0 $common --out $P/Qwen3-1.7B/chat/vanilla/seed0/test
python -m cProfile -o $P/online_alpha.prof -m engine.run --live online_alpha $common --out $P/Qwen3-1.7B/chat/live_online_alpha/seed0/test
python -m cProfile -o $P/coverspec.prof -m engine.run --live coverspec $common --out $P/Qwen3-1.7B/chat/live_coverspec/seed0/test
for f in vanilla online_alpha coverspec; do
  echo "===== $f"; python -c "import json;s=json.load(open('$P/Qwen3-1.7B/chat/'+{'vanilla':'vanilla','online_alpha':'live_online_alpha','coverspec':'live_coverspec'}['$f']+'/seed0/test/summary.json'));print('tok/s cycles', round(s['tok_per_s_cycles']))"
  python -c "import pstats;pstats.Stats('$P/$f.prof').sort_stats('tottime').print_stats(25)" | sed -n 1,45p
done
echo PROFILE DONE
