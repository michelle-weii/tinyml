#!/bin/bash
#SBATCH --job-name=cost-refit-v2
#SBATCH --partition=long,standard
#SBATCH --gres=gpu:a6000:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=1:00:00
#SBATCH --output=/data/cl/u/mjwei/tinyml/jobs/logs/%x.out
# Refit the live policy's timing model from TONIGHT's runs only (docs/LIVE_OVERHEAD.md, fix (d)):
# vanilla seeds 1-2 (results/), same-night fixed controls (results_control/), regime grid (results_grid/).
# No k = 16 runs tonight, so the v2 policy offers k in {0, 4, 8}.
set -eo pipefail
cd /data/cl/u/mjwei/tinyml
source engine/env.sh
T=cost_tonight_tree; rm -rf $T
link() { [ -f "$1/DONE" ] || return 0; dst="$T/$2"; mkdir -p "$(dirname "$dst")"; ln -sfn "$(realpath "$1")" "$dst"; }
for d in results/*/*/vanilla/seed[12]/*; do link "$d" "${d#results/}"; done
for d in results_control/*/*/*/seed0/* results_grid/*/*/*/seed0/*; do link "$d" "${d#*/}"; done
find $T -maxdepth 5 -mindepth 5 | sed 's#.*/\(Qwen3-[^/]*\)/[^/]*/\([^/]*\)/.*#\1 \2#' | sort | uniq -c
for m in Qwen3-1.7B Qwen3-8B; do
  python -m engine.live_cost --results $T --model $m --out cost_v2/$m.json
  python - <<PY
import json
o=json.load(open("cost/$m.json"))["coefficients"]; n=json.load(open("cost_v2/$m.json"))["coefficients"]
print("$m old vs new coefficients [c0, per verify token, per draft token, per request]:")
for k in sorted(n, key=int): print("  k", k, "old", [round(x,4) for x in o.get(k,[])], "new", [round(x,4) for x in n[k]])
PY
done
echo COST REFIT DONE
