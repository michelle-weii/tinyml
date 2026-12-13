#!/usr/bin/env bash
# One entry point for reproducing CoverSpec's results. Run from anywhere; it works from the repo root.
#
#   bash reproduce.sh figures    CPU, ~1 min.   Every table and figure in the report from the released CSVs.
#   bash reproduce.sh test       CPU, ~5 min.   Unit tests, then the whole simulator pipeline on synthetic logs.
#   bash reproduce.sh analysis   CPU, ~4 h.     Recompute every CSV from the per-step logs (positions.parquet).
#   bash reproduce.sh smoke      1 GPU, ~1 h.   Install the engine, then CoverSpec vs plain decoding on 16 math prompts.
#   bash reproduce.sh all        Slurm cluster. The full A100 study end to end (~240 GPU-hours), then `analysis`.
#
# See README.md ("Reproducing the results") for what each step produces.
set -euo pipefail
cd "$(dirname "$0")"
STEP="${1:-figures}"
PY="${PYTHON:-python}"
say() { printf '\n== %s\n' "$*"; }

figures() {
  say "Tables and figures from the released CSVs (no GPU, no logs)"
  $PY analysis/a100_batch_table.py                 # Figure 3 table: figures/a100/table_batch_sizes.md
  $PY analysis/poster_panels.py a6000              # Table 1 and Figure 1 panels: figures/a6000/poster_*.pdf
  $PY analysis/poster_choice.py a6000              # Figure 1 bars: how often CoverSpec speculates
  $PY analysis/report_extras.py                    # rule transfer and timing-model tables: figures/report_extras/
  $PY analysis/paper_analysis_fig.py               # analysis figure: figures/paper/fig_analysis.pdf
  say "Done. Main numbers: figures/a6000/table_like_for_like.md, figures/a100/table_like_for_like.md"
}

test_cpu() {
  say "Engine unit tests (no GPU)"
  $PY -m engine.tests.test_cpu
  say "Simulator pipeline on synthetic logs"
  out="$(mktemp -d)"
  (cd analysis && $PY make_synthetic_logs.py --out "$out" --models Qwen3-1.7B --prompts 8)
  $PY -m sim.run_all --results "$out/results" --out "$out/figures_sim" --predictors "$out/predictors" --min-budget 0
  say "Done. Synthetic results in $out/figures_sim"
}

analysis() {
  [ -n "$(ls results/*/*/*/seed*/test/positions.parquet 2>/dev/null | head -1)" ] || {
    echo "No per-step logs found (results/**/positions.parquet). They are too large for GitHub: run 'all' first,"
    echo "or use 'figures', which rebuilds everything from the CSVs computed from those logs."; exit 1; }
  W="${WORKERS:-8}"
  say "Live results, both GPUs"
  for g in a6000 a100; do $PY analysis/why_speedup.py $g; $PY analysis/gpu_results.py $g; done
  $PY analysis/a100_batch_sizes.py && $PY analysis/a100_batch_context.py && $PY analysis/a100_batch_table.py
  $PY analysis/live_trace.py
  say "Simulated analyses"
  $PY -m sim.run_all --results results --out figures/sim --split test test_unseen --predictors predictors
  $PY -m sim.acceptance_structure --results results --out figures/acceptance_structure
  $PY -m sim.crossover --results results --cost-results results_cost --out figures/crossover
  $PY -m sim.granularity --results results --extra-results results_grid --predictors predictors \
      --out figures/granularity --workers "$W"
  $PY -m sim.batch_regime --results results --extra-results results_grid --cost-results results_cost \
      --predictors predictors --out figures/batch_regime --workers "$W"
  $PY -m sim.headroom --results results --predictors predictors --workers "$W" --out figures/headroom
  $PY -m sim.kb_regime --results results --cost-results results_cost --predictors predictors \
      --out figures/kb_regime --workers "$W"
  say "Report experiments"
  $PY analysis/report_like_for_like.py
  $PY analysis/cost_by_batch.py && $PY analysis/cost_by_batch.py cost_a100/Qwen3-1.7B_sq.json
  $PY analysis/heldout_timing_check.py
  figures
}

smoke() {
  command -v nvidia-smi >/dev/null || { echo "smoke needs a GPU node"; exit 1; }
  say "Install (skips steps already done) and self-test"
  bash engine/install.sh --models Qwen/Qwen3-1.7B --selftest
  source engine/env.sh
  case "$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)" in
    *A100*) cost=cost_a100/Qwen3-1.7B.json; pred=a100/predictors/Qwen3-1.7B/full.npz ;;
    *)      cost=cost_v2/Qwen3-1.7B.json;   pred=predictors/Qwen3-1.7B/full.npz ;;
  esac
  out=results_smoke/Qwen3-1.7B/math
  common="--model Qwen3-1.7B --model_id Qwen/Qwen3-1.7B --workload math --split test --prompts data/math_test.jsonl
          --seed 0 --batch_size 16 --max_new_tokens 16384 --max_prompts 16"
  say "Plain decoding"
  $PY -m engine.run --k 0 --b 0 $common --out $out/vanilla
  say "CoverSpec (live: picks k and b every step)"
  $PY -m engine.run --live coverspec --cost $cost --predictor $pred --live_k 4 8 --live_v2 $common --out $out/coverspec
  $PY - "$out" <<'PY'
import json, sys
t = lambda r: json.load(open(f"{sys.argv[1]}/{r}/summary.json"))["tok_per_s_cycles"]
print(f"\nplain decoding {t('vanilla'):.0f} tok/s, CoverSpec {t('coverspec'):.0f} tok/s: "
      f"{t('coverspec') / t('vanilla'):.2f}x (one batch, one seed; the report averages 3 seeds and adjusts for output length)")
PY
}

all() {
  command -v sbatch >/dev/null || { echo "'all' needs a Slurm cluster (see README.md)"; exit 1; }
  mkdir -p jobs/logs
  say "Full A100 pipeline: training logs -> predictor -> CoverSpec, variants and baselines at batch 16-128"
  echo "Runs detached; progress in jobs/logs/a100_redo.log. When it prints ALL DONE, run: bash reproduce.sh analysis"
  setsid nohup bash jobs/a100_redo.sh >/dev/null 2>&1 &
}

case "$STEP" in
  figures) figures ;;
  test) test_cpu ;;
  analysis) analysis ;;
  smoke) smoke ;;
  all) all ;;
  *) sed -n 2,9p "$0"; exit 1 ;;
esac
