# Live adaptive runs (runner's sheet)

The engine can now choose (k, b) every cycle with a policy, instead of running one fixed configuration:
k for the whole batch (0 = speculation off, 4, 8, 16) and b per request (2, 5, 10%). It calls the
simulator's own policy objects (`sim/policies.py`) with the same inputs, so live and simulated
CoverSpec make decisions from the same code. All costs are inside the measured cycle times:
the coverage the policy reads, the hidden-state projection, the predictor call, re-ranking when b
changes, and switching k. Logging work is excluded, as in every other run.

Nothing to reinstall: the SparseSpec patches did not change. `git pull` and go.

## 1. Debug run (~15-30 min, A6000; Maureen on a call if anything breaks)
```sh
python jobs/make_live_jobs.py
sbatch jobs/live/debug_Qwen3-1p7B.sbatch
```
It fits `cost/Qwen3-1.7B.json` from the existing test logs (CPU, a few minutes), then runs 4 math
prompts × 1024 tokens three times: speculation on/off only (`--live_k 8`), full CoverSpec, online α.
Then it runs the checker. **Pass = three PASS rows** at the end of the job log
(`jobs/logs/live-debug.out`). Send Maureen the log if not.

## 2. Real runs (~10 GPU-hours, 20 jobs, ~3 h on 4 GPUs)
```sh
bash jobs/live/submit.sh
```
| policy | models | jobs (math test, math test_unseen, code, chat) | GPU-h |
|---|---|---|---|
| `live_coverspec` | 1.7B (A6000), 8B (A100) | 8 | ~4 |
| `live_online_alpha` | 1.7B, 8B | 8 | ~4 |
| `live_coverspec_b10` (k adapts, b fixed 10%: isolates the cost of switching b) | 1.7B | 4 | ~2 |

Output goes to `results_live/` (never `results/`: the simulator reads everything under `results/`
as fixed configurations). Same resumable format; `watch_logs.py --results results_live` checks it.
Priority if GPUs are short: 1.7B `live_coverspec` first, then 1.7B `live_online_alpha`, then 8B.

## 3. Results table (CPU, seconds)
```sh
python -m engine.compare_live --live results_live --sim figures/sim --out figures/live
```
Per (model, workload, split, policy): live tok/s, speedup over measured vanilla, measured best-fixed
speedup, the simulator's speedup for the same policy, how often each k was chosen, and mean output
length. Commit `figures/live/live_vs_sim.csv` and the runs' `summary.json` / `run_meta.json` like before.

Demo figure (per-cycle k chosen, tokens per cycle, coverage; picks the batch with the most switches):
```sh
python -m engine.demo_live results_live/Qwen3-1.7B/math/live_coverspec/seed0/test --out figures/live
python -m engine.demo_live results_live/Qwen3-1.7B/chat/live_coverspec/seed0/test --out figures/live
```

## 4. Extra analyses (CPU, independent of the live runs; ~3 h)
```sh
sbatch jobs/extras.sbatch
```
Per-token latency (`figures/latency/`), the KV-read-cost what-if for coverage (`figures/whatif/`),
robustness variants (`figures/robustness/`: requests that hit the 16K cap left out, other reference runs), and Person 3's
signal figures (`figures/analysis/`). Commit those folders.

## How it works (for the system section)
- **k per cycle:** lockstep batches stay aligned, so the scheduler's draft length is simply set before
  each cycle. One build serves every k: kernels and buffers are sized for k = 16 (for Qwen3-8B this
  changes the score kernel's tile from 32 to 64 rows, so 8B k = 8 no longer drops score rows).
- **k = 0:** a plain full-attention step through SparseSpec's own decoding path. Each request keeps its
  last PillarAttn ranking; when speculation resumes, the first draft uses that ranking plus the most
  recent tokens, capped at the new budget, and the next verification re-ranks.
- **b per request:** applied at verification. If the policy picks a different b than the one just used,
  PillarAttn's top-k is re-run on the same verification scores (the cost of switching b, timed).
- **Inputs** are built as in the simulator: coverage from the last verification (prompt at cycle 0),
  the hidden state projected to 256-d and refreshed every 4th cycle, decayed acceptance α, and the
  cost model fitted from the fixed-configuration logs (`engine/live_cost.py`).
- Logs have k and b varying by cycle; k = 0 cycles are ordinary k = 0 rows.

## 5. "When does adapting pay off?" experiments

Six more experiments (granularity of the oracle's headroom, KV/weights crossover, bigger batches,
wider budget grid, a simple rule, acceptance structure): see `jobs/regime/README.md`.
Short version: `python jobs/make_regime_jobs.py && sbatch jobs/regime/debug.sbatch`, then
`bash jobs/regime/submit.sh`.
