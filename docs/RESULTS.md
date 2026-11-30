# CoverSpec results: details (stages 1-4, 2026-11-30)

> [!WARNING]
> **CoverSpec results are simulated.** No live engine run of CoverSpec exists yet (see
> [Why the engine can't switch yet](#why-the-engine-cant-switch-yet)). Fixed-config and vanilla numbers
> are real runs; adaptive-policy numbers (CoverSpec, oracle, online α, ablations) are replayed from them.

Short version: [README](../README.md). Engine fixes and the overnight log: [`jobs/OVERNIGHT_NOTES.md`](../jobs/OVERNIGHT_NOTES.md).

Everything below is seed 0, batch size 16, Qwen3-1.7B on A6000 and Qwen3-8B on A100. 

## Headline: simulated speedup over vanilla (test prompts, equal work)

| policy | 1.7B chat | 1.7B code | 1.7B math | **1.7B geomean** | 8B chat | 8B code | 8B math | **8B geomean** |
|---|---|---|---|---|---|---|---|---|
| oracle (upper bound) | 1.00 | 1.65 | 1.63 | **1.39** | 1.00 | 1.24 | 1.21 | **1.14** |
| **CoverSpec** | 1.00 | 1.24 | 1.25 | **1.16** | 1.00 | 1.06 | 1.07 | **1.05** |
| CoverSpec without coverage input | 1.00 | 1.23 | 1.25 | 1.15 | 1.00 | 1.06 | 1.07 | 1.05 |
| online alpha (no learned predictor) | 1.00 | 1.16 | 1.10 | 1.08 | 1.00 | 1.00 | 1.00 | 1.00 |
| CoverSpec without k = 0 option | 0.57 | 1.20 | 1.22 | 0.94 | 0.75 | 1.02 | 1.04 | 0.93 |
| best fixed (selected on dev) | 0.57 | 1.15 | 1.11 | 0.90 | 0.69 | 1.01 | 1.03 | 0.89 |
| SparseSpec default (k8, b5%) | 0.46 | 1.04 | 1.07 | 0.80 | 0.61 | 0.86 | 0.89 | 0.77 |

Math pools `test` (OlympiadBench + AIME 2024) and `test_unseen` (AIME 2026, after Qwen3's release).
Numbers are recomputed from `figures/sim/per_run.csv` (see flag 5: `summary.csv`/`geomean.csv` predate a pooling fix).
AIME 2026 alone: CoverSpec 1.34x (1.7B) / 1.11x (8B), best fixed 1.17x / 1.05x.

**What drives the gain:** (1) turning speculation off where it doesn't pay (chat), (2) picking k and b per
cycle on code/math, where the learned predictor beats the online-alpha rule by ~6-14%. Coverage adds ~0.1%.

## Figures
All in [`figures/sim/`](../figures/sim/); each PDF has a CSV of the plotted numbers next to it.
Generated before the pooling fix (flag 5): math bars are off by <= 0.01.

| figure | Qwen3-1.7B | Qwen3-8B |
|---|---|---|
| Speedup per policy and workload (main result) | [PDF](../figures/sim/fig_main_Qwen3-1.7B.pdf) | [PDF](../figures/sim/fig_main_Qwen3-8B.pdf) |
| Ablations (no coverage, single alpha, prompt-only, ...) | [PDF](../figures/sim/fig_ablations_Qwen3-1.7B.pdf) | [PDF](../figures/sim/fig_ablations_Qwen3-8B.pdf) |
| Fraction of the oracle's gain captured | [PDF](../figures/sim/fig_fraction_of_oracle_Qwen3-1.7B.pdf) | [PDF](../figures/sim/fig_fraction_of_oracle_Qwen3-8B.pdf) |
| Measured speedup, all 9 fixed (k, b) | [PDF](../figures/sim/fig_heatmap_Qwen3-1.7B.pdf) | [PDF](../figures/sim/fig_heatmap_Qwen3-8B.pdf) |
| Predictor calibration on dev | [PNG](../predictors/Qwen3-1.7B/calibration.png) | [PNG](../predictors/Qwen3-8B/calibration.png) |

Simulator check (both models): [`fig_predicted_vs_measured.pdf`](../figures/sim/fig_predicted_vs_measured.pdf).
Tables: [`per_run.csv`](../figures/sim/per_run.csv) (per split, correct), [`summary.csv`](../figures/sim/summary.csv),
[`geomean.csv`](../figures/sim/geomean.csv), [`usage.csv`](../figures/sim/usage.csv) (how often each k, b was chosen).

## What "simulated" means
The engine only runs fixed (k, b). CoverSpec is evaluated in Anne's replay simulator (`sim/`): every test
prompt was run under all 9 fixed configs plus vanilla; each simulated cycle the policy picks (k, b) and the
simulator looks up what that config accepted on the same prompt at the same context length, then charges a
cycle time from a cost model fitted to measured timings. Every policy generates the same tokens per prompt.
Check: replaying each fixed config reproduces its measured throughput within ~1-4%
(`figures/sim/fig_predicted_vs_measured`).

## Why the engine can't switch yet
The engine passes one k and one b to SparseSpec at startup (`engine/spec_engine.py`, `spec_args`).
What each part would take, from reading SparseSpec (estimates, not tried):

| change | where it's fixed today | work |
|---|---|---|
| **b per cycle** | `budget_ratio` is passed into `PillarCachePtr.get_select_metadata` after every verify (`spec_scheduler.py`), per request | **Small.** Pass the policy's b per request instead of the constant. Buffers are already sized for the largest budget. |
| **k per cycle (4/8/16)** | `spec_stride` is a scheduler constant; a request switches from drafting to verifying when `cur_spec_idx == spec_stride`. Buffers, the score-dump kernel (`MAX_SPEC_STRIDE` is compiled in) and the rejection sampler are sized from it. | **Medium.** Start with k = 16 so everything is sized for the max, then make the draft-to-verify switch use the k chosen this cycle. Lockstep batches already keep batch-mates aligned, so one k per batch fits. Must check CUDA graphs (captured at startup) and the score-dump kernel's tile choice at each k. |
| **k = 0 (speculation off)** | vanilla uses a different scheduler (`LockstepVanillaScheduler`) and attention path | **Hardest, and the biggest win** (chat). Either a verify-only step (one token, full attention) inside the speculative scheduler, or switching schedulers mid-run. |
| **predictor in the loop** | coverage and hidden states are already computed for logging; online α is in the checker | **Small.** Call `Predictor.predict` each cycle; `engine/time_predictor.py` measures its cost (not run yet). |

Rough total: b switching in hours, k switching in 1-2 days with validation, k = 0 another day or so.

**What to build first: k, not b.** Simulated speedup over vanilla when only one knob adapts:

| policy | 1.7B chat | 1.7B code | 1.7B math | 8B chat | 8B code | 8B math |
|---|---|---|---|---|---|---|
| SparseSpec default (k = 8, b = 5%) | 0.46 | 1.04 | 1.09 | 0.61 | 0.86 | 0.90 |
| adapt b only (k fixed at 8; `ablate_sparsity_only`) | 0.59 | 1.11 | 1.15 | 0.55 | 0.92 | 0.96 |
| adapt k only, incl. k = 0 (b fixed at 5%; `ablate_draft_only`) | 1.00 | 1.20 | 1.24 | 1.00 | 1.05 | 1.07 |
| full CoverSpec (both) | 1.00 | 1.24 | 1.26 | 1.00 | 1.06 | 1.08 |

Live b switching alone (the easy part) would beat SparseSpec's default but not vanilla, since it can't
turn speculation off. Adapting k does nearly all the work, mostly through k = 0. **Cheapest convincing
live demo: per-cycle switching between k = 8 and k = 0** (speculation on/off), then add k = 4/16 and b.

## Data and held-out evaluation
- Predictor (Rachel's, one per model) trained on **train**-split logs (chat 100 / code 100 / math 150
  prompts x 9 fixed configs; 3.8M cycles for 1.7B), checkpoint and best-fixed selected on **dev**
  (30 / 30 / 50 prompts). All numbers above are on **test** prompts (100 / 100 / 160 + 30 AIME 2026),
  deduplicated against train/dev; code test is LiveCodeBench after Qwen3's cutoff.

## Flags for the team
1. **Coverage adds nothing measurable.** The same predictor without the coverage input matches full
   CoverSpec on every workload, both models, including AIME 2026. The predictor gets its signal from
   acceptance history and the hidden state. This is the paper's central claim; needs a decision
   (find a coverage signal that adds information, or report it as a negative ablation).
2. **Measured fixed-config numbers are skewed by repetition loops.** At temperature 0.65 Qwen3 sometimes
   repeats until the 16K cap; under lockstep batching one such request keeps a whole batch running alone
   for minutes. Whether it happens is sampling luck per config (1.7B chat: vanilla had 2 loops = 316 of
   436 s; k4/b2 had none -> "measured" 1.65x, simulated 0.64x). Compare policies on simulated numbers and
   say so in the paper.
3. **Score-dump truncation is wider than the engine README says** (stock SparseSpec, unchanged). The score
   kernel uses a 32-row tile whenever (GQA group x (k+1)) <= 48, dropping rows 33-48: 8B k=8 (36 rows,
   SparseSpec's own default), 1.7B k=16 (34), and 8B k=16 (68 > 64). Affects PillarAttn's top-b selection
   and our coverage alike. One-line fix in `serve/attention/backend.py`, but changes those configs'
   results -> rerun needed. Maureen's call.
4. **Simulated, not live** (see [above](#why-the-engine-cant-switch-yet)); predictor overhead not included yet. **Simulator limitation.** A real CoverSpec run would generate somewhat different text than the logged
   fixed runs; the simulator assumes acceptance at a point equals that config's logged acceptance there.
   Good estimate, not a live measurement.
5. **Minor:** the cost model was fitted on test logs' cycle times (timing only, shared by all policies;
   cleaner to fit on train/dev). **Fixed bug in `sim/experiments.py`:** pooled batches were keyed by
   (seed, batch), and batch ids restart per split, so AIME 2026's 2 batches overwrote math test batches
   0-1 in `summary.csv` / `geomean.csv` / figure bars (math 1.26 -> 1.25 for 1.7B; geomeans move <= 0.01).
   Now keyed by (split, seed, batch); the committed `figures/sim/` was generated before the fix
   (rerun `jobs/sim_all.sbatch` to refresh). `per_run.csv` was unaffected.
6. **Not run yet (plan stage 5):** seeds 1-2 for vanilla / default / best fixed (error bars: 1.159 vs 1.158
   is within noise), batch-size sweep, predictor timing. CoverSpec still captures only ~40% of the
   oracle's gain on code/math, so there is headroom for a better predictor.

## What is in the repo vs on /data
- Committed: `figures/sim/` (all figures + CSVs, `geomean.csv`, `summary.csv`, `per_run.csv`),
  `predictors/<model>/` (4 variants + `metrics.json`), `processed/STATUS.md` and `processed/reports/`
  (checker, 187 PASS / 0 FAIL), `results/**/summary.json` + `run_meta.json` (per-run summaries).
- Only on `/data/cl/u/mjwei/tinyml` (42 GB): per-position logs (`positions.parquet`), hidden states,
  `processed/labels/` (1.3 GB).
- W&B: <https://forge.coreweave.com/wandb/michelle-wei899-massachusetts-institute-of-technology/coverspec>
  (one run per engine run, grouped by kind/model/workload/split: per-batch tok/s and acceptance curves,
  end-of-run tables for acceptance by position, acceptance vs coverage, cycle time by context). Ask Michelle for access.
