# CoverSpec: detailed results (stages 1-4, 2026-11-30)

> [!WARNING]
> **CoverSpec results are simulated.** No live engine run of CoverSpec exists yet: the engine runs one
> fixed (k, b) per run (see [Live switching](#live-switching-what-it-takes)). Vanilla and fixed-config
> numbers are real GPU runs; adaptive-policy numbers (CoverSpec, oracle, online α, ablations) are replayed
> from those runs in the simulator.
>
> **What these numbers do NOT include:**
> 1. **The cost of choosing the configuration.** Running the predictor every cycle to pick (k, b) takes time
>    that is not counted (`engine/time_predictor.py` would measure it; not run yet).
> 2. **The cost of switching.** The simulator assumes k and b can change every cycle for free. That is
>    **not implemented** in the engine, and a real implementation may add overhead (different kernels and
>    CUDA graphs per k, rebuilding the sparse index selection per b) that shrinks the gain or makes
>    CoverSpec **slower than vanilla**.
>
> Until a live run exists, treat these as upper-bound estimates, not demonstrated speedups.

Short version: [README](../README.md). Engine fixes and the overnight log: [`jobs/OVERNIGHT_NOTES.md`](../jobs/OVERNIGHT_NOTES.md).

## Setup
- **k** = draft length: tokens the sparse draft guesses before the full model verifies them. k = 0 is
  plain decoding (vanilla). **b** = KV budget: share of earlier tokens the draft attends to (2, 5 or 10%).
- **Coverage** at budget b = share of the previous verify pass's attention mass that lands on the tokens
  the draft keeps at b (`engine/coverage.py`). Given to the predictor at all three budgets.
- **Predictor** (Rachel's `predictor/`): 2-layer MLP per model; inputs are a 256-d projection of the hidden
  state, coverage, and recent acceptance (α); outputs per-position acceptance probabilities for each b.
  The policy picks the (k, b) with the most expected tokens per ms.
- Seed 0, batch size 16 (lockstep batches), temperature 0.65, Qwen3-1.7B on A6000, Qwen3-8B on A100.

## Headline: simulated speedup over vanilla (held-out test prompts, equal work)

| policy | 1.7B chat | 1.7B code | 1.7B math | **1.7B geomean** | 8B chat | 8B code | 8B math | **8B geomean** |
|---|---|---|---|---|---|---|---|---|
| oracle (upper bound) | 1.00 | 1.65 | 1.63 | **1.39** | 1.00 | 1.24 | 1.21 | **1.14** |
| **CoverSpec** | 1.00 | 1.24 | 1.25 | **1.16** | 1.00 | 1.06 | 1.07 | **1.05** |
| best fixed (selected on dev) | 0.57 | 1.15 | 1.11 | 0.90 | 0.69 | 1.01 | 1.03 | 0.89 |
| SparseSpec default (k = 8, b = 5%) | 0.46 | 1.04 | 1.07 | 0.80 | 0.60 | 0.86 | 0.89 | 0.77 |

- Math pools `test` (OlympiadBench + AIME 2024) and `test_unseen` (AIME 2026, released after Qwen3).
  AIME 2026 alone: CoverSpec 1.34x (1.7B) / 1.11x (8B), best fixed 1.17x / 1.05x.
- Chat: speculation never pays (oracle 1.00); CoverSpec learns to turn it off, every fixed config can't.
- CoverSpec captures ~40% of the oracle's gain on code/math, so a better predictor has room.
- Numbers recomputed from `figures/sim/per_run.csv` with the pooling fix (see [Code changes](#code-changes)).

## Where the gain comes from (ablations, simulated)

| variant | 1.7B chat | 1.7B code | 1.7B math | **1.7B geo** | 8B chat | 8B code | 8B math | **8B geo** |
|---|---|---|---|---|---|---|---|---|
| **CoverSpec (full)** | 1.00 | 1.24 | 1.25 | **1.16** | 1.00 | 1.06 | 1.07 | **1.05** |
| no coverage input | 1.00 | 1.23 | 1.25 | 1.15 | 1.00 | 1.06 | 1.07 | 1.05 |
| single α (one probability per budget) | 1.00 | 1.24 | 1.25 | 1.16 | 1.00 | 1.06 | 1.07 | 1.05 |
| prompt-only (inputs frozen at prefill) | 1.00 | 1.23 | 1.23 | 1.15 | 1.00 | 1.05 | 1.06 | 1.04 |
| online α (no learned predictor) | 1.00 | 1.16 | 1.10 | 1.08 | 1.00 | 1.00 | 1.00 | 1.00 |
| adapt k only, incl. k = 0 (b = 5%) | 1.00 | 1.20 | 1.23 | 1.14 | 1.00 | 1.05 | 1.06 | 1.04 |
| adapt b only (k = 8) | 0.59 | 1.11 | 1.15 | 0.91 | 0.55 | 0.92 | 0.95 | 0.79 |
| no k = 0 option | 0.57 | 1.20 | 1.22 | 0.94 | 0.75 | 1.02 | 1.04 | 0.93 |

1. **Turning speculation off (k = 0)** is the biggest piece: without it CoverSpec drops below vanilla.
2. **Adapting k** does nearly all the rest; adapting b alone beats SparseSpec's default but not vanilla.
3. **The learned predictor** beats the online-α rule by ~6-14% on code/math.
4. **Coverage adds ~0.1%**: the predictor gets its signal from acceptance history and the hidden state.

## Figures
All in [`figures/sim/`](../figures/sim/) as PNG + PDF, each with a CSV of the plotted numbers.
The committed figures predate the pooling fix: math bars are off by <= 0.01.

| figure | Qwen3-1.7B | Qwen3-8B |
|---|---|---|
| Speedup per policy and workload (main result) | [PNG](../figures/sim/fig_main_Qwen3-1.7B.png) | [PNG](../figures/sim/fig_main_Qwen3-8B.png) |
| Ablations | [PNG](../figures/sim/fig_ablations_Qwen3-1.7B.png) | [PNG](../figures/sim/fig_ablations_Qwen3-8B.png) |
| Fraction of the oracle's gain captured | [PNG](../figures/sim/fig_fraction_of_oracle_Qwen3-1.7B.png) | [PNG](../figures/sim/fig_fraction_of_oracle_Qwen3-8B.png) |
| Measured speedup, all 9 fixed (k, b) | [PNG](../figures/sim/fig_heatmap_Qwen3-1.7B.png) | [PNG](../figures/sim/fig_heatmap_Qwen3-8B.png) |
| Predictor calibration on dev | [PNG](../predictors/Qwen3-1.7B/calibration.png) | [PNG](../predictors/Qwen3-8B/calibration.png) |

Simulator check (both models): [`fig_predicted_vs_measured.png`](../figures/sim/fig_predicted_vs_measured.png).
Tables: [`per_run.csv`](../figures/sim/per_run.csv) (per split), [`summary.csv`](../figures/sim/summary.csv),
[`geomean.csv`](../figures/sim/geomean.csv), [`usage.csv`](../figures/sim/usage.csv) (how often each k, b was chosen).

## How the simulator works
Anne's replay simulator (`sim/`, details in [`sim/README.md`](../sim/README.md)):
1. Every test prompt was run for real under all 9 fixed (k, b) configs plus vanilla, logging how many
   draft tokens were accepted at every cycle.
2. Each simulated cycle, the policy picks (k, b); the simulator looks up what that config accepted on the
   same prompt at the same context length.
3. Time per cycle comes from a **timing model** fitted to the runs' measured cycle times
   (`base + c_verify · context + c_draft · k · budget + c_batch · batch`; fit error 2-5%).
4. Every policy generates the same number of tokens per prompt (equal work), so repetition loops don't
   skew comparisons the way they skew measured runs.

**Check:** replaying each fixed config reproduces its real measured throughput within ~1-4%.

**Limitations** (all push a live number below the simulated one; the first two could make it slower than vanilla):
- **Switching is assumed free and isn't implemented.** The simulator changes k and b every cycle at no
  cost. A real engine may pay for it: per-k kernels/CUDA graphs, rebuilding the sparse index selection for
  a new b, or extra synchronization.
- **Choosing the configuration is assumed free.** Predictor time per cycle is not counted
  (`engine/time_predictor.py` measures it; not run yet).
- A live CoverSpec run would generate different text; the simulator assumes acceptance at a point equals
  that config's logged acceptance there.
- The timing model is fitted on test-run timings (hardware speed only, no acceptance labels, shared by
  every policy). Fitting it on train/dev would need vanilla runs there, which don't exist (~6 short runs).

## Data and held-out evaluation

| split | prompts (chat / code / math) | sources | used for |
|---|---|---|---|
| train | 100 / 100 / 150 | ShareGPT; LiveCodeBench before Qwen3's cutoff; MATH L5 + OlympiadBench | predictor training (3.8M cycles for 1.7B) |
| dev | 30 / 30 / 50 | same sources, different prompts | checkpoint selection, best-fixed selection |
| test | 100 / 100 / 160 | ShareGPT; LiveCodeBench **after** the cutoff; OlympiadBench + AIME 2024 | all reported numbers |
| test_unseen | - / - / 30 | AIME 2026 | held-out check (in math) |

Prompts are deduplicated across splits (`analysis/make_data.py`). Train/dev logs: 9 fixed configs each,
no vanilla. Test: 9 fixed configs + vanilla.

## Live switching: what it takes
The engine passes one k and one b to SparseSpec at startup (`engine/spec_engine.py`, `spec_args`).
From reading SparseSpec (estimates, not tried). "Work" is implementation effort; the **runtime cost** of
switching is unknown until it's built and timed, and is exactly what the simulated numbers leave out.

| change | where it's fixed today | work |
|---|---|---|
| **b per cycle** | `budget_ratio` is passed into `PillarCachePtr.get_select_metadata` after every verify (`spec_scheduler.py`), per request | **Small (hours).** Pass the policy's b per request instead of the constant. Buffers are already sized for the largest budget. |
| **k per cycle (4/8/16)** | `spec_stride` is a scheduler constant; a request switches from drafting to verifying when `cur_spec_idx == spec_stride`. Buffers, the score-dump kernel (`MAX_SPEC_STRIDE` is compiled in) and the rejection sampler are sized from it. | **Medium (1-2 days).** Start with k = 16 so everything is sized for the max, then make the draft-to-verify switch use this cycle's k. Lockstep batches keep batch-mates aligned, so one k per batch fits. Check CUDA graphs (captured at startup) and the score-dump kernel's tile choice at each k. |
| **k = 0 (speculation off)** | vanilla uses a different scheduler (`LockstepVanillaScheduler`) and attention path | **Hardest (~1 more day), and the biggest win.** Either a verify-only step (one token, full attention) inside the speculative scheduler, or switching schedulers mid-run. |
| **predictor in the loop** | coverage and hidden states are already computed for logging | **Small.** Call `Predictor.predict` each cycle. |

**Build k first, not b** (see [ablations](#where-the-gain-comes-from-ablations-simulated)): live b switching
alone would beat SparseSpec's default but not vanilla. **Cheapest convincing live demo: per-cycle
switching between k = 8 and k = 0** (speculation on/off), then add k = 4/16 and b. Engine owner's call (Maureen).

## Flags for the team
0. **Simulated, not live.** Numbers exclude predictor overhead and assume free per-cycle switching of k and b,
   which isn't implemented and could make CoverSpec slower than vanilla. See the warning at the top and
   [Live switching](#live-switching-what-it-takes).
1. **Coverage adds nothing measurable.** The same predictor without coverage matches full CoverSpec on every
   workload, both models, including AIME 2026. This is the paper's central claim; needs a decision: find a
   coverage signal that adds information, or report it as a negative ablation.
2. **Measured fixed-config numbers are skewed by repetition loops.** At temperature 0.65 Qwen3 sometimes
   repeats until the 16K cap; under lockstep batching one such request keeps a whole batch running alone
   for minutes, and whether it happens is sampling luck per config (1.7B chat: vanilla had 2 loops = 316
   of 436 s; k4/b2 had none -> "measured" 1.65x, simulated 0.64x). Compare policies on simulated numbers
   and say so in the paper.
3. **SparseSpec drops some attention-score rows** (stock behavior, unchanged). The score kernel uses a
   32-row tile whenever (GQA group x (k+1)) <= 48, dropping rows 33-48: 8B k=8 (36 rows, SparseSpec's own
   default), 1.7B k=16 (34), and 8B k=16 (68 > 64, documented). Affects PillarAttn's top-b selection and
   our coverage alike. One-line fix in `serve/attention/backend.py`, but those configs would need
   rerunning. Maureen's call.
4. **Not run yet (plan stage 5):** seeds 1-2 for vanilla / default / best fixed (error bars: full vs
   no-coverage is within noise), batch-size sweep, predictor timing.

## Code changes
- **Simulator:** `sim/experiments.py` pooled batches by (seed, batch), but batch ids restart per split, so
  AIME 2026's 2 batches overwrote math test batches 0-1 in `summary.csv`, `geomean.csv` and the bar charts
  (1.7B math 1.26 -> 1.25; geomeans move <= 0.01; `per_run.csv` was unaffected). Now keyed by
  (split, seed, batch). `sim/figures.py` also writes PNGs. Rerun `sbatch jobs/sim_all.sbatch` (~30-45
  min, CPU) to regenerate the committed figures.
- **Engine:** uv install, SparseSpec EOS fix, float32 coverage, A6000 and NFS kernel fixes, W&B logging;
  see [`jobs/OVERNIGHT_NOTES.md`](../jobs/OVERNIGHT_NOTES.md).

## What is in the repo vs on /data
- Committed: `figures/sim/`, `predictors/<model>/` (4 variants + `metrics.json` + calibration),
  `processed/STATUS.md` and `processed/reports/` (checker: 187 PASS / 0 FAIL),
  `results/**/summary.json` + `run_meta.json` (per-run summaries).
- Only on `/data/cl/u/mjwei/tinyml` (42 GB): per-position logs (`positions.parquet`), hidden states,
  `processed/labels/` (1.3 GB).
- W&B: <https://forge.coreweave.com/wandb/michelle-wei899-massachusetts-institute-of-technology/coverspec>
  (one run per engine run, grouped by kind/model/workload/split: per-batch tok/s and acceptance curves,
  end-of-run tables for acceptance by position, acceptance vs coverage, cycle time by context). Ask Michelle for access.
