# Preliminary results: when does adapting pay off? (from what is already on disk)

These come from numbers we already have: `figures/sim/summary.csv` (the simulator run on all 188 logs)
and each run's `summary.json`. The per-cycle logs (positions.parquet) live only on the cluster, so the
other experiments wait for `jobs/regime/analysis.sbatch`. Those are: the per-batch and per-request
levels, the 1–30% budgets, the larger batches, and the structure of acceptance within requests.

Reproduce with `python -m sim.preliminary` (writes the CSVs next to this file). All speedups are over
vanilla, simulated, at batch 16, as geomeans over math, code and chat, on the test and test_unseen splits.

## 1. Most of the gain comes from choosing per workload and turning speculation off, not from picking k and b

Hindsight best at each level of choice, and the deployable policies. "Share" is the fraction of the
per-cycle oracle's gain over vanilla.

| | Qwen3-1.7B | share | Qwen3-8B | share |
|---|---|---|---|---|
| One setting for every workload (hindsight) | **1.000** (vanilla) | 0% | **1.000** (vanilla) | 0% |
| One setting per workload (hindsight) | 1.134 | 34% | 1.015 | 10% |
| Per-cycle oracle (greedy) | 1.397 | 100% | 1.144 | 100% |
| **CoverSpec** | **1.159** | 40% | **1.047** | 33% |
| CoverSpec without coverage | 1.158 | 40% | 1.046 | 32% |
| CoverSpec, prompt-only predictor | 1.153 | 39% | 1.039 | 27% |
| CoverSpec, k only (b fixed at 5%) | 1.142 | 36% | 1.039 | 27% |
| Online α (no training) | 1.088 | 22% | 1.000 | 0% |
| CoverSpec, never turns speculation off | 0.946 | – | 0.926 | – |
| Best fixed chosen on dev (no vanilla) | 0.902 | – | 0.896 | – |
| SparseSpec default (k8 / b5%) | 0.805 | – | 0.775 | – |

- **No single setting beats vanilla.** On both models the best "one setting for all" is no
  speculation, because speculation loses badly on chat (0.27–0.76×).
- **Choosing per workload (chat off, k4/b10% on math and code) gets 34% of the oracle's gain on 1.7B
  but only 10% on 8B.** CoverSpec adds +2.2% (1.7B) and +3.2% (8B) on top of that.
- **That extra gain comes from turning speculation off mid-run, not from choosing k and b.** On math
  and code, the adaptive policy that can't turn speculation off is almost exactly as good as the best
  fixed setting. The k = 0 switch is what adds the rest:

| | best fixed (hindsight) | adaptive, no k=0 | CoverSpec | oracle |
|---|---|---|---|---|
| 1.7B code | 1.202 | 1.203 | 1.235 | 1.649 |
| 1.7B math | 1.213 | 1.227 | 1.261 | 1.650 |
| 8B code | 1.014 | 1.021 | 1.064 | 1.236 |
| 8B math | 1.031 | 1.043 | 1.079 | 1.212 |

- **About 60–67% of the oracle's gain stays uncaptured.** The per-batch and per-request levels on the
  cluster will show whether that headroom is per-cycle variation (unpredictable from the prompt) or
  per-request variation (a prediction problem).

## 2. The budget: the largest budget in the grid (10%) nearly always wins, and speedup is still rising there

Simulated speedup of each fixed config on math and code (chat is below vanilla everywhere):

| | k | b = 2% | b = 5% | b = 10% |
|---|---|---|---|---|
| 1.7B code | 4 / 8 / 16 | 1.07 / 0.90 / 0.72 | 1.15 / 1.04 / 0.83 | **1.20 / 1.09 / 0.90** |
| 1.7B math | 4 / 8 / 16 | 1.10 / 0.99 / 0.79 | 1.18 / 1.09 / 0.89 | **1.21 / 1.12 / 0.96** |
| 8B code | 4 / 8 / 16 | 0.93 / 0.77 / 0.51 | 0.99 / 0.86 / 0.64 | **1.01 / 0.92 / 0.72** |
| 8B math | 4 / 8 / 16 | 0.97 / 0.81 / 0.56 | 1.02 / 0.90 / 0.67 | **1.03 / 0.96 / 0.79** |

- **10% wins in 12 of 12 simulated math/code cases, and speedup rises monotonically with b in every
  one.** The measured runs agree in 11 of 12; the exception is 8B code at k4, where 5% beats 10%,
  1.054 vs 1.033, with overlapping intervals. So the best budget probably lies above our grid. The
  20%/30% runs (`jobs/regime/grid-*`) test this directly.
- SparseSpec's own default (k8 / b5%) is never best. The smallest k (4) wins at every budget.
- The measured chat speedups have very wide intervals (e.g. [0.30, 1.37]), because chat has few,
  short batches. Use the simulated chat numbers.

## 3. Why the budget barely matters: weights dominate a draft step (bytes model)

A draft step reads all the weights plus b × the batch's total context. Per model, the KV tokens whose
bytes equal one weight read, and the largest share of a draft step that KV reads can reach when the
logged GPU's KV memory is completely full:

| | weights read / step | KV / token | KV tokens = weights | KV memory (logged GPU) | max KV share, b = 5% | b = 10% | b = 30% |
|---|---|---|---|---|---|---|---|
| Qwen3-1.7B (A6000) | 3.4 GB | 112 KB | 30K | 321K tokens | 35% | 52% | 76% |
| Qwen3-8B (A100-80GB) | 15.1 GB | 144 KB | 103K | 382K tokens | 16% | 27% | 53% |

- **For 8B, even with GPU memory full, going from 10% to 5% shortens a draft step by at most
  about 14%** (26% for 1.7B), and typical batches use much less memory. The acceptance lost at 5% outweighs that.
  This is why coverage, which only informs b, has nothing to decide at batch 16.
- **"Bigger batches" can't reach the regime where b matters on these GPUs with 16K outputs.** One
  batch of 16 × 16K is already 262K tokens (82% of the 1.7B's KV memory, 69% of the 8B's). What sets
  the regime is total context, and memory caps it. `sim.batch_regime` replays larger batches anyway
  and marks the ones that would need a bigger GPU or KV offloading.
- These are byte counts, not time measurements. `sim.crossover` checks them against the cost model
  fitted to the logs.

## 4. Per-token latency (`figures/latency/`)

| | mean ms/token 1.7B | p99 1.7B (worst workload) | mean 8B | p99 8B |
|---|---|---|---|---|
| Vanilla | 21.8 | 41 | 19.8 | 30 |
| SparseSpec default (k8/b5) | 20.4 | 114 | 22.3 | 142 |
| Best fixed (dev) | 19.3 | 80 | 19.5 | 76 |
| Online α | 19.3 | 55 | 19.8 | 30 |
| **CoverSpec** | **17.5** | **55** | **18.4** | **47** |
| Oracle | 13.5 | 27 | 16.5 | 20 |

CoverSpec has the lowest mean latency of the deployable policies. Its tail (p99) is worse than
vanilla's but less than half of SparseSpec's default.

## 5. Data note: 30–52% of math and code requests hit the 16K cap

| | chat | code | math |
|---|---|---|---|
| Qwen3-1.7B | 1% | 52% | 39% |
| Qwen3-8B | 0.1% | 44% | 30% |

These are mostly long reasoning traces, not only repetition loops. In lockstep, a batch runs as long
as its longest request, so these requests set most batches' length. The robustness variant that
leaves them out is now named `no_capped` (it was `no_loops`). It asks whether the results hold on the
requests that finish on their own.

## Still to run on the cluster (`jobs/regime/README.md`)

Per-batch and per-request levels of section 1, the rule tuned on dev, budgets of 1/20/30%, larger
batches with measured timings, and the structure of acceptance within requests (variance split and
autocorrelation).
