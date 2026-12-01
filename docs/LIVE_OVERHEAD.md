# Live mode: what's slowing it down and what to fix

For Maureen (engine). From the first live runs, 2026-12-01 night. All numbers are cycle-time tok/s,
same GPU type, with every live cost counted (predictor, coverage, hidden projection, switching).

## TL;DR
Live CoverSpec works (no crashes, k and b switch every cycle), but it doesn't yet beat a well-chosen fixed
configuration. Three problems, in order of impact:

1. **A live k = 0 step costs ~2.5 ms more than a vanilla step** (~20% on 1.7B, 6-18% on 8B). CoverSpec keeps
   speculation off in about half of all cycles, so this hits everywhere: chat ends up slower than vanilla.
2. **The policy's timing model is stale.** It was fitted on last night's fixed runs, whose speculative cycles
   were ~10% slower than tonight's. The policy therefore overprices speculation and turns it off too often.
3. **Switching b costs more than it gains.** Every b change re-runs PillarAttn's top-k. Adapting k only
   (b fixed at 10%) beats full CoverSpec on every workload measured.

Fixing 1 and 2 and dropping 3 should make live CoverSpec clearly beat the best fixed config on 1.7B.

## 1. Overhead on k = 0 steps

**Measured.** 1.7B chat, 16 prompts x 512 tokens, identical output text in all three runs, every cycle k = 0
(`jobs/live/profile_live.sbatch`, profiles in `results_profile/*.prof`):

| run | tok/s | ms per cycle |
|---|---|---|
| vanilla | 1449 | 11.0 |
| live online α (barely computes anything) | 1180 | 13.6 |
| live CoverSpec | 1159 | 13.8 |

Full 8B chat test runs, median cycle time at matched batch size and context: online α +6-12%, CoverSpec
+13-18% over vanilla. So most of the overhead is in the k = 0 path itself, not in the predictor.

**Where it goes** (cProfile; the ranking matters more than the exact ms):

| cost per k = 0 cycle | why it exists | vanilla pays it? |
|---|---|---|
| `pillar.py: dispatch_attn_plan`, every step | the k = 0 step runs through SparseSpec's speculative scheduler (NORMAL path), which plans PillarAttn attention each step | no, vanilla plans a plain decode |
| `pillar.py: from_kv_cache` / `PillarCachePtr.__init__`, ~14 per cycle | SparseSpec turns every NORMAL request into a fresh pointer with a cold-start full-cache selection; `_after_plain_step` then swaps the old pointer back, so the new one is thrown away | no |
| `live.py: decide` -> `sim/policies.py: choose` (~0.6 ms) | the policy runs every cycle, scoring 3 budgets x 4 k values | no |

**What to fix:**
- **(a)** Patch SparseSpec so a NORMAL step keeps the request's existing pointer instead of building a
  cold-start one (removes the throw-away pointers and the swap).
- **(b)** On k = 0 cycles use vanilla's decode plan, or cache the plan across consecutive k = 0 steps.
- **(c)** While speculation is off, re-decide every 4th cycle (aligned with the hidden-state refresh)
  instead of every cycle. The state changes slowly at k = 0, since there's no new acceptance signal.

**How to check:** rerun `jobs/live/profile_live.sbatch`. Live online α should be within ~2% of vanilla.

## 2. Stale timing model

**Measured.** Same engine code, same AIME 2026 prompts and seed, 1.7B, rerun tonight (`results_control/`):

| run | last night | tonight |
|---|---|---|
| vanilla | 447 tok/s | 446 tok/s (identical text) |
| fixed k8/b10 | 585 | 662 (+13%) |
| fixed k4/b10 | 598 | 635 (+6%) |

At matched batch size and context, tonight's speculative cycles are ~10% shorter. Vanilla didn't change, and
neither did the fixed-run code path. Most likely last night's packed nodes slowed the CPU-heavier
speculative cycles.

**Why it matters:** `cost/<model>.json` (fitted by `engine/live_cost.py` from `results/`) is what the live
policy uses to compare "speculate" against "don't". With speculation priced ~10% too high, it picks k = 0 more
often than it should. The simulator uses the same fits, so its speculative numbers are slightly pessimistic too.

**What to fix:**
- **(d)** Refit `cost/<model>.json` from tonight's runs: `results_control/` (fixed configs) plus the regime
  grid in `results_grid/`, both same engine and night as the live runs. Or have `live_cost.py` take a list
  of result folders.
- **(e)** Longer term, record node and concurrent-job count in `run_meta.json`, so timing drift can be
  spotted.

## 3. Switching b

On 1.7B AIME 2026 (seed 0, vanilla 446): live k-only 655 tok/s, full CoverSpec 584, best fixed tonight 662
(k8/b10). Full CoverSpec changed b 2,492 times, and each change re-runs PillarAttn's top-k on the
verification scores. k-only also wins on code (1.16x vs 1.09x) and chat.

**What to fix:**
- **(f)** Make b fixed at 10% the default live policy (`--live_b 0.10`). CoverSpec picks 10% in 72-100% of
  cycles anyway.
- **(g)** If adaptive b stays, only switch when the predicted gain beats the re-selection cost (add that cost to
  the policy's objective).

## Status: v2 (runner, 2026-12-01 ~04:00)
Fixes (a) and (c) are implemented behind `--live_v2` (`engine/spec_engine.py: _plain_update_v2`, `_live_next`);
(d) is `jobs/live_v2/cost_refit.sbatch` -> `cost_v2/<model>.json`; (f) is the k-only v2 run. (b) and (g) are not done.

Same-GPU A/B (`jobs/live_v2/ab_test.sbatch`, terrier, 2 repeats each, repeats within 1%):

| | chat, batch 16, all k = 0 | long math, 4 x 6144 |
|---|---|---|
| vanilla | 1518 tok/s | |
| v1 | 1272 / 1276 | 358 / 360 |
| v2 | 1385 / 1395 (+9%) | 373 / 376 (+4%) |

v2 halves the k = 0 overhead (19% -> 9% slower than vanilla on chat). The rest is mostly (b), PillarAttn
planning on k = 0 steps. 40 v2 runs are queued: `jobs/live_v2/`, results in `results_live/*/*/*_v2/`.

## Suggested order
(a) + (b) + (c), then (d), then rerun the 1.7B live jobs with `--live_b 0.10`
(`jobs/live/live-1p7B-*-live_coverspec_b10.sbatch`, ~2 GPU-hours) and compare with `results_control/`
using `python analysis/live_table.py`.

## Timing-model refit result (04:32)
`cost_v2/<model>.json`, fitted on tonight's vanilla seeds, controls and regime grid (fit error 2-5%). Fixed cost
per cycle, old -> new: **1.7B k=4 47.5 -> 42.8 ms (-10%), k=8 84.5 -> 78.4 ms (-7%)**, k=0 unchanged;
**8B unchanged** (k=4 68.3 -> 68.4, k=8 122.4 -> 125.3). So last night's slow speculative timings were specific
to the A6000 nodes; the 8B (A100) timing model was never stale.

