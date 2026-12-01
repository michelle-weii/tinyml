# CoverSpec: detailed results

Everything measured so far (2026-11-30 to 2026-12-01). Short version: [README](../README.md).
Engine overhead and what to fix in live mode: [LIVE_OVERHEAD.md](LIVE_OVERHEAD.md).

> [!IMPORTANT]
> **Two kinds of numbers.**
> - **Live** (sections 2-3): real GPU runs. The engine picks k and b every cycle and every cost is counted:
>   predictor, coverage, hidden-state projection, switching. **These are the numbers to report.**
> - **Simulated** (sections 4-5): replays of logged fixed-config runs. They leave out the predictor and switching
>   costs and assume the policy's text matches the logged text. Use them for questions that live runs can't answer
>   cheaply: oracles, batch sizes we can't fit, budgets we didn't run.

## Contents
1. [Setup](#1-setup)
2. [Live results](#2-live-results)
3. [Live overhead: v1 vs v2](#3-live-overhead-v1-vs-v2)
4. [When does adapting pay off? (simulated regime analysis)](#4-when-does-adapting-pay-off-simulated-regime-analysis)
5. [Simulated results (stages 1-4)](#5-simulated-results-stages-1-4)
6. [Data and held-out evaluation](#6-data-and-held-out-evaluation)
7. [Flags for the team](#7-flags-for-the-team)
8. [Next steps](#8-next-steps)
9. [Reproducing, code changes, where things live](#9-reproducing-code-changes-where-things-live)

---

## 1. Setup
- **k** = draft length: how many tokens the sparse draft guesses before the full model verifies them.
  k = 0 means speculation is off (plain decoding). Live mode uses k in {0, 4, 8} (v2) or {0, 4, 8, 16} (v1).
- **b** = KV budget: the share of earlier tokens the draft attends to (2, 5 or 10%), selected by PillarAttn.
- **Coverage** at budget b: the share of the previous verify pass's attention mass that falls on the tokens the
  draft keeps at b (`engine/coverage.py`).
- **Predictor** (`predictor/`): a 2-layer MLP per model. Inputs: a 256-d projection of the hidden state, coverage at
  all three budgets, and recent acceptance (α). Output: per-position acceptance probabilities for each b.
- **Policy** (`sim/policies.py`): picks the (k, b) with the most expected tokens per ms, using a timing model fitted
  to measured cycle times (`cost/<model>.json`; v2 uses `cost_v2/<model>.json`).
- **Engine:** SparseSpec with lockstep batches of 16. A batch runs until its slowest request finishes. k is shared by
  the batch; b is chosen per request.
- **Models and GPUs:** Qwen3-1.7B on A6000, Qwen3-8B on A100-80GB. Temperature 0.65, 16K output cap.
- **Workloads** (held-out test prompts): math (OlympiadBench + AIME 2024, 160 prompts), AIME 2026 (30 prompts,
  released after Qwen3), code (LiveCodeBench after Qwen3's cutoff, 100), chat (ShareGPT, 100). See [section 6](#6-data-and-held-out-evaluation).
- **Metric:** decode throughput, tok/s over cycle time (prefill excluded), divided by vanilla's at the same seed.
  Geomeans are over math, code and chat (AIME 2026 is reported separately).

## 2. Live results

### 2.1 How the live runs work
`engine/live.py` (Maureen) runs the simulator's policy objects inside the engine. Each cycle it reads coverage, the
hidden state and acceptance, asks the policy for a (k, b), and applies it: one k per batch (lockstep), one b per
request. Policies:

| name in results | what adapts | notes |
|---|---|---|
| `live_coverspec` (v1) | k in {0,4,8,16}, b in {2,5,10%} | first version |
| `live_coverspec_k0-4-8_v2` (v2) | k in {0,4,8}, b in {2,5,10%} | overhead fixes + refitted timing model ([section 3](#3-live-overhead-v1-vs-v2)) |
| `live_coverspec_b10`, `..._k0-4-8_b10_v2` | k only | b fixed at 10% |
| `live_coverspec_k8` | b only | k fixed at 8 (1.7B only) |
| `live_online_alpha`, `..._k0-4-8_v2` | k and b | no learned predictor: running acceptance average only |

Baselines were rerun the same night on the same engine (`results_control/`): the fixed config chosen on **dev**
(`figures/sim/best_fixed.json`) at seeds 0-2, plus other fixed configs at seed 0. Vanilla seeds 0-2 are in `results/`.
CoverSpec v1, v2, vanilla and the dev-selected fixed config have 3 seeds each; the ablations have seed 0 only.

### 2.2 Headline (geomean over math, code, chat; 3 seeds each side)

| | CoverSpec v1 | **CoverSpec v2** | fixed config chosen on dev |
|---|---|---|---|
| Qwen3-1.7B | 1.14x | **1.15x** | 1.08x |
| Qwen3-8B | 0.90x | **0.93x** | 0.84x |

With AIME 2026 in place of math: 1.7B v2 1.23x vs fixed 1.13x; 8B v2 0.94x vs 0.85x.

### 2.3 Per workload (mean over 3 seeds, range in brackets)

| model | workload | CoverSpec v1 | **CoverSpec v2** | fixed, dev-selected | fixed, best in hindsight (seed 0) | SparseSpec default k8/b5 (seed 0) |
|---|---|---|---|---|---|---|
| 1.7B | math | 1.21x (1.05-1.37) | **1.13x (1.07-1.25)** | 1.14x (k8_b10) | 1.18x (k8_b10) | 1.12x |
| 1.7B | AIME 2026 | 1.31x (1.15-1.46) | **1.38x (1.30-1.46)** | 1.32x (k8_b10) | 1.48x (k8_b10) | 1.39x |
| 1.7B | code | 1.28x (1.09-1.38) | **1.33x (1.22-1.38)** | 1.26x (k4_b5) | 1.26x (k4_b5) | 1.11x |
| 1.7B | chat | 0.96x (0.91-1.03) | **1.01x (0.95-1.10)** | 0.88x (k4_b10) | 1.60x (k8_b5) | 1.60x |
| 8B | math | 0.98x (0.96-1.00) | **1.01x (0.97-1.08)** | 1.01x (k4_b10) | 1.02x (k4_b10) | 0.83x |
| 8B | AIME 2026 | 1.03x (1.00-1.05) | **1.02x (1.01-1.04)** | 1.06x (k4_b10) | 1.04x (k4_b10) | 0.96x |
| 8B | code | 0.99x (0.97-1.02) | **1.03x (1.00-1.04)** | 1.01x (k4_b10) | 1.05x (k4_b10) | 0.85x |
| 8B | chat | 0.75x (0.48-0.90) | **0.78x (0.47-0.95)** | 0.58x (k4_b2) | 0.75x (k4_b10) | 0.55x |

- **v2 vs dev-selected fixed:** wins on 1.7B AIME 2026, code, chat and on 8B chat; ties on 1.7B math and 8B
  math/code; loses on 8B AIME 2026 (1.02 vs 1.06).
- **"Best in hindsight" is not a fair baseline.** It is the best of several fixed configs on the test set, at one seed.
  Its 1.60x on 1.7B chat (k8_b5) is seed-0 luck: vanilla was unusually slow at seed 0 (252 tok/s vs 335 at seeds
  1-2) because of repetition loops (see [2.6](#26-noise-and-repetition-loops)).
- **The 8B model barely benefits from speculation** on these tasks under any method (best case ~1.05x).

Per-seed numbers (speedup over vanilla at the same seed; vanilla tok/s in brackets):

| model | workload | seed 0: v1 / v2 | seed 1: v1 / v2 | seed 2: v1 / v2 |
|---|---|---|---|---|
| 1.7B | math | 1.05 / 1.09 (513) | 1.37 / 1.25 (448) | 1.21 / 1.07 (507) |
| 1.7B | AIME 2026 | 1.31 / 1.46 (447) | 1.15 / 1.30 (515) | 1.46 / 1.37 (452) |
| 1.7B | code | 1.09 / 1.22 (467) | 1.38 / 1.38 (416) | 1.39 / 1.38 (416) |
| 1.7B | chat | 0.93 / 1.10 (252) | 1.03 / 0.97 (335) | 0.91 / 0.95 (333) |
| 8B | math | 0.96 / 0.99 (524) | 1.00 / 1.08 (503) | 0.98 / 0.97 (523) |
| 8B | AIME 2026 | 1.05 / 1.01 (557) | 1.03 / 1.01 (557) | 1.00 / 1.04 (560) |
| 8B | code | 1.02 / 1.04 (477) | 1.00 / 1.00 (501) | 0.97 / 1.04 (505) |
| 8B | chat | 0.85 / 0.93 (522) | 0.90 / 0.95 (503) | 0.48 / 0.47 (485) |

Vanilla itself moves by up to 33% between seeds (1.7B chat 252 vs 335 tok/s), which is why every comparison is
paired by seed and averaged.

### 2.4 Ablations (seed 0 only)

| model | workload | v2 (seed 0) | k only v2 | online α v2 | v1 (seed 0) | k only v1 | b only v1 (k = 8) | online α v1 |
|---|---|---|---|---|---|---|---|---|
| 1.7B | math | 1.09x | 1.08x | 1.17x | 1.05x | 1.19x | 1.14x | 1.00x |
| 1.7B | AIME 2026 | 1.46x | 1.48x | 1.25x | 1.31x | 1.47x | 1.46x | 1.21x |
| 1.7B | code | 1.22x | 1.23x | 1.07x | 1.09x | 1.16x | 1.15x | 1.02x |
| 1.7B | chat | 1.10x | 0.97x | 1.10x | 0.93x | 1.05x | 1.82x* | 1.06x |
| 8B | math | 0.99x | 1.03x | 0.93x | 0.96x | - | - | 0.90x |
| 8B | AIME 2026 | 1.01x | 1.07x | 0.94x | 1.05x | - | - | 0.89x |
| 8B | code | 1.04x | 1.04x | 0.98x | 1.02x | - | - | 0.98x |
| 8B | chat | 0.93x | 0.88x | 0.89x | 0.85x | - | - | 0.91x |

\* b only on 1.7B chat generated much shorter outputs than vanilla (mean 751 vs 1099 tokens), so it avoided the
repetition loops vanilla hit; this is sampling luck, not a policy effect.

- **k only vs k and b:** in v1, k only beat full CoverSpec everywhere, because each b change re-runs PillarAttn's
  top-k selection. In v2 the two are within noise (1.7B: 1.08 vs 1.09 math, 1.48 vs 1.46 AIME, 1.23 vs 1.22 code).
  On 8B, v2 chooses b = 10% in ~100% of speculative cycles, so full v2 and k only make the same decisions there; their
  3-6% differences show the run-to-run noise.
- **Learned predictor vs online α:** the predictor wins on 1.7B AIME 2026 (+17%) and code (+14%) and on all 8B
  workloads (+4-7%), but online α v2 is ahead on 1.7B math at seed 0 (1.17 vs 1.09). Needs more seeds.
- **Adapting b alone** (k = 8 fixed) is competitive on 1.7B math/code (1.14-1.46x) but can't turn speculation off, so
  it can't protect chat or 8B.

### 2.5 What the policy chose

Share of batch cycles at each k, and share of speculative request-cycles at each b (v2, mean of 3 seeds;
per-run numbers vary by <= 2 points between seeds):

| model | workload | k = 0 | k = 4 | k = 8 | b = 2% | b = 5% | b = 10% |
|---|---|---|---|---|---|---|---|
| 1.7B | math | 41% | 30% | 29% | 4% | 17% | 79% |
| 1.7B | AIME 2026 | 44% | 20% | 35% | 7% | 23% | 70% |
| 1.7B | code | 45% | 31% | 23% | 2% | 10% | 88% |
| 1.7B | chat | 91% | 9% | 0% | - | - | 100% |
| 8B | math | 72% | 27% | 1% | 0% | 0% | 100% |
| 8B | AIME 2026 | 69% | 28% | 3% | 0% | 0% | 100% |
| 8B | code | 76% | 23% | 1% | 0% | 0% | 100% |
| 8B | chat | 100% | 0% | 0% | - | - | - |

- Speculation is off in 41-45% of cycles on 1.7B math/code and ~70-76% on 8B. Without the k = 0 option, CoverSpec
  would lose to vanilla on chat and on 8B.
- v1 used k = 8 much less (1-6% of cycles vs 23-35% in v2) because its stale timing model overpriced speculation.
  v1 also turned speculation off entirely on 1.7B chat; v2 speculates in ~9% of chat cycles.
- b = 10% dominates; smaller budgets are picked mostly on long 1.7B math (AIME 2026: 30% of speculative cycles).
- Switching actually happens: e.g. one 1.7B AIME 2026 v1 run changed k 242 times and b 2,492 times without errors.

### 2.6 Noise and repetition loops
- **Repetition loops:** at temperature 0.65 Qwen3 sometimes repeats text until the 16K cap. Under lockstep batching
  one looping request keeps its whole batch running, mostly alone, for minutes. Whether a loop happens is sampling
  luck, and changing the policy changes the sampled text, so a single run's speedup can swing ~15%.
- **Example:** 8B chat seed 2 is 0.47x for both v1 and v2 although the policy chose k = 0 (plain decoding) in every
  cycle; the live run hit a loop the vanilla run didn't (mean output 937 vs 779 tokens).
- **Mitigation used here:** 3 seeds paired with vanilla's, reported as mean and range.
- **"No-capped" view** (drop every batch where either run has a request at the cap): only usable on chat, since
  almost every math/code batch has at least one capped request. v2 seed 0: 1.7B chat 1.10x (5 of 7 batches kept),
  8B chat 0.93x (7 of 7).
- **Don't pick the best seed.** Seeds don't train anything: they only change which tokens are sampled. Picking the
  best seed would report luck, not the method.

### 2.7 Live vs simulated
Seed 0, v1, same policy and predictor:

| 1.7B | math | AIME 2026 | code | chat |
|---|---|---|---|---|
| simulated CoverSpec | 1.23x | 1.34x | 1.24x | 1.00x |
| live v1 | 1.05x | 1.31x | 1.09x | 0.93x |
| live v2 | 1.09x | 1.46x | 1.22x | 1.10x |

The simulator overstated v1 by 2-15% (live overhead, stale timing model, different sampled text). v2 closes most of
the gap. Table: `figures/live/live_vs_sim.csv` (v1 only). Per-cycle demo plots of what live CoverSpec chose:
`figures/live/fig_demo_*.png`.

### 2.8 Lockstep penalty
Our lockstep batching (needed so every request in a batch shares k) vs SparseSpec's own continuous-batching scheduler,
32 math prompts, seed 0, wall-clock tok/s, one run each (`jobs/regime/lockstep-*.sbatch`, `results_lockstep/`):

| | 1.7B vanilla | 1.7B k8/b5 | 8B vanilla | 8B k8/b5 |
|---|---|---|---|---|
| SparseSpec scheduler | 541 | 607 | 536 | 445 |
| lockstep | 506 (-6%) | 530 (-13%) | 488 (-9%) | 434 (-2%) |

Lockstep costs 2-13% of throughput. All live and simulated numbers above are lockstep vs lockstep, so comparisons are
fair, but absolute speedups would differ under continuous batching.

## 3. Live overhead: v1 vs v2
Full write-up for the engine owner: [LIVE_OVERHEAD.md](LIVE_OVERHEAD.md). Summary:

| problem in v1 | cause | v2 fix | status |
|---|---|---|---|
| a k = 0 cycle cost ~2.5 ms more than a vanilla step (~19% on 1.7B chat) | SparseSpec built and threw away a cold-start PillarAttn pointer per request every k = 0 step; the policy ran every cycle; PillarAttn planned attention every step | **(a)** keep the existing pointer on k = 0 steps; **(c)** while k = 0, re-decide every 4th cycle | done (`--live_v2`) |
| | | **(b)** use vanilla's decode plan on k = 0 steps | not done: the remaining ~9% |
| stale timing model | fitted on the previous night's runs, whose speculative cycles on the A6000s were ~10% slower | **(d)** refit on same-night runs (`cost_v2/`): 1.7B k=4 47.5 -> 42.8 ms, k=8 84.5 -> 78.4 ms; 8B unchanged | done |
| switching b re-runs PillarAttn's top-k | each b change re-selects KV | **(g)** add the re-selection cost to the policy objective | not done |

Same-GPU A/B (one node, 2 repeats, repeats within 1%):

| | 1.7B chat, batch 16, all k = 0 | 1.7B long math, 4 x 6144 tokens |
|---|---|---|
| vanilla | 1518 tok/s | |
| v1 | 1272 / 1276 | 358 / 360 |
| v2 | 1385 / 1395 (+9%) | 373 / 376 (+4%) |

## 4. When does adapting pay off? (simulated regime analysis)
Maureen's analyses (`jobs/regime/`, `sim/{granularity,crossover,batch_regime,acceptance_structure}.py`), run on the
logged fixed-config runs plus 36 extra-budget runs (1/20/30%, `results_grid/`) and timing runs at batch 32-128
(`results_cost/`). Simulated, so no live overheads.

### 4.1 How fine-grained does the choice need to be?
Best choice in hindsight at each granularity (geomean speedup; share of the per-cycle oracle's gain in brackets):

| choice made per | 1.7B, k and b | 1.7B, k only | 1.7B, b only | 8B, k and b | 8B, k only | 8B, b only |
|---|---|---|---|---|---|---|
| model (one config) | 1.00x (0%) | 1.00x | 0.97x | 1.00x (0%) | 1.00x | 0.92x |
| workload | 1.16x (38%) | 1.16x | 1.01x | 1.01x (8%) | 1.01x | 0.92x |
| batch | 1.16x (38%) | 1.16x | 1.07x | 1.02x (11%) | 1.02x | 0.94x |
| request (b per request) | 1.17x (38%) | 1.16x | 1.09x | 1.02x (15%) | 1.02x | 0.95x |
| cycle (oracle) | 1.43x (100%) | 1.27x | 1.23x | 1.14x (100%) | 1.09x | 1.06x |

Deployable policies on the same batches:

| | 1.7B | 8B |
|---|---|---|
| CoverSpec | 1.19x (43% of oracle gain) | 1.04x (31%) |
| CoverSpec without coverage | 1.18x | 1.04x |
| prompt-only predictor | 1.18x | 1.04x |
| **simple rule, tuned on dev** | **1.18x** | **1.03x** |
| online α | 1.13x | 1.00x |

The simple rule: one fixed (k, b) per workload (k4/b10 for all six), with speculation off while the batch's total
context is below a threshold (16K tokens for chat, 32K for 1.7B math/code, 64K for 8B math/code).
`figures/granularity/rule_choice.csv`.

- **CoverSpec beats every static choice in hindsight** (1.19x vs 1.17x per request on 1.7B; 1.04x vs 1.02x on 8B).
- **But a two-parameter rule gets almost all of it** (1.18x vs 1.19x). The paper needs to say what CoverSpec
  adds over this rule.
- **The oracle's extra gain comes from noise.** Acceptance is 97-99% within-request variance with lag-1
  autocorrelation ~0.03 (section 4.2), so the per-cycle oracle is mostly exploiting luck it can see in hindsight.

![granularity, 1.7B](../figures/granularity/fig_granularity_Qwen3-1.7B.png)

### 4.2 Is acceptance predictable from cycle to cycle?
`figures/acceptance_structure/`: for every model, workload and fixed config, 97-99% of acceptance variance is within
a request (2-3% between requests, <2% between workloads). Lag-1 autocorrelation is ~0.00-0.07 and stays flat out
to lag 32. A previous-cycle predictor explains <1% of variance. Only 1.7B chat at k = 16 shows more between-request
structure (18-26%).

**Meaning:** there are few predictable "easy" and "hard" stretches to adapt to. Most of what a per-cycle policy can
exploit is the request's average difficulty and the context length.

![acceptance variance](../figures/acceptance_structure/fig_acceptance_variance.png)

### 4.3 When does the KV budget matter? (crossover)
A draft step reads the model weights once plus b x (total batch context) KV tokens. The KV reads only rival the
weight reads at (`figures/crossover/crossover.csv`):

| | 1.7B (A6000) | 8B (A100-80GB) |
|---|---|---|
| total batch context needed at b = 10% | 458K tokens (~54 requests of 8.4K) | 1.45M tokens (~175 requests) |
| at b = 2% | 2.3M (~272 requests) | 7.3M (~874 requests) |
| batch-16 total context (median / max) | 71K / 219K | 69K / 214K |
| KV capacity of the GPU | 321K | 382K |

At batch 16 the budget barely changes cycle time, so adapting b has little to gain; the 8B crossover is beyond what
the GPU can hold at any budget.

![crossover](../figures/crossover/fig_crossover.png)

### 4.4 Larger batches
Replayed batches of 16-128 requests (acceptance from the logs, cycle time from the timing runs; batches >= 32 with
long outputs exceed GPU memory, marked in `memory.csv`):

| geomean speedup | 1.7B bs16 | bs32 | bs64 | bs128 | 8B bs16 | bs32 | bs64 | bs128 |
|---|---|---|---|---|---|---|---|---|
| oracle | 1.46 | 1.70 | 1.93 | 2.14 | 1.15 | 1.26 | 1.40 | 1.52 |
| CoverSpec | 1.20 | 1.34 | 1.47 | 1.59 | 1.05 | 1.11 | 1.22 | 1.31 |
| CoverSpec without coverage | 1.20 | 1.34 | 1.45 | 1.57 | 1.05 | 1.11 | 1.21 | 1.31 |
| best fixed | 1.18 | 1.31 | 1.41 | 1.50 | 1.02 | 1.07 | 1.15 | 1.22 |
| online α | 1.15 | 1.30 | 1.43 | 1.54 | 1.00 | 1.03 | 1.15 | 1.24 |
| SparseSpec default k8/b5 | 0.83 | 0.91 | 1.14 | 1.12 | 0.78 | 0.83 | 0.94 | 0.98 |

**Coverage's gain grows with batch size** (`coverage_vs_batch.csv`): 1.7B code +0.05% at bs16, +0.3% at 32, +1.7%
at 64, +2.8% at 128; 1.7B math +0.1 / -0.3 / +2.0 / +0.8%; 8B math/code +0.2-1.5% up to bs64, mixed at 128. At
larger batches the policy picks small budgets more often (1.7B code: 0.2% of cycles at bs16, 41% at bs128).
CoverSpec's lead over the best fixed config also grows: +1% at bs16 to +6% at bs128 (1.7B), +4% to +7% (8B).

![coverage vs batch](../figures/batch_regime/fig_coverage_vs_batch.png)

### 4.5 Which budget is best?
Best fixed config per workload at each budget, 1.7B (`budget_curve_geomean.csv`):

| budget | 1% | 2% | 5% | 10% | **20%** | 30% |
|---|---|---|---|---|---|---|
| bs16 | 0.92 | 0.96 | 0.91 | 1.03 | **1.14** | 1.13 |
| bs128 | 1.25 | 1.23 | 1.17 | 1.30 | **1.42** | 1.41 |

On 1.7B, 20% beats 10% at every batch size; CoverSpec's 2/5/10% menu leaves this out. On 8B the curve is flat
(0.83-0.94 at bs16) and peaks at 5% for bs64-128.

![best budget](../figures/batch_regime/fig_best_budget.png)

### 4.6 Is adaptive b bad in theory, or just overhead?
Both, at batch 16. In theory the gain is small because KV reads are a small part of a draft step at this batch size
(4.3), and adapting b alone, even per request in hindsight, gains at most 9% on 1.7B and nothing on 8B (4.1). In practice each b switch costs a
PillarAttn re-selection (3). The gain should grow with batch size and context length (4.4), so adaptive b is a
large-batch / long-context feature, not a batch-16 one.

## 5. Simulated results (stages 1-4)
Seed 0, batch 16, held-out test prompts, equal work per policy. These numbers came before live mode existed.

### 5.1 Headline

| policy | 1.7B chat | 1.7B code | 1.7B math | **1.7B geomean** | 8B chat | 8B code | 8B math | **8B geomean** |
|---|---|---|---|---|---|---|---|---|
| oracle (upper bound) | 1.00 | 1.65 | 1.63 | **1.39** | 1.00 | 1.24 | 1.21 | **1.14** |
| **CoverSpec** | 1.00 | 1.24 | 1.25 | **1.16** | 1.00 | 1.06 | 1.07 | **1.05** |
| best fixed (selected on dev) | 0.57 | 1.15 | 1.11 | 0.90 | 0.69 | 1.01 | 1.03 | 0.89 |
| SparseSpec default (k = 8, b = 5%) | 0.46 | 1.04 | 1.07 | 0.80 | 0.60 | 0.86 | 0.89 | 0.77 |

- Math pools `test` and `test_unseen` (AIME 2026). AIME 2026 alone: CoverSpec 1.34x (1.7B) / 1.11x (8B), best fixed
  1.17x / 1.05x.
- The section 4 numbers differ slightly (e.g. 1.7B CoverSpec 1.19 vs 1.16) because they use the extra-budget runs
  and a different batch set.

### 5.2 Ablations: where the gain comes from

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
2. **Adapting k** does nearly all the rest.
3. **The learned predictor** beats the online-α rule by ~6-14% on code/math.
4. **Coverage adds ~0.1%** at batch 16; the signal comes from acceptance history and the hidden state.

### 5.3 How the simulator works
Anne's replay simulator (`sim/`, details in [`sim/README.md`](../sim/README.md)):
1. Every test prompt was run for real under all 9 fixed (k, b) configs plus vanilla, logging acceptance every cycle.
2. Each simulated cycle, the policy picks (k, b); the simulator looks up what that config accepted on the same prompt
   at the same context length.
3. Time per cycle comes from a timing model fitted to the measured cycle times
   (`base + c_verify · context + c_draft · k · budget + c_batch · batch`; fit error 2-5%).
4. Every policy generates the same number of tokens per prompt (equal work), so repetition loops don't skew it.

Replaying each fixed config reproduces its measured throughput within ~1-4%.

**Limitations:** no predictor or switching cost; assumes the policy's text matches the logged text; timing model
fitted on test-run timings (hardware only, no labels). Section 2.7 shows the resulting gap to live.

### 5.4 Figures

| figure | Qwen3-1.7B | Qwen3-8B |
|---|---|---|
| Speedup per policy and workload | [PNG](../figures/sim/fig_main_Qwen3-1.7B.png) | [PNG](../figures/sim/fig_main_Qwen3-8B.png) |
| Ablations | [PNG](../figures/sim/fig_ablations_Qwen3-1.7B.png) | [PNG](../figures/sim/fig_ablations_Qwen3-8B.png) |
| Fraction of the oracle's gain captured | [PNG](../figures/sim/fig_fraction_of_oracle_Qwen3-1.7B.png) | [PNG](../figures/sim/fig_fraction_of_oracle_Qwen3-8B.png) |
| Measured speedup, all 9 fixed (k, b) | [PNG](../figures/sim/fig_heatmap_Qwen3-1.7B.png) | [PNG](../figures/sim/fig_heatmap_Qwen3-8B.png) |
| Predictor calibration on dev | [PNG](../predictors/Qwen3-1.7B/calibration.png) | [PNG](../predictors/Qwen3-8B/calibration.png) |
| Granularity (section 4.1) | [PNG](../figures/granularity/fig_granularity_Qwen3-1.7B.png) | [PNG](../figures/granularity/fig_granularity_Qwen3-8B.png) |
| Batch-size sweep (section 4.4) | [PNG](../figures/batch_regime/fig_batch_speedup_Qwen3-1.7B.png) | [PNG](../figures/batch_regime/fig_batch_speedup_Qwen3-8B.png) |

Also: [simulator check](../figures/sim/fig_predicted_vs_measured.png),
[acceptance autocorrelation](../figures/acceptance_structure/fig_acceptance_autocorr.png). Tables:
[`per_run.csv`](../figures/sim/per_run.csv), [`summary.csv`](../figures/sim/summary.csv),
[`geomean.csv`](../figures/sim/geomean.csv), [`usage.csv`](../figures/sim/usage.csv).

## 6. Data and held-out evaluation

| split | prompts (chat / code / math) | sources | used for |
|---|---|---|---|
| train | 100 / 100 / 150 | ShareGPT; LiveCodeBench before Qwen3's cutoff; MATH L5 + OlympiadBench | predictor training (3.8M cycles for 1.7B) |
| dev | 30 / 30 / 50 | same sources, different prompts | checkpoint selection, fixed-config selection, rule tuning |
| test | 100 / 100 / 160 | ShareGPT; LiveCodeBench **after** the cutoff; OlympiadBench + AIME 2024 | all reported numbers |
| test_unseen | - / - / 30 | AIME 2026 | held-out check |

Prompts are deduplicated across splits (`analysis/make_data.py`). Train/dev logs: 9 fixed configs each. Nothing
reported was tuned on test, except the "best in hindsight" columns, which are labelled as such.

## 7. Flags for the team
1. **Coverage, the paper's central claim, adds ~nothing at batch 16** (simulated; there is no live no-coverage run yet). It starts to help at
   batch 64-128 (+1-3%), where the KV budget matters. Decide: reframe as a large-batch result (needs a bigger
   GPU or KV offloading to run live), find a stronger coverage signal, or report it as a negative ablation.
2. **A simple dev-tuned rule** (fixed config + speculation off below a context threshold) gets 1.18x vs CoverSpec's
   1.19x in simulation. The paper should include it as a baseline and say what CoverSpec adds.
3. **Live mode still has ~9% overhead on speculation-off steps** (fix (b), PillarAttn planning) and pays a
   re-selection cost per b switch that the policy ignores (fix (g)). Both are Maureen's call;
   [LIVE_OVERHEAD.md](LIVE_OVERHEAD.md).
4. **Extend the budget menu to 20%** on 1.7B: it beats 10% at every batch size.
5. **Noise:** single runs swing ~15% from repetition loops. Report seed means (3 seeds now), never the best seed.
6. **SparseSpec drops some attention-score rows** (stock behavior): the score kernel uses a 32-row tile whenever
   (GQA group x (k+1)) <= 48, dropping rows 33-48 at 8B k=8 (SparseSpec's default), 1.7B k=16 and 8B k=16. Affects
   PillarAttn's selection and our coverage. One-line fix in `serve/attention/backend.py`; the affected configs would
   need rerunning. Live v2 avoids k=16, but 8B k=8 is still affected.
7. **The 8B model gains little from speculation** on these tasks under any method. Consider a larger model or a
   setting where speculation pays more.

8. **Every real run used batch 16; the SparseSpec paper used batch 256** (H100, continuous batching, CPU KV
   offloading; arXiv 2512.01278 §5.1; it has no batch-size sweep). Its argument is that at large batch and long
   context the KV cache dominates each step. At batch 16 it doesn't (section 4.3), which is the regime where
   sparse drafting, coverage and adaptive b help least, and likely why SparseSpec's default gets only 0.55-1.12x
   here vs up to 2.13x in the paper.

## 8. Next steps
In priority order (also in the README).
1. **Live runs at larger batches:** 1.7B at batch 32 and 64 (128 if it fits) on A100-80GB; CoverSpec v2, vanilla,
   dev-selected fixed and SparseSpec's default, 3 seeds; outputs capped at 4K tokens so the KV fits and loops cost
   less. Refit the timing model with `results_cost/` included. Tests the paper's main claim where section 4.4 says
   it should show (coverage +1.7-2.8% at batch 64-128).
2. **Seeds 1-2 for the ablations** (k only, online α), since single-seed differences are within noise.
3. **Fix (b)** in the engine, then rerun v2 at 3 seeds.
4. **20% budget** in the live menu for 1.7B.
5. **Calibrated oracle** (cheap, CPU): refit the simulator's timing on same-night runs, add v2's measured per-cycle
   live overhead, check it reproduces live CoverSpec, then report the per-cycle k and b oracle as "simulated,
   calibrated to live timing". The best fixed config in hindsight is the measured ceiling.
6. **Later:** batch 256 with CPU KV offloading (untested with lockstep); long-context workloads for adaptive b.

## 9. Reproducing, code changes, where things live
- **Live table:** `python analysis/live_table.py` -> `figures/live/live_table.csv` (+ markdown on stdout).
- **Live jobs:** `jobs/live/` (v1, controls, seeds), `jobs/live_v2/` (v2 runs, cost refit, A/B test). Watchdog:
  `jobs/watchdog_tonight.sh`.
- **Regime analysis:** `sbatch jobs/regime/analysis.sbatch` -> `figures/{granularity,crossover,batch_regime,acceptance_structure}/`.
- **Simulator figures:** `python -m sim.run_all` (see `sim/README.md`).
- **Code changes by the runner:**
  - `sim/experiments.py`: batch ids restart per split, so AIME 2026 batches overwrote math test batches in
    `summary.csv`, `geomean.csv` and the bar charts. Now keyed by (split, seed, batch); effect <= 0.01.
    `sim/figures.py` also writes PNGs.
  - `engine/`: `--live_v2` (fixes (a) and (c), `engine/spec_engine.py`), W&B logging for live runs, plus the earlier
    uv install, SparseSpec EOS fix, float32 coverage, A6000 and NFS kernel fixes
    ([`jobs/OVERNIGHT_NOTES.md`](../jobs/OVERNIGHT_NOTES.md)).
- **Committed:** per-run `summary.json` + `run_meta.json` for `results*/`, `cost/`, `cost_v2/`, all `figures/`,
  `predictors/`, checker reports. **Only on `/data/cl/u/mjwei/tinyml`:** per-position logs (`positions.parquet`),
  hidden states, `processed/labels/`.
- **W&B:** <https://forge.coreweave.com/wandb/michelle-wei899-massachusetts-institute-of-technology/coverspec>
  (one run per engine run; ask Michelle for access).
