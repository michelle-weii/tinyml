# CoverSpec: detailed results log

The team's running results notes, kept as written during the project. For an overview, installation and how to reproduce, see the [main README](../README.md).

Adaptive draft length k and KV budget b for SparseSpec, chosen per cycle by a small learned predictor
that can use attention coverage. Evaluated live on GPU (the engine switches k and b every cycle) and in a
replay simulator built from logged runs (simulated numbers leave out predictor and switching costs).

**Start with the A6000 results right below:** they are the current results. Everything under [Older notes](#older-notes-may-be-out-of-date)
is kept for reference only. **W&B:** <https://forge.coreweave.com/wandb/michelle-wei899-massachusetts-institute-of-technology/coverspec>

**Newest (Dec 12):** [extra experiments for the report](#extra-experiments-for-the-report-dec-12): rule thresholds across GPUs, a batch-squared
timing term, and two simulation analyses.

**Figures:** every figure is a PNG and PDF in `figures/`, next to the CSV it was drawn from.

## A6000 results (Qwen3-1.7B, batch 16): use these for the poster
Everything in this section was trained, tuned and measured on A6000 GPUs. These are real GPU runs with every cost counted, not
simulations. Don't mix them with A100 numbers: vanilla is about 2x faster there, so speedups are smaller. A100 runs are in
[their own section](#a100-results-qwen3-17b-batch-16-to-128-separate-from-the-a6000-ones).

**Short version:** CoverSpec decodes **1.15x** faster than vanilla on average and up to **1.38x** on AIME 2026. The best fixed (k, b)
gets 1.08x. The speedup comes from speculating when the batch holds a lot of context. CoverSpec's edge over a fixed config comes
mostly from not speculating when it holds little.

**Setup:** outputs capped at 16K tokens, temperature 0.65. Test prompts: 160 math, 30 AIME 2026, 100 code, 100 chat, none used to
train the predictor or pick the fixed config. The predictor was trained on 350 other prompts, each run with 9 fixed (k, b) configs.

**How CoverSpec chooses:** the predictor estimates how many drafted tokens will be accepted for each (k, b). A timing formula measured
on the same GPU type estimates how long each step would take. CoverSpec picks the (k, b) with the most expected tokens per ms, and
k = 0 (speculation off) is one of the options. The A6000 timing formula was fitted to step times from vanilla and fixed-config runs on
the test prompts. It uses only how long steps take, not which tokens were accepted.

### What to highlight on the poster
1. **Speculation wins at long context and loses at short context.** The switch happens at around 32K tokens held by the whole batch.
   Figure: [fig_why_speedup](../figures/a6000/fig_why_speedup.png).
2. **CoverSpec gets the wins and avoids most of the losses:** 1.15x over vanilla on average, against 1.08x for the best fixed (k, b),
   and up to 1.38x on AIME 2026. Figure: [fig_methods](../figures/a6000/fig_methods.png).
3. **The part that matters is being able to turn speculation off.** On chat (like-for-like), the two methods that can't turn it off
   lose about 15% (b only 0.85x, best fixed 0.83x). Every method that can is at 0.96-1.04x.
4. **A one-line rule does as well as the learned predictor** (1.18x vs 1.15x, a tie given the noise). CoverSpec learned nearly the
   same on/off point by itself. Coverage and adapting b on top of k add at most a few percent, which we can't tell from noise.

**Poster panels sized for one column:** [poster_table](../figures/a6000/poster_table.png) and [poster_why](../figures/a6000/poster_why.png) (PNG and
PDF). Both use the like-for-like numbers (CoverSpec 1.16x, best fixed 1.07x, simple rule 1.19x, AIME 2026 1.41x), so the poster text
should too. The table below and the list above use the directly measured numbers (1.15x, 1.08x, 1.18x, 1.38x). Don't mix the two sets.

### Speedup over vanilla
<!-- TABLE: figures/a6000/table.md, from: python analysis/gpu_results.py a6000 -->
| method | math | AIME 2026 | code | chat | average¹ | average, like-for-like² |
|---|---|---|---|---|---|---|
| CoverSpec | 1.13x (1.07-1.25) | 1.38x (1.30-1.46) | 1.33x (1.22-1.38) | 1.01x (0.95-1.10) | 1.15x | **1.16x** |
| CoverSpec, no coverage | 1.17x (1.13-1.26) | 1.34x (1.16-1.50) | 1.23x (1.12-1.30) | 0.97x (0.96-0.98) | 1.12x | **1.13x** |
| CoverSpec, k only | 1.23x (1.08-1.38) | 1.36x (1.29-1.48) | 1.25x (1.23-1.27) | 0.96x (0.95-0.97) | 1.14x | **1.15x** |
| CoverSpec, b only | 1.21x (1.15-1.30) | 1.31x (1.25-1.36) | 1.29x (1.23-1.40) | 1.24x† (0.66-2.21) | 1.25x† | **1.11x** |
| Simple rule | 1.22x (1.10-1.28) | 1.39x (1.31-1.53) | 1.35x (1.15-1.45) | 1.00x (0.93-1.11) | 1.18x | **1.19x** |
| Online α | 1.14x (1.06-1.19) | 1.23x (1.14-1.30) | 1.17x (1.07-1.22) | 1.04x (0.92-1.10) | 1.11x | **1.13x** |
| Best fixed (k, b) on dev | 1.14x (1.07-1.18) | 1.32x (1.16-1.48) | 1.26x (1.26-1.26) | 0.88x (0.56-1.23) | 1.08x | **1.07x** |

Qwen3-1.7B on A6000, batch 16, 16K output cap. Mean speedup over vanilla at the same seed (range over 3 seeds). Vanilla tok/s: math 489, AIME 2026 471, code 433, chat 307.

¹ Geometric mean of math, code and chat.

² The same average with the luck of answer length removed: vanilla's time for exactly the tokens each run produced, divided by the run's time.

†CoverSpec, b only on chat: one seed wrote answers of very different length from vanilla's. Like-for-like it is **0.85x**, so don't quote 1.24x or the CoverSpec, b only average.
<!-- END TABLE -->

| method | what it is |
|---|---|
| **CoverSpec** | a small predictor picks k (0, 4 or 8; 0 = speculation off) for the batch and b (2, 5 or 10%) per request as it decodes |
| no coverage | the same, but the predictor doesn't see attention coverage |
| k only | the same, but b is always 10% |
| b only | k fixed at the best fixed config's k, speculation always on, only b adapts. Compare with the best fixed config |
| Simple rule | k=4, b=10%, with speculation off until the batch holds 32K tokens of context in total (16K for chat); tuned on dev prompts |
| Online α | no trained predictor: uses each request's recent acceptance rate |
| Best fixed (k, b) on dev | one setting per workload, chosen on dev prompts: math and AIME k=8 b=10%, code k=4 b=5%, chat k=4 b=10% |

![speedup by method](../figures/a6000/fig_methods.png)

### What causes the speedup
For every step of the real runs, we compared its time with what vanilla would have needed for the same tokens, and grouped steps by
how much context the whole batch held at that moment.

![speedup vs batch context](../figures/a6000/fig_why_speedup.png)

**1. Long context is where the time is saved.** Vanilla rereads the whole context for every token. Speculation does that once per
step and gets several tokens (about 4-5 at k=4). Above 128K tokens of batch context, both methods run about 1.4-1.6x faster than
vanilla. On math, code and AIME 2026, over 90% of vanilla's time is spent above 32K, so nearly all the speedup comes from there.

**2. At short context, speculation costs more than it saves.** Below 16K tokens, the fixed config runs at only 0.65-0.82x of vanilla's
speed. CoverSpec turns speculation off for 92-100% of those steps and gets 0.84-1.04x.

**3. How much turning it off matters depends on the workload.** Time saved, as % of vanilla's time:

| | math | AIME 2026 | code | chat |
|---|---|---|---|---|
| fixed config, below 32K context | -3.0% | -1.9% | -1.2% | **-22.4%** |
| CoverSpec, below 32K context | -1.3% | 0.0% | +0.3% | **+0.3%** |
| fixed config, above 32K context | +16.9% | +27.2% | +23.0% | never gets there |
| CoverSpec, above 32K context | +13.6% | +28.8% | +25.0% | never gets there |

- **Chat** answers are short, so the whole run is in the losing region. Turning speculation off is the entire benefit: it avoids a 22%
  loss. This is most of CoverSpec's lead over the fixed config in the average.
- **Math, code and AIME 2026** outputs are long, so the short-context part is under 10% of the time. Turning speculation off there
  adds only about 1.5-2 points. The rest of the speedup is ordinary speculation, which a fixed config also gets.

**4. The same thing shows up by output length.** Scoring the same runs as if outputs had stopped early, CoverSpec's lead is largest for
short outputs. At 2K tokens the fixed config is at 0.70-0.84x and CoverSpec at 0.85-1.03x.

![speedup vs output length](../figures/a6000/fig_output_length.png)

| what CoverSpec chose | math | AIME 2026 | code | chat |
|---|---|---|---|---|
| steps with speculation off | 42% | 44% | 45% | 91% |
| steps with k=4 | 29% | 20% | 31% | 9% |
| steps with k=8 | 29% | 35% | 23% | 0% |

A step with speculation off gives 1 token per request, so on math, code and AIME 2026 those 42-45% of steps produce only about 15% of
the tokens.

### What we can and can't claim
- **Can:** CoverSpec beats the best fixed config on average (1.15x vs 1.08x over math, code and chat), mostly because of chat. On math
  they tie.
- **Can:** speculation helps more as context grows, and should be off when there is little of it.
- **Can't: that coverage helps.** It looks slightly better on code, chat and AIME 2026 and worse on math; the gaps are within the spread between seeds.
- **Can't: that adapting b helps.** On top of adapting k it adds +1% (standard error 2%). On its own (b only vs the best fixed
  config, same k) it adds +3% (standard error 3%), like-for-like.
- **Can't: that CoverSpec beats the simple rule.** The rule averages 1.18x, slightly ahead but within the noise. It also turns
  speculation on and off by context, which is most of what matters.

Seeds often differ by 10-20% for the same method, so treat gaps of a few percent as ties. About 35% of math, 50% of code and 60% of
AIME 2026 requests are cut off at the 16K cap, and those long outputs drive much of the gain.

**Files:** figures (PNG and PDF) and per-run numbers in [figures/a6000/](../figures/a6000/). Scripts:
[analysis/gpu_results.py](../analysis/gpu_results.py) (table, first and last figure), [analysis/why_speedup.py](../analysis/why_speedup.py)
(cause of the speedup and the [like-for-like table per workload](../figures/a6000/table_like_for_like.md)), [analysis/check_gpu_separation.py](../analysis/check_gpu_separation.py) (no run mixes GPUs). Don't use
`figures/poster/fig_live_headline` for A6000-only results: it shows 1.7B (A6000) next to 8B (A100).

## A100 results (Qwen3-1.7B, batch 16 to 128): separate from the A6000 ones
Everything here was trained, tuned and measured on A100s: its own training logs, predictor, timing model and baselines. Don't average
or compare these with the A6000 numbers above. Vanilla is about 2x faster on this GPU, so there is less to gain.

**Short version:** at batch 16 CoverSpec is **1.00x** vanilla on average (math 1.05x, AIME 2026 1.14x, code 1.07x, chat 0.89x). The best
fixed (k, b) is at 0.90x and the simple rule at 1.07x. Speculation helps most at batch 32: about 1.2x on math and code.

### Batch 16, speedup over vanilla (like-for-like, 3 seeds)
| method | math | AIME 2026 | code | chat | average* |
|---|---|---|---|---|---|
| CoverSpec | 1.05x (1.01-1.07) | 1.14x (1.13-1.16) | 1.07x (1.02-1.12) | 0.89x (0.84-0.93) | **1.00x** |
| CoverSpec, no coverage | 1.04x (1.02-1.06) | 1.17x (1.15-1.18) | 1.12x (1.09-1.16) | 0.90x (0.85-0.95) | **1.02x** |
| CoverSpec, k only | 1.05x (1.00-1.08) | 1.08x (1.05-1.13) | 1.04x (1.00-1.08) | 0.89x (0.83-0.92) | **0.99x** |
| CoverSpec, b only | 1.03x (0.99-1.05) | 1.05x (1.04-1.06) | 1.04x (1.01-1.06) | 0.69x (0.62-0.74) | **0.90x** |
| Simple rule | 1.07x (1.05-1.11) | 1.17x (1.16-1.18) | 1.13x (1.06-1.17) | 1.00x (1.00-1.00) | **1.07x** |
| Online α | 0.92x (0.91-0.93) | 1.03x (0.99-1.06) | 1.04x (0.99-1.09) | 0.90x (0.85-0.93) | **0.95x** |
| Best fixed (k, b) on dev | 1.04x (1.02-1.07) | 1.10x (1.06-1.13) | 1.02x (1.00-1.04) | 0.69x (0.66-0.73) | **0.90x** |

Like-for-like: vanilla's time for exactly the tokens each run produced, divided by the run's own time. Mean (range) over 3 seeds.
*Geometric mean of math, code and chat. On chat the tuned rule is "never speculate", so it is the vanilla run.

![speedup vs batch context, A100](../figures/a100/fig_why_speedup.png)

### Batch size: average speedup over vanilla
Geometric mean of math and code, then mean (range) over 3 seeds. Like-for-like, as in the batch-16 table: vanilla's time for the same
tokens divided by the run's time. Raw tokens/s ratios are 1-3 points lower (`raw_speedup` in the CSV) and show the same trend.

| batch | max output tokens | CoverSpec | no coverage | k only | simple rule | best fixed |
|---|---|---|---|---|---|---|
| 16 | 16K | 1.06x (1.05-1.06) | 1.08x (1.07-1.09) | 1.05x (1.00-1.08) | 1.10x (1.08-1.11) | 1.03x (1.03-1.03) |
| 32 | 16K | 1.22x (1.21-1.23) | 1.27x (1.24-1.32) | 1.21x (1.19-1.23) | 1.26x (1.21-1.31) | 1.23x (1.22-1.25) |
| 64 | 8K | 1.11x (1.10-1.11) | 1.19x (1.14-1.21) | 1.12x (1.10-1.14) | 1.19x (1.18-1.20) | 1.14x (1.10-1.16) |
| 128 | 3K | 0.87x (0.86-0.89) | 0.93x (0.91-0.96) | 0.89x (0.85-0.93) | 0.98x (0.96-1.01) | 0.95x (0.95-0.96) |

The same, split into math / code (mean of 3 seeds):

| batch | max output tokens | CoverSpec | no coverage | k only | simple rule | best fixed |
|---|---|---|---|---|---|---|
| 16 | 16K | 1.05 / 1.07 | 1.04 / 1.12 | 1.05 / 1.04 | 1.07 / 1.13 | 1.04 / 1.02 |
| 32 | 16K | 1.25 / 1.19 | 1.28 / 1.25 | 1.25 / 1.17 | 1.29 / 1.24 | 1.25 / 1.21 |
| 64 | 8K | 1.11 / 1.11 | 1.18 / 1.19 | 1.13 / 1.11 | 1.20 / 1.18 | 1.18 / 1.10 |
| 128 | 3K | 0.87 / 0.88 | 0.91 / 0.94 | 0.90 / 0.89 | 0.96 / 1.01 | 0.99 / 0.91 |

**Why gains peak at 32.** Drafting saves cache reads, which grow with context, but costs extra compute for every request in the batch.
From 16 to 32, requests are equally long (7.4K tokens of context on average) and the batch holds about twice the context, so there is more
to save. Batch 64 and 128 needed lower output caps to fit in memory, so requests average only 4.2K and 1.8K tokens: gains shrink at 64,
and at 128 every method is slower than vanilla on average. Batch size and output length change together there, so this is not a clean batch-size effect.
Chat is in the CSV too, but its measured speedups are distorted by answer length (best fixed
on chat at batch 16 is 1.14x measured, 0.69x like-for-like), so don't plot chat from the batch-size file.

### What we can say
- Going from batch 16 to 32 at the same output cap raises the speedup for every method on math and code: more total context means
  more KV reads to save.
- The simple rule is ahead of or tied with CoverSpec at every batch size. Coverage doesn't help: "no coverage" is equal or better in
  most cells, and computing coverage costs time that grows with the batch.
- On chat, CoverSpec turns speculation off and still loses about 11%: that is the overhead of the live engine.

### Data for plots
| file | one row per | use it for |
|---|---|---|
| [figures/a100/batch_sizes_avg.csv](../figures/a100/batch_sizes_avg.csv) | batch size, method | average speedup vs batch size, with min and max over seeds |
| [figures/a100/batch_context.csv](../figures/a100/batch_context.csv) | batch size | average context per request and per batch, from [analysis/a100_batch_context.py](../analysis/a100_batch_context.py) |
| [figures/a100/batch_sizes.csv](../figures/a100/batch_sizes.csv) | batch size, workload, seed, method | speedup vs batch size (math and code): `adjusted` is like-for-like, `speedup` is raw |
| [figures/a100/why_speedup.csv](../figures/a100/why_speedup.csv) | workload, seed, method, context bin, speculating or not | batch 16: like-for-like speedup = sum of `vanilla_ms` / sum of `ms` |
| [figures/a100/table_like_for_like.md](../figures/a100/table_like_for_like.md) | method | the batch-16 table above |
| [figures/a6000/runs.csv](../figures/a6000/runs.csv), [figures/a6000/why_speedup.csv](../figures/a6000/why_speedup.csv) | same layouts | the A6000 results |

`speedup` is tokens/s divided by vanilla's at the same seed, batch size and GPU, except in `batch_sizes_avg.csv`, where it is like-for-like. Scripts:
[analysis/a100_batch_sizes.py](../analysis/a100_batch_sizes.py), [analysis/a100_batch_table.py](../analysis/a100_batch_table.py), [analysis/why_speedup.py](../analysis/why_speedup.py) (`a100`).
Per-run summaries: `a100/results*/` (batch 16: `results`, `results_live`, `results_control`; larger: `results_bs32`, `results_bs64`, `results_bs128`).

## Extra experiments for the report (Dec 12)
24 live GPU runs (Qwen3-1.7B, seeds 0-2) and two simulation analyses. Speedups are like-for-like, as in the A100 tables above.

**Short version:**
- **The simple rule doesn't need a precise threshold on code.** With the other GPU's threshold it runs as fast, within noise.
- **A batch-squared timing term doesn't fix CoverSpec at batch 128** (0.87x before, 0.88x after).
- **At batch 128, more than half of the lost time is in steps where speculation is off**, which a better timing model can't fix.
- **In simulation, little of the oracle's gain is predictable,** and adapting b on top of k adds at most about 3% at real KV costs.

### 1. Does the simple rule need a threshold tuned for each GPU?
The rule turns speculation on once the batch holds enough context. We ran each GPU with the threshold tuned on the other one, wherever the two differ. Batch 16.

| GPU | workload | own threshold | other GPU's threshold | CoverSpec |
|---|---|---|---|---|
| A6000 | code | 32K: 1.36x (1.16-1.47) | **64K: 1.39x (1.25-1.46)** | 1.34x (1.24-1.40) |
| A6000 | chat | 16K: 1.00x (0.93-1.11) | never: 1.00x (vanilla) | 1.01x (0.95-1.10) |
| A100 | code | 64K: 1.13x (1.06-1.17) | 32K: 1.11x (1.06-1.19) | 1.07x (1.02-1.12) |
| A100 | chat | never: 1.00x (vanilla) | **16K: 0.92x (0.80-1.04)** | 0.89x (0.84-0.93) |

Mean (range) over 3 seeds; **bold** = new runs. Math uses 32K on both GPUs, so there is nothing to swap.

- **Code:** 32K and 64K tie on both GPUs, even though 64K speculates on about 27% of steps and 32K on about 54%.
- **Chat:** with the 16K threshold, the A100 speculates on under 1% of steps. The 0.92x therefore isn't a cost of speculating at the wrong
  time. It is noise between seeds plus, probably, the overhead of the live engine. "Never" is the safer choice there.

### 2. Does a batch-squared timing term fix CoverSpec at large batches?
**Why we tried it:** CoverSpec falls to 0.87x at batch 128 on the A100. Its timing model is linear in batch size. If steps really got
more expensive faster than that, CoverSpec would think speculation is cheaper than it is and use it too often. We refit the model on the
same timing runs with a batch-size-squared term, then reran CoverSpec with nothing else changed.

| batch | workload | linear timing model | with squared term | steps speculating, linear | steps speculating, squared |
|---|---|---|---|---|---|
| 16 | math | 1.05x (1.01-1.07) | 1.00x (0.96-1.07) | 43% | 41% |
| 16 | code | 1.07x (1.03-1.12) | 1.09x (1.02-1.15) | 37% | 37% |
| 64 | math | 1.11x (1.09-1.13) | 1.12x (1.11-1.15) | 40% | 36% |
| 64 | code | 1.11x (1.10-1.13) | 1.13x (1.11-1.14) | 42% | 38% |
| 128 | math | 0.87x (0.84-0.91) | 0.87x (0.84-0.90) | 14% | 11% |
| 128 | code | 0.88x (0.88-0.88) | 0.89x (0.87-0.91) | 23% | 20% |

Averaged over math and code and paired by seed, the change is -1.6% at batch 16 (-6.7 to +3.2), +1.6% at 64 (-0.5 to +4.4) and +1.2% at
128 (+0.4 to +1.7). These are ties at batch 16 and 64. At 128 all three seeds improve slightly, but CoverSpec is still well below vanilla.

**The squared term came out negative** for every k. In the timing runs, step time grows slightly *slower* than linearly with batch size,
the opposite of what we expected. The new model also predicts the live batch-128 runs no better:

| batch 128, predicted vs real step time | k=0 | k=4 | k=8 |
|---|---|---|---|
| linear | -10.2% | -7.6% | -4.2% |
| with squared term | -10.3% | -8.3% | -4.7% |

Negative = the model predicts steps are faster than they are. Averaged over all live A100 batch-128 runs.

**Where the time goes at batch 128** (linear model; time lost against vanilla, as % of vanilla's time):

| | math | code |
|---|---|---|
| steps with speculation off | 9.4% lost (0.82x vanilla's speed) | 7.8% lost (0.80x) |
| steps with speculation on | 5.8% lost (0.91x) | 6.3% lost (0.92x) |

Both kinds of step lose time. With speculation off, CoverSpec does the same decoding as vanilla, so that loss is overhead, probably from the predictor,
coverage and engine bookkeeping. Even perfect on/off choices would leave CoverSpec below vanilla here until that overhead is reduced.

### 3. How much of the oracle's gain is predictable? (simulated)
The oracle picks the best (k, b) knowing how many tokens each step will accept. Here it sees only the acceptance of *nearby* steps of the
same request, not the step it is choosing for.

| speedup over vanilla, batch 16 | 1.7B | 8B |
|---|---|---|
| full oracle (knows this step) | 1.43x | 1.14x |
| best with nearby steps only | 1.23x (±2 steps) | 1.06x (±4 steps) |
| CoverSpec | 1.19x | 1.04x |

Without knowing the current step, the oracle keeps only about half of its gain. The rest is step-to-step luck that a request's
own acceptance history can't predict. CoverSpec is within 2-4 points of what is left, so a predictor built on that history has little
room to improve.

![oracle headroom](../figures/headroom/fig_headroom.png)

### 4. When does adapting b pay off? (simulated)
Gain from adapting b and k together over adapting k alone at the best fixed b:

| batch | 16 | 32 | 64 | 128 |
|---|---|---|---|---|
| 1.7B: KV reads, share of a draft step | 14% | 24% | 36% | 50% |
| 1.7B: CoverSpec | +0.1% | +1.3% | +2.4% | +2.6% |
| 8B: KV reads, share of a draft step | 5% | 11% | 18% | 30% |
| 8B: CoverSpec | +0.4% | +0.4% | +2.7% | +2.1% |

The gain grows as KV reads take up more of each step but stays under 3%, less than the noise between live seeds. With KV cost artificially raised 8x
at batch 16, CoverSpec's adaptive b loses 4.8% on 1.7B.

![when adapting b pays off](../figures/kb_regime/fig_kb_regime.png)

### Files
| what | where |
|---|---|
| like-for-like tables and per-seed numbers | [figures/report_extras/](../figures/report_extras/), from [analysis/report_like_for_like.py](../analysis/report_like_for_like.py) (needs the step logs on the cluster) |
| raw tokens/s tables | `rule_transfer.md` and `costsq.md` in the same folder, from [analysis/report_extras.py](../analysis/report_extras.py) (summaries only) |
| timing-model error by batch size | [cost_by_batch.csv](../a100/figures/cost_by_batch.csv) (linear), [cost_by_batch_sq.csv](../a100/figures/cost_by_batch_sq.csv) (squared) |
| refit timing model | [cost_a100/Qwen3-1.7B_sq.json](../cost_a100/Qwen3-1.7B_sq.json) |
| simulation analyses | [figures/headroom/](../figures/headroom/), [figures/kb_regime/](../figures/kb_regime/) |
| jobs | [jobs/report/](../jobs/report/), [jobs/bigbatch/analysis.sbatch](../jobs/bigbatch/analysis.sbatch) |

---

# Older notes (may be out of date)
Written before the A6000 section above; where they disagree, the section above is right. Here 1.7B means A6000 and 8B means A100.
Older full write-up: [docs/DETAILED_RESULTS.md](../docs/DETAILED_RESULTS.md) (includes 8B). Engine overhead:
[docs/LIVE_OVERHEAD.md](../docs/LIVE_OVERHEAD.md).

## What ran Nov 30 -> Dec 1
188 Slurm jobs, all completed (the watchdog resubmitted preempted jobs). Live runs are real GPU runs where the engine
picks k and b every cycle with every cost counted; they are the numbers to report.

| what | jobs | why | what happened |
|---|---|---|---|
| **Live CoverSpec v1** and ablations: k only, b only, online α (seed 0) | 24 ([jobs/live/](../jobs/live/)) | first test of Maureen's live mode | worked, no crashes, k and b switched every cycle; but speculation-off steps were ~19% slower than vanilla and the policy turned speculation off too often |
| **Seeds 1-2** for live CoverSpec v1 and vanilla | 32 | single runs swing ~15%, mostly from which requests run to the 16K cap | 3 seeds per method; all speedups are now seed-paired means |
| **Same-night fixed baselines**: the dev-selected fixed config at seeds 0-2, plus other fixed configs at seed 0 | 37 | the previous night's fixed runs were ~10% slower (1.7B nodes), so comparing to them was unfair | fair baseline: 1.08x (1.7B) and 0.84x (8B) |
| **Profiling and debug** runs | 3 | find where live mode loses time | overhead was in SparseSpec's speculation-off path (throw-away KV pointers, attention planning), not the predictor |
| **Live v2**: overhead fixes (`--live_v2`) + timing model refit on same-night runs; CoverSpec at 3 seeds, k only and online α at seed 0 | 40 + refit + A/B ([jobs/live_v2/](../jobs/live_v2/)) | fix the problems found above | speculation-off overhead halved (19% -> 9%); CoverSpec 1.15x (1.7B) and 0.93x (8B), beating the fixed baseline |
| **Regime experiments** (Maureen): fixed runs at 1/20/30% budgets, timing runs at batch 32-128, lockstep penalty, CPU analysis | 36 + 6 + 2 + 1 ([jobs/regime/](../jobs/regime/)) | when does adapting k and b pay off? | coverage and adaptive b only start to matter at batch 64-128; 20% budget beats 10%; a simple rule nearly matches CoverSpec |
| **Extras** (Maureen): latency, KV what-if, robustness, simulator figures with the pooling fix | 2 | figures for the paper | in [figures/](../figures/) |

Timeline: seeds, controls and v1 runs from ~02:30; profiling showed the overhead by ~03:30; v2 fixes in at 03:47 and
the timing refit at 04:32; v2 runs finished and the live table was built at ~06:50; the regime analysis finished at
07:34. Overhead details for Maureen: [docs/LIVE_OVERHEAD.md](../docs/LIVE_OVERHEAD.md).

## Summary of findings

**Headline (live, speedup over vanilla, geomean over math, code and chat, 3 seeds each side):**

| | CoverSpec v1 | **CoverSpec v2** | fixed config chosen on dev |
|---|---|---|---|
| Qwen3-1.7B | 1.14x | **1.15x** | 1.08x |
| Qwen3-8B | 0.90x | **0.93x** | 0.84x |

v1 = live mode as first written; v2 = with overhead fixes and a timing model refit on same-night runs
([details](../docs/DETAILED_RESULTS.md#3-live-overhead-v1-vs-v2)). Per-workload table: [section 2.3](../docs/DETAILED_RESULTS.md#23-per-workload-mean-over-3-seeds-range-in-brackets).

1. **Live CoverSpec beats the fair fixed baseline.** v2 wins on 1.7B AIME 2026 (1.38x vs 1.32x), code (1.33x vs
   1.26x) and chat (1.01x vs 0.88x) and on 8B chat (0.78x vs 0.58x); it ties on 1.7B math and 8B math/code and
   loses on 8B AIME 2026 (1.02x vs 1.06x).
2. **The speedup comes from speculating at long context; CoverSpec's edge over a fixed config comes mostly from turning
   speculation off (k = 0) at short context.** That matters most on chat. The policy keeps it off in 41-45% of steps on 1.7B
   math/code, 70-76% on 8B and ~90-100% on chat. [Breakdown](#what-causes-the-speedup).
3. **Adapting k matters; adapting b barely does at batch 16.** Live, k only ties full CoverSpec (v2) or beats it (v1,
   where each b switch costs a PillarAttn re-selection). KV reads are a small part of a draft step until ~54 (1.7B)
   or ~175 (8B) requests of 8K context.
4. **Coverage adds ~nothing at batch 16** (simulated; live A6000 runs are within noise, [table](#speedup-over-vanilla)). In simulation it starts to help at batch 64-128
   (+1-3%), where the budget matters. This is the paper's central claim: needs a decision ([flags](../docs/DETAILED_RESULTS.md#7-flags-for-the-team)).
5. **A simple rule nearly matches CoverSpec in simulation:** a fixed config per workload, with speculation off while
   the batch's total context is below a dev-tuned threshold, gets 1.18x vs CoverSpec's 1.19x (1.7B).
6. **The per-cycle oracle's big gains (1.43x on 1.7B) are mostly hindsight.** 97-99% of acceptance variance is
   within a request and cycle-to-cycle autocorrelation is ~0.03, so there's little predictable structure to adapt to.
7. **The learned predictor vs online α:** ahead on 1.7B code over 3 seeds, tied on math and slightly behind on chat
   ([table](#speedup-over-vanilla)); ahead on 8B by 4-7% at seed 0.
8. **Live overhead:** v2 halves the cost of a speculation-off step (19% -> 9% slower than vanilla); the rest is
   PillarAttn attention planning (not fixed yet). Simulation overstated v1 by 2-15%; v2 closes most of that gap.
9. **The 8B model gains little from speculation** on these tasks with any method (best ~1.05x).
10. **Single runs are noisy** (~15%, mostly from which long outputs run to the 16K cap under lockstep batching), so every number is paired with
    vanilla at the same seed and averaged over 3 seeds. Picking the best seed would report luck.

## Figures
When adapting pays off (simulated): coverage's gain vs batch size, and how fine-grained the choice needs to be.

![coverage vs batch](../figures/batch_regime/fig_coverage_vs_batch.png)
![granularity, Qwen3-1.7B](../figures/granularity/fig_granularity_Qwen3-1.7B.png)

Stage 1-4 simulated speedup per workload (bars simulated, ◆ measured fixed configs):

![main result, Qwen3-1.7B](../figures/sim/fig_main_Qwen3-1.7B.png)
![main result, Qwen3-8B](../figures/sim/fig_main_Qwen3-8B.png)

Ablations (CoverSpec vs no coverage, single α, prompt-only, ...):

![ablations, Qwen3-1.7B](../figures/sim/fig_ablations_Qwen3-1.7B.png)
![ablations, Qwen3-8B](../figures/sim/fig_ablations_Qwen3-8B.png)

More: fixed-config heatmaps ([1.7B](../figures/sim/fig_heatmap_Qwen3-1.7B.png), [8B](../figures/sim/fig_heatmap_Qwen3-8B.png)),
fraction of oracle ([1.7B](../figures/sim/fig_fraction_of_oracle_Qwen3-1.7B.png), [8B](../figures/sim/fig_fraction_of_oracle_Qwen3-8B.png)),
[simulator check](../figures/sim/fig_predicted_vs_measured.png). PDFs and CSVs in [figures/sim/](../figures/sim/).
All figures with descriptions: [docs/DETAILED_RESULTS.md](../docs/DETAILED_RESULTS.md#54-figures).

## Flags for the team
1. **Coverage adds ~nothing at batch 16.** Reframe as a large-batch result, find a stronger signal, or report it as
   a negative ablation. Needs a team decision.
2. **Add the simple dev-tuned rule as a baseline** and say what CoverSpec adds over it.
3. **Engine (Maureen):** ~9% overhead left on speculation-off steps (fix (b)); the policy ignores the cost of
   switching b (fix (g)). See [docs/LIVE_OVERHEAD.md](../docs/LIVE_OVERHEAD.md).
4. **Add a 20% budget** for 1.7B: it beats 10% at every batch size in simulation.
5. **SparseSpec drops some attention-score rows** at 8B k=8 (its own default), 1.7B k=16 and 8B k=16. One-line fix;
   affected configs would need rerunning.

6. **Every real run used batch 16; the SparseSpec paper used batch 256** (H100, continuous batching, CPU KV
   offloading; arXiv 2512.01278 §5.1). At batch 16 the KV cache is a small part of each step, which is the regime
   where sparse drafting, coverage and adaptive b help least. See "What to run next".

Details and next steps: [docs/DETAILED_RESULTS.md](../docs/DETAILED_RESULTS.md#7-flags-for-the-team).

## What to run next
In priority order. None of these need predictor retraining.

1. **Live runs at larger batches** (top priority, ~1 night, ~40-50 GPU jobs). 1.7B at batch 32 and 64 (128 if it
   fits) on the A100-80GB nodes. Run CoverSpec v2, vanilla, the dev-selected fixed config and SparseSpec's default
   (k8/b5), 3 seeds each, with outputs capped at 4K tokens.
   - Why: in simulation coverage gains 1.7-2.8% at batch 64-128 (vs 0.05% at 16), and CoverSpec's lead over the
     best fixed config grows from +1% to +6%. The SparseSpec paper ran at batch 256. This is the test of the
     paper's main claim.
   - The 4K cap keeps batch 64 within GPU memory (1.7B on an A6000 holds ~320K tokens) and cuts repetition-loop
     noise, which gets worse as lockstep batches grow.
   - Setup: add `--batch_size` / `--max_new_tokens` options to [jobs/make_live_jobs.py](../jobs/make_live_jobs.py);
     refit the timing model with the batch 32-128 timing runs in [results_cost/](../results_cost/) included
     (as in [jobs/live_v2/cost_refit.sbatch](../jobs/live_v2/cost_refit.sbatch)). No engine changes.
2. **Seeds 1-2 for the live ablations** (k only and online α, v2; ~16 jobs). Their seed-0 differences are within
   noise.
3. **Engine fix (b)** (Maureen): use vanilla's decode plan on speculation-off steps (~9% overhead left), then rerun
   CoverSpec v2 at 3 seeds. [docs/LIVE_OVERHEAD.md](../docs/LIVE_OVERHEAD.md).
4. **Add a 20% budget** to the live menu for 1.7B (beats 10% at every batch size in simulation).
5. **Calibrated oracle** (CPU only): refit the simulator's timing on same-night runs plus v2's measured live
   overhead, check it reproduces live CoverSpec, then report the per-cycle k and b oracle as "simulated,
   calibrated to live timing".
6. **Later:** batch 256 like the SparseSpec paper (needs CPU KV offloading, untested with our lockstep scheduler);
   longer-context workloads for adaptive b.

## Changes to shared code (runner, 2026-11-30)
- **Simulator (`sim/`):** fixed a pooling bug in `experiments.py`: batch ids restart per split, so AIME 2026
  batches overwrote math test batches in `summary.csv`, `geomean.csv` and the bar charts (effect <= 0.01).
  `figures.py` now also writes a PNG next to each PDF. Figures regenerated with the fix (2026-12-01).
- **Engine (`engine/`):** `--live_v2` overhead fixes (2026-12-01, off by default; [details](../docs/LIVE_OVERHEAD.md)), uv install, SparseSpec EOS fix, float32 coverage, A6000 and NFS kernel fixes,
  W&B logging. List in [jobs/OVERNIGHT_NOTES.md](../jobs/OVERNIGHT_NOTES.md).

## Where everything is

**Docs**
| | |
|---|---|
| [docs/DETAILED_RESULTS.md](../docs/DETAILED_RESULTS.md) | all results, tables, flags, next steps |
| [docs/LIVE_OVERHEAD.md](../docs/LIVE_OVERHEAD.md) | live-mode overhead and timing-model problems, fixes (a)-(g), v1 vs v2 A/B (for Maureen) |
| [jobs/OVERNIGHT_NOTES.md](../jobs/OVERNIGHT_NOTES.md) | engine fixes and the night-1 log |
| [jobs/regime/README.md](../jobs/regime/README.md) | Maureen's regime experiments: what each job and analysis answers |
| [sim/README.md](../sim/README.md) | how the simulator works |

**Figures and tables** (PNG/PDF plus a CSV of the plotted numbers)
| folder | what | made by |
|---|---|---|
| [figures/live/](../figures/live/) | [live_table.csv](../figures/live/live_table.csv) (all live speedups), [live_vs_sim.csv](../figures/live/live_vs_sim.csv), per-cycle demo plots ([math](../figures/live/fig_demo_Qwen3-1.7B_math_live_coverspec_seed0_test.png), [chat](../figures/live/fig_demo_Qwen3-1.7B_chat_live_coverspec_seed0_test.png)) | [analysis/live_table.py](../analysis/live_table.py), [jobs/live/tables.sbatch](../jobs/live/tables.sbatch) |
| [figures/sim/](../figures/sim/) | stage 1-4 simulated results, ablations, heatmaps, [best_fixed.json](../figures/sim/best_fixed.json) (dev-selected fixed configs) | `sim/run_all.py` |
| [figures/granularity/](../figures/granularity/) | best choice per workload / batch / request / cycle; simple rule ([1.7B](../figures/granularity/fig_granularity_Qwen3-1.7B.png), [8B](../figures/granularity/fig_granularity_Qwen3-8B.png)) | `sim/granularity.py` |
| [figures/acceptance_structure/](../figures/acceptance_structure/) | acceptance variance split and autocorrelation ([variance](../figures/acceptance_structure/fig_acceptance_variance.png), [autocorr](../figures/acceptance_structure/fig_acceptance_autocorr.png)) | `sim/acceptance_structure.py` |
| [figures/crossover/](../figures/crossover/) | when KV reads rival weight reads ([plot](../figures/crossover/fig_crossover.png)) | `sim/crossover.py` |
| [figures/batch_regime/](../figures/batch_regime/) | batch 16-128 replay, coverage vs batch, best budget ([1.7B](../figures/batch_regime/fig_batch_speedup_Qwen3-1.7B.png), [8B](../figures/batch_regime/fig_batch_speedup_Qwen3-8B.png), [budget](../figures/batch_regime/fig_best_budget.png)) | `sim/batch_regime.py` |
| [figures/whatif/](../figures/whatif/) | would coverage matter if KV reads cost 2-8x more? ([coverage](../figures/whatif/fig_whatif_coverage.png), [1.7B](../figures/whatif/fig_whatif_speedup_Qwen3-1.7B.png), [8B](../figures/whatif/fig_whatif_speedup_Qwen3-8B.png)) | `sim/whatif_kv.py` |
| [figures/robustness/](../figures/robustness/) | simulated results without capped requests / with other reference runs ([1.7B](../figures/robustness/fig_robustness_Qwen3-1.7B.png), [8B](../figures/robustness/fig_robustness_Qwen3-8B.png)) | `sim/robustness.py` |
| [figures/latency/](../figures/latency/) | per-token latency, mean and p99 ([plot](../figures/latency/fig_latency.png)) | `sim/latency.py` |
| [figures/analysis/](../figures/analysis/) | acceptance by position, coverage vs acceptance, seen vs unseen, speedup by context (PDF) | `analysis/figures.py` |
| [figures/preliminary/](../figures/preliminary/) | early regime answers from summaries only ([README](../figures/preliminary/README.md)) | `sim/preliminary.py` |

**Run results** (committed: `summary.json` + `run_meta.json` per run; per-position logs only on `/data/cl/u/mjwei/tinyml`)
| folder | what |
|---|---|
| [results/](../results/) | fixed-config and vanilla runs (train/dev/test), vanilla seeds 1-2 |
| [results_live/](../results_live/) | live CoverSpec v1 and v2 (3 seeds), k-only, b-only, online α |
| [results_control/](../results_control/) | same-night fixed baselines (dev-selected config at 3 seeds, others at seed 0) |
| [results_grid/](../results_grid/) | fixed runs at 1/20/30% budgets (regime) |
| [results_cost/](../results_cost/) | timing runs at batch 32/64/128 (regime) |
| [cost/](../cost/), [cost_v2/](../cost_v2/) | timing models used by live mode (v1, and v2 refit on same-night runs) |

**Jobs and scripts**
| | |
|---|---|
| [jobs/live/](../jobs/live/) | live v1 runs, seeds ([submit_seeds.sh](../jobs/live/submit_seeds.sh)), same-night controls ([submit_controls.sh](../jobs/live/submit_controls.sh), [submit_fixed_seeds.sh](../jobs/live/submit_fixed_seeds.sh)), [profiling](../jobs/live/profile_live.sbatch), [debug](../jobs/live/debug2_Qwen3-1p7B.sbatch), [v2 test](../jobs/live/test_v2.sbatch) |
| [jobs/live_v2/](../jobs/live_v2/) | 40 v2 runs ([submit.sh](../jobs/live_v2/submit.sh)), [timing refit](../jobs/live_v2/cost_refit.sbatch), [same-GPU A/B](../jobs/live_v2/ab_test.sbatch) |
| [jobs/regime/](../jobs/regime/) | budget-grid, timing and lockstep-penalty runs; [analysis.sbatch](../jobs/regime/analysis.sbatch) |
| [jobs/make_live_jobs.py](../jobs/make_live_jobs.py) | generates `jobs/live/` |
| [jobs/watchdog_tonight.sh](../jobs/watchdog_tonight.sh) | overnight retry loop (resubmits failed jobs) |
| [analysis/live_table.py](../analysis/live_table.py) | builds the live results table |

**Code**
| | |
|---|---|
| `engine/` | SparseSpec + lockstep logging, coverage export, live mode (`live.py`, `--live_v2`). Install: `bash engine/install.sh` (uv) |
| `analysis/` | data, log checker, Slurm job generation (Sophia, below) |
| `predictor/` | predictor training (Rachel); trained models in `predictors/` |
| `sim/` | replay simulator, policies, regime analyses, figures (Anne, Maureen) |

---

# Person 3 (Sophia): data and analysis scripts

Matches the 4-day plan: per-position log format, `results/<model>/<workload>/<policy>/seed<s>/<split>/`,
Slurm scripts from Person 2's templates, context bins <1K / 1-2K / 2-4K / 4-8K / 8-16K.
Install: `pip install pandas numpy pyarrow matplotlib datasets huggingface_hub transformers`

| Plan task | Script | Command |
|---|---|---|
| 9 am: log format draft | `LOG_FORMAT.md` | bring to the kickoff; `common.py` is the code version |
| Morning: data | `make_data.py` | `python make_data.py --out data` |
| By 11 am: synthetic log | `make_synthetic_logs.py` | `python make_synthetic_logs.py --out synth` (1.7B, ~2 min); `--models both` (~4 min) |
| Afternoon: checker + labels | `watch_logs.py` | `python watch_logs.py --results results --out processed` (leave running) |
| Afternoon: Slurm scripts | `make_jobs.py` | `python make_jobs.py --kind smoke/logging/test_sweep --a100 <tmpl> --a6000 <tmpl>` |
| Afternoon: figures | `figures.py` | `python figures.py --results results --processed processed --data data --out figures` |

**Done when** these run on `synth/` and on the smoke test's real logs:
```
python make_synthetic_logs.py --out synth
python watch_logs.py --results synth/results --out synth/processed --once
python figures.py --results synth/results --processed synth/processed --data synth/data --out synth/figures
```

## Notes
- **Data:** `data/<workload>_<split>.jsonl`, chat-templated `prompt` field, `seen` flag, `batch_id`.
  Math test 160 + test_unseen 30 (= the plan's 190); code and chat 100/30/100. Thinking is on for math/code
  and off for chat (team decision; change `THINKING`). Confirmed sources: OlympiadBench, MathArena AIME 2025/2026.
  Unconfirmed: hendrycks_math, the aime24 split name, LiveCodeBench `release_v6`; if one fails, fix its loader.
- **Synthetic logs:** same layout and format as real runs. Ground truth in `synth/TRUTH.json`.
  Speedups in synthetic data come from a toy cost model: don't read anything into them.
  Logging runs: 9 configs on train/dev. Test sweeps: 9 configs + vanilla.
- **Checker:** enforces every rule in `LOG_FORMAT.md`; writes `processed/STATUS.md`,
  per-run reports, and `processed/labels/<run>.parquet` (Person 4's input: label rows plus coverage at the
  run's budget, causal online α, `has_hidden`). About 1 min per 17M rows.
- **Slurm:** one `.sbatch` per (model, workload, split, config, seed); 8B → A100, 1.7B → A6000;
  `--batch-8b 8` for 40GB A100s. Each script exits at once if its `DONE` exists, and `submit.sh` skips
  finished jobs, so reruns after interruptions are safe. `jobs.csv` gives estimated hours for the job table.
- **Figures:** one set per model, each with a CSV of the plotted numbers; bootstrap CIs over prompts.
  Use `--policies fixed_k8_b5 <best_fixed> coverspec` for paper versions. Acceptance by position is
  *conditional* (later positions are reached mostly in easy stretches), so it can rise with position:
  say so in the caption.
