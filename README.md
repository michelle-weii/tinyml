# CoverSpec: Coverage-Guided Adaptive Drafting for Sparse Self-Speculative Decoding

Anne Christiono, Sophia Guan, Michelle Wei, Rachel Wu, Maureen Zhang
MIT 6.5940 (TinyML and Efficient Deep Learning Computing), Fall 2026

[Replay demo](demo/) | [Detailed results](docs/RESULTS.md)

<p align="center">
  <img src="docs/assets/method.png" width="85%" alt="CoverSpec chooses a draft length and cache budget before every decoding step">
</p>

## Overview

Sparse self-speculative decoding ([SparseSpec](https://github.com/sspec-project/SparseSpec)) speeds up long
generations by letting the model draft several tokens while reading only a small part of its KV cache, then checking
them with one full-attention pass. It uses the same draft length (k = 8) and cache budget (b = 5%) for every request
at every step.

CoverSpec chooses both during decoding. Before every step, a small MLP predicts how many drafted tokens the verifier
will accept, using the model's hidden state, the request's recent acceptance, and *attention coverage*: the share of
the last verification pass's attention that a candidate budget would keep. A timing model fitted on the same GPU
predicts how long the step would take. CoverSpec then picks the draft length for the batch (including k = 0, which
turns speculation off) and the budget for each request that give the most expected tokens per millisecond.

**What we found.** Running everything live on A6000 and A100 GPUs with Qwen3-1.7B, CoverSpec is faster than the best
fixed setting, almost entirely because it turns speculation off while the batch holds little context. A simple rule
that does only that, speculating once the batch holds a set amount of context, does as well or better. Coverage and
adapting the budget add little at the batch sizes that fit on our GPUs, and our analysis shows why: most of the
step-to-step variation in acceptance cannot be predicted, and KV reads are a small part of a draft step until the batch
holds roughly 460K tokens.

## Main results

Qwen3-1.7B, batch size 16, outputs up to 16K tokens, 3 seeds. Speedup over plain decoding, adjusted for output
length (plain decoding's time for the same tokens divided by the run's time). Average is the geometric mean of math,
code and chat. Every run is live, with the predictor, coverage and switching costs included.

| Method | A6000 math | A6000 code | A6000 chat | **A6000 avg.** | A100 math | A100 code | A100 chat | **A100 avg.** |
|---|---|---|---|---|---|---|---|---|
| Best fixed (k, b), tuned on dev | 1.16 | 1.28 | 0.83 | **1.07** | 1.04 | 1.02 | 0.69 | **0.90** |
| CoverSpec | 1.15 | 1.34 | 1.01 | **1.16** | 1.05 | 1.07 | 0.89 | **1.00** |
| CoverSpec without coverage | 1.19 | 1.25 | 0.97 | **1.13** | 1.04 | 1.12 | 0.90 | **1.02** |
| Simple threshold rule | 1.23 | 1.36 | 1.00 | **1.19** | 1.07 | 1.13 | 1.00 | **1.07** |

The full table (AIME 2026, more variants, ranges over seeds), batch sizes 32 to 128, and the simulated analyses are in
[docs/RESULTS.md](docs/RESULTS.md).

## Installation

**Analysis only (CPU).** Everything that rebuilds tables and figures, the replay simulator and the unit tests need only
Python 3 and four packages:

```bash
git clone https://github.com/michelle-weii/tinyml.git && cd tinyml
pip install -r requirements.txt
```

**GPU engine.** Live runs use SparseSpec, pinned as a submodule, with our patches in `engine/patches/`. The installer sets up CUDA 12.8, PyTorch
2.8, FlashInfer and RAFT without root, under `$COVERSPEC_HOME` (default: next to the repository), and compiles for the
GPU it finds. We used NVIDIA RTX A6000 (sm 8.6) and A100-80GB (sm 8.0) GPUs.

```bash
git submodule update --init engine/SparseSpec
bash engine/install.sh --models Qwen/Qwen3-1.7B --selftest   # on a GPU node; the first install can take an hour
source engine/env.sh                                         # in every new shell
```

The self-test decodes 2 prompts at k = 0, 4, 8 and 16; `selftest/Qwen3-1.7B/processed/STATUS.md` should show PASS on
every row.

## Reproducing the results

One script covers every level, from rebuilding the figures on a laptop to rerunning the whole study on a cluster:

| Command | Needs | Time | What it does |
|---|---|---|---|
| `bash reproduce.sh figures` | CPU | ~1 min | Rebuilds the report's tables and figures from the released CSVs |
| `bash reproduce.sh test` | CPU | ~5 min | Unit tests, then the whole simulator pipeline on synthetic logs |
| `bash reproduce.sh smoke` | 1 GPU | ~1 h | Installs the engine, then runs CoverSpec and plain decoding on 16 math prompts and prints the speedup |
| `bash reproduce.sh all` | Slurm cluster | ~240 GPU-hours | The full A100 study: training logs, predictor, timing model, every method at batch 16 to 128 |
| `bash reproduce.sh analysis` | CPU + step logs | ~4 h | Recomputes every CSV from the per-step logs, then runs `figures` |

The per-step logs (`positions.parquet`, one row per drafted token) are too large for GitHub, so the repository ships
each run's `summary.json` and the CSVs computed from the logs. `figures` works from those; `analysis` needs the logs,
which `all` produces. The Slurm jobs use the templates in `jobs/slurm_a100.tmpl` and `jobs/slurm_a6000.tmpl`: change the
partition and GPU names there for another cluster.

## Tutorial

This walks through the pieces one at a time, on a single GPU. Run everything from the repository root after
`source engine/env.sh`.

### 1. Run one fixed configuration

```bash
python -m engine.run --model Qwen3-1.7B --model_id Qwen/Qwen3-1.7B --workload math --split test \
    --prompts data/math_test.jsonl --k 8 --b 0.05 --seed 0 --batch_size 16 --max_new_tokens 16384 \
    --max_prompts 16 --out results_tutorial/fixed_k8_b5
```

`--k 8 --b 0.05` is SparseSpec's default; `--k 0 --b 0` is plain decoding. The run directory holds `summary.json`
(throughput in `tok_per_s_cycles`), `run_meta.json`, `hidden.npz`, and `positions.parquet`, which records for every
step the draft length, each request's budget, which drafted tokens were accepted, the coverage at each budget, the
context length and the step's measured time. [LOG_FORMAT.md](LOG_FORMAT.md) lists every column. Runs are resumable:
a restarted job skips the batches it already finished.

### 2. Fit the timing model

```bash
python -m engine.live_cost --results results --model Qwen3-1.7B --splits train dev --out cost/Qwen3-1.7B.json
```

This fits, for each draft length, step time as a linear function of the KV entries read by verification and by the
drafts and of the number of requests, using the finished fixed-configuration and plain-decoding runs on the splits you pass
(the command above uses train and dev). The fits we used differ: `cost_v2/` (A6000) was fitted on the test-prompt runs, and
`cost_a100/` (A100) on train-prompt runs at batch sizes 16 to 128. Use a timing model only on the GPU type it was fitted on.

### 3. Train the acceptance predictor

```bash
python analysis/watch_logs.py --results results --out processed --once
SIM_RESULTS=results SIM_MODEL=Qwen3-1.7B python -m predictor.train --results results --processed processed \
    --model Qwen3-1.7B --out predictors/Qwen3-1.7B --dev-scorer sim.dev_scorer:score
```

The predictor learns, for every logged step on the training prompts, which drafted positions were accepted, and
keeps the checkpoint with the highest simulated throughput on the dev prompts. It writes `full.npz` and the ablation variants (`no_coverage`, `single_alpha`, `prompt_only`). Our trained predictors are
in `predictors/` (A6000) and `a100/predictors/` (A100), so you can skip this step.

### 4. Run CoverSpec live

```bash
python -m engine.run --live coverspec --cost cost_v2/Qwen3-1.7B.json --predictor predictors/Qwen3-1.7B/full.npz \
    --live_k 4 8 --live_v2 --model Qwen3-1.7B --model_id Qwen/Qwen3-1.7B --workload math --split test \
    --prompts data/math_test.jsonl --seed 0 --batch_size 16 --max_new_tokens 16384 --max_prompts 16 \
    --out results_tutorial/coverspec
```

The engine calls the policy before every step and applies its choice: one draft length for the batch, one budget per
request. Other policies use the same command with a different `--live`: `online_alpha` (no trained predictor) or
`rule` with `--live_k 4 --live_b 0.10 --rule_ctx 32768` (the simple threshold rule). Compare `tok_per_s_cycles` in the
two runs' `summary.json` to get the speedup.

### 5. Replay policies in the simulator

```bash
python -m sim.run_all --results results --out figures/sim --split test test_unseen --predictors predictors
```

The simulator replays the logged fixed-configuration runs under any policy: each simulated step looks up what the chosen
(k, b) accepted on the same prompt at the same context length, and takes its time from the timing model. It is how we
evaluate the hindsight oracle and policies that would be expensive to run live. Simulated numbers leave out the
predictor and switching costs; every number in the report's main results is live. See [sim/README.md](sim/README.md).

### 6. Step through a run in the replay demo

```bash
open demo/index.html     # or xdg-open; works offline
```

The demo replays one real batch of a live CoverSpec run next to plain decoding on the same prompts: tokens generated
over measured GPU time, the draft length CoverSpec chose at every step against the batch's context, and, at each step,
every request's budget, coverage and accepted tokens. `python analysis/demo_data.py <coverspec run> <vanilla run>`
builds it from any pair of runs.

## Repository structure

```
engine/        SparseSpec fork (submodule), logging, coverage export, lockstep batching, live policies (live.py)
predictor/     acceptance predictor: features, training, NumPy inference
sim/           replay simulator, policies, timing model, oracle and regime analyses
analysis/      scripts that turn logs into the CSVs, tables and figures in figures/
jobs/          Slurm job generators (make_*_jobs.py) and the A100 pipeline driver (a100_redo.sh)
data/          prompt files (train / dev / test per workload) and their manifest
results*/      per-run summaries and metadata (A6000); a100/ holds the separate A100 pipeline
predictors/    trained predictors (A6000); cost_v2/ and cost_a100/ hold the fitted timing models
figures/       every CSV behind a table or figure, with the figures as PNG and PDF
demo/          replay demo of a real run; docs/ detailed results and engine notes
```

## Data

| Workload | Sources | Train / dev / test prompts |
|---|---|---|
| Math | MATH Level 5, OlympiadBench, AIME 2024-2025 | 150 / 50 / 160 |
| AIME 2026 | AIME 2026 (released after Qwen3, so unseen) | test only, 30 |
| Code | LiveCodeBench v6 (test: the 100 most recent problems) | 100 / 30 / 100 |
| Chat | ShareGPT | 100 / 30 / 100 |

Splits are by prompt. Thinking mode is on for math and code and off for chat. Sampling temperature is 0.65, as in
SparseSpec. `data/manifest.json` records each file's size and hash.

## Notes and limitations

- Every batch runs in lockstep so that all its requests share a draft length. This costs 2-13% of throughput against
  SparseSpec's own scheduler; all methods, including plain decoding, use it, so comparisons are fair.
- Speedups for the same method vary by 10-20% between seeds (repetition loops and answer length at temperature 0.65).
  Every run is paired with plain decoding at the same seed, and we report the mean and range over 3 seeds.
- Steps with speculation off still run about 9% slower than plain decoding in our engine. See
  [docs/LIVE_OVERHEAD.md](docs/LIVE_OVERHEAD.md).
- Throughput is not comparable across GPU types; the A6000 and A100 pipelines are kept fully separate
  (`analysis/check_gpu_separation.py` checks this).

## Acknowledgements

CoverSpec builds on [SparseSpec](https://github.com/sspec-project/SparseSpec) and its PillarAttn kernels, and uses the
[Qwen3](https://github.com/QwenLM/Qwen3) models. We thank the 6.5940 course staff for their guidance.

## Citation

```bibtex
@misc{coverspec2026,
  title  = {CoverSpec: Coverage-Guided Adaptive Drafting for Sparse Self-Speculative Decoding},
  author = {Christiono, Anne and Guan, Sophia and Wei, Michelle and Wu, Rachel and Zhang, Maureen},
  year   = {2026},
  note   = {MIT 6.5940 final project}
}
```
