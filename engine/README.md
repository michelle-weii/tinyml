# Person 1 (Maureen): engine

SparseSpec ([sspec-project/SparseSpec](https://github.com/sspec-project/SparseSpec), pinned at
`5c9616c` as the submodule `engine/SparseSpec`) with CoverSpec's logging, coverage export and
fixed-configuration settings. Writes exactly the format in `LOG_FORMAT.md`.

| Plan task | File | Command |
|---|---|---|
| install.sh for the runner | `install.sh` | `bash engine/install.sh --selftest` (on a GPU node) |
| Logging hook (agreed format) | `recorder.py`, `spec_engine.py` | used by `run.py` |
| Coverage export from verification scores | `coverage.py`, `spec_engine.py` | used by `run.py` |
| Settings for k = 0, 4, 8, 16 and b = 2, 5, 10% | `run.py` | see below |
| Hidden state every 4th cycle | `spec_engine.py` (`HiddenTap`) | used by `run.py` |
| Time the predictor's MLP next to a step | `time_predictor.py` | see below |
| Tests that need no GPU | `tests/test_cpu.py` | `python -m engine.tests.test_cpu` |
| Live adaptive (k, b) every cycle (stretch goal) | `live.py`, `live_cost.py`, `compare_live.py` | see [LIVE.md](LIVE.md) |

## Running one configuration

From the repository root, after `conda activate coverspec`:
```sh
python -m engine.run --model Qwen3-1.7B --workload math --split dev --prompts data/math_dev.jsonl \
    --k 8 --b 0.05 --seed 0 --batch_size 16 --max_new_tokens 16384 \
    --out results/Qwen3-1.7B/math/fixed_k8_b5/seed0/dev
```
- It takes every `make_jobs.py` placeholder (`--model --model_id --gpu --workload --split --prompts
  --policy --k --b --seed --batch_size --max_new_tokens --max_prompts --out`), so Person 2's
  template can pass them straight through. `--k 0 --b 0` is vanilla.
- Output in `--out`: `run_meta.json`, `positions.parquet`, `hidden.npz`, `summary.json`, `DONE`.
- **Resumable:** each finished batch is saved in `<out>/parts/` straight away. A restarted job skips
  finished batches and redoes only the one that was interrupted. If `DONE` exists, it exits at once.
- `--max_prompts 5` for the smoke test. `--merge_batches 4` combines 4 data-file batches of 16 into
  batches of 64 for the batch-size sweep (then `--batch_size 64`).
- Defaults: temperature 0.65, `--min_budget 32`, `--warmup_tokens 128` (untimed warm-up on the
  first batch before timing starts), `--prefill_tokens 2048`.
- Throughput is in `summary.json`: `tok_per_s_cycles` (logged tokens / summed cycle times, what the
  logs and simulator use) and `tok_per_s_wall` (end to end, including prefill and logging).

## Afternoon session with the runner (in this order)

1. `bash engine/install.sh` on an A6000 node, then on an A100 node. The first risk is that the
   kernels were only tested on H100: the script compiles for the GPU it finds (8.6 / 8.0).
2. `bash engine/install.sh --models Qwen/Qwen3-1.7B --selftest`: 2 prompts × 64 tokens at k = 0, 4, 8, 16.
   The first run of each k also JIT-compiles that k's kernels. Then read `selftest/Qwen3-1.7B/processed/STATUS.md`:
   every row should be PASS.
3. Smoke test: `python analysis/make_jobs.py --kind smoke ...`, which runs 5 prompts × 9 configs (+ vanilla).
4. Lockstep penalty (one run per model, for the system section):
   ```sh
   python -m engine.run ... --k 8 --b 0.05 --max_prompts 16 --schedule stock --out tmp/stock_k8
   python -m engine.run ... --k 8 --b 0.05 --max_prompts 16 --out tmp/lockstep_k8
   ```
   Compare `tok_per_s_wall` in `tmp/stock_k8/stock_summary.json` and `tmp/lockstep_k8/summary.json`.

If something breaks, the error messages name the cause. The likely ones:
- `lockstep broken: ...`: a request got out of step. Send me the traceback.
- `coverage/selection mismatch`: our coverage doesn't describe SparseSpec's real draft set. Send me the traceback.
- `batch needs ~N GB`: lower `--batch_size` (8 for Qwen3-8B on 40GB A100s).
- Out-of-memory during prefill: lower `--prefill_tokens` to 1024.

## What changed in SparseSpec (for the system section)

All of these are runtime hooks in `spec_engine.py`, except three one-line edits in
`patches/sparsespec.patch` (applied by `install.sh`):
1. **Lockstep batches.** SparseSpec's unified scheduler staggers requests so one forward pass mixes
   drafting and verification. We admit the whole batch at once. Prefill is split evenly so every
   request finishes it in the same pass (patch: per-request prefill chunk). Everyone drafts
   k tokens, then everyone verifies, with the CPU work synchronous (SparseSpec's "delayed
   verification" is off). So every batch-mate shares k, cycle time and tokens read (log rule 4).
   `--schedule stock` keeps SparseSpec's own scheduling to measure what lockstep costs.
2. **Fixed batches.** No refill when a request finishes, and no KV offloading to CPU (patch: no pinned host pool).
3. **Logging.** One row per verified draft position, written when each cycle closes.
4. **Coverage** at 2%, 5% and 10% comes from the verification pass's attention scores: the same tensor
   PillarAttn ranks, so there's no extra attention computation, only one top-k (definition below).
5. **Cycle 0** (`--cycle0 prefill`, default): the prompt's last position gives the first ranking,
   coverage and hidden state, so cycle 0 drafts sparsely like every later cycle (proposal §3.4).
   Stock SparseSpec drafts cycle 0 over the full cache (`--cycle0 full`).
6. **Hidden state**: the final-layer, post-norm state at the last accepted position (the one that
   produced the cycle's last token), float16, full width, saved for cycles with cycle % 4 == 0.
7. **Minimum budget** set to 32 instead of SparseSpec's 128. With 128, b = 2% and 5% read the same
   tokens below about 6.4K context.
8. **Buffer sizes.** Verifying the whole batch at once needs a bigger score buffer than SparseSpec's
   256K tokens (16 × 16K+), so it's sized from the batch.

**CUDA graphs.** SparseSpec captures one graph per token count, not per k. Its fused kernel serves
drafting and verification. k only sets the score kernel's compiled stride, so one fixed configuration
per process needs nothing extra.

**Timing.** `cycle_time_ms` is the wall time of the cycle's k + 1 forward passes (k = 0: one), including
SparseSpec's own scheduling and rejection sampling. Our logging and coverage work is synchronized
and excluded. Its total is `logging_s` in `summary.json`. `tokens_read` counts the KV positions the
kernels actually read: drafts read the budget plus the tokens drafted so far, and verification reads
the whole cache plus the k + 1 new positions.

### Coverage definition

For one request, the verification pass gives, for each layer l and KV head h, the attention of the
pass's queries to every cached position j (softmax, averaged over the queries and the GQA group).
PillarAttn always keeps the n_recent newest positions (A + 2 after a cycle that accepted A). From the
older "history" positions it keeps the top `n_sel(b) = max(32, ⌈b·L⌉) − n_recent`. Coverage is the
share of the history's attention mass that those positions hold, averaged over layers and KV heads:

  cov_b = mean over (l, h) of [ Σ over the top n_sel(b) positions of s ] / [ Σ over all history positions of s ]

The recent window is left out for two reasons: every budget keeps it, so it can't tell budgets apart,
and SparseSpec's kernel does not dump scores for the pass's own query positions. The engine checks on
every cycle that `n_sel` at the run's budget equals the number of positions SparseSpec really
selected (tested against its formula in `tests/test_cpu.py`).

## Timing the predictor (plan job 12)

```sh
python -m engine.time_predictor --model Qwen3-8B --predictor predictors/Qwen3-8B/full.npz \
    --results results --batch 16 --out results/timing/predictor_Qwen3-8B.json
```
This times what a live engine would add per cycle: projecting the hidden state to 256 dimensions, the MLP on
16 × 3 rows, and scoring all 9 (k, b). It runs on GPU (torch, CUDA events) and on CPU (Person 4's NumPy
`Predictor`). It then prints each as a share of the measured step and cycle times from the logs.

## Known limits

- **Not run on a GPU yet**, so expect bugs in `spec_engine.py` during the session. Everything else is
  covered by `tests/test_cpu.py`: coverage against brute force, budget sizes against SparseSpec's
  formula, prefill chunking, resume, and fake logs passing Person 3's checker, Person 4's loader and
  trainer, and Person 5's simulator.
- **Qwen3-8B at k = 16:** (k + 1) × GQA group = 68 exceeds the score kernel's 64 packed rows, so
  SparseSpec truncates the score dump. That affects PillarAttn's own ranking and our coverage alike
  (stock behavior, flagged by a warning). Qwen3-1.7B is unaffected (34).
- Lockstep and synchronous CPU mean "SparseSpec default" here is slower than the paper's numbers.
  Report the measured lockstep penalty (step 4 above).
