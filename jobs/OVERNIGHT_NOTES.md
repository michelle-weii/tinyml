# Overnight run notes (runner, 2026-11-30)

## Fixed during the night (uncommitted, branch `runner-uv`)
- `engine/install.sh`, `engine/env.sh`: uv instead of conda; CUDA 12.8 toolkit in `coverspec_env/`; RAFT/rmm in
  `$INSTALL_PREFIX`; every cache off AFS (Slurm jobs cannot write the AFS home); GPU arch from torch
  (`nvidia-smi` is broken on the nodes); W&B key from `/data/cl/u/mjwei/.wandb-home/.netrc`.
- `engine/spec_engine.py`: stub for `vllm._custom_ops` (SparseSpec imports it; single-GPU never uses it);
  SparseSpec's per-step `wandb_logger.step()` disabled (it would log ~100K times per run and its time
  landed in the next cycle's `cycle_time_ms`).
- `engine/spec_engine.py`: **EOS bug in stock SparseSpec** (`SpecScheduler.is_request_complete`): it scans the
  last k+1 tokens for EOS but `break`s while the output is shorter than k+1, so an EOS in a request's first
  k+1 output tokens was missed and generation ran past it; the next cycle then trimmed tokens of the
  previous cycle (recorder: "emitted -12"). Lockstep scheduler now overrides it with the same rule minus
  the bug. Found by the stage-1 kernel prewarm on chat prompts (smoke never hit EOS: 2K cap).
- `engine/coverage.py`: all buffers float32 (the engine's fp16 default made index_put crash and would
  have summed attention mass in half precision).
- `engine/patches/flashinfer.patch` (new): persistent attention kernel used a hard-coded 2 CTAs/SM;
  A6000's 100 KB smem/SM fits 1 -> "too many blocks in cooperative launch". Now 2 only if smem >= 160 KB.
- `engine/patches/flashinfer.patch` (+ `FLASHINFER_JIT_SKIP_EXISTING=1` in env.sh): FlashInfer's JIT runs ninja on
  every module load; on the shared NFS cache, dozens of jobs doing that at once corrupted the shared
  `.ninja_log`, ninja re-linked finished kernels under running jobs -> "Stale file handle" / SIGBUS at
  stage-1 start (04:02-04:05). Existing .so files are now loaded without ninja.
- `analysis/make_jobs.py`: smoke writes `results_smoke/` (its DONE files used to block the real math/dev runs).
- `engine/wandb_log.py` (new): per-batch + compact end-of-run W&B logging (project `coverspec`).
- `jobs/`: Slurm templates, `watchdog.py`, generated job scripts.

## For the team to decide (NOT changed)
- **Score-dump truncation is wider than the engine README says.** Stock SparseSpec picks the score
  kernel's CTA_TILE_Q = 32 whenever (GQA group x (k+1)) <= 48, so packed rows 33..48 are dropped:
  Qwen3-8B k=8 (36 rows, SparseSpec's own default!), Qwen3-1.7B k=16 (34), and Qwen3-8B k=16 (68 > 64, as
  documented). Affects PillarAttn's ranking and our coverage alike (consistent, stock behavior). A one-line
  change in `serve/attention/backend.py` (32 only if <= 32) would fix the first two. Maureen's call;
  changing it mid-pipeline changes the "SparseSpec default" baseline.

## Observations
- Qwen3 at temperature 0.65 sometimes falls into repetition loops and runs to the 16K cap (seen in the chat
  prewarm: one 1.7B k=16 request, 100% full-draft acceptance after ~2K tokens). Real engine behavior, not a
  bug; such requests make some batches long and inflate acceptance at long contexts.
- Stage-1 kernels were pre-compiled (jobs/prewarm_*.sbatch, 16 chat prompts x k=0,4,8,16 per GPU type, all
  PASS the checker incl. EOS endings) before stage 1 was released, to avoid concurrent JIT builds (SIGBUS).
- **Stage 3 started for Qwen3-1.7B** (all 54 train/dev logs done by 06:20): `predictors/Qwen3-1.7B/{full,no_coverage,
  single_alpha,prompt_only}.npz`, `metrics.json`, `calibration.png` (jobs/predictor_Qwen3-1.7B.sbatch,
  selection by sim.dev_scorer, 3.8M train / 1.0M dev cycles). First look: dev BCE full 0.3000 < no_coverage
  0.3008 < single_alpha 0.3013 < prompt_only 0.3069, but simulated dev tok/s is flat (457-459) across
  variants. Dev logs have no vanilla, so k=0 was off in that scoring; worth re-scoring with a cost table.
- **Stage 4 for Qwen3-1.7B done** (07:45): `figures/sim_Qwen3-1.7B/` (heatmap, main, fraction of oracle, ablations,
  predicted vs measured; CSVs next to each PDF; `geomean.csv`, `summary.csv`). Cost model fitted from logs
  (fit error 2.7-4.8%). Best fixed (dev): chat k4/b10, code k4/b5, math k8/b10. Geomean speedup vs vanilla
  over 3 workloads (simulated): oracle 1.40x, **CoverSpec 1.16x**, no-coverage 1.16x, single-alpha 1.16x,
  prompt-only 1.15x, draft-only 1.14x, online-alpha 1.09x, vanilla 1.00, no-k0 0.95x, best fixed 0.90x,
  SparseSpec default (k8/b5) 0.80x. Fixed configs lose on average because they can't turn speculation off
  (chat, short contexts). Coverage adds ~nothing over the other predictor inputs here.
- Queued, start by themselves: `jobs/predictor_Qwen3-8B.sbatch` (after all 8B train/dev logs) and
  `jobs/sim_all.sbatch` (after all 8B tests + 8B predictor; both models -> `figures/sim/`).

## Final status (10:25): stage 1 + predictors + simulator DONE for both models
- Stage 1: 80/80 test sweeps, 108/108 logging runs; checker 187 PASS / 0 FAIL (`processed/STATUS.md`).
- Predictors: `predictors/{Qwen3-1.7B,Qwen3-8B}/{full,no_coverage,single_alpha,prompt_only}.npz`.
- Simulator + all figures, both models: `figures/sim/` (`geomean.csv`, `summary.csv`, `fig_*.pdf` + CSVs).
- Geomean speedup over vanilla, 3 workloads, simulated (like-for-like):
  | policy | Qwen3-1.7B | Qwen3-8B |
  |---|---|---|
  | oracle | 1.40 | 1.14 |
  | CoverSpec | 1.16 | 1.05 |
  | no coverage / single alpha | 1.16 / 1.16 | 1.05 / 1.05 |
  | draft-only / prompt-only | 1.14 / 1.15 | 1.04 / 1.04 |
  | online alpha | 1.09 | 1.00 |
  | best fixed (dev-selected) | 0.90 | 0.90 |
  | SparseSpec default k8/b5 | 0.80 | 0.78 |
- Simulator check: replayed vs measured fixed configs agree within ~1-4% per workload (fig_predicted_vs_measured).
- **Measured fixed-config numbers are dominated by repetition-loop stragglers under lockstep batching.**
  E.g. Qwen3-1.7B chat test: vanilla had 2 requests loop to the 16K cap (batches 3, 5), each batch then ran
  ~158 s with 1 request left (316 of 436 s); fixed_k4_b2 happened to have no loops -> "measured" 1.65x on chat
  is sampling luck. Compare policies on the simulated (equal-work) numbers, as Anne's README proposes, and
  say so in the paper. 8B measured vs simulated agree closely.
- Coverage adds ~nothing on top of the other predictor inputs in simulated throughput (both models).
- Not run yet (plan stage 5): seeds 1-2 for vanilla / default / best fixed, batch-size sweep, predictor timing.
