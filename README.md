# CoverSpec

Adaptive draft length k and KV budget b for SparseSpec, chosen per cycle by a small learned predictor
that can use attention coverage. Evaluated in a replay simulator built from logged runs.

> [!WARNING]
> **All CoverSpec numbers below are simulated, not measured.** The engine runs one fixed (k, b) per run
> and cannot switch during generation yet. CoverSpec's speedups come from replaying logs of real
> fixed-config GPU runs (the simulator matches real fixed-config runs within 1-4%); **no live CoverSpec
> run exists.**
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
> See [what live switching takes](docs/DETAILED_RESULTS.md#live-switching-what-it-takes).

**Details:** [docs/DETAILED_RESULTS.md](docs/DETAILED_RESULTS.md) (full tables, data splits, how the simulator works, all flags) ·
**W&B:** <https://forge.coreweave.com/wandb/michelle-wei899-massachusetts-institute-of-technology/coverspec>

## Results so far (SIMULATED, seed 0, held-out test prompts)

Speedup over vanilla decoding, geometric mean over chat, code and math:

| | Qwen3-1.7B | Qwen3-8B |
|---|---|---|
| oracle (upper bound) | 1.39x | 1.14x |
| **CoverSpec** | **1.16x** | **1.05x** |
| CoverSpec without the coverage input | 1.15x | 1.05x |
| best single fixed (k, b) | 0.90x | 0.89x |
| SparseSpec default (k=8, b=5%) | 0.80x | 0.77x |

- **Adaptive k/b works:** 1.24-1.25x on code/math for 1.7B (1.34x on AIME 2026), and it learns to turn
  speculation off on chat, where every fixed config is slower than vanilla.
- **Coverage adds ~nothing:** the predictor without it scores the same. The gain comes from the
  learned predictor and the option to switch speculation off.

## Figures
Speedup per workload (bars simulated, ◆ measured):

![main result, Qwen3-1.7B](figures/sim/fig_main_Qwen3-1.7B.png)
![main result, Qwen3-8B](figures/sim/fig_main_Qwen3-8B.png)

Ablations (CoverSpec vs no coverage, single α, prompt-only, ...):

![ablations, Qwen3-1.7B](figures/sim/fig_ablations_Qwen3-1.7B.png)
![ablations, Qwen3-8B](figures/sim/fig_ablations_Qwen3-8B.png)

More: fixed-config heatmaps ([1.7B](figures/sim/fig_heatmap_Qwen3-1.7B.png), [8B](figures/sim/fig_heatmap_Qwen3-8B.png)),
fraction of oracle ([1.7B](figures/sim/fig_fraction_of_oracle_Qwen3-1.7B.png), [8B](figures/sim/fig_fraction_of_oracle_Qwen3-8B.png)),
[simulator check](figures/sim/fig_predicted_vs_measured.png). PDFs and CSVs in [figures/sim/](figures/sim/).

## Flags for the team
0. **CoverSpec has only been simulated**, excluding predictor overhead and assuming free per-cycle switching
   (not implemented; could be slower than vanilla). A live engine run is needed to claim real speedups. **Switching k (including k = 0, speculation off) is the part worth building:**
   in simulation, adapting k alone gets nearly all of CoverSpec's gain, while adapting b alone still loses
   to vanilla on chat and on 8B. Cheapest live demo: switch between k = 8 and k = 0 per cycle
   ([details](docs/DETAILED_RESULTS.md#live-switching-what-it-takes)). Engine owner's call (Maureen).
1. **Coverage, the paper's central claim, doesn't help yet.** Needs a decision.
2. **Use simulated numbers, not measured ones.** Repetition loops (Qwen3 repeating text to the 16K cap)
   make measured fixed-config throughput mostly luck under lockstep batching.
3. **SparseSpec drops some attention-score rows** at 8B k=8 (its own default), 1.7B k=16 and 8B k=16.
   One-line fix, but those configs would need rerunning. Maureen's call.
4. **Not run yet:** extra seeds (error bars), batch-size sweep, predictor timing.

Details on each: [docs/DETAILED_RESULTS.md](docs/DETAILED_RESULTS.md#flags-for-the-team).

## Changes to shared code (runner, 2026-11-30)
- **Simulator (`sim/`):** fixed a pooling bug in `experiments.py`: batch ids restart per split, so AIME 2026
  batches overwrote math test batches in `summary.csv`, `geomean.csv` and the bar charts (effect <= 0.01).
  `figures.py` now also writes a PNG next to each PDF. The committed figures predate the fix; rerun
  `sbatch jobs/sim_all.sbatch` to regenerate them (~30-45 min, CPU).
- **Engine (`engine/`):** uv install, SparseSpec EOS fix, float32 coverage, A6000 and NFS kernel fixes,
  W&B logging. List in [jobs/OVERNIGHT_NOTES.md](jobs/OVERNIGHT_NOTES.md).

## Repo map
| | |
|---|---|
| `engine/` | SparseSpec + lockstep logging, coverage export. Install: `bash engine/install.sh` (uv) |
| `analysis/` | data, log checker, Slurm job generation (Sophia, below) |
| `predictor/` | predictor training (Rachel) |
| `sim/` | replay simulator, policies, figures (Anne) |
| `jobs/` | Slurm templates, job scripts, watchdog, [overnight notes](jobs/OVERNIGHT_NOTES.md) |
| `results/`, `processed/`, `predictors/`, `figures/sim/` | committed summaries; bulk logs (42 GB) are on `/data/cl/u/mjwei/tinyml` |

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
