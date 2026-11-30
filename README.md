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
