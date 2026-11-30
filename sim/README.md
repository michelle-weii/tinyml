# Person 5 (Anne): simulator, policies, metrics and figures

Replays the logged fixed-configuration runs under any policy, using a cycle-time model fitted
to measured timings. Reads Person 3's log format and Person 4's predictor exports as they are.
Needs numpy, pandas, pyarrow, matplotlib. Run every command from the repository root.

| Plan task | File | Command |
|---|---|---|
| Simulator + policies + ablations | `replay.py`, `cost.py`, `policies.py`, `simulator.py` | (used by the commands below) |
| Best-fixed selector | `best_fixed.py` | `python -m sim.best_fixed --results results --split dev --out results/best_fixed.json` |
| Metrics with CIs | `metrics.py`, `experiments.py` | (used by `run_all`) |
| Figures | `figures.py` | (used by `run_all`) |
| One command for everything | `run_all.py` | see below |
| Checkpoint scoring for Person 4 | `dev_scorer.py` | see below |

## One command

```sh
python -m sim.run_all --results results --out figures/sim --split test test_unseen \
    --predictors predictors --cost-table cost/cost_table.csv
```
It works with whatever exists: no predictors → CoverSpec rows are skipped; no cost table →
fitted from the logs' own cycle times; no `best_fixed.json` → selected from dev logs.

Outputs in `--out`: `per_run.csv`, `summary.csv` (seeds pooled: tok/s, latency mean/p99,
speedup over vanilla with 95% CI, fraction of oracle gain), `geomean.csv` (geometric mean and
worst case across workloads), `usage.csv` (how often each k and b was chosen), and figures,
each with a CSV of the plotted numbers:

- `fig_heatmap_<model>`: measured speedup for all 9 fixed (k, b), per workload
- `fig_main_<model>`: speedup per policy and workload; bars simulated, measured fixed configs as ◆
- `fig_fraction_of_oracle_<model>`: (T_policy − T_default) / (T_oracle − T_default)
- `fig_ablations_<model>`: CoverSpec vs draft-only, sparsity-only, no k = 0, no coverage, single α, prompt-only, online α
- `fig_predicted_vs_measured`: the simulator check, replaying each fixed config at its own logged lengths

Synthetic test (both models, 32 prompts per split, ~3.5 min):
```sh
cd analysis && python make_synthetic_logs.py --out ../synth --models both --prompts 32 && cd ..
python -m sim.run_all --results synth/results --out synth/figures_sim --predictors synth/predictors --min-budget 0
```
`--min-budget 0` because synthetic logs have no budget floor; real runs use the default 32
(the engine's `--min_budget`, recorded as `min_budget` in each run's `run_meta.json`).

## For Person 4: checkpoint selection

```sh
SIM_RESULTS=results SIM_MODEL=Qwen3-8B SIM_COST_TABLE=cost/cost_table.csv \
  python -m predictor.train ... --dev-scorer sim.dev_scorer:score
```
Returns the geometric mean over workloads of simulated dev tok/s (~6 s per call on synthetic
data). Dev logs have no vanilla runs, so without `SIM_COST_TABLE` the k = 0 option is off.
`run_all` expects exports at `predictors/<model>/{full,no_coverage,single_alpha,prompt_only}.npz`,
i.e. `--out predictors/<model>` in Person 4's trainer.

## For Person 2: cost table columns

`model, k, b, batch size, context length, total tokens read, cycle ms` (header case and spaces
don't matter). **Include k = 0 rows**: every adaptive policy can turn speculation off and needs its cost.

## How the simulator works (for the system section)

- **Lockstep batches.** Each cycle the policy picks one k for the whole batch and a budget per
  request (log rule 4: batch-mates draft and verify in the same forward passes, so they share k;
  b only changes which indices are read).
  So the interface is `choose(state) -> Decision(k, {request_id: b})`.
- **Outcomes.** "What would (k, b) accept here?" = that config's logged run of the same prompt,
  at the latest cycle whose context length ≤ the simulated one. If that config is missing, the
  k = 16 run at the same budget, truncated (shorter drafts are prefixes).
- **Inputs to policies** (coverage, hidden state) come from one reference run, (8, 5%), so every
  policy sees identical inputs at the same point. Hidden states carry forward from the last
  snapshot (`cycle % 4 == 0`), as in Person 4's trainer.
- **Equal work.** Every policy generates the same tokens per request: the mean output length
  across that prompt's logged configs.
- **Cost.** Per k: `cycle_ms = c0 + c_verify·ΣL + c_draft·k·Σ budget_tokens + c_batch·B`.
  Budget choice uses exact Dinkelbach iterations on tokens/ms for each k.
- **Online α** keeps decayed accept/reject counts per request and budget (λ = 0.9, prior 4:1).
  The scalar α passed to the predictor uses Person 3's exact update, so it matches training.
- **Oracle** scores every (k, b) by the accept count actually logged for it at that point.
- **CIs** bootstrap over batches (paired across policies), since batch-mates are correlated.

Synthetic check: replaying each fixed config reproduces measured tok/s within 0.3% for every
model, workload and config. On real logs this check also absorbs real timing noise.

## Decisions to confirm with the team

1. **Main figure: bars are all simulated.** The plan says fixed policies come from real runs.
   But sampled runs differ in length (one long request dominates a batch's time), so measured
   fixed vs simulated adaptive isn't like-for-like. Measured values are overlaid as ◆ instead.
2. **Best fixed is selected on dev, not test**, so test numbers aren't tuned on test. `--split test` restores the plan's wording.
3. **Interface change**: `choose(state)` returns (k for the batch, b per request), not one (k, b).
4. **Matching is approximate** (different sampled traces per config). Say so next to the simulated results.
