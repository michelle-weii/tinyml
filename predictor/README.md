# Person 4 acceptance predictor

## Execution plan

1. Use Person 3's synthetic traces and checker to exercise the feature loader.
2. Give the runner the hidden-state reducer for real traces. Once a run has
   written `DONE`, reduce its snapshots before syncing the run. The reducer
   preserves the request and cycle keys, replaces the file atomically, and skips
   snapshots that are already 256-dimensional.
3. Train all four variants per model. Use the five-prompt real smoke test next,
   then run on the full train/dev traces when they are labeled.
4. Connect the dev replay scorer, select checkpoints, and hand the selected
   exports to Person 5 for held-out test replay. Use the replay results for the
   ablation table and the coverage discussion.

## Commands

Run from the repository root with NumPy, pandas, PyArrow, and Matplotlib installed.

```sh
python analysis/make_synthetic_logs.py --out synth --models both --prompts 2
python analysis/watch_logs.py --results synth/results --out synth/processed --once
python -m predictor.train --results synth/results --processed synth/processed \
  --model Qwen3-1.7B --out synth/predictors/Qwen3-1.7B --smoke
```

Repeat the training command with `--model Qwen3-8B` and a separate output directory.
Each invocation writes four NPZ models, `calibration.png`, and `metrics.json`.
Smoke mode selects by dev binary cross-entropy. Its metrics are pipeline checks.

For real logs, the runner calls `python -m predictor.reduce_hidden path/to/run/hidden.npz`
after engine completion and before sync. Train with the same command, point it
at the real results and processed directories, and replace `--smoke` with
`--dev-scorer MODULE:FUNCTION`. The supplied function receives a candidate
checkpoint path and returns simulated dev tokens per second for that checkpoint.
It should close over or otherwise configure the model's dev replay traces and cost
table. The function is called once per epoch and variant. The trainer reads
train/dev only. Production selection requires all nine configurations per workload
and seed for each split.

## Simulator handoff

`from predictor.model import Predictor` loads the export. Call
`Predictor(path).predict(hidden, coverage, alpha)` with a 256-element hidden
state, the three coverage values in 2%, 5%, 10% order, and the scalar
`alpha_online`. The output shape is `(3, 16)` for one request or
`(batch, 3, 16)` for a batch. For a draft of length k, use the first k
probabilities at the chosen budget. The expected number emitted before the
end-of-generation boundary is one plus the sum of their cumulative products.

Use the latest available hidden snapshot for the request, matching the trainer's
carry-forward from cycles divisible by four. Use current-cycle coverage and
causal acceptance history. For `prompt_only`, supply the cycle-zero hidden
state, coverage, and acceptance prior at every cycle to keep predictions fixed
throughout generation. Person 3's scalar acceptance prior is 0.8. Match their
0.9 decay update after observing each speculative cycle.

## Predictor methods draft

We freeze Qwen3 and train a two-layer MLP with a 32-unit ReLU hidden layer
separately for each Qwen3 size. The shared MLP scores three KV budgets using a
256-dimensional seeded Gaussian projection of the dense hidden state, the
candidate budget, the previous pass's attention coverage at that budget, and
causal acceptance history. We carry the latest hidden snapshot forward between
logged snapshots. For each budget, the output is 16 probabilities of accepting
a draft token conditional on acceptance of all previous positions. We minimize
binary cross-entropy over verified positions, including the first rejection.
We select checkpoints by simulated development throughput and inspect
reliability plots by budget on development prompts.

The no-coverage ablation removes the coverage input. Single-alpha reuses one
learned probability per budget across every position. Prompt-only holds the
predictor inputs at their prefill values. The final ablation table needs held-out
simulated tokens per second for each variant and the online-alpha baseline,
with results grouped by model and workload. The difference between full and
no-coverage estimates the value of coverage given the other predictor inputs.
