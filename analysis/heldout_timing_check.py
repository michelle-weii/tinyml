"""Does the A6000 timing model depend on having seen the test prompts? (CPU, a few minutes; run where the logs are)

    python analysis/heldout_timing_check.py      # -> figures/paper/heldout_timing.csv

cost_v2/Qwen3-1.7B.json (used by every A6000 live run) was fitted to step times from fixed-config and vanilla runs on
the test prompts. This refits the same model on the train and dev prompts only (results/, A6000, same engine) and
scores both models on the test-prompt steps. If the held-out model predicts test step times about as well, and its
coefficients are close, fitting on test step times did not help CoverSpec. Only timing is involved either way: the
fit never sees which tokens were accepted.
"""
import glob
import json
import os
import sys

import numpy as np
import pandas as pd

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
from engine.live_cost import cost_rows  # noqa: E402
from sim.cost import CostModel  # noqa: E402

M = "Qwen3-1.7B"


def rows(splits):
    frames = []
    for split in splits:
        for meta in sorted(glob.glob(f"results/{M}/*/*/seed*/{split}/run_meta.json")):
            d = os.path.dirname(meta)
            m = json.load(open(meta))
            if m.get("live") or "A6000" not in m.get("gpu", "") or not os.path.exists(f"{d}/positions.parquet"):
                continue
            frames.append(cost_rows(d))
    if not frames:
        raise SystemExit(f"no A6000 runs with logs for {splits}; run from the repo root on the cluster")
    return pd.concat(frames, ignore_index=True)


test = rows(["test", "test_unseen"])
used = CostModel.from_json(f"cost_v2/{M}.json")
held = CostModel.fit(rows(["train", "dev"]), used.min_budget)

out = []
for k, part in test.groupby("k"):
    k = int(k)
    if not (used.has(k) and held.has(k)):
        continue
    real = part.cycle_ms.to_numpy()
    for name, model in (("fitted on test (used)", used), ("fitted on train+dev", held)):
        pred = np.array([model.cycle_ms_from_reads(k, r.tokens_read, r.verify_tokens, r.batch_size)
                         for r in part.itertuples()])
        err = (pred - real) / real
        out.append(dict(k=k, model=name, steps=len(part), signed_err=err.mean(), abs_err=np.abs(err).mean(),
                        **dict(zip(["c0_ms", "ms_per_verify_token", "ms_per_draft_token", "ms_per_request"],
                                   model.coefficients[k]))))
t = pd.DataFrame(out)
os.makedirs("figures/paper", exist_ok=True)
t.to_csv("figures/paper/heldout_timing.csv", index=False)
print(t.round(6).to_string(index=False))
print("-> figures/paper/heldout_timing.csv")
