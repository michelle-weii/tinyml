"""How well the A100 timing model predicts step time at each batch size, measured on the live A100 runs.

    python analysis/cost_by_batch.py          # CPU only, a few minutes; run where the logs are (the cluster)
    python analysis/cost_by_batch.py cost_a100/Qwen3-1.7B_sq.json      # the same check for another timing model

cost_a100/Qwen3-1.7B.json was fitted once on timing runs at batch 16, 32, 64 and 128 (jobs/bigbatch/refit.sbatch).
It reports one fit error over all of them, about 4-5%. This script breaks that down by batch size and k on the
A100 runs in Figure 3 (every policy, every seed), using the same rows as the fit (engine/live_cost.py).

    signed_err > 0   the model predicts steps slower than they really are
    signed_err < 0   the model predicts steps faster than they are; for k > 0, the policy
                     then thinks speculating is cheaper than it is and speculates too often

It also reports how often CoverSpec speculated at each batch size. If the k > 0 rows at batch 128 show a clearly
negative signed error that the smaller batches don't, that would explain why CoverSpec falls to 0.87x there.
-> a100/figures/cost_by_batch.csv (or cost_by_batch_<name>.csv for another timing model)
"""
import glob
import os
import sys

import numpy as np
import pandas as pd

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
from engine.live_cost import cost_rows  # noqa: E402
from sim.cost import CostModel  # noqa: E402

MODEL = "Qwen3-1.7B"
# the separate A100 pipeline that Figure 3 uses (analysis/a100_batch_sizes.py)
ROOTS = {16: ["a100/results", "a100/results_live", "a100/results_control"], 32: ["a100/results_bs32"],
         64: ["a100/results_bs64"], 128: ["a100/results_bs128"]}
COST = sys.argv[1] if len(sys.argv) > 1 else f"cost_a100/{MODEL}.json"
NAME = os.path.basename(COST)[:-5].replace(MODEL, "").strip("_")
OUT = "a100/figures/cost_by_batch" + (f"_{NAME}" if NAME else "") + ".csv"
cost = CostModel.from_json(COST)
print(f"timing model {COST}" + (" (with batch-squared term)" if cost.batch_squared else ""))

frames = []
for batch, roots in ROOTS.items():
    for path in sorted(p for root in roots for p in glob.glob(f"{root}/{MODEL}/*/*/seed*/test/positions.parquet")):
        run = os.path.dirname(path)
        if not os.path.exists(os.path.join(run, "DONE")):
            continue
        rows = cost_rows(run)
        rows["batch"], rows["policy"] = batch, run.split(os.sep)[-3]
        frames.append(rows)
        print(f"{run}: {len(rows)} steps")
if not frames:
    raise SystemExit("no finished runs found; run this from the repo root on the cluster")
rows = pd.concat(frames, ignore_index=True)
rows = rows[rows.k.map(cost.has)]
rows["pred_ms"] = [cost.cycle_ms_from_reads(int(r.k), r.tokens_read, r.verify_tokens, r.batch_size)
                   for r in rows.itertuples()]
rows["err"] = (rows.pred_ms - rows.cycle_ms) / rows.cycle_ms

table = (rows.groupby(["batch", "k"])
         .agg(steps=("err", "size"), mean_ms=("cycle_ms", "mean"), signed_err=("err", "mean"),
              abs_err=("err", lambda e: e.abs().mean()))
         .reset_index())
cs = rows[rows.policy == "live_coverspec_k0-4-8_v2"]
share = cs.groupby("batch").k.apply(lambda k: (k > 0).mean()).rename("coverspec_speculates")
table = table.merge(share, on="batch", how="left")
os.makedirs(os.path.dirname(OUT), exist_ok=True)
table.to_csv(OUT, index=False)
print(table.assign(signed_err=lambda t: (100 * t.signed_err).round(1).astype(str) + "%",
                   abs_err=lambda t: (100 * t.abs_err).round(1).astype(str) + "%",
                   coverspec_speculates=lambda t: (100 * t.coverspec_speculates).round(0).astype(str) + "%",
                   mean_ms=lambda t: t.mean_ms.round(1)).to_string(index=False))
print(f"-> {OUT}")
