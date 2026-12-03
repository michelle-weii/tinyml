"""How long requests are at each batch size (A100, plain decoding).  -> figures/a100/batch_context.csv

    python analysis/a100_batch_context.py

Per batch size, over math and code and 3 seeds: mean context per request, and mean context held by the whole batch, over decoding steps.
Explains the batch-size figure: drafting saves cache reads (grow with context per request) but costs compute per request.
"""
import numpy as np
import pandas as pd

rows = []
for bs, root in ((16, "a100/results"), (32, "a100/results_bs32"), (64, "a100/results_bs64"), (128, "a100/results_bs128")):
    for wl in ("math", "code"):
        for s in (0, 1, 2):
            d = pd.read_parquet(f"{root}/Qwen3-1.7B/{wl}/vanilla/seed{s}/test/positions.parquet", columns=["request_id", "batch_id", "cycle", "context_len"])
            d = d.drop_duplicates(["request_id", "cycle"])
            rows.append(dict(batch=bs, workload=wl, seed=s, context_per_request=d.context_len.mean(),
                             context_per_batch=d.groupby(["batch_id", "cycle"]).context_len.sum().mean()))
t = pd.DataFrame(rows).groupby("batch")[["context_per_request", "context_per_batch"]].mean().round(0).astype(int).reset_index()
t.to_csv("figures/a100/batch_context.csv", index=False)
print(t)
