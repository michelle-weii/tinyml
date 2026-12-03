"""One batch of one live CoverSpec run, per step, for the poster's live-run figure.

    python analysis/live_trace.py      # -> figures/a6000/live_trace.csv (every step of one batch), prints all batches

Default: the current CoverSpec (k in {0, 4, 8}), Qwen3-1.7B, math, seed 0, A6000; the same batch number as the earlier figure (6).
"""
import sys

import pandas as pd

RUN = "results_live/Qwen3-1.7B/math/live_coverspec_k0-4-8_v2/seed0/test"
BATCH = int(sys.argv[1]) if len(sys.argv) > 1 else 6
import pyarrow.parquet as pq  # noqa: E402

names = pq.ParquetFile(f"{RUN}/positions.parquet").schema_arrow.names
print(names)
cov = [c for c in names if c.startswith("cov") or "coverage" in c]
d = pd.read_parquet(f"{RUN}/positions.parquet", columns=["request_id", "batch_id", "cycle", "k", "b", "emitted", "context_len", "cycle_time_ms"] + cov)
d = d.drop_duplicates(["batch_id", "request_id", "cycle"])
if "coverage" not in d:
    d["coverage"] = [getattr(r, f"cov_{int(round(r.b * 100))}", None) if r.k else None for r in d.itertuples()]
g = d.groupby(["batch_id", "cycle"]).agg(k=("k", "first"), n=("request_id", "nunique"), b=("b", "mean"), tokens=("emitted", "mean"),
                                         coverage=("coverage", "mean"), context=("context_len", "sum"), ms=("cycle_time_ms", "first")).reset_index()
for bid, x in g.groupby("batch_id"):
    print(bid, "steps", len(x), "switches", int((x.k.diff().fillna(0) != 0).sum()), "first on", x.cycle[x.k > 0].min(),
          "ctx there", x.context[x.k > 0].min(), dict(x.k.value_counts()))
ids = sorted(g.batch_id.unique(), key=lambda s: (len(str(s)), str(s)))
bid = next(i for i in ids if str(i).split("-")[-1].lstrip("batch_") == str(BATCH) or str(i) == str(BATCH))
x = g[g.batch_id == bid].drop(columns="batch_id")
x.round(4).to_csv("figures/a6000/live_trace.csv", index=False)
x["phase"] = pd.cut(x.cycle, 8)
print(x.groupby(["phase", "k"], observed=True).agg(steps=("n", "size"), n=("n", "mean"), b=("b", "mean"), tokens=("tokens", "mean"), cov=("coverage", "mean"), ctx=("context", "mean"), ms=("ms", "mean")).round(3).to_string())
