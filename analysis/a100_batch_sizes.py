"""A100 speedup over vanilla by batch size (separate A100 pipeline), paired by seed.  -> figures/a100/batch_sizes.csv

    python analysis/a100_batch_sizes.py

The output cap differs by batch size (CAP): only 16 and 32 are directly comparable. Chat has no batch 128. The rule on chat is "never speculate" = vanilla.
"""
import csv
import json
import os

import numpy as np
import pandas as pd

M, P, V2 = "Qwen3-1.7B", "a100", "live_coverspec_k0-4-8"
BEST = {w: v["policy"] for w, v in json.load(open(f"{P}/best_fixed.json"))[M].items()}
RULE = {r["workload"]: "vanilla" if int(r["k"]) == 0 else f"live_rule_k{r['k']}_b{round(float(r['b']) * 100)}_ctx{r['min_total_context']}_v2"
        for r in csv.DictReader(open(f"{P}/figures/granularity/rule_choice.csv")) if r["model"] == M}
CAP = {16: 16384, 32: 16384, 64: 8192, 128: 3072}      # max output tokens per request, lowered at big batches to fit in GPU memory
METHODS = {"CoverSpec": lambda w: f"{V2}_v2", "no coverage": lambda w: f"{V2}_no_coverage_v2", "k only": lambda w: f"{V2}_b10_v2",
           "simple rule": lambda w: RULE[w], "best fixed": lambda w: BEST[w]}


def tps(bs, kind, wl, label, s):
    root = f"results_bs{bs}" if bs > 16 else ("results" if label == "vanilla" else kind)
    f = f"{P}/{root}/{M}/{wl}/{label}/seed{s}/test/summary.json"
    return json.load(open(f))["tok_per_s_cycles"] if os.path.exists(f) else np.nan


rows = []
for bs in (16, 32, 64, 128):
    for wl in ("math", "code", "chat"):
        for s in (0, 1, 2):
            v = tps(bs, "results", wl, "vanilla", s)
            for m, f in METHODS.items():
                x = tps(bs, "results_control" if m == "best fixed" else "results_live", wl, f(wl), s)
                rows.append(dict(batch=bs, max_output=CAP[bs], workload=wl, seed=s, method=m, vanilla_tok_s=v, tok_s=x, speedup=x / v))
t = pd.DataFrame(rows)
os.makedirs("figures/a100", exist_ok=True)
t.dropna().to_csv("figures/a100/batch_sizes.csv", index=False)
print(t.groupby(["workload", "batch", "method"]).speedup.agg(["mean", "min", "max", "count"]).round(2).unstack("method")["mean"][list(METHODS)])
print(t.groupby(["workload", "batch", "method"]).speedup.count().unstack("method")[list(METHODS)])
print(t.drop_duplicates(["workload", "batch", "seed"]).groupby(["workload", "batch"]).vanilla_tok_s.mean().unstack("batch").round(0))
g = t.groupby(["batch", "workload", "method"]).speedup.mean().unstack("workload")
print("geomean math+code\n", np.sqrt(g.math * g.code).unstack("method")[list(METHODS)].round(2))
print("geomean math+code+chat\n", np.cbrt(g.math * g.code * g.chat).unstack("method")[list(METHODS)].round(2))
