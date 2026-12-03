"""A100 speedup over vanilla by batch size (separate A100 pipeline), paired by seed.  -> figures/a100/batch_sizes.csv

    python analysis/a100_batch_sizes.py

speedup   = tokens/s divided by vanilla's tokens/s (raw; depends on how long the sampled answers happened to be)
adjusted  = vanilla's time for exactly the tokens the run produced / the run's time, as in why_speedup.py and the batch-16 table.
            Math and code only. Vanilla's step time is linear in batch context and active requests. One fit per batch size, over all
            math and code vanilla runs, scaled to the vanilla run of the same workload and seed. (A fit per run, as in why_speedup.py,
            gives the same numbers up to batch 64, but fails at batch 128: there the vanilla requests of a code run all end together,
            so the cost per active request can't be told apart from the constant, and some step times come out negative.)

The output cap differs by batch size (CAP): only 16 and 32 are directly comparable. Chat has no batch 128. The rule on chat is "never speculate" = vanilla.
"""
import csv
import json
import os
import sys

import numpy as np
import pandas as pd

sys.argv[1:] = ["a100"]                                # gpu_results.py, imported by why_speedup.py, reads the GPU from argv
from why_speedup import design, steps  # noqa: E402

M, P, V2 = "Qwen3-1.7B", "a100", "live_coverspec_k0-4-8"
BEST = {w: v["policy"] for w, v in json.load(open(f"{P}/best_fixed.json"))[M].items()}
RULE = {r["workload"]: "vanilla" if int(r["k"]) == 0 else f"live_rule_k{r['k']}_b{round(float(r['b']) * 100)}_ctx{r['min_total_context']}_v2"
        for r in csv.DictReader(open(f"{P}/figures/granularity/rule_choice.csv")) if r["model"] == M}
CAP = {16: 16384, 32: 16384, 64: 8192, 128: 3072}      # max output tokens per request, lowered at big batches to fit in GPU memory
METHODS = {"CoverSpec": lambda w: f"{V2}_v2", "no coverage": lambda w: f"{V2}_no_coverage_v2", "k only": lambda w: f"{V2}_b10_v2",
           "simple rule": lambda w: RULE[w], "best fixed": lambda w: BEST[w]}


def run(bs, kind, wl, label, s):
    root = f"results_bs{bs}" if bs > 16 else ("results" if label == "vanilla" else kind)
    return f"{P}/{root}/{M}/{wl}/{label}/seed{s}/test"


def tps(d):
    return json.load(open(f"{d}/summary.json"))["tok_per_s_cycles"] if os.path.exists(f"{d}/summary.json") else np.nan


rows = []
for bs in (16, 32, 64, 128):
    van = {(wl, s): steps(run(bs, "results", wl, "vanilla", s)) for wl in ("math", "code") for s in (0, 1, 2)}
    fit = pd.concat([g[g.ms < g.ms.quantile(0.999)] for g in van.values()])
    coef = np.linalg.lstsq(design(fit), fit.ms, rcond=None)[0]
    for wl in ("math", "code", "chat"):
        for s in (0, 1, 2):
            v = tps(run(bs, "results", wl, "vanilla", s))
            if wl != "chat":
                scale = van[wl, s].ms.sum() / (design(van[wl, s]) @ coef).sum()
                assert abs(scale - 1) < 0.1, (bs, wl, s, scale)
            for m, f in METHODS.items():
                d = run(bs, "results_control" if m == "best fixed" else "results_live", wl, f(wl), s)
                x, adj = tps(d), np.nan
                if wl != "chat":
                    g = steps(d)
                    step_ms = scale * (design(g) @ coef)
                    assert step_ms.min() > 0, d
                    adj = (g.tokens / g.n * step_ms).sum() / g.ms.sum()
                rows.append(dict(batch=bs, max_output=CAP[bs], workload=wl, seed=s, method=m, vanilla_tok_s=v, tok_s=x, speedup=x / v, adjusted=adj))
t = pd.DataFrame(rows)
os.makedirs("figures/a100", exist_ok=True)
t.dropna(subset=["speedup"]).to_csv("figures/a100/batch_sizes.csv", index=False)
print(t.groupby(["workload", "batch", "method"]).speedup.agg(["mean", "min", "max", "count"]).round(2).unstack("method")["mean"][list(METHODS)])
print(t.groupby(["workload", "batch", "method"]).speedup.count().unstack("method")[list(METHODS)])
print(t.drop_duplicates(["workload", "batch", "seed"]).groupby(["workload", "batch"]).vanilla_tok_s.mean().unstack("batch").round(0))
g = t.groupby(["batch", "workload", "method"]).speedup.mean().unstack("workload")
print("geomean math+code\n", np.sqrt(g.math * g.code).unstack("method")[list(METHODS)].round(2))
a = t.groupby(["batch", "workload", "method"]).adjusted.mean().unstack("workload")
print("adjusted, math\n", a.math.unstack("method")[list(METHODS)].round(2), "\nadjusted, code\n", a.code.unstack("method")[list(METHODS)].round(2))
print("geomean math+code+chat\n", np.cbrt(g.math * g.code * g.chat).unstack("method")[list(METHODS)].round(2))
