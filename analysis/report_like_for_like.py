"""Like-for-like versions of the two report experiments (analysis/report_extras.py has the raw tokens/s versions).

    python analysis/report_like_for_like.py     # needs the per-step logs (positions.parquet), so run it on the cluster
    -> figures/report_extras/rule_transfer_like_for_like.md, costsq_like_for_like.md, like_for_like.csv

Like-for-like = vanilla's time for exactly the tokens a run produced / the run's time, which removes the luck of answer length.
Same method as the README tables: vanilla's step time is linear in batch context and active requests.
  rule transfer (batch 16): one fit per vanilla run, as in why_speedup.py
  timing model (batch 16-128): one fit per batch size over the math and code vanilla runs, scaled to each run, as in a100_batch_sizes.py
"""
import os
import sys

import numpy as np
import pandas as pd

sys.argv[1:] = ["a100"]                                # gpu_results.py, imported by why_speedup.py, reads the GPU from argv
from why_speedup import design, steps  # noqa: E402

M, OUT, SEEDS = "Qwen3-1.7B", "figures/report_extras", (0, 1, 2)
V2 = "live_coverspec_k0-4-8_v2"
rows = []


def fit(g):
    g = g[g.ms < g.ms.quantile(0.999)]
    return np.linalg.lstsq(design(g), g.ms, rcond=None)[0]


def add(experiment, gpu, bs, wl, s, method, g, vanilla_ms):
    assert vanilla_ms.min() > 0, (experiment, gpu, bs, wl, s, method)
    v, on = g.tokens / g.n * vanilla_ms, g.k > 0
    # time lost against vanilla (negative = saved), as % of vanilla's time, split by whether the step speculated
    lost = {f"lost_pct_{name}": 100 * (g.ms[x].sum() - v[x].sum()) / v.sum() for name, x in (("off", ~on), ("on", on))}
    rows.append(dict(experiment=experiment, gpu=gpu, batch=bs, workload=wl, seed=s, method=method,
                     like_for_like=v.sum() / g.ms.sum(), share_speculating=on.mean(),
                     speed_off=v[~on].sum() / g.ms[~on].sum(), speed_on=v[on].sum() / g.ms[on].sum() if on.any() else np.nan, **lost))


def cell(t):
    return f"{t.like_for_like.mean():.2f}x ({t.like_for_like.min():.2f}-{t.like_for_like.max():.2f})" if len(t) else ""


# 1. the simple rule with the other GPU's threshold (None = never speculate = the vanilla run)
RULE = {("A6000", "math"): (32768, 32768), ("A6000", "code"): (32768, 65536), ("A6000", "chat"): (16384, None),
        ("A100", "math"): (32768, 32768), ("A100", "code"): (65536, 32768), ("A100", "chat"): (None, 16384)}
for (gpu, wl), (own, other) in RULE.items():
    p = "a100/" if gpu == "A100" else ""
    for s in SEEDS:
        coef = fit(steps(f"{p}results/{M}/{wl}/vanilla/seed{s}/test"))
        for method, label in (("own", own), ("other", other), ("CoverSpec", V2)):
            if label is None:
                rows.append(dict(experiment="rule_transfer", gpu=gpu, batch=16, workload=wl, seed=s, method=method,
                                 like_for_like=1.0, share_speculating=0.0))
                continue
            label = label if method == "CoverSpec" else f"live_rule_k4_b10_ctx{label}_v2"
            g = steps(f"{p}results_live/{M}/{wl}/{label}/seed{s}/test")
            add("rule_transfer", gpu, 16, wl, s, method, g, design(g) @ coef)

# 2. CoverSpec with the linear timing model vs with the batch-squared term
for bs in (16, 64, 128):
    root, van = (f"a100/results_bs{bs}",) * 2 if bs > 16 else ("a100/results_live", "a100/results")
    v = {(wl, s): steps(f"{van}/{M}/{wl}/vanilla/seed{s}/test") for wl in ("math", "code") for s in SEEDS}
    coef = fit(pd.concat([g[g.ms < g.ms.quantile(0.999)] for g in v.values()]))
    for (wl, s), gv in v.items():
        scale = gv.ms.sum() / (design(gv) @ coef).sum()
        assert abs(scale - 1) < 0.1, (bs, wl, s, scale)
        for method, label in (("linear", V2), ("squared", V2 + "_costsq")):
            g = steps(f"{root}/{M}/{wl}/{label}/seed{s}/test")
            add("timing_model", "A100", bs, wl, s, method, g, scale * (design(g) @ coef))

t = pd.DataFrame(rows)
os.makedirs(OUT, exist_ok=True)
t.round(4).to_csv(f"{OUT}/like_for_like.csv", index=False)

r = t[t.experiment == "rule_transfer"]
name = lambda c: "never" if c is None else f"{c // 1024}K"
lines = ["| GPU | workload | rule, own threshold | rule, other GPU's threshold | CoverSpec |", "|---|---|---|---|---|"]
for (gpu, wl), (own, other) in RULE.items():
    x = {m: r[(r.gpu == gpu) & (r.workload == wl) & (r.method == m)] for m in ("own", "other", "CoverSpec")}
    lines.append(f"| {gpu} | {wl} | {name(own)}: {cell(x['own'])} | "
                 + ("same" if own == other else f"{name(other)}: {cell(x['other'])}") + f" | {cell(x['CoverSpec'])} |")
lines += ["", "Qwen3-1.7B, batch 16. Like-for-like speedup over vanilla, mean (range) over 3 seeds."]
open(f"{OUT}/rule_transfer_like_for_like.md", "w").write("\n".join(lines) + "\n")
print("\n".join(lines), "\n")

c = t[t.experiment == "timing_model"]
lines = ["| batch | workload | linear timing model | + batch-squared term | steps speculating, linear | steps speculating, + squared |",
         "|---|---|---|---|---|---|"]
for (bs, wl), x in c.groupby(["batch", "workload"], sort=False):
    a, b = x[x.method == "linear"], x[x.method == "squared"]
    lines.append(f"| {bs} | {wl} | {cell(a)} | {cell(b)} | {a.share_speculating.mean():.0%} | {b.share_speculating.mean():.0%} |")
lines += ["", "Qwen3-1.7B, A100. Only the timing model differs. Like-for-like speedup over vanilla, mean (range) over 3 seeds."]
open(f"{OUT}/costsq_like_for_like.md", "w").write("\n".join(lines) + "\n")
print("\n".join(lines), "\n")

print("where the time goes (mean of 3 seeds)\n", c.groupby(["batch", "workload", "method"], sort=False)[
    ["speed_off", "speed_on", "lost_pct_off", "lost_pct_on"]].mean().round(2).to_string(), "\n")
g = c.pivot_table(index=["batch", "seed"], columns=["method", "workload"], values="like_for_like")
g = pd.DataFrame({m: np.sqrt(g[m].math * g[m].code) for m in ("linear", "squared")})
g["change_pct"] = 100 * (g.squared / g.linear - 1)
print("geomean of math and code, paired by seed\n", g.round(3).to_string())
print(g.groupby("batch").agg(["mean", "min", "max"]).round(3).to_string())
