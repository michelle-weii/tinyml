"""Live results at larger batches (jobs/bigbatch/): speedups paired by seed, and the poster figure.

    python analysis/bigbatch_table.py          # needs only summary.json files; writes figures/bigbatch/

Speedup = tok/s over cycle time divided by vanilla's at the same seed, batch size and GPU (all from the same
results root). Over seeds: mean and range. The two questions:
  1. does CoverSpec's lead over fixed configs and the simple rule grow with batch size?
  2. do coverage (vs no coverage) and adapting b (k+b vs k only) start to pay off at batch 64?
"""
import glob
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOTS = {16: "results_bs16_a100", 32: "results_bs32", 64: "results_bs64", 128: "results_bs128"}
MODEL = "Qwen3-1.7B"
NAMES = [("live_coverspec_k0-4-8_v2", "CoverSpec (k+b)"),
         ("live_coverspec_k0-4-8_no_coverage_v2", "CoverSpec, no coverage"),
         ("live_coverspec_k0-4-8_b10_v2", "k only (b = 10%)"),
         ("live_rule_", "simple rule (dev-tuned)"),
         ("fixed_dev", "fixed config chosen on dev"),
         ("fixed_k8_b5", "SparseSpec default (k8/b5)"),
         ("fixed_k4_b20", "fixed k4/b20")]
DEV = {w: v["policy"] for w, v in json.load(open("figures/sim/best_fixed.json"))[MODEL].items()}


def tps(d):
    return json.load(open(os.path.join(d, "summary.json")))["tok_per_s_cycles"]


def collect():
    rows = []
    for bs, root in ROOTS.items():
        for done in glob.glob(f"{root}/{MODEL}/*/*/seed*/test/DONE"):
            d = os.path.dirname(done)
            wl, pol, seed = d.split(os.sep)[-4], d.split(os.sep)[-3], int(d.split(os.sep)[-2][4:])
            van = f"{root}/{MODEL}/{wl}/vanilla/seed{seed}/test"
            if pol == "vanilla" or not os.path.exists(f"{van}/DONE"):
                continue
            name = next((n for key, n in NAMES if pol.startswith(key)), None)
            if pol == DEV.get(wl):
                name = "fixed config chosen on dev"
            if name is None:
                continue
            rows.append(dict(batch_size=bs, workload=wl, policy=name, run=pol, seed=seed, speedup=tps(d) / tps(van)))
    return pd.DataFrame(rows)


def main():
    os.makedirs("figures/bigbatch", exist_ok=True)
    df = collect()
    if df.empty:
        raise SystemExit("no finished big-batch runs yet (jobs/bigbatch/)")
    df.to_csv("figures/bigbatch/runs.csv", index=False)
    t = (df.groupby(["batch_size", "workload", "policy"]).speedup
         .agg(mean="mean", lo="min", hi="max", seeds="count").reset_index())
    t.to_csv("figures/bigbatch/bigbatch_table.csv", index=False)
    print(t.round(3).to_string(index=False))
    # paired differences that answer question 2 (same seed, same batch size)
    pairs = []
    for (bs, wl, seed), g in df.groupby(["batch_size", "workload", "seed"]):
        s = g.set_index("policy").speedup
        for a, b, label in [("CoverSpec (k+b)", "CoverSpec, no coverage", "coverage gain %"),
                            ("CoverSpec (k+b)", "k only (b = 10%)", "adapting-b gain %"),
                            ("CoverSpec (k+b)", "simple rule (dev-tuned)", "vs simple rule %")]:
            if a in s and b in s:
                pairs.append(dict(batch_size=bs, workload=wl, seed=seed, comparison=label, pct=100 * (s[a] / s[b] - 1)))
    if pairs:
        p = pd.DataFrame(pairs).groupby(["comparison", "batch_size", "workload"]).pct.agg(["mean", "min", "max", "count"])
        p.to_csv("figures/bigbatch/paired_gains.csv")
        print(p.round(2).to_string())

    # figure: geomean over math and code of the seed-mean speedup, per policy, vs batch size
    colors = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2"]
    mc = t[t.workload.isin(["math", "code"])]
    geo = (mc.groupby(["batch_size", "policy"])["mean"].apply(lambda x: float(np.exp(np.log(x).mean())) if len(x) == 2
                                                               else np.nan).dropna().reset_index())
    fig, ax = plt.subplots(figsize=(5.6, 3.4))
    for color, (_, name) in zip(colors, NAMES):
        p = geo[geo.policy == name].sort_values("batch_size")
        if p.empty:
            continue
        ax.plot(p.batch_size, p["mean"], "-o", color=color, lw=2, ms=6, label=name)
    ax.axhline(1.0, color="#999999", lw=0.8)
    ax.set_xscale("log", base=2)
    ax.set_xticks(sorted(ROOTS))
    ax.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax.set_xlabel("batch size (live, Qwen3-1.7B, A100-80GB)")
    ax.set_ylabel("speedup over vanilla\n(geomean of math and code, seed mean)")
    ax.grid(axis="y", color="#e5e5e5", lw=0.6)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, fontsize=7, loc="center left", bbox_to_anchor=(1.0, 0.5))
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(f"figures/bigbatch/fig_live_vs_batch.{ext}", bbox_inches="tight", dpi=150)
    print("wrote figures/bigbatch/")


if __name__ == "__main__":
    main()
