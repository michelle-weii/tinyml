"""Where does the speedup come from? Time saved against vanilla, split by how much context the batch holds. One GPU type.

    python analysis/why_speedup.py a6000      # -> figures/a6000/why_speedup.csv, fig_why_speedup.png/pdf

Batch context = tokens of context summed over the batch's active requests. For every step of a run we know its time and how
many tokens it produced. "Vanilla time" for the same tokens = (tokens / active requests) x the time of a vanilla step with
that context and batch size, from a linear fit to the vanilla run of the same workload and seed. Saved = vanilla - actual.
"""
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from gpu_results import BLUE, GPU, GRID, INK, M, MUTED, NAME, ORANGE, OUT, PRE, WL, methods, save
from live_table import run_dir, tps

EDGES = [0, 16e3, 32e3, 64e3, 128e3, 1e9]
BINS = ["<16K", "16-32K", "32-64K", "64-128K", ">128K"]
SHOW = {"CoverSpec": BLUE, "Simple rule": "#8c8c8c", "Best fixed (k, b) on dev": ORANGE}


def steps(d):
    x = pd.read_parquet(f"{d}/positions.parquet", columns=["request_id", "batch_id", "cycle", "k", "context_len", "batch_size",
                                                          "cycle_time_ms", "emitted"]).drop_duplicates(["request_id", "cycle"])
    g = x.groupby(["batch_id", "cycle"]).agg(k=("k", "first"), ms=("cycle_time_ms", "first"), n=("request_id", "size"),
                                             ctx=("context_len", "sum"), tokens=("emitted", "sum")).reset_index()
    g["bin"] = pd.cut(g.ctx, EDGES, labels=BINS, right=False)
    return g


def design(g):
    return np.column_stack([np.ones(len(g)), g.ctx, g.n])


def main():
    rows = []
    for name, wl, sp in WL:
        for s in (0, 1, 2):
            v = run_dir(f"{PRE}results", M, wl, "vanilla", s, sp)
            gv = steps(v)
            fit = gv[gv.ms < gv.ms.quantile(0.999)]
            coef = np.linalg.lstsq(design(fit), fit.ms, rcond=None)[0]
            err = abs((design(gv) @ coef).sum() / gv.ms.sum() - 1)
            assert err < 0.02, (v, err)
            for m in methods():
                root, label = methods()[m]
                d = run_dir(PRE + ("results" if label(wl) == "vanilla" else root), M, wl, label(wl), s, sp)
                if not d:
                    continue
                g = steps(d)
                g["vanilla_ms"] = g.tokens / g.n * (design(g) @ coef)
                for (b, on), x in g.groupby(["bin", g.k > 0], observed=True):
                    rows.append(dict(workload=name, seed=s, method=m, bin=b, speculating=on, steps=len(x), ms=x.ms.sum(),
                                     vanilla_ms=x.vanilla_ms.sum(), measured_speedup=tps(d) / tps(v)))
    t = pd.DataFrame(rows)
    t.to_csv(f"{OUT}/why_speedup.csv", index=False)
    key = ["workload", "method"]
    tot = t.groupby(key + ["seed"]).agg(ms=("ms", "sum"), v=("vanilla_ms", "sum"), meas=("measured_speedup", "first"))
    tot["estimated"] = tot.v / tot.ms
    print("check: estimated vs measured speedup\n", tot.groupby(key)[["estimated", "meas"]].mean().round(3).to_string())
    like = tot.estimated.unstack("seed")
    like = pd.DataFrame(dict(mean=like.mean(axis=1), lo=like.min(axis=1), hi=like.max(axis=1)))
    names = [w for w, _, _ in WL]
    lines = ["| method | " + " | ".join(names) + " | average* |", "|---|" + "---|" * (len(names) + 1)]
    for m in methods():
        c = [like.loc[(w, m)] for w in names]
        avg = np.exp(np.mean([np.log(like.loc[(w, m), "mean"]) for w in ("math", "code", "chat")]))
        lines.append(f"| {m} | " + " | ".join(f"{x['mean']:.2f}x ({x.lo:.2f}-{x.hi:.2f})" for x in c) + f" | **{avg:.2f}x** |")
    lines += ["", "Like-for-like: vanilla's time for exactly the tokens each run produced, divided by the run's own time. Mean (range) over 3 seeds.",
              "*Geometric mean of math, code and chat."]
    open(f"{OUT}/table_like_for_like.md", "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))
    t["saved"] = t.vanilla_ms - t.ms
    denom = t.groupby(key + ["seed"]).vanilla_ms.transform("sum")
    t["saved_pct"] = 100 * t.saved / denom
    t["vshare"] = 100 * t.vanilla_ms / denom
    per = t.groupby(key + ["seed", "bin"], observed=True)[["saved_pct", "vshare", "ms", "vanilla_ms"]].sum().reset_index()
    per["speedup"] = per.vanilla_ms / per.ms
    pv = per.groupby(key + ["bin"], observed=True)[["speedup", "saved_pct", "vshare"]].mean()
    print(pv.round(2).unstack("bin").to_string())
    on = t.groupby(key + ["seed", "speculating"])[["saved_pct", "ms", "vanilla_ms"]].sum().reset_index()
    on["speedup"] = on.vanilla_ms / on.ms
    print(on.groupby(key + ["speculating"])[["saved_pct", "speedup"]].mean().round(2).to_string())
    off = t.groupby(key + ["seed", "bin"], observed=True).apply(lambda x: x[~x.speculating].steps.sum() / x.steps.sum(), include_groups=False)
    print("share of steps with speculation off\n", off.groupby(key + ["bin"], observed=True).mean().unstack("bin").round(2).to_string())

    fig, axes = plt.subplots(1, 4, figsize=(11, 2.9), sharey=True)
    for ax, (w, _, _) in zip(axes, WL):
        ax.axhline(1, color=MUTED, lw=1, zorder=1)
        for m in ("Best fixed (k, b) on dev", "CoverSpec"):
            x = pv.loc[(w, m)].speedup.reindex(BINS)
            ax.plot(range(len(BINS)), x, color=SHOW[m], lw=2, marker="o", ms=7, mec="white", mew=1.2, label=m, zorder=3)
        ax.set_xticks(range(len(BINS)), BINS, fontsize=7.5)
        ax.set_xlim(-0.35, len(BINS) - 0.65)
        ax.set_title(w, loc="left", fontsize=11, color=INK)
        ax.grid(axis="y", color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        ax.tick_params(length=0)
    axes[0].set_ylabel("speedup over vanilla")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h[::-1], l[::-1], frameon=False, fontsize=9.5, ncol=2, loc="upper right", bbox_to_anchor=(0.995, 1.0))
    fig.supxlabel("context held by the whole batch at that moment (tokens); mean of 3 seeds", fontsize=9.5, color=MUTED)
    fig.suptitle(f"Speculation loses time at short context and wins at long context (Qwen3-1.7B, {NAME})", x=0.01, ha="left", fontsize=12)
    fig.tight_layout()
    save(fig, "fig_why_speedup")


if __name__ == "__main__":
    main()
