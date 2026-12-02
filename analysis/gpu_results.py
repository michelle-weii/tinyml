"""Qwen3-1.7B live results for ONE GPU type: table and poster figures. Nothing is shared between the two GPUs.

    python analysis/gpu_results.py a6000     # -> figures/a6000/
    python analysis/gpu_results.py a100      # -> figures/a100/   (after jobs/a100_redo.sh has finished)

Batch 16, 16K output cap. Speedup = decode tok/s over vanilla at the same seed on the same GPU; mean and range over seeds.

runs.csv                  one row per method, workload and seed
table.md                  mean (range) per method and workload, geomean over math, code and chat
fig_methods.png/pdf       every method per workload: mean, and each seed as a small dot
fig_output_length.png/pdf speedup if outputs had stopped at 2K / 4K / 8K / 16K tokens (same runs, scored up to that point)
"""
import csv
import json
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from live_capped import CUTS, load, score  # noqa: E402
from live_table import run_dir, tps  # noqa: E402

M = "Qwen3-1.7B"
GPU = sys.argv[1]
PRE, BEST, RULES = {"a6000": ("", "figures/sim/best_fixed.json", "figures/granularity/rule_choice.csv"),
                    "a100": ("a100/", "a100/best_fixed.json", "a100/figures/granularity/rule_choice.csv")}[GPU]
NAME = {"a6000": "A6000", "a100": "A100"}[GPU]
OUT = f"figures/{GPU}"
WL = [("math", "math", "test"), ("AIME 2026", "math", "test_unseen"), ("code", "code", "test"), ("chat", "chat", "test")]
INK, MUTED, GRID, BLUE, ORANGE, GRAY = "#191919", "#666666", "#e7e7e7", "#257de0", "#f47230", "#8c8c8c"
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#c2c2c2",
                     "text.color": INK, "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED})


def methods():
    """name -> (results root, workload -> run label)"""
    best = json.load(open(BEST))[M]
    rule = {r["workload"]: f"live_rule_k{r['k']}_b{round(float(r['b']) * 100)}_ctx{r['min_total_context']}_v2"
            for r in csv.DictReader(open(RULES)) if r["model"] == M}
    v2 = "live_coverspec_k0-4-8"
    return {"CoverSpec": ("results_live", lambda w: f"{v2}_v2"),
            "CoverSpec, no coverage": ("results_live", lambda w: f"{v2}_no_coverage_v2"),
            "CoverSpec, k only": ("results_live", lambda w: f"{v2}_b10_v2"),
            "Simple rule": ("results_live", lambda w: rule[w]),
            "Online α": ("results_live", lambda w: "live_online_alpha_k0-4-8_v2"),
            "Best fixed (k, b) on dev": ("results_control", lambda w: best[w]["policy"])}


def collect():
    rows = []
    for name, wl, sp in WL:
        for s in (0, 1, 2):
            v = run_dir(f"{PRE}results", M, wl, "vanilla", s, sp)
            assert v, (name, s, "vanilla is missing")
            assert NAME in json.load(open(f"{v}/run_meta.json"))["gpu"]
            dv = load(v)
            base = {n: score(dv, n) for n in CUTS}
            for m, (root, label) in methods().items():
                d = run_dir(PRE + root, M, wl, label(wl), s, sp)
                if not d:
                    print(f"missing: {m}, {name}, seed {s}")
                    continue
                assert NAME in json.load(open(f"{d}/run_meta.json"))["gpu"], d
                x = load(d) if m in ("CoverSpec", "Best fixed (k, b) on dev") else None
                rows.append(dict(workload=name, seed=s, method=m, label=label(wl), vanilla_tok_s=tps(v), tok_s=tps(d),
                                 speedup=tps(d) / tps(v),
                                 **({f"speedup_{n // 1024}K": score(x, n) / base[n] for n in CUTS} if x is not None else {})))
    return pd.DataFrame(rows)


def table(t):
    g = t.groupby(["method", "workload"]).speedup.agg(["mean", "min", "max", "count"])
    names = [w for w, _, _ in WL]
    lines = ["| method | " + " | ".join(names) + " | average* |", "|---|" + "---|" * (len(names) + 1)]
    for m in methods():
        cells = []
        for w in names:
            if (m, w) not in g.index:
                cells.append("-")
                continue
            r = g.loc[(m, w)]
            cells.append(f"{r['mean']:.2f}x ({r['min']:.2f}-{r['max']:.2f})" + ("" if r["count"] == 3 else f", {int(r['count'])} seed(s)"))
        avg = np.exp(np.mean([np.log(g.loc[(m, w), "mean"]) for w in ("math", "code", "chat")]))
        lines.append(f"| {m} | " + " | ".join(cells) + f" | **{avg:.2f}x** |")
    van = t.drop_duplicates(["workload", "seed"]).groupby("workload").vanilla_tok_s.mean()
    lines += ["", f"Qwen3-1.7B on {NAME}, batch 16, 16K output cap. Mean speedup over vanilla at the same seed (range over 3 seeds).",
              "*Geometric mean of math, code and chat. Vanilla tok/s: " + ", ".join(f"{w} {van[w]:.0f}" for w in names) + "."]
    return "\n".join(lines) + "\n"


def fig_methods(t):
    ms = list(methods())
    fig, axes = plt.subplots(1, 4, figsize=(11, 3.1), sharey=True, sharex=True)
    for ax, (w, _, _) in zip(axes, WL):
        ax.axvline(1, color=MUTED, lw=1, zorder=1)
        for i, m in enumerate(ms):
            x = t[(t.workload == w) & (t.method == m)].speedup
            if x.empty:
                continue
            y, c = len(ms) - 1 - i, BLUE if m == "CoverSpec" else GRAY
            ax.plot([x.min(), x.max()], [y, y], color=c, lw=2, alpha=0.35, solid_capstyle="round", zorder=2)
            ax.scatter(x, [y] * len(x), s=14, color=c, alpha=0.55, lw=0, zorder=3)
            ax.scatter([x.mean()], [y], s=75, color=c, edgecolor="white", lw=1.5, zorder=4)
            ax.text(1.02, y, f"{x.mean():.2f}x", transform=ax.get_yaxis_transform(), va="center", ha="left", fontsize=9,
                    color=INK, fontweight="bold" if m == "CoverSpec" else "normal")
        ax.set_title(w, loc="left", fontsize=11, color=INK)
        ax.grid(axis="x", color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        ax.tick_params(length=0)
        ax.spines["left"].set_visible(False)
    axes[0].set_yticks(range(len(ms)), ms[::-1], color=INK)
    axes[0].set_ylim(-0.6, len(ms) - 0.4)
    fig.supxlabel("speedup over vanilla (large dot: mean of 3 seeds, small dots: each seed)", fontsize=9.5, color=MUTED)
    fig.suptitle(f"Live decode speedup, Qwen3-1.7B on {NAME}, batch 16", x=0.01, ha="left", fontsize=12)
    fig.tight_layout(w_pad=2.2)
    save(fig, "fig_methods")


def fig_output_length(t):
    fig, axes = plt.subplots(1, 4, figsize=(11, 2.9), sharey=True)
    cols = [f"speedup_{n // 1024}K" for n in CUTS]
    for ax, (w, _, _) in zip(axes, WL):
        ax.axhline(1, color=MUTED, lw=1, zorder=1)
        for m, c in (("Best fixed (k, b) on dev", ORANGE), ("CoverSpec", BLUE)):
            x = t[(t.workload == w) & (t.method == m)][cols]
            ax.fill_between(range(len(cols)), x.min(), x.max(), color=c, alpha=0.10, lw=0)
            ax.plot(range(len(cols)), x.mean(), color=c, lw=2, marker="o", ms=7, mec="white", mew=1.2, label=m, zorder=3)
        ax.set_xticks(range(len(cols)), [f"{n // 1024}K" for n in CUTS])
        ax.set_title(w, loc="left", fontsize=11, color=INK)
        ax.grid(axis="y", color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        ax.tick_params(length=0)
    axes[0].set_ylabel("speedup over vanilla")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h[::-1], l[::-1], frameon=False, fontsize=9.5, ncol=2, loc="upper right", bbox_to_anchor=(0.995, 1.0))
    fig.supxlabel("output length limit (tokens); line: mean of 3 seeds, band: range", fontsize=9.5, color=MUTED)
    fig.suptitle(f"Speculation pays off as outputs get longer (Qwen3-1.7B, {NAME})", x=0.01, ha="left", fontsize=12)
    fig.tight_layout()
    save(fig, "fig_output_length")


def save(fig, name):
    for ext in ("png", "pdf"):
        fig.savefig(f"{OUT}/{name}.{ext}", dpi=220, bbox_inches="tight")
    plt.close(fig)


def main():
    os.makedirs(OUT, exist_ok=True)
    t = collect()
    t.to_csv(f"{OUT}/runs.csv", index=False)
    open(f"{OUT}/table.md", "w").write(table(t))
    print(table(t))
    print(t[t.method.isin(["CoverSpec", "Best fixed (k, b) on dev"])].groupby(["workload", "method"], sort=False)
          [[f"speedup_{n // 1024}K" for n in CUTS]].mean().round(2).to_string())
    fig_methods(t)
    fig_output_length(t)


if __name__ == "__main__":
    main()
