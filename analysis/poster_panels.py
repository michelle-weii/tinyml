"""Column-shaped poster panels for one GPU type, from tables already in figures/<gpu>/ (no logs needed).

    python analysis/poster_panels.py a6000      # after why_speedup.py; -> figures/a6000/poster_table, poster_why (png, pdf)

poster_table  speedup over vanilla per method and workload, like-for-like (vanilla's time for the same tokens / the run's time)
poster_why    speedup against how much context the batch holds, 2 x 2
"""
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

GPU = sys.argv[1]
OUT = f"figures/{GPU}"
TAG = "Qwen3-1.7B · " + {"a6000": "A6000", "a100": "A100-80GB"}.get(GPU, GPU.upper()) + " · batch 16"
INK, MUTED, GRID, BLUE, ORANGE = "#191919", "#666666", "#e7e7e7", "#257de0", "#f47230"
WL = ["math", "AIME 2026", "code", "chat"]
BINS = ["<16K", "16-32K", "32-64K", "64-128K", ">128K"]
FIXED = "Best fixed (k, b) on dev"
ROWS = [("Learned", [("CoverSpec", "CoverSpec (full)"), ("CoverSpec, no coverage", "no coverage"),
                     ("CoverSpec, k only", "k only"), ("CoverSpec, b only", "b only")]),
        ("Baselines", [("Simple rule", "simple context rule"), ("Online α", "online acceptance rate"), (FIXED, "best fixed (k, b)")])]
plt.rcParams.update({"font.size": 13, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#c2c2c2",
                     "text.color": INK, "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED})


def save(fig, name):
    for ext in ("png", "pdf"):
        fig.savefig(f"{OUT}/{name}.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)


def poster_table(t):
    x = t.groupby(["workload", "method", "seed"])[["vanilla_ms", "ms"]].sum()
    like = (x.vanilla_ms / x.ms).groupby(["workload", "method"]).mean()
    n = sum(len(r) for _, r in ROWS) + len(ROWS) + 1
    fig, ax = plt.subplots(figsize=(7.4, 0.42 * n))
    ax.set_xlim(0, 1)
    ax.set_ylim(n, -0.8)
    ax.axis("off")
    cols = np.linspace(0.44, 0.94, 5)
    for c, h in zip(cols, ["math", "AIME", "code", "chat", "avg*"]):
        ax.text(c, 0.5, h, ha="center", va="center", color=MUTED, fontsize=12.5)
    ax.text(0.005, -0.35, TAG, va="center", color=INK, fontsize=12.5, fontweight="bold")
    ax.axhline(1, color="#c2c2c2", lw=1)
    y = 1
    for group, rows in ROWS:
        ax.text(0.005, y + 0.55, group, va="center", color=MUTED, fontsize=11.5)
        y += 1
        for m, label in rows:
            main = m == "CoverSpec"
            if main:
                ax.axhspan(y + 0.03, y + 0.97, color=BLUE, alpha=0.12, lw=0)
            ax.text(0.03, y + 0.5, label, va="center", fontweight="bold" if main else "normal")
            vals = [like[w, m] for w in WL]
            vals.append(np.exp(np.mean(np.log([like[w, m] for w in ("math", "code", "chat")]))))
            for i, (c, v) in enumerate(zip(cols, vals)):
                slow = v < 0.9
                ax.text(c, y + 0.5, f"{v:.2f}x", ha="center", va="center",
                        fontweight="bold" if main or i == 4 or slow else "normal", color="#b3261e" if slow else INK)
            y += 1
    ax.axhline(n, color="#c2c2c2", lw=1)
    save(fig, "poster_table")
    print(like.unstack("workload")[WL].round(2))


def poster_why(t):
    x = t.groupby(["workload", "method", "seed", "bin"])[["vanilla_ms", "ms"]].sum()
    s = (x.vanilla_ms / x.ms).groupby(["workload", "method", "bin"]).mean()
    fig, axes = plt.subplots(2, 2, figsize=(7.4, 5.6), sharex=True, sharey=True)
    for ax, w in zip(axes.flat, WL):
        ax.axhline(1, color=MUTED, lw=1.2, zorder=1)
        for m, c, lab in ((FIXED, ORANGE, "best fixed (k, b)"), ("CoverSpec", BLUE, "CoverSpec")):
            ax.plot(range(len(BINS)), s[w, m].reindex(BINS), color=c, lw=2.6, marker="o", ms=9, mec="white", mew=1.4, label=lab, zorder=3)
        ax.set_title(w, loc="left", fontsize=14, color=INK)
        ax.set_xticks(range(len(BINS)), [b.replace("K", "") for b in BINS], fontsize=11)
        ax.set_xlim(-0.35, len(BINS) - 0.65)
        ax.grid(axis="y", color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        ax.tick_params(length=0)
    axes[1, 1].text(1.55, 1.33, "chat answers are short:\nthe batch never\ngets past 32K", fontsize=11, color=MUTED, va="center")
    axes[0, 0].text(4.3, 1.02, "vanilla", fontsize=10.5, color=MUTED, ha="right", va="bottom")
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h[::-1], l[::-1], frameon=False, ncol=2, loc="upper center", bbox_to_anchor=(0.53, 1.04))
    fig.text(0.01, 1.09, TAG, fontsize=13, fontweight="bold", color=INK, ha="left")
    fig.supylabel("speedup over vanilla", fontsize=13, color=MUTED)
    fig.supxlabel("context held by the whole batch (thousands of tokens)", fontsize=13, color=MUTED)
    fig.tight_layout()
    save(fig, "poster_why")


t = pd.read_csv(f"{OUT}/why_speedup.csv")
poster_table(t)
poster_why(t)
