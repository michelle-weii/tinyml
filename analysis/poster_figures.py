"""Poster figures from committed tables only (no logs needed).

    python analysis/poster_figures.py        # writes figures/poster/

fig_live_headline   live speedup over vanilla per workload: CoverSpec v2 (mean of 3 seeds, bar; range = whisker),
                    the fixed config chosen on dev (3-seed mean). Seed-paired: each seed vs vanilla at that seed.
                    Source: figures/live/live_table.csv (analysis/live_table.py).
"""
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

OUT = "figures/poster"
WORKLOADS = [("math", "math"), ("aime26", "AIME 2026\n(unseen)"), ("code", "code"), ("chat", "chat")]
SERIES = [("v2_mean", "CoverSpec (live, 3 seeds)", "#257de0"),
          ("dev_fixed_speedup", "best fixed (k, b) chosen on dev (3 seeds)", "#f47230")]
# SparseSpec's default k8/b5 has seed 0 only; its 1.60x on 1.7B chat is seed-0 luck (vanilla hit repetition
# loops that seed), so it is left out of the poster figure. Its numbers are in live_table.csv.
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})


def live_headline(table):
    models = ["Qwen3-1.7B", "Qwen3-8B"]
    fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.2), sharey=True)
    width, gap = 0.36, 0.04
    for ax, model in zip(axes, models):
        t = table[table.model == model].set_index("workload")
        x = np.arange(len(WORKLOADS))
        for i, (col, label, color) in enumerate(SERIES):
            ys = [t.loc[w, col] if w in t.index else np.nan for w, _ in WORKLOADS]
            pos = x + (i - 0.5) * (width + gap)
            ax.bar(pos, ys, width, color=color, label=label, edgecolor="white", linewidth=0.5)
            if col == "v2_mean":
                lo = [t.loc[w, "v2_min"] for w, _ in WORKLOADS]
                hi = [t.loc[w, "v2_max"] for w, _ in WORKLOADS]
                ax.vlines(pos, lo, hi, color="#191919", lw=1)
                for p, y, h in zip(pos, ys, hi):
                    ax.text(p, h + 0.02, f"{y:.2f}", ha="center", va="bottom", fontsize=6.5,
                            color="#191919")
        ax.axhline(1.0, color="#666666", lw=0.8, ls="--")
        ax.set_xticks(x, [lab for _, lab in WORKLOADS])
        ax.set_title(model, loc="left", fontsize=9)
        ax.grid(axis="y", color="#e5e5e5", lw=0.6)
        ax.set_axisbelow(True)
    axes[0].set_ylabel("decode speedup over vanilla\n(live, batch 16)")
    axes[0].set_ylim(0.4, 1.65)
    axes[1].legend(frameon=False, fontsize=7, loc="upper right")
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(OUT, f"fig_live_headline.{ext}"), bbox_inches="tight", dpi=200)
    plt.close(fig)


def main():
    os.makedirs(OUT, exist_ok=True)
    live_headline(pd.read_csv("figures/live/live_table.csv"))
    print(f"wrote {OUT}/")


if __name__ == "__main__":
    main()
