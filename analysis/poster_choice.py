"""Poster panel: how often CoverSpec speculates, by how much context the batch holds (from figures/<gpu>/why_speedup.csv).

    python analysis/poster_choice.py a6000      # -> figures/a6000/poster_choice (png, pdf)

Bars: % of CoverSpec's steps (all 3 seeds pooled) that speculated (k > 0), per batch-context bin.
Gray shading: where the dev-tuned simple rule speculates (from 32K of batch context; 16K for chat).
Same style and width as analysis/poster_panels.py.
"""
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

GPU = sys.argv[1] if len(sys.argv) > 1 else "a6000"
OUT = f"figures/{GPU}"
TAG = "Qwen3-1.7B · " + {"a6000": "A6000", "a100": "A100-80GB"}.get(GPU, GPU.upper()) + " · batch 16"
INK, MUTED, GRID, BLUE, RULE = "#191919", "#666666", "#e7e7e7", "#257de0", "#ececec"
WL = ["math", "AIME 2026", "code", "chat"]
BINS = ["<16K", "16-32K", "32-64K", "64-128K", ">128K"]
EDGES = [0, 16e3, 32e3, 64e3, 128e3]
RULES = {"a6000": "figures/granularity/rule_choice.csv", "a100": "a100/figures/granularity/rule_choice.csv"}[GPU]
_r = pd.read_csv(RULES)
CUT = {w: int(_r[(_r.model == "Qwen3-1.7B") & (_r.workload == w)].min_total_context.iloc[0]) for w in ("math", "code", "chat")}
CUT["AIME 2026"] = CUT["math"]                                   # AIME runs use the math rule
RULE_FROM = {w: sum(e <= c for e in EDGES) - 1 for w, c in CUT.items()}   # first bin the rule speculates in (bin edges)
plt.rcParams.update({"font.size": 13, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#c2c2c2",
                     "text.color": INK, "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED})

t = pd.read_csv(f"{OUT}/why_speedup.csv")
c = t[t.method == "CoverSpec"].groupby(["workload", "bin", "speculating"]).steps.sum().unstack(fill_value=0)
share = 100 * c[True] / (c[True] + c[False])

fig, axes = plt.subplots(1, 4, figsize=(7.4, 2.7), sharey=True)
for ax, w in zip(axes, WL):
    s = share[w].reindex(BINS)
    ax.axvspan(RULE_FROM[w] - 0.5, len(BINS) - 0.5, color=RULE, lw=0, zorder=0)
    x = [i for i, v in enumerate(s) if pd.notna(v)]
    ax.bar(x, s.dropna(), width=0.72, color=BLUE, zorder=2)
    for i in x:
        ax.text(i, s.iloc[i] + 3, f"{s.iloc[i]:.0f}", ha="center", va="bottom", fontsize=8, color=INK)
    ax.set_title(w, loc="left", fontsize=13, color=INK)
    ax.set_xticks(range(len(BINS)), [b.replace("K", "") for b in BINS], fontsize=8.5, rotation=45)
    ax.set_xlim(-0.6, len(BINS) - 0.4)
    ax.set_ylim(0, 112)
    ax.set_yticks([0, 50, 100])
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)
axes[3].text(3, 50, "never gets\npast 32K", ha="center", va="center", fontsize=9.5, color=MUTED)
axes[0].set_ylabel("% of steps\nCoverSpec speculates")
fig.supxlabel("context held by the whole batch (thousands of tokens)", fontsize=11.5, color=MUTED, y=0.02)
fig.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=BLUE), plt.Rectangle((0, 0), 1, 1, color=RULE)],
           labels=["CoverSpec (learned)", "where the simple rule speculates (tuned on dev)"],
           frameon=False, ncol=2, fontsize=10, loc="upper center", bbox_to_anchor=(0.53, 1.1))
fig.tight_layout()
fig.text(0.01, 1.13, TAG, fontsize=12, fontweight="bold", color=INK, ha="left")
for ext in ("png", "pdf"):
    fig.savefig(f"{OUT}/poster_choice.{ext}", dpi=300, bbox_inches="tight")
print(share.unstack("bin")[BINS].round(0))
