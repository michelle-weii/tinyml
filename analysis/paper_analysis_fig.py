"""Report figure: why a better predictor or adaptive b has little room to help (simulated, batch 16-128).

    python analysis/paper_analysis_fig.py      # -> figures/paper/fig_analysis.{pdf,png}

(a) Oracle headroom (figures/headroom/headroom_geomean.csv, sim.headroom): the per-step oracle knows how many drafted
    tokens each step will accept; the weaker oracles know only the acceptance of nearby steps of the same request.
(b) Gain from adapting b on top of k (figures/kb_regime/kb_regime_geomean.csv, sim.kb_regime): k and b together vs
    k alone at the best fixed b, as KV reads take up more of a draft step (batch 16, 32, 64, 128; real KV cost).
"""
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

OUT = "figures/paper"
INK, MUTED, GRID = "#191919", "#666666", "#e7e7e7"
COLOR = {"Qwen3-1.7B": "#2f5bb7", "Qwen3-8B": "#c98a1b"}
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#b5b5b5",
                     "text.color": INK, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
                     "pdf.fonttype": 42})

fig, (a, b) = plt.subplots(1, 2, figsize=(7.0, 2.6), gridspec_kw=dict(width_ratios=[1.15, 1], wspace=0.32))

# (a) headroom
h = pd.read_csv("figures/headroom/headroom_geomean.csv").set_index(["model", "policy"]).geomean_speedup
order = ["oracle", "oracle_pm1", "oracle_pm2", "oracle_pm4", "oracle_pm16", "oracle_pm64", "oracle_request"]
labels = ["this\nstep", "±1", "±2", "±4", "±16", "±64", "whole\nrequest"]
for m, c in COLOR.items():
    y = [h[m, p] for p in order]
    a.plot(range(len(order)), y, "-o", color=c, lw=1.6, ms=4, label=f"{m.replace('Qwen3-', '')} oracle")
    a.axhline(h[m, "coverspec"], color=c, lw=1.1, ls="--")
    a.text(1.0, h[m, "coverspec"] - 0.008, f"CoverSpec {h[m, 'coverspec']:.2f}×", color=c, fontsize=7.5, ha="left", va="top")
    a.text(-0.15, y[0], f"{y[0]:.2f}×", color=c, fontsize=7.5, ha="right", va="center")
a.axhline(1.0, color="#9a9a9a", lw=0.8)
a.set_xticks(range(len(order)), labels, fontsize=7.5)
a.set_xlim(-0.75, len(order) - 0.4)
a.set_ylabel("simulated speedup over\nplain decoding (geomean)")
a.set_xlabel("what the oracle knows about acceptance\n(steps of the same request around this one)")
a.set_title("(a) Headroom for a better predictor", loc="left", fontsize=9)
a.legend(frameon=False, fontsize=7.5, loc="upper right")
a.grid(axis="y", color=GRID, lw=0.7)
a.set_axisbelow(True)

# (b) adapting b on top of k, real KV cost (kv_scale = 1), batch 16-128
r = pd.read_csv("figures/kb_regime/kb_regime_geomean.csv")
r = r[r.kv_scale == 1.0].sort_values(["model", "batch_size"])
for m, c in COLOR.items():
    s = r[r.model == m]
    x = 100 * s.kv_share
    b.plot(x, s.oracle_gain_vs_best_b_pct, ":s", color=c, lw=1.3, ms=3.5, mfc="white")
    b.plot(x, s.coverspec_gain_vs_best_b_pct, "-o", color=c, lw=1.6, ms=4)
    for xi, yi, bs in zip(x, s.coverspec_gain_vs_best_b_pct, s.batch_size):
        b.annotate(f"{bs}", (xi, yi), textcoords="offset points", xytext=(0, -10), ha="center", fontsize=6.5, color=MUTED)
    b.text(x.iloc[-1] + 1, s.oracle_gain_vs_best_b_pct.iloc[-1], m.replace("Qwen3-", ""), color=c, fontsize=7.5, va="center")
b.axhline(0, color="#9a9a9a", lw=0.8)
b.plot([], [], "-o", color=MUTED, ms=4, label="CoverSpec")
b.plot([], [], ":s", color=MUTED, ms=3.5, mfc="white", label="per-step oracle")
b.legend(frameon=False, fontsize=7.5, loc="upper left")
b.set_xlabel("KV reads (% of a draft step, b = 10%)\nnumbers under points: batch size")
b.set_ylabel("gain from also adapting b (%)")
b.set_title("(b) Adapting b on top of k", loc="left", fontsize=9)
b.grid(axis="y", color=GRID, lw=0.7)
b.set_axisbelow(True)
b.set_ylim(-3, 25)

os.makedirs(OUT, exist_ok=True)
for ext in ("pdf", "png"):
    fig.savefig(f"{OUT}/fig_analysis.{ext}", dpi=250, bbox_inches="tight")
print(f"-> {OUT}/fig_analysis.pdf")
