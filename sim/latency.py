"""Per-token latency (mean and p99) per policy, from run_all's summary.csv (no simulation needed).

    python -m sim.latency --summary figures/sim/summary.csv --out figures/latency

The course asks for throughput AND per-token latency. run_all already computes per-token latency
for every simulated policy (each cycle's time divided by the tokens it emitted, pooled over
batches and splits); this tabulates and plots it. Output: latency.csv, fig_latency.png/pdf
(one panel per model: token-weighted mean over all runs, and the worst workload's p99).
"""
import argparse
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

POLICIES = [("vanilla", "Vanilla"), ("fixed_k8_b5", "SparseSpec default"), ("best_fixed", "Best fixed"),
            ("online_alpha", "Online α"), ("coverspec", "CoverSpec"), ("oracle", "Oracle")]
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 150})


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--summary", default="figures/sim/summary.csv")
    ap.add_argument("--per-run", default="figures/sim/per_run.csv")
    ap.add_argument("--out", default="figures/latency")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    s = pd.read_csv(args.summary)
    s = s[(s.source == "simulated") & s.policy.isin([p for p, _ in POLICIES])].dropna(subset=["latency_mean_ms"])
    table = s[["model", "workload", "policy", "latency_mean_ms", "latency_p99_ms", "speedup"]].copy()
    table.to_csv(os.path.join(args.out, "latency.csv"), index=False)
    # mean: token-weighted over every simulated run (per_run.csv has tokens); p99: worst workload
    # (p99s cannot be pooled without the raw samples; summary.csv's are pooled within a workload)
    runs = pd.read_csv(args.per_run)
    runs = runs[(runs.source == "simulated") & runs.policy.isin([p for p, _ in POLICIES])].dropna(subset=["latency_mean_ms"])
    mean = (runs.assign(w=runs.latency_mean_ms * runs.tokens).groupby(["model", "policy"])
            .apply(lambda g: g.w.sum() / g.tokens.sum()).rename("mean_ms"))
    worst = table.groupby(["model", "policy"])["latency_p99_ms"].max().rename("worst_p99_ms")
    pooled = pd.concat([mean, worst], axis=1).reset_index()
    pooled.to_csv(os.path.join(args.out, "latency_pooled.csv"), index=False)

    models = sorted(table.model.unique())
    fig, axes = plt.subplots(1, len(models), figsize=(4.6 * len(models), 3.2), squeeze=False)
    for ax, model in zip(axes[0], models):
        part = pooled[pooled.model == model].set_index("policy").reindex([p for p, _ in POLICIES]).dropna(how="all")
        xs = range(len(part))
        ax.scatter(xs, part.mean_ms, color="#257de0", marker="o", s=40, label="mean", zorder=3,
                   edgecolors="white", linewidths=1)
        ax.scatter(xs, part.worst_p99_ms, color="#f47230", marker="s", s=40, label="p99 (worst workload)", zorder=3,
                   edgecolors="white", linewidths=1)
        for x, (m, p) in zip(xs, zip(part.mean_ms, part.worst_p99_ms)):
            ax.vlines(x, m, p, color="#cccccc", linewidth=2, zorder=1)
            ax.annotate(f"{p:.0f}", (x, p), xytext=(0, 5), textcoords="offset points", ha="center", fontsize=7)
            ax.annotate(f"{m:.0f}", (x, m), xytext=(0, -11), textcoords="offset points", ha="center", fontsize=7)
        labels = dict(POLICIES)
        ax.set_xticks(list(xs))
        ax.set_xticklabels([labels[p] for p in part.index], rotation=25, ha="right", fontsize=8)
        ax.set_ylabel("per-token latency (ms)")
        ax.set_title(f"{model} (simulated)", fontsize=9)
        ax.grid(axis="y", color="#e5e5e5", linewidth=0.8)
        ax.set_ylim(bottom=0)
    axes[0][0].legend(frameon=False, fontsize=7, loc="upper left")
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(args.out, f"fig_latency.{ext}"))
    plt.close(fig)
    print(pooled.pivot_table(index="policy", columns="model", values=["mean_ms", "worst_p99_ms"]).round(1).to_string())
    print(f"wrote {args.out}/")


if __name__ == "__main__":
    main()
