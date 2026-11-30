"""Counterfactual: would coverage matter if reading the KV cache cost more? (CPU only)

    python -m sim.whatif_kv --results results --predictors predictors --out figures/whatif

At batch 16 a draft step's time is dominated by reading the weights, so reading 10% of the KV cache
costs little more than 2%; CoverSpec then picks b = 10% almost always and coverage (whose job is
choosing b) has nothing to decide. This replays the same logged acceptance with the cost model's two
KV-read terms (verification and draft reads) multiplied by s = 1, 2, 4, 8, which emulates a more
memory-bound regime (larger batches or longer contexts) while keeping the weight-read cost fixed.
It is a what-if on the cost side only: acceptance comes from the real batch-16 logs. Label it so.

Outputs in --out: whatif_kv.csv (per model, workload, policy, scale), whatif_kv_geomean.csv,
fig_whatif_speedup_<model>.png/pdf (geomean speedup over vanilla vs s) and
fig_whatif_coverage.png/pdf (CoverSpec vs the same predictor without coverage, and CoverSpec's
share of small budgets, vs s).
"""
import argparse
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from .replay import ReplayIndex  # noqa: E402
from .run_all import fit_cost_models  # noqa: E402
from .subset import geomean_table, run_subset, scale_kv  # noqa: E402

POLICIES = ["coverspec", "ablate_no_coverage", "online_alpha", "fixed_k8_b5", "oracle", "ablate_sparsity_only"]
# fixed color per policy (validated categorical slots, same in every extra figure) + marker as second cue
STYLE = {"coverspec": ("#257de0", "o", "CoverSpec"), "ablate_no_coverage": ("#f47230", "s", "No coverage"),
         "online_alpha": ("#00b894", "^", "Online α"), "fixed_k8_b5": ("#f2a600", "D", "SparseSpec default"),
         "oracle": ("#ee7fac", "v", "Oracle"), "ablate_sparsity_only": ("#6a4ce2", "P", "Sparsity-only")}
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 150})


def line_panel(ax, frame, x, y, series, ylabel):
    for name, (color, marker, label) in STYLE.items():
        part = frame[frame[series] == name].sort_values(x)
        if part.empty:
            continue
        # six series: the legend (color + marker) identifies them; end labels would collide where lines overlap
        ax.plot(part[x], part[y], color=color, marker=marker, markersize=5, linewidth=2, label=label)
    ax.set_xscale("log", base=2)
    ax.set_xlabel("KV-read cost × s (counterfactual)")
    ax.set_ylabel(ylabel)
    ax.grid(axis="y", color="#e5e5e5", linewidth=0.8)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", default="results")
    ap.add_argument("--predictors", default="predictors")
    ap.add_argument("--split", nargs="+", default=["test", "test_unseen"])
    ap.add_argument("--models", nargs="*", default=None)
    ap.add_argument("--scales", type=float, nargs="+", default=[1, 2, 4, 8])
    ap.add_argument("--min-budget", type=int, default=32)
    ap.add_argument("--out", default="figures/whatif")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    index = ReplayIndex.load(args.results, splits=args.split, models=args.models)
    base_costs = fit_cost_models(index, None, args.min_budget)
    tables = []
    for s in args.scales:
        print(f"KV-read cost x{s:g}")
        costs = {m: scale_kv(c, s) for m, c in base_costs.items()}
        t = run_subset(index, costs, args.predictors, POLICIES, log=lambda *_: None)
        tables.append(t.assign(kv_scale=s))
    table = pd.concat(tables, ignore_index=True)
    table.to_csv(os.path.join(args.out, "whatif_kv.csv"), index=False)
    geo = geomean_table(table, ["kv_scale"])
    geo.to_csv(os.path.join(args.out, "whatif_kv_geomean.csv"), index=False)

    for model, frame in geo.groupby("model"):
        fig, ax = plt.subplots(figsize=(5.2, 3.4))
        line_panel(ax, frame[frame.policy != "vanilla"], "kv_scale", "geomean_speedup", "policy",
                   "speedup over vanilla (geomean)")
        ax.axhline(1.0, color="#666666", linewidth=1, linestyle="--")
        ax.set_title(f"{model}: speedup as KV reads get more expensive (simulated)", fontsize=9)
        ax.legend(frameon=False, fontsize=7, loc="center left", bbox_to_anchor=(1.0, 0.5))
        fig.tight_layout()
        for ext in ("png", "pdf"):
            fig.savefig(os.path.join(args.out, f"fig_whatif_speedup_{model}.{ext}"))
        plt.close(fig)

    # coverage's value: CoverSpec over the same predictor without coverage, and how often small budgets win
    cov = table[table.policy.isin(["coverspec", "ablate_no_coverage"])]
    gain = (cov.pivot_table(index=["model", "workload", "kv_scale"], columns="policy", values="tokens_per_s")
            .dropna().reset_index())
    if not gain.empty:
        gain["coverage_gain_pct"] = 100 * (gain["coverspec"] / gain["ablate_no_coverage"] - 1)
        small = table[table.policy == "coverspec"].copy()
        shares = small.reindex(columns=["b2_share", "b5_share"]).fillna(0)
        small["small_b_share"] = shares["b2_share"] + shares["b5_share"]
        gain = gain.merge(small[["model", "workload", "kv_scale", "small_b_share"]], on=["model", "workload", "kv_scale"])
        gain.to_csv(os.path.join(args.out, "whatif_coverage.csv"), index=False)
        fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.2))
        colors = ["#257de0", "#f47230", "#00b894"]
        markers = ["o", "s", "^"]
        for ax, col, label in [(axes[0], "coverage_gain_pct", "CoverSpec vs no-coverage (%)"),
                               (axes[1], "small_b_share", "CoverSpec cycles with b < 10%")]:
            for i, ((model, wl), part) in enumerate(gain.groupby(["model", "workload"])):
                part = part.sort_values("kv_scale")
                ax.plot(part.kv_scale, part[col], color=colors[i % 3], marker=markers[i % 3],
                        linestyle="-" if model.endswith("1.7B") else ":", linewidth=2, markersize=5,
                        label=f"{model} {wl}")
            ax.set_xscale("log", base=2)
            ax.set_xlabel("KV-read cost × s (counterfactual)")
            ax.set_ylabel(label)
            ax.grid(axis="y", color="#e5e5e5", linewidth=0.8)
        axes[0].axhline(0, color="#666666", linewidth=1, linestyle="--")
        axes[1].legend(frameon=False, fontsize=7)
        fig.suptitle("Does coverage start to matter when KV reads dominate? (simulated)", fontsize=9)
        fig.tight_layout()
        for ext in ("png", "pdf"):
            fig.savefig(os.path.join(args.out, f"fig_whatif_coverage.{ext}"))
        plt.close(fig)
    print(geo.pivot_table(index=["model", "policy"], columns="kv_scale", values="geomean_speedup").round(3).to_string())
    print(f"wrote {args.out}/")


if __name__ == "__main__":
    main()
