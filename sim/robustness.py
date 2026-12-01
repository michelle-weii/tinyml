"""Robustness of the simulated results (CPU only).

    python -m sim.robustness --results results --predictors predictors --out figures/robustness

Reruns the key policies under variants that each remove one assumption:
  baseline          as in run_all (coverage and hidden states from the k8/b5 run)
  no_capped         requests that hit the 16K cap in any logged config are left out. Not only repetition
                    loops: 30-50% of math/code requests reach the cap (long reasoning), so this variant
                    asks whether the result holds on the requests that finish on their own
  ref_k4_b10        coverage and hidden states taken from the k4/b10 run instead of k8/b5
  ref_k16_b5        ... from the k16/b5 run
If the ranking of policies and the speedups barely move, the results do not hinge on those choices.

Outputs: robustness.csv (per model, workload, policy, variant), robustness_geomean.csv,
fig_robustness_<model>.png/pdf (geomean speedup per policy, one marker per variant).
"""
import argparse
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from .replay import ReplayIndex  # noqa: E402
from .run_all import fit_cost_models  # noqa: E402
from .subset import geomean_table, run_subset  # noqa: E402

POLICIES = ["coverspec", "ablate_no_coverage", "online_alpha", "fixed_k8_b5", "oracle"]
LABELS = {"coverspec": "CoverSpec", "ablate_no_coverage": "No coverage", "online_alpha": "Online α",
          "fixed_k8_b5": "SparseSpec default", "oracle": "Oracle"}
VARIANTS = [("baseline", None, False), ("no_capped", None, True), ("ref_k4_b10", (4, 0.1), False),
            ("ref_k16_b5", (16, 0.05), False)]
VARIANT_STYLE = {"baseline": ("#257de0", "o"), "no_capped": ("#f47230", "s"), "ref_k4_b10": ("#00b894", "^"),
                 "ref_k16_b5": ("#f2a600", "D")}
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 150})


def loop_requests(index: ReplayIndex, threshold: int):
    drop = {}
    for key, group in index.groups.items():
        drop[key] = {rid for runs in group.traces.values() for rid, tr in runs.items() if tr.total_emitted >= threshold}
    return drop


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", default="results")
    ap.add_argument("--predictors", default="predictors")
    ap.add_argument("--split", nargs="+", default=["test", "test_unseen"])
    ap.add_argument("--models", nargs="*", default=None)
    ap.add_argument("--min-budget", type=int, default=32)
    ap.add_argument("--loop-threshold", type=int, default=16000, help="output tokens counted as hitting the cap")
    ap.add_argument("--out", default="figures/robustness")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    index = ReplayIndex.load(args.results, splits=args.split, models=args.models)
    costs = fit_cost_models(index, None, args.min_budget)
    loops = loop_requests(index, args.loop_threshold)
    n_loops = sum(len(v) for v in loops.values())
    n_all = sum(len(r) for g in index.groups.values() for r in g.batches.values())
    print(f"requests at the cap (>= {args.loop_threshold} tokens in any config): {n_loops} of {n_all}")
    tables = []
    for name, reference, drop_loops in VARIANTS:
        print(f"variant {name}")
        t = run_subset(index, costs, args.predictors, POLICIES, reference=reference,
                       drop=loops if drop_loops else None, log=lambda *_: None)
        tables.append(t.assign(variant=name))
    table = pd.concat(tables, ignore_index=True)
    table.to_csv(os.path.join(args.out, "robustness.csv"), index=False)
    geo = geomean_table(table, ["variant"])
    geo.to_csv(os.path.join(args.out, "robustness_geomean.csv"), index=False)

    for model, frame in geo.groupby("model"):
        frame = frame[frame.policy != "vanilla"]
        order = [p for p in POLICIES if p in set(frame.policy)]
        fig, ax = plt.subplots(figsize=(5.6, 3.0))
        for j, (variant, (color, marker)) in enumerate(VARIANT_STYLE.items()):
            part = frame[frame.variant == variant].set_index("policy").reindex(order)
            ax.scatter([i + (j - 1.5) * 0.12 for i in range(len(order))], part.geomean_speedup, color=color,
                       marker=marker, s=36, label=variant.replace("_", " "), edgecolors="white", linewidths=1, zorder=3)
        ax.axhline(1.0, color="#666666", linewidth=1, linestyle="--")
        ax.set_xticks(range(len(order)))
        ax.set_xticklabels([LABELS[p] for p in order], fontsize=8)
        ax.set_ylabel("speedup over vanilla (geomean)")
        ax.grid(axis="y", color="#e5e5e5", linewidth=0.8)
        ax.legend(frameon=False, fontsize=7, ncol=2)
        ax.set_title(f"{model}: simulated results under each robustness variant", fontsize=9)
        fig.tight_layout()
        for ext in ("png", "pdf"):
            fig.savefig(os.path.join(args.out, f"fig_robustness_{model}.{ext}"))
        plt.close(fig)
    print(geo.pivot_table(index=["model", "policy"], columns="variant", values="geomean_speedup").round(3).to_string())
    print(f"wrote {args.out}/")


if __name__ == "__main__":
    main()
