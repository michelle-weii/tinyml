"""Exp. 2: when can the KV budget matter at all? Bytes model vs the fitted cycle-time model. (CPU)

    python -m sim.crossover --results results --cost-results results_cost --out figures/crossover

A draft step reads all the weights (W bytes) plus b x the batch's total context (sum L) KV tokens of
kappa bytes each. The budget can only matter once b * sum(L) * kappa is comparable to W:

    sum(L)*(b) = W / (kappa * b)          (the batch context at which draft KV reads = weight reads)

and on one GPU sum(L) can never exceed the KV capacity left after the weights. This script reports, per
model: the bytes-only crossover; the same crossover from the cycle-time model fitted to the logs
(time per draft step that does not depend on context vs ms per draft KV token); the batch-16 runs' actual
sum(L); the GPU's KV capacity; and the batch size at which the logged mean context reaches the crossover.

If --cost-results has engine runs at larger batches (jobs/regime/cost_*.sbatch), it also checks the
cost model fitted on batch-16 logs against them (does it extrapolate?) and reports the refit.

Outputs: crossover.csv, cost_fit.csv (coefficients per k), cost_extrapolation.csv (if cost runs exist),
fig_crossover.png/pdf (KV share of a draft step vs batch context, one line per budget).
"""
import argparse
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from .cost import CostModel  # noqa: E402
from .regime import (MODEL_SPECS, GPU_SPECS, kv_bytes_per_token, kv_capacity_tokens, weight_bytes,  # noqa: E402
                     budget_label)
from .replay import ReplayIndex  # noqa: E402

BUDGETS = (0.01, 0.02, 0.05, 0.10, 0.20, 0.30)
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 150})


def cost_rows(index: ReplayIndex, model: str) -> pd.DataFrame:
    rows = [r for key, g in index.groups.items() if key[0] == model for r in g.cost_rows]
    return pd.DataFrame(rows)


def per_step_terms(cost: CostModel):
    """(ms per draft step independent of context, ms per draft KV token, how the first was estimated)."""
    ks = sorted(k for k in cost.coefficients if k > 0)
    c0 = np.array([cost.coefficients[k][0] for k in ks])
    c_draft = float(np.mean([cost.coefficients[k][2] for k in ks]))
    if len(ks) >= 2:
        slope = float(np.polyfit(ks, c0, 1)[0])   # c0(k) = a + slope * k: the fixed time each draft step adds
        if slope > 0:
            return slope, c_draft, "slope of c0 over k"
    return float(cost.coefficients[0][0]) if 0 in cost.coefficients else float(c0[0] / (ks[0] + 1)), c_draft, \
        "vanilla step's fixed time"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", default="results")
    ap.add_argument("--cost-results", default="results_cost", help="larger-batch timing runs (optional)")
    ap.add_argument("--split", nargs="+", default=["test", "test_unseen"])
    ap.add_argument("--models", nargs="*", default=None)
    ap.add_argument("--min-budget", type=int, default=32)
    ap.add_argument("--out", default="figures/crossover")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    index = ReplayIndex.load(args.results, splits=args.split, models=args.models)
    extra = None
    if args.cost_results and os.path.isdir(args.cost_results):
        try:
            extra = ReplayIndex.load(args.cost_results, models=args.models)
        except SystemExit:
            print(f"no finished runs under {args.cost_results}; extrapolation check skipped")
    models = sorted({key[0] for key in index.groups})
    summary, fits, checks, curves = [], [], [], {}
    for model in models:
        base_rows = cost_rows(index, model)
        cost = CostModel.fit(base_rows, args.min_budget)
        for k, c in sorted(cost.coefficients.items()):
            fits.append(dict(model=model, data="batch-16 logs", k=k, c0_ms=c[0], c_verify_ms_per_token=c[1],
                             c_draft_ms_per_token=c[2], c_batch_ms_per_request=c[3], fit_mape=cost.fit_error[k]))
        if extra is not None:
            more = cost_rows(extra, model)
            if not more.empty:
                for k, part in more.groupby("k"):
                    if not cost.has(int(k)):
                        continue
                    for batch_size, rows in part.groupby(pd.cut(part.batch_size, [0, 16, 32, 64, 128, 1024],
                                                                 labels=["1-16", "17-32", "33-64", "65-128", ">128"]),
                                                          observed=True):
                        if rows.empty:
                            continue
                        pred = [cost.cycle_ms_from_reads(int(k), r.tokens_read, r.verify_tokens, r.batch_size)
                                for r in rows.itertuples()]
                        err = np.abs(np.array(pred) - rows.cycle_ms.to_numpy()) / rows.cycle_ms.to_numpy()
                        checks.append(dict(model=model, k=int(k), batch_size=str(batch_size), cycles=len(rows),
                                           mape_batch16_fit=float(err.mean()),
                                           mean_cycle_ms=float(rows.cycle_ms.mean())))
                refit = CostModel.fit(pd.concat([base_rows, more], ignore_index=True), args.min_budget)
                for k, c in sorted(refit.coefficients.items()):
                    fits.append(dict(model=model, data="batch-16 logs + larger-batch runs", k=k, c0_ms=c[0],
                                     c_verify_ms_per_token=c[1], c_draft_ms_per_token=c[2],
                                     c_batch_ms_per_request=c[3], fit_mape=refit.fit_error[k]))
                cost = refit

        kappa, w = kv_bytes_per_token(model), weight_bytes(model)
        step_ms, draft_ms_per_token, how = per_step_terms(cost)
        n_bytes = w / kappa                       # draft KV tokens per step whose bytes equal the weights
        n_fit = step_ms / draft_ms_per_token      # ... whose read time equals the step's fixed time
        verify = base_rows.drop_duplicates()["verify_tokens"]
        spec = base_rows[base_rows.k > 0]
        mean_context = float((spec.verify_tokens / spec.batch_size).mean()) if len(spec) else float("nan")
        capacity = kv_capacity_tokens(model)
        gpu = MODEL_SPECS[model]["gpu"]
        row = dict(model=model, gpu=gpu, kv_bytes_per_token=kappa, weight_gb=w / 1e9,
                   crossover_draft_tokens_bytes=n_bytes, crossover_draft_tokens_fit=n_fit, fixed_step_from=how,
                   fixed_ms_per_draft_step=step_ms, ms_per_draft_kv_token=draft_ms_per_token,
                   effective_weight_gbs=w / 1e6 / step_ms, effective_draft_kv_gbs=kappa / 1e6 / draft_ms_per_token,
                   gpu_peak_gbs=GPU_SPECS[gpu]["bandwidth_gbs"], kv_capacity_tokens=capacity,
                   batch16_sum_context_median=float(verify.median()), batch16_sum_context_p90=float(verify.quantile(0.9)),
                   batch16_sum_context_max=float(verify.max()), mean_context_per_request=mean_context)
        for b in BUDGETS:
            row[f"crossover_sum_context_b{budget_label(b)}"] = n_fit / b
            row[f"crossover_batch_b{budget_label(b)}"] = n_fit / b / mean_context
            row[f"max_kv_share_at_capacity_b{budget_label(b)}"] = (b * capacity) / (b * capacity + n_fit)
        summary.append(row)
        curves[model] = (n_fit, row)

    pd.DataFrame(summary).to_csv(os.path.join(args.out, "crossover.csv"), index=False)
    pd.DataFrame(fits).to_csv(os.path.join(args.out, "cost_fit.csv"), index=False)
    if checks:
        pd.DataFrame(checks).to_csv(os.path.join(args.out, "cost_extrapolation.csv"), index=False)
        print(pd.DataFrame(checks).round(3).to_string(index=False))

    fig, axes = plt.subplots(1, len(models), figsize=(4.4 * len(models), 3.3), squeeze=False, sharey=True)
    ramp = plt.get_cmap("Blues")(np.linspace(0.35, 1.0, len(BUDGETS)))
    x = np.logspace(3, 7, 300)
    for ax, model in zip(axes[0], models):
        n_fit, row = curves[model]
        for color, b in zip(ramp, BUDGETS):
            ax.plot(x, b * x / (b * x + n_fit), color=color, linewidth=2, label=f"b = {budget_label(b)}")
        ax.axvspan(row["batch16_sum_context_median"], row["batch16_sum_context_p90"], color="#efefef", zorder=0,
                   label="batch-16 runs (median-p90)")
        ax.axvline(row["kv_capacity_tokens"], color="#222222", linewidth=1.2, linestyle="--",
                   label=f"KV capacity ({row['gpu']})")
        ax.axhline(0.5, color="#999999", linewidth=1, linestyle=":")
        ax.annotate("KV reads = weight reads", (x[0], 0.5), xytext=(2, 3), textcoords="offset points", fontsize=7,
                    color="#555555")
        ax.set_xscale("log")
        ax.set_xlabel("total context of the batch, Σ L (tokens)")
        ax.set_title(model, fontsize=9, loc="left")
        ax.grid(axis="y", color="#e5e5e5", linewidth=0.8)
    axes[0][0].set_ylabel("KV share of a draft step's time\n(fitted cost model)")
    axes[0][-1].legend(frameon=False, fontsize=7, loc="center left", bbox_to_anchor=(1.0, 0.5))
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(args.out, f"fig_crossover.{ext}"), bbox_inches="tight")
    plt.close(fig)
    cols = ["model", "crossover_draft_tokens_bytes", "crossover_draft_tokens_fit", "batch16_sum_context_median",
            "kv_capacity_tokens", "crossover_sum_context_b10%", "crossover_batch_b10%", "max_kv_share_at_capacity_b10%"]
    print(pd.DataFrame(summary)[cols].round(2).T.to_string(header=False))
    print(f"wrote {args.out}/")


if __name__ == "__main__":
    main()
