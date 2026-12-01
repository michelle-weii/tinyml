"""Exp. 3 + 4: the policy comparison where the budget can matter (bigger batches), on a wider budget grid. (CPU)

    python -m sim.batch_regime --results results --extra-results results_grid --cost-results results_cost \
        --predictors predictors --out figures/batch_regime --workers 12

Acceptance does not depend on batch size (a request's draft reads only its own KV), so a batch of B
requests is replayed by drawing B logged requests side by side (sim.regime.alias_group); only the cycle
time changes, through the cost model. For each B in --batch-sizes we draw --requests / B random batches
per (model, workload) from the test split (same draws for every policy) and run:
  vanilla, SparseSpec default (k8/b5), best fixed per workload in hindsight (main grid and, if the
  extra-budget runs exist, the 1-30% grid), online alpha, CoverSpec, no-coverage, per-cycle oracle.
Budget curve (exp. 4): for every logged budget, the speedup with the best k for that budget (hindsight),
to show whether the best budget moves from "as large as possible" at batch 16 to small at large batches.

The cost model is fitted to the batch-16 logs, plus the larger-batch timing runs if --cost-results has them;
without those, B > 16 is an extrapolation (label it). Memory: each batch's KV need (sum of prompt + output)
is compared with the logged GPU's capacity; batches that do not fit are marked (they would need a
bigger GPU or KV offloading). Long math/code outputs at B >= 32 do not fit on the logged GPUs.

Outputs: batch_regime.csv, batch_regime_geomean.csv, budget_curve.csv, memory.csv,
fig_batch_speedup_<model>, fig_coverage_vs_batch, fig_best_budget (png/pdf).
"""
import argparse
import os
from collections import defaultdict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from .cost import CostModel  # noqa: E402
from .experiments import load_predictors  # noqa: E402
from .metrics import geometric_mean, paired_speedup  # noqa: E402
from .regime import (MAIN_CONFIGS, alias_group, batch_ms_fixed, budget_label, configs_of, fixed_table,  # noqa: E402
                     kv_capacity_tokens, load_index, parallel_map)
from .replay import ReplayIndex  # noqa: E402
from .simulator import BatchSimulator  # noqa: E402
from .subset import FACTORIES  # noqa: E402

SIM_POLICIES = ["online_alpha", "coverspec", "ablate_no_coverage", "oracle"]
STYLE = {"coverspec": ("#257de0", "o", "CoverSpec"), "ablate_no_coverage": ("#f47230", "s", "No coverage"),
         "online_alpha": ("#00b894", "^", "Online α"), "fixed_k8_b5": ("#f2a600", "D", "SparseSpec default"),
         "oracle": ("#ee7fac", "v", "Oracle (per cycle)"), "best_fixed": ("#6a4ce2", "P", "Best fixed (hindsight)"),
         "best_fixed_wide": ("#444444", "X", "Best fixed, 1-30% budgets")}
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 150})


def fit_costs(index, cost_root, models, min_budget):
    costs, sources = {}, {}
    extra = None
    if cost_root and os.path.isdir(cost_root):
        try:
            extra = ReplayIndex.load(cost_root, models=models)
        except SystemExit:
            pass
    for model in sorted({key[0] for key in index.groups}):
        rows = [r for key, g in index.groups.items() if key[0] == model for r in g.cost_rows]
        source = "batch-16 logs (B > 16 extrapolated)"
        if extra is not None:
            more = [r for key, g in extra.groups.items() if key[0] == model for r in g.cost_rows]
            if more:
                rows += more
                sizes = sorted({r["batch_size"] for r in more})
                source = f"batch-16 logs + timing runs up to batch {max(sizes)}"
        costs[model] = CostModel.fit(pd.DataFrame(rows), min_budget)
        sources[model] = source
        print(f"cost model {model}: {source}; fit error " +
              ", ".join(f"k={k}: {100 * e:.1f}%" for k, e in sorted(costs[model].fit_error.items())))
    return costs, sources


def _worker(job):
    key, group, cost, predictor_dir, batch_size, n_batches, seed = job
    model = key[0]
    g = alias_group(group, batch_size, n_batches, seed=seed)
    main = sorted(set([c for c in configs_of(g, "main") if cost.has(c[0])] + [(0, 0.0)]))
    wide = sorted(set([c for c in configs_of(g, "all") if cost.has(c[0])] + [(0, 0.0)]))
    table = fixed_table(g, cost, wide)
    out = dict(key=key, batch_size=batch_size, tokens=dict(table.tokens), ms={}, shares={}, fixed={}, memory=[])
    for c in wide:
        out["fixed"][c] = {b: batch_ms_fixed(table, cost, rids, c) for b, rids in g.batches.items()}
    out["ms"]["vanilla"] = out["fixed"][(0, 0.0)]
    if (8, 0.05) in out["fixed"]:
        out["ms"]["fixed_k8_b5"] = out["fixed"][(8, 0.05)]
    capacity = kv_capacity_tokens(model)
    for b, rids in g.batches.items():
        need = sum(g.start_context(r) + g.output_length(r) for r in rids)
        out["memory"].append(dict(kv_tokens_needed=need, fits=need <= capacity, capacity=capacity))
    complete = all(g.has_config(k, b) for k, b in MAIN_CONFIGS if k > 0)
    if complete:
        predictors = load_predictors(predictor_dir, model)
        sim = BatchSimulator(g, cost)
        for name in SIM_POLICIES:
            try:
                policy = FACTORIES[name](cost, predictors)
            except KeyError:
                continue
            res = sim.run(policy)
            out["ms"][name] = dict(res.batch_ms)
            n = sum(res.budget_cycles.values()) or 1
            out["shares"][name] = {b: c / n for b, c in res.budget_cycles.items()}
    out["main"], out["wide"] = main, wide
    return out


def aggregate(results):
    by = defaultdict(list)
    for r in results:
        by[r["key"][0], r["key"][1], r["batch_size"]].append(r)
    rows, curve, memory = [], [], []
    for (model, workload, bs), entries in sorted(by.items()):
        def pooled(getter):
            tokens, ms, base = {}, {}, {}
            for r in entries:
                values = getter(r)
                if values is None:
                    return None
                for b, t in r["tokens"].items():
                    key = (r["key"][2], r["key"][3], b)
                    tokens[key], ms[key], base[key] = t, values[b], r["ms"]["vanilla"][b]
            return tokens, ms, base

        def speedup(getter):
            p = pooled(getter)
            return None if p is None else paired_speedup(p[0], p[1], p[0], p[2])

        fixed_speed = {}
        configs = set.intersection(*[set(r["fixed"]) for r in entries])
        for c in configs:
            fixed_speed[c] = speedup(lambda r, c=c: r["fixed"][c])
        mains = [c for c in configs if c in MAIN_CONFIGS]
        named = {}
        if mains:
            named["best_fixed"] = max(mains, key=lambda c: fixed_speed[c][0])
        if len(configs) > len(mains):
            named["best_fixed_wide"] = max(configs, key=lambda c: fixed_speed[c][0])
        for name in ["vanilla", "fixed_k8_b5", *SIM_POLICIES, *named]:
            if name in named:
                s, choice = fixed_speed[named[name]], str(named[name])
            else:
                s, choice = speedup(lambda r: r["ms"].get(name)), ""
            if s is None:
                continue
            row = dict(model=model, workload=workload, batch_size=bs, policy=name, choice=choice,
                       speedup=s[0], lo=s[1], hi=s[2], batches=sum(len(r["tokens"]) for r in entries))
            shares = [r["shares"].get(name) for r in entries if r["shares"].get(name)]
            if shares:
                for b in sorted({b for s_ in shares for b in s_}):
                    row[f"b{budget_label(b)}_share"] = float(np.mean([s_.get(b, 0.0) for s_ in shares]))
            rows.append(row)
        for b in sorted({c[1] for c in configs if c[0] > 0}):
            options = {c: fixed_speed[c] for c in configs if c[0] > 0 and abs(c[1] - b) < 1e-9}
            best = max(options, key=lambda c: options[c][0])
            curve.append(dict(model=model, workload=workload, batch_size=bs, budget=b, best_k=best[0],
                              speedup=options[best][0], lo=options[best][1], hi=options[best][2]))
        mem = [m for r in entries for m in r["memory"]]
        memory.append(dict(model=model, workload=workload, batch_size=bs, share_of_batches_fitting=np.mean(
            [m["fits"] for m in mem]), max_kv_tokens_needed=max(m["kv_tokens_needed"] for m in mem),
            kv_capacity_tokens=mem[0]["capacity"]))
    return pd.DataFrame(rows), pd.DataFrame(curve), pd.DataFrame(memory)


def _feasible(memory, model):
    m = memory[memory.model == model]
    return m.groupby("batch_size")["share_of_batches_fitting"].min().to_dict()


def figures(table, geo, curve, memory, sources, out):
    models = sorted(geo.model.unique())
    for model in models:
        fig, ax = plt.subplots(figsize=(5.4, 3.4))
        fits = _feasible(memory, model)
        for name, (color, marker, label) in STYLE.items():
            p = geo[(geo.model == model) & (geo.policy == name)].sort_values("batch_size")
            if p.empty:
                continue
            ax.plot(p.batch_size, p.geomean_speedup, color=color, linewidth=2, label=label)
            ok = p.batch_size.map(lambda b: fits.get(b, 1) >= 1)
            ax.scatter(p.batch_size[ok], p.geomean_speedup[ok], color=color, marker=marker, s=30, zorder=3)
            ax.scatter(p.batch_size[~ok], p.geomean_speedup[~ok], facecolors="white", edgecolors=color,
                       marker=marker, s=30, zorder=3)
        ax.axhline(1.0, color="#999999", linewidth=1)
        ax.set_xscale("log", base=2)
        ax.set_xticks(sorted(geo.batch_size.unique()))
        ax.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
        ax.set_xlabel("batch size (replayed)")
        ax.set_ylabel("speedup over vanilla (geomean)")
        ax.set_title(f"{model} (simulated; cost: {sources[model]})\nhollow = some batches exceed the GPU's KV memory",
                     fontsize=8, loc="left")
        ax.grid(axis="y", color="#e5e5e5", linewidth=0.8)
        ax.legend(frameon=False, fontsize=7, loc="center left", bbox_to_anchor=(1.0, 0.5))
        fig.tight_layout()
        for ext in ("png", "pdf"):
            fig.savefig(os.path.join(out, f"fig_batch_speedup_{model}.{ext}"), bbox_inches="tight")
        plt.close(fig)

    # coverage's value vs batch size
    cov = table[table.policy.isin(["coverspec", "ablate_no_coverage"])]
    gain = cov.pivot_table(index=["model", "workload", "batch_size"], columns="policy", values="speedup").dropna()
    if not gain.empty:
        gain = gain.reset_index()
        gain["coverage_gain_pct"] = 100 * (gain["coverspec"] / gain["ablate_no_coverage"] - 1)
        small = table[table.policy == "coverspec"].copy()
        cols = [c for c in small.columns if c.startswith("b") and c.endswith("_share") and c not in ("b10%_share",)]
        small["small_b_share"] = small[cols].fillna(0).sum(axis=1) if cols else 0.0
        gain = gain.merge(small[["model", "workload", "batch_size", "small_b_share"]], on=["model", "workload", "batch_size"])
        gain.to_csv(os.path.join(out, "coverage_vs_batch.csv"), index=False)
        fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.2))
        colors = {"math": "#257de0", "code": "#f47230", "chat": "#00b894"}
        markers = {"math": "o", "code": "s", "chat": "^"}
        for ax, col, label in [(axes[0], "coverage_gain_pct", "CoverSpec vs no-coverage (%)"),
                               (axes[1], "small_b_share", "CoverSpec cycles with b < 10%")]:
            for (model, wl), part in gain.groupby(["model", "workload"]):
                part = part.sort_values("batch_size")
                ax.plot(part.batch_size, part[col], color=colors.get(wl, "#6a4ce2"), marker=markers.get(wl, "D"),
                        linestyle="-" if model.endswith("1.7B") else ":", linewidth=2, markersize=5,
                        label=f"{model} {wl}")
            ax.set_xscale("log", base=2)
            ax.set_xticks(sorted(gain.batch_size.unique()))
            ax.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
            ax.set_xlabel("batch size (replayed)")
            ax.set_ylabel(label)
            ax.grid(axis="y", color="#e5e5e5", linewidth=0.8)
        axes[0].axhline(0, color="#999999", linewidth=1)
        axes[1].legend(frameon=False, fontsize=7, loc="center left", bbox_to_anchor=(1.0, 0.5))
        fig.suptitle("Does coverage start to matter when the budget does? (simulated; solid 1.7B, dotted 8B)",
                     fontsize=9)
        fig.tight_layout()
        for ext in ("png", "pdf"):
            fig.savefig(os.path.join(out, f"fig_coverage_vs_batch.{ext}"), bbox_inches="tight")
        plt.close(fig)

    # headline: speedup at each budget (best k) vs batch size
    if not curve.empty:
        cg = (curve.groupby(["model", "batch_size", "budget"])["speedup"].apply(geometric_mean)
              .rename("geomean_speedup").reset_index())
        cg.to_csv(os.path.join(out, "budget_curve_geomean.csv"), index=False)
        budgets = sorted(cg.budget.unique())
        ramp = plt.get_cmap("Blues")(np.linspace(0.35, 1.0, len(budgets)))
        fig, axes = plt.subplots(1, len(models), figsize=(4.4 * len(models), 3.3), squeeze=False)
        for ax, model in zip(axes[0], models):
            for color, b in zip(ramp, budgets):
                p = cg[(cg.model == model) & (cg.budget == b)].sort_values("batch_size")
                ax.plot(p.batch_size, p.geomean_speedup, color=color, marker="o", markersize=4, linewidth=2,
                        label=f"b = {budget_label(b)}")
            ax.axhline(1.0, color="#999999", linewidth=1)
            ax.set_xscale("log", base=2)
            ax.set_xticks(sorted(cg.batch_size.unique()))
            ax.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
            ax.set_xlabel("batch size (replayed)")
            ax.set_title(model, fontsize=9, loc="left")
            ax.grid(axis="y", color="#e5e5e5", linewidth=0.8)
        axes[0][0].set_ylabel("speedup over vanilla, best k\nper budget (geomean, hindsight)")
        axes[0][-1].legend(frameon=False, fontsize=7, loc="center left", bbox_to_anchor=(1.0, 0.5))
        fig.suptitle("Which KV budget wins as the batch grows? (simulated)", fontsize=9)
        fig.tight_layout()
        for ext in ("png", "pdf"):
            fig.savefig(os.path.join(out, f"fig_best_budget.{ext}"), bbox_inches="tight")
        plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", default="results")
    ap.add_argument("--extra-results", nargs="*", default=["results_grid"])
    ap.add_argument("--cost-results", default="results_cost")
    ap.add_argument("--predictors", default="predictors")
    ap.add_argument("--split", nargs="+", default=["test"])
    ap.add_argument("--models", nargs="*", default=None)
    ap.add_argument("--batch-sizes", type=int, nargs="+", default=[16, 32, 64, 128])
    ap.add_argument("--requests", type=int, default=256, help="requests replayed per (workload, batch size)")
    ap.add_argument("--min-budget", type=int, default=32)
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    ap.add_argument("--out", default="figures/batch_regime")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    index = load_index(args.results, args.extra_results, splits=args.split, models=args.models)
    costs, sources = fit_costs(index, args.cost_results, args.models, args.min_budget)
    jobs = []
    for key, group in sorted(index.groups.items()):
        if not group.speculative_configs():
            continue
        for bs in args.batch_sizes:
            jobs.append((key, group, costs[key[0]], args.predictors, bs, max(2, args.requests // bs), 1000 + bs))
    results = parallel_map(_worker, jobs, args.workers)
    table, curve, memory = aggregate(results)
    table.to_csv(os.path.join(args.out, "batch_regime.csv"), index=False)
    curve.to_csv(os.path.join(args.out, "budget_curve.csv"), index=False)
    memory.to_csv(os.path.join(args.out, "memory.csv"), index=False)
    geo = (table.groupby(["model", "batch_size", "policy"])["speedup"].apply(geometric_mean)
           .rename("geomean_speedup").reset_index())
    geo.to_csv(os.path.join(args.out, "batch_regime_geomean.csv"), index=False)
    figures(table, geo, curve, memory, sources, args.out)
    print(geo.pivot_table(index=["model", "policy"], columns="batch_size", values="geomean_speedup").round(3).to_string())
    if not curve.empty:
        print(curve.pivot_table(index=["model", "workload", "budget"], columns="batch_size", values="speedup")
              .round(3).to_string())
    print(memory.round(2).to_string(index=False))
    print(f"wrote {args.out}/")


if __name__ == "__main__":
    main()
