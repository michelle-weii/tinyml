"""When does adapting b as well as k pay off, over adapting k alone? (CPU)

    python -m sim.kb_regime --results results --cost-results results_cost --predictors predictors \
        --out figures/kb_regime --workers 16

At batch 16 adapting k does nearly everything (live and simulated). Adapting b can only matter when the
KV reads of a draft step are a sizeable part of its time, so we sweep the regime along two axes:
  batch size     16-128, replayed from logged requests (sim.regime.alias_group; timing from the batch-16
                 logs plus the batch 32-128 timing runs in results_cost/)
  KV cost x s    at batch 16, both KV-read terms of the cost model multiplied by s (sim.subset.scale_kv):
                 a stand-in for longer contexts or a GPU with less bandwidth per FLOP
Each point is placed on one common x-axis: the share of a b = 10% draft step's time spent reading KV,
at the batch's mean total context (from the cost model).

At each point, for the learned policy and for the per-cycle oracle:
  k+b            CoverSpec / oracle choosing k per batch and b per request every cycle
  k only, b = x  the same policy with b fixed at x in {2, 5, 10}%; "k only, best b" is the best x in
                 hindsight (a conservative baseline: it gets to pick b on the test set)
  gain from adapting b = k+b / (k only, best b) - 1
and, exact and in hindsight, the static version: k per batch with b per request vs one b for the batch.

Outputs: kb_regime.csv, kb_regime_geomean.csv, fig_kb_regime.png/pdf.
Caveat: the predictor only knows 2/5/10%, so 20% (best fixed budget on 1.7B) is not in the k-only menu.
"""
import argparse
import os
from collections import defaultdict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from .batch_regime import fit_costs  # noqa: E402
from .experiments import load_predictors  # noqa: E402
from .metrics import geometric_mean, paired_speedup  # noqa: E402
from .policies import CoverSpecPolicy, OraclePolicy  # noqa: E402
from .regime import (MAIN_CONFIGS, alias_group, batch_ms_fixed, batch_ms_per_request, configs_of,  # noqa: E402
                     fixed_table, load_index, parallel_map)
from .simulator import BatchSimulator  # noqa: E402
from .subset import scale_kv  # noqa: E402

BUDGETS = (0.02, 0.05, 0.10)
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 150})


def kv_share(cost, total_context, k=8, b=0.10):
    """Share of one draft step's time spent on KV reads at this total batch context."""
    c0, _, c_draft, _ = cost._coefficients(k)
    c0_off = cost._coefficients(0)[0] if cost.has(0) else 0.0
    per_step_fixed = max((c0 - c0_off) / k, 1e-9)
    kv = c_draft * b * total_context
    return kv / (kv + per_step_fixed)


def _worker(job):
    key, group, cost, predictor_dir, batch_size, n_batches, seed, scale = job
    g = alias_group(group, batch_size, n_batches, seed=seed) if n_batches else group
    cost = scale_kv(cost, scale) if scale != 1 else cost
    main = sorted(set([c for c in configs_of(g, "main") if cost.has(c[0])] + [(0, 0.0)]))
    table = fixed_table(g, cost, main)
    out = dict(key=key, batch_size=batch_size, scale=scale, tokens=dict(table.tokens), ms={})
    out["ms"]["vanilla"] = {b: batch_ms_fixed(table, cost, rids, (0, 0.0)) for b, rids in g.batches.items()}
    # static, exact, hindsight: b per request vs one b per batch (k per batch either way, k = 0 allowed)
    out["ms"]["static_k+b"] = {b: batch_ms_per_request(table, cost, rids, main)[0] for b, rids in g.batches.items()}
    for x in BUDGETS:
        opts = [c for c in main if c[0] == 0 or abs(c[1] - x) < 1e-9]
        out["ms"][f"static_k_b{int(x * 100)}"] = {b: min(batch_ms_fixed(table, cost, rids, c) for c in opts)
                                                 for b, rids in g.batches.items()}
    # mean total context of a batch over its life: sum over requests of prompt + half the output
    ctx = [sum(g.start_context(r) + g.output_length(r) / 2 for r in rids) for rids in g.batches.values()]
    out["kv_share"] = kv_share(cost, float(np.mean(ctx)))
    out["mean_total_context"] = float(np.mean(ctx))
    if all(g.has_config(k, b) for k, b in MAIN_CONFIGS if k > 0):
        full = load_predictors(predictor_dir, key[0]).get("full")
        sim = BatchSimulator(g, cost)
        policies = {"oracle_k+b": OraclePolicy(cost)}
        policies.update({f"oracle_k_b{int(x * 100)}": OraclePolicy(cost, budgets=(x,)) for x in BUDGETS})
        if full is not None:
            policies["coverspec_k+b"] = CoverSpecPolicy(cost, full, name="coverspec")
            policies.update({f"coverspec_k_b{int(x * 100)}": CoverSpecPolicy(cost, full, name="k_only", budgets=(x,))
                             for x in BUDGETS})
        for name, policy in policies.items():
            out["ms"][name] = dict(sim.run(policy).batch_ms)
    return out


def aggregate(results):
    by = defaultdict(list)
    for r in results:
        by[r["key"][0], r["key"][1], r["batch_size"], r["scale"]].append(r)
    rows = []
    for (model, workload, bs, scale), entries in sorted(by.items()):
        names = set.intersection(*[set(r["ms"]) for r in entries])
        speed = {}
        for name in names:
            tokens, ms, base = {}, {}, {}
            for r in entries:
                for b, t in r["tokens"].items():
                    key = (r["key"][2], r["key"][3], b)
                    tokens[key], ms[key], base[key] = t, r["ms"][name][b], r["ms"]["vanilla"][b]
            speed[name] = paired_speedup(tokens, ms, tokens, base)[0]
        row = dict(model=model, workload=workload, batch_size=bs, kv_scale=scale,
                   kv_share=float(np.mean([r["kv_share"] for r in entries])),
                   mean_total_context=float(np.mean([r["mean_total_context"] for r in entries])))
        row.update({f"speedup_{n}": s for n, s in speed.items()})
        for fam in ("coverspec", "oracle", "static"):
            if f"{fam}_k+b" not in speed:
                continue
            konly = {x: speed.get(f"{fam}_k_b{int(x * 100)}") for x in BUDGETS}
            konly = {x: s for x, s in konly.items() if s is not None}
            best = max(konly, key=konly.get)
            row[f"{fam}_konly_best_b"] = best
            row[f"{fam}_gain_vs_best_b_pct"] = 100 * (speed[f"{fam}_k+b"] / konly[best] - 1)
            row[f"{fam}_gain_vs_b10_pct"] = 100 * (speed[f"{fam}_k+b"] / konly[0.10] - 1)
        rows.append(row)
    return pd.DataFrame(rows)


def figure(geo, path):
    """Gain from adapting b vs the KV share of a draft step; one panel per model."""
    models = sorted(geo.model.unique())
    fams = [("coverspec", "#257de0", "o", "CoverSpec (learned)"), ("oracle", "#f47230", "s", "per-cycle oracle"),
            ("static", "#00b894", "^", "static, b per request (hindsight)")]
    fig, axes = plt.subplots(1, len(models), figsize=(4.6 * len(models), 3.3), squeeze=False, sharey=True)
    for ax, model in zip(axes[0], models):
        g = geo[geo.model == model].sort_values("kv_share")
        for fam, color, marker, label in fams:
            col = f"{fam}_gain_vs_best_b_pct"
            if col not in g:
                continue
            for axis, ls, filled in (("batch", "-", True), ("scale", ":", False)):
                p = g[(g.kv_scale == 1)] if axis == "batch" else g[(g.batch_size == 16)]
                p = p.dropna(subset=[col]).sort_values("kv_share")
                if p.empty:
                    continue
                ax.plot(100 * p.kv_share, p[col], ls=ls, color=color, lw=2,
                        label=label if axis == "batch" else None)
                ax.scatter(100 * p.kv_share, p[col], marker=marker, s=28, zorder=3,
                           facecolors=color if filled else "white", edgecolors=color)
                if axis == "batch" and fam == "coverspec":
                    for _, r in p.iterrows():
                        ax.annotate(f"bs{int(r.batch_size)}", (100 * r.kv_share, r[col]), fontsize=6.5,
                                    xytext=(3, 4), textcoords="offset points", color="#444444")
        ax.axhline(0, color="#999999", lw=0.8)
        ax.set_title(model, fontsize=9, loc="left")
        ax.set_xlabel("KV reads, % of a draft step's time (b = 10%)")
        ax.grid(axis="y", color="#e5e5e5", lw=0.6)
    axes[0][0].set_ylabel("gain from adapting b too (%)\nk+b vs k only at the best fixed b")
    axes[0][-1].legend(frameon=False, fontsize=7, loc="upper left")
    fig.suptitle("When does adapting b pay off over adapting k alone? (simulated; solid: batch 16-128, "
                 "dotted/hollow: batch 16 with KV cost x2-8)", fontsize=8)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(f"{path}.{ext}", bbox_inches="tight")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", default="results")
    ap.add_argument("--cost-results", default="results_cost")
    ap.add_argument("--predictors", default="predictors")
    ap.add_argument("--split", nargs="+", default=["test"])
    ap.add_argument("--models", nargs="*", default=None)
    ap.add_argument("--batch-sizes", type=int, nargs="+", default=[16, 32, 64, 128])
    ap.add_argument("--kv-scales", type=float, nargs="+", default=[2, 4, 8], help="extra points at batch 16")
    ap.add_argument("--requests", type=int, default=256, help="requests replayed per (workload, batch size > 16)")
    ap.add_argument("--min-budget", type=int, default=32)
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    ap.add_argument("--out", default="figures/kb_regime")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    index = load_index(args.results, (), splits=args.split, models=args.models)
    costs, _ = fit_costs(index, args.cost_results, args.models, args.min_budget)
    points = [(bs, 1.0) for bs in args.batch_sizes] + [(16, s) for s in args.kv_scales if s != 1]
    jobs = []
    for key, g in sorted(index.groups.items()):
        if key[0] not in costs or not g.speculative_configs():
            continue
        for bs, scale in points:
            # batch 16 uses the logged batches as they are; larger batches are random draws
            n = 0 if bs == 16 else max(2, args.requests // bs)
            jobs.append((key, g, costs[key[0]], args.predictors, bs, n, 0, scale))
    table = aggregate(parallel_map(_worker, jobs, args.workers))
    table.to_csv(os.path.join(args.out, "kb_regime.csv"), index=False)
    num = [c for c in table.columns if c.startswith("speedup_")]
    geo = table.groupby(["model", "batch_size", "kv_scale"]).agg(
        {**{c: geometric_mean for c in num}, "kv_share": "mean", "mean_total_context": "mean"}).reset_index()
    for fam in ("coverspec", "oracle", "static"):
        if f"speedup_{fam}_k+b" not in geo:
            continue
        konly = geo[[f"speedup_{fam}_k_b{int(x * 100)}" for x in BUDGETS]]
        geo[f"{fam}_konly_best_b"] = [BUDGETS[i] for i in np.argmax(konly.to_numpy(), axis=1)]
        geo[f"{fam}_gain_vs_best_b_pct"] = 100 * (geo[f"speedup_{fam}_k+b"] / konly.max(axis=1) - 1)
        geo[f"{fam}_gain_vs_b10_pct"] = 100 * (geo[f"speedup_{fam}_k+b"] / geo[f"speedup_{fam}_k_b10"] - 1)
    geo.to_csv(os.path.join(args.out, "kb_regime_geomean.csv"), index=False)
    cols = ["model", "batch_size", "kv_scale", "kv_share"] + [c for c in geo.columns if c.endswith("_pct")]
    print(geo[cols].round(3).to_string(index=False))
    figure(geo, os.path.join(args.out, "fig_kb_regime"))
    print(f"wrote {args.out}/")


if __name__ == "__main__":
    main()
