"""Exp. 1 + 5: where is the headroom? Hindsight best choice at five granularities, vs deployable policies. (CPU)

    python -m sim.granularity --results results --extra-results results_grid --predictors predictors \
        --out figures/granularity --workers 12

Levels of choice (all in hindsight on the evaluated split, so each is an upper bound for its level):
  global     one fixed (k, b) for every workload of a model (chosen for the best geomean speedup)
  workload   one fixed (k, b) per workload
  batch      one fixed (k, b) per batch
  request    k fixed per batch (lockstep shares it), b fixed per request
  cycle      the simulator's per-cycle oracle (greedy: best expected rate each cycle; not a global optimum)
Each level is computed with three knob sets: k and b; k only (b = 10%); b only (k pinned to the workload's
best speculative k). The static levels are exact optima (see sim/regime.py); "cycle" is simulated.
If extra-budget runs (1/20/30%) exist, the static levels are also computed on the wider budget grid.

Deployable policies on the same batches: CoverSpec, no-coverage and prompt-only predictors, online alpha,
and the simple rule of exp. 5, tuned on dev (not test):
  rule       fixed (k, b) per workload, speculation off while the batch's total context is below T;
             candidates: every main-grid fixed config (T = 0) and k in {4, 8, 16} at b = 10% with
             T in --thresholds. The best on dev per (model, workload) is evaluated on test.

Outputs: granularity.csv (per model, workload, level, knobs), granularity_geomean.csv (+ share of the
per-cycle oracle's gain), deployable.csv, rule_choice.csv, fig_granularity_<model>.png/pdf.
"""
import argparse
import os
from collections import defaultdict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from .experiments import load_predictors  # noqa: E402
from .metrics import geometric_mean, paired_speedup  # noqa: E402
from .policies import OraclePolicy  # noqa: E402
from .regime import (MAIN_CONFIGS, RulePolicy, batch_ms_fixed, batch_ms_per_request, configs_of,  # noqa: E402
                     fixed_table, load_index, parallel_map)
from .replay import ReplayIndex  # noqa: E402
from .run_all import fit_cost_models  # noqa: E402
from .simulator import BatchSimulator  # noqa: E402
from .subset import FACTORIES  # noqa: E402

LEVELS = ["global", "workload", "batch", "request", "cycle"]
LEVEL_LABELS = {"global": "one setting\nfor all", "workload": "per\nworkload", "batch": "per\nbatch",
                "request": "per\nrequest", "cycle": "per\ncycle"}
KNOBS = {"k+b": ("#6a4ce2", "o", "k and b"), "k": ("#f2a600", "D", "k only (b = 10%)"),
         "b": ("#f47230", "s", "b only (k fixed per workload)"), "k+b wide": ("#ee7fac", "v", "k and b, 1-30% budgets")}
DEPLOYABLE = {"coverspec": ("#257de0", "--", "CoverSpec"), "online_alpha": ("#00b894", ":", "Online α"),
              "rule": ("#444444", "-.", "Simple rule (dev-tuned)")}
POLICIES = ["coverspec", "ablate_no_coverage", "ablate_prompt_only", "online_alpha"]
SPEC_KS = (4, 8, 16)
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 150})


# ---------------------------------------------------------------- workers (one per logged group)

def _tune_worker(job):
    """Dev: pooled tokens and ms for every rule candidate."""
    key, group, cost, thresholds = job
    out = {}
    configs = [c for c in MAIN_CONFIGS if cost.has(c[0]) and (c[0] == 0 or c in group.traces)]
    table = fixed_table(group, cost, configs)
    tokens = sum(table.tokens.values())
    for c in configs:
        out[(c[0], c[1], 0)] = (tokens, sum(batch_ms_fixed(table, cost, rids, c) for rids in group.batches.values()))
    sim = BatchSimulator(group, cost)
    for k in SPEC_KS:
        if (k, 0.1) not in group.traces:
            continue
        for t in thresholds:
            if t > 0:
                res = sim.run(RulePolicy(k, 0.10, t))
                out[(k, 0.1, t)] = (sum(res.batch_tokens.values()), sum(res.batch_ms.values()))
    return key, out


def _test_worker(job):
    """Test: per-batch ms of every fixed config and every static optimum, plus simulated policies."""
    key, group, cost, predictor_dir, rule = job
    model = key[0]
    main = [c for c in configs_of(group, "main") if cost.has(c[0])] + [(0, 0.0)]
    main = sorted(set(main))
    wide = [c for c in configs_of(group, "all") if cost.has(c[0])] + [(0, 0.0)]
    wide = sorted(set(wide))
    table = fixed_table(group, cost, wide)
    out = dict(key=key, tokens=dict(table.tokens), fixed={}, static={}, sim={}, has_wide=len(wide) > len(main))
    for c in wide:
        out["fixed"][c] = {b: batch_ms_fixed(table, cost, rids, c) for b, rids in group.batches.items()}
    knob_sets = {"k+b": main, "k": [c for c in main if c[0] == 0 or abs(c[1] - 0.10) < 1e-9]}
    for k in SPEC_KS:
        knob_sets[f"b@{k}"] = [c for c in main if c[0] == k]
    if out["has_wide"]:
        knob_sets["k+b wide"] = wide
    for name, configs in knob_sets.items():
        if not configs:
            continue
        per_batch = {b: min(batch_ms_fixed(table, cost, rids, c) for c in configs) for b, rids in group.batches.items()}
        per_request = {b: batch_ms_per_request(table, cost, rids, configs)[0] for b, rids in group.batches.items()}
        out["static"][name] = dict(batch=per_batch, request=per_request)

    sim = BatchSimulator(group, cost)
    predictors = load_predictors(predictor_dir, model)
    policies = {"cycle:k+b": OraclePolicy(cost), "cycle:k": OraclePolicy(cost, budgets=(0.10,))}
    for k in SPEC_KS:
        if cost.has(k):
            policies[f"cycle:b@{k}"] = OraclePolicy(cost, draft_lengths=(k,), allow_no_speculation=False)
    for name in POLICIES:
        try:
            policies[name] = FACTORIES[name](cost, predictors)
        except KeyError:
            pass                                    # predictor variant not exported
    if rule is not None:
        policies["rule"] = RulePolicy(*rule)
    complete = all(group.has_config(k, b) for k, b in MAIN_CONFIGS if k > 0)
    for name, policy in policies.items():
        if not complete and name != "rule":
            continue
        res = sim.run(policy)
        out["sim"][name] = dict(res.batch_ms)
    return out


# ---------------------------------------------------------------- aggregation

def _speedup(tokens, ms, base_ms):
    return paired_speedup(tokens, ms, tokens, base_ms)


def aggregate(results, models):
    """Rows (model, workload, level, knobs, speedup, lo, hi) and deployable rows."""
    by_mw = defaultdict(list)
    for r in results:
        model, workload, split, seed = r["key"]
        by_mw[model, workload].append(r)

    def pooled(entries, getter):
        tokens, ms, base = {}, {}, {}
        for r in entries:
            _, _, split, seed = r["key"]
            values = getter(r)
            if values is None:
                return None
            for b, t in r["tokens"].items():
                tokens[(split, seed, b)] = t
                ms[(split, seed, b)] = values[b]
                base[(split, seed, b)] = r["fixed"][(0, 0.0)][b]
        return _speedup(tokens, ms, base)

    rows, deploy = [], []
    for model in models:
        workloads = sorted(w for m, w in by_mw if m == model)
        # per-workload fixed speedups of every config (for global / workload levels)
        fixed_speedups = {}
        for w in workloads:
            configs = set.intersection(*[set(r["fixed"]) for r in by_mw[model, w]])
            for c in configs:
                fixed_speedups[w, c] = pooled(by_mw[model, w], lambda r, c=c: r["fixed"][c])
        main_configs = list(MAIN_CONFIGS)
        knob_filter = {"k+b": lambda c: c in main_configs,
                       "k": lambda c: c in main_configs and (c[0] == 0 or abs(c[1] - 0.10) < 1e-9),
                       "k+b wide": lambda c: True}
        best_workload = {}
        for w in workloads:
            spec = {c: s for (ww, c), s in fixed_speedups.items() if ww == w and c[0] > 0 and c in main_configs}
            best_workload[w] = max(spec, key=lambda c: spec[c][0])[0] if spec else 8
        for knobs in ("k+b", "k", "b", "k+b wide"):
            # the wide grid only where every group of the workload has the extra-budget runs
            ws = [w for w in workloads if knobs != "k+b wide" or all(r["has_wide"] for r in by_mw[model, w])]
            if not ws:
                continue

            def allowed(w, c):
                if knobs == "b":
                    return c in main_configs and c[0] == best_workload[w]
                return knob_filter[knobs](c)

            # global: one config for every workload, best geomean (b-only: one b, each workload's own k)
            candidates = defaultdict(dict)
            for (w, c), s in fixed_speedups.items():
                if w in ws and allowed(w, c):
                    candidates[c[1] if knobs == "b" else c][w] = s
            full = {c: v for c, v in candidates.items() if len(v) == len(ws)}
            if full:
                g = max(full, key=lambda c: geometric_mean([full[c][w][0] for w in ws]))
                for w in ws:
                    rows.append(dict(model=model, workload=w, level="global", knobs=knobs, choice=str(g),
                                     **dict(zip(("speedup", "lo", "hi"), full[g][w]))))
            for w in ws:
                options = {c: s for (ww, c), s in fixed_speedups.items() if ww == w and allowed(w, c)}
                if options:
                    c = max(options, key=lambda c: options[c][0])
                    rows.append(dict(model=model, workload=w, level="workload", knobs=knobs, choice=str(c),
                                     **dict(zip(("speedup", "lo", "hi"), options[c]))))
                static_name = f"b@{best_workload[w]}" if knobs == "b" else knobs
                for level in ("batch", "request"):
                    s = pooled(by_mw[model, w], lambda r: r["static"].get(static_name, {}).get(level))
                    if s is not None:
                        rows.append(dict(model=model, workload=w, level=level, knobs=knobs, choice="",
                                         **dict(zip(("speedup", "lo", "hi"), s))))
                if knobs != "k+b wide":
                    s = pooled(by_mw[model, w], lambda r: r["sim"].get(f"cycle:{static_name}"))
                    if s is not None:
                        rows.append(dict(model=model, workload=w, level="cycle", knobs=knobs, choice="",
                                         **dict(zip(("speedup", "lo", "hi"), s))))
        for w in workloads:
            for name in POLICIES + ["rule"]:
                s = pooled(by_mw[model, w], lambda r: r["sim"].get(name))
                if s is not None:
                    deploy.append(dict(model=model, workload=w, policy=name,
                                       **dict(zip(("speedup", "lo", "hi"), s))))
    return pd.DataFrame(rows), pd.DataFrame(deploy)


def figure(geo, dep_geo, model, out):
    fig, ax = plt.subplots(figsize=(6.4, 3.4))
    part = geo[geo.model == model]
    xs = {lv: i for i, lv in enumerate(LEVELS)}
    for knobs, (color, marker, label) in KNOBS.items():
        p = part[part.knobs == knobs].set_index("level").reindex(LEVELS).dropna(subset=["geomean_speedup"])
        if p.empty:
            continue
        ax.plot([xs[lv] for lv in p.index], p.geomean_speedup, color=color, marker=marker, markersize=6,
                linewidth=2, label=label)
    d = dep_geo[dep_geo.model == model].set_index("policy")["geomean_speedup"]
    for name, (color, style, label) in DEPLOYABLE.items():
        if name in d:
            ax.axhline(d[name], color=color, linestyle=style, linewidth=1.5, label=f"{label} (deployable)")
    ax.axhline(1.0, color="#999999", linewidth=1)
    ax.set_xticks(range(len(LEVELS)))
    ax.set_xticklabels([LEVEL_LABELS[lv] for lv in LEVELS], fontsize=8)
    ax.set_xlabel("granularity of the hindsight choice (finer →)")
    ax.set_ylabel("speedup over vanilla (geomean)")
    ax.grid(axis="y", color="#e5e5e5", linewidth=0.8)
    ax.set_title(f"{model}: hindsight headroom by granularity (simulated, batch 16)", fontsize=9, loc="left")
    ax.legend(frameon=False, fontsize=7, loc="center left", bbox_to_anchor=(1.0, 0.5))
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(out, f"fig_granularity_{model}.{ext}"), bbox_inches="tight")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", default="results")
    ap.add_argument("--extra-results", nargs="*", default=["results_grid"], help="extra-budget runs (optional)")
    ap.add_argument("--predictors", default="predictors")
    ap.add_argument("--split", nargs="+", default=["test", "test_unseen"])
    ap.add_argument("--tune-split", default="dev", help="split the simple rule is chosen on")
    ap.add_argument("--models", nargs="*", default=None)
    ap.add_argument("--thresholds", type=int, nargs="+", default=[0, 8192, 16384, 32768, 65536, 131072],
                    help="total batch context (tokens) below which the rule turns speculation off")
    ap.add_argument("--min-budget", type=int, default=32)
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    ap.add_argument("--out", default="figures/granularity")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    index = load_index(args.results, args.extra_results, splits=args.split, models=args.models)
    costs = fit_cost_models(index, None, args.min_budget)
    models = sorted(costs)

    # exp. 5: tune the rule on dev
    rules, rule_rows = {}, []
    try:
        dev = ReplayIndex.load(args.results, splits=[args.tune_split], models=args.models)
    except SystemExit:
        dev = None
        print(f"no {args.tune_split} logs: the simple rule is skipped")
    if dev is not None:
        jobs = [(key, g, costs[key[0]], args.thresholds) for key, g in sorted(dev.groups.items()) if key[0] in costs]
        totals = defaultdict(lambda: defaultdict(lambda: [0, 0.0]))
        for key, out in parallel_map(_tune_worker, jobs, args.workers):
            for cand, (t, ms) in out.items():
                totals[key[0], key[1]][cand][0] += t
                totals[key[0], key[1]][cand][1] += ms
        for (model, workload), cands in totals.items():
            best = max(cands, key=lambda c: cands[c][0] / cands[c][1])
            rules[model, workload] = best
            rule_rows.append(dict(model=model, workload=workload, k=best[0], b=best[1], min_total_context=best[2],
                                  dev_tokens_per_s=1000 * cands[best][0] / cands[best][1]))
        pd.DataFrame(rule_rows).to_csv(os.path.join(args.out, "rule_choice.csv"), index=False)
        print("simple rule chosen on dev:\n" + pd.DataFrame(rule_rows).to_string(index=False))

    jobs = [(key, g, costs[key[0]], args.predictors, rules.get((key[0], key[1])))
            for key, g in sorted(index.groups.items()) if g.speculative_configs()]
    results = parallel_map(_test_worker, jobs, args.workers)
    table, deploy = aggregate(results, models)
    table.to_csv(os.path.join(args.out, "granularity.csv"), index=False)
    deploy.to_csv(os.path.join(args.out, "deployable.csv"), index=False)
    geo = (table.groupby(["model", "level", "knobs"])["speedup"].apply(geometric_mean).rename("geomean_speedup")
           .reset_index())
    oracle = geo[(geo.level == "cycle") & (geo.knobs == "k+b")].set_index("model")["geomean_speedup"]
    geo["share_of_cycle_oracle_gain"] = [(s - 1) / (oracle.get(m, float("nan")) - 1) for m, s in
                                         zip(geo.model, geo.geomean_speedup)]
    geo.to_csv(os.path.join(args.out, "granularity_geomean.csv"), index=False)
    dep_geo = (deploy.groupby(["model", "policy"])["speedup"].apply(geometric_mean).rename("geomean_speedup")
               .reset_index()) if not deploy.empty else pd.DataFrame(columns=["model", "policy", "geomean_speedup"])
    dep_geo["share_of_cycle_oracle_gain"] = [(s - 1) / (oracle.get(m, float("nan")) - 1) for m, s in
                                             zip(dep_geo.model, dep_geo.geomean_speedup)]
    dep_geo.to_csv(os.path.join(args.out, "deployable_geomean.csv"), index=False)
    for model in models:
        figure(geo, dep_geo, model, args.out)
    print(geo.pivot_table(index=["model", "knobs"], columns="level", values="geomean_speedup")
          .reindex(columns=LEVELS).round(3).to_string())
    print(dep_geo.round(3).to_string(index=False))
    print(f"wrote {args.out}/")


if __name__ == "__main__":
    main()
