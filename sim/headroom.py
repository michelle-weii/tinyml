"""How much of the per-cycle oracle's gain is predictable, and how much is luck? (CPU)

    python -m sim.headroom --results results --predictors predictors --workers 16 --out figures/headroom

The usual oracle scores every (k, b) with the accept count that was actually logged for that cycle, so it
"knows" this cycle's coin flip. Here the oracle is given progressively less of that:

  this cycle      the standard oracle (sim.policies.OraclePolicy)
  +-w cycles      the mean accept count of the w logged cycles on each side, excluding this one
                  (leave-one-out: it knows the request's local acceptance rate, not this cycle's outcome)
  whole request   the mean over every other cycle of the request (its average difficulty, in hindsight)

If acceptance had predictable easy and hard stretches, the +-1 to +-16 oracles would keep most of the
oracle's gain. If it is mostly per-cycle noise (sim.acceptance_structure: 97-99% of the variance is within a
request, lag-1 autocorrelation ~0.03), they fall to roughly what a good predictor can reach, and the gap
between "this cycle" and the rest is luck that no deployable policy can capture. CoverSpec (the learned
predictor) is drawn on the same batches for reference.

Outputs: headroom.csv (per model, workload, oracle), headroom_geomean.csv (+ share of the oracle's gain),
fig_headroom.png/pdf.
"""
import argparse
import os
from collections import defaultdict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from .experiments import load_predictors  # noqa: E402
from .metrics import geometric_mean, paired_speedup  # noqa: E402
from .policies import BUDGETS, FixedPolicy, OraclePolicy, ScoredPolicy  # noqa: E402
from .regime import MAIN_CONFIGS, parallel_map  # noqa: E402
from .replay import ReplayIndex, config_of  # noqa: E402
from .run_all import fit_cost_models  # noqa: E402
from .simulator import BatchSimulator  # noqa: E402
from .subset import FACTORIES  # noqa: E402

WINDOWS = [0, 1, 2, 4, 16, 64, None]          # 0 = the standard oracle, None = whole request
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 150})


def window_label(w):
    return "this cycle\n(oracle)" if w == 0 else ("whole\nrequest" if w is None else f"±{w}")


def policy_name(w):
    return "oracle" if w == 0 else ("oracle_request" if w is None else f"oracle_pm{w}")


class SmoothedOraclePolicy(ScoredPolicy):
    """Oracle that sees the logged accept counts around this cycle, but not this cycle's own."""

    def __init__(self, cost_model, group, window, **kwargs):
        super().__init__(cost_model, policy_name(window), **kwargs)
        self.group, self.window = group, window
        self._cum = {}

    def _mean(self, request_id, k, b, context):
        trace = self.group.trace(config_of(k, b), request_id)
        key = (id(trace), k)
        cum = self._cum.get(key)
        if cum is None:
            cum = np.concatenate([[0.0], np.cumsum(np.minimum(trace.num_accepted, k).astype(float))])
            self._cum[key] = cum
        n = len(cum) - 1
        row = trace.row_at(context)
        lo, hi = (0, n) if self.window is None else (max(0, row - self.window), min(n, row + self.window + 1))
        count = hi - lo - 1
        if count <= 0:                               # a one-cycle request: nothing else to look at
            lo, hi, count = 0, n, n - 1
        if count <= 0:
            return float(cum[n])
        return float((cum[hi] - cum[lo] - (cum[row + 1] - cum[row])) / count)

    def expected_tokens(self, state, k):
        return np.array([[1.0 + self._mean(r.request_id, k, b, r.context_len) for b in BUDGETS]
                         for r in state.requests])


def _worker(job):
    key, group, cost, predictor_dir, name = job
    sim = BatchSimulator(group, cost)
    if name == "vanilla":
        policy = FixedPolicy(0, 0.0)
    elif name == "coverspec":
        policy = FACTORIES["coverspec"](cost, load_predictors(predictor_dir, key[0]))
    else:
        w = {policy_name(w): w for w in WINDOWS}[name]
        policy = OraclePolicy(cost) if w == 0 else SmoothedOraclePolicy(cost, group, w)
    res = sim.run(policy)
    return key, name, dict(res.batch_tokens), dict(res.batch_ms)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", default="results")
    ap.add_argument("--predictors", default="predictors")
    ap.add_argument("--split", nargs="+", default=["test", "test_unseen"])
    ap.add_argument("--models", nargs="*", default=None)
    ap.add_argument("--min-budget", type=int, default=32)
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    ap.add_argument("--out", default="figures/headroom")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    index = ReplayIndex.load(args.results, splits=args.split, models=args.models)
    costs = fit_cost_models(index, None, args.min_budget)
    names = ["vanilla", "coverspec"] + [policy_name(w) for w in WINDOWS]
    groups = {key: g for key, g in sorted(index.groups.items())
              if key[0] in costs and all(g.has_config(k, b) for k, b in MAIN_CONFIGS if k > 0)}
    jobs = [(key, g, costs[key[0]], args.predictors, n) for key, g in groups.items() for n in names]
    runs = defaultdict(dict)                         # (model, workload) -> name -> (tokens, ms) keyed by batch
    for key, name, tokens, ms in parallel_map(_worker, jobs, args.workers):
        model, workload, split, seed = key
        t, m = runs[model, workload].setdefault(name, ({}, {}))
        for b in tokens:
            t[(split, seed, b)], m[(split, seed, b)] = tokens[b], ms[b]

    rows = []
    for (model, workload), r in sorted(runs.items()):
        bt, bm = r["vanilla"]
        for name in names[1:]:
            if name in r:
                s, lo, hi = paired_speedup(*r[name], bt, bm)
                rows.append(dict(model=model, workload=workload, policy=name, speedup=s, lo=lo, hi=hi))
    table = pd.DataFrame(rows)
    table.to_csv(os.path.join(args.out, "headroom.csv"), index=False)
    geo = table.groupby(["model", "policy"])["speedup"].apply(geometric_mean).rename("geomean_speedup").reset_index()
    oracle = geo[geo.policy == "oracle"].set_index("model")["geomean_speedup"]
    geo["share_of_oracle_gain"] = [(s - 1) / (oracle[m] - 1) for m, s in zip(geo.model, geo.geomean_speedup)]
    geo.to_csv(os.path.join(args.out, "headroom_geomean.csv"), index=False)
    print(table.round(3).to_string(index=False))
    print(geo.round(3).to_string(index=False))
    figure(geo, os.path.join(args.out, "fig_headroom"))
    print(f"wrote {args.out}/")


def figure(geo, path):
    colors = ["#257de0", "#f47230"]                  # categorical slots 1-2 (dataviz reference palette)
    fig, ax = plt.subplots(figsize=(5.6, 3.2))
    x = np.arange(len(WINDOWS))
    for i, model in enumerate(sorted(geo.model.unique())):
        g = geo[geo.model == model].set_index("policy")["geomean_speedup"]
        ys = [g.get(policy_name(w), np.nan) for w in WINDOWS]
        ax.plot(x, ys, "-o", color=colors[i % 2], lw=2, ms=6, label=f"{model}: oracle")
        if "coverspec" in g:
            ax.axhline(g["coverspec"], color=colors[i % 2], ls="--", lw=1.2)
            ax.text(x[-1] + 0.15, g["coverspec"], f"CoverSpec\n{g['coverspec']:.2f}×", va="center", fontsize=7,
                    color="#444444")
        ax.text(x[0] - 0.15, ys[0], f"{ys[0]:.2f}×", ha="right", va="center", fontsize=7, color="#444444")
    ax.axhline(1.0, color="#999999", lw=0.8)
    ax.set_xticks(x, [window_label(w) for w in WINDOWS], fontsize=7.5)
    ax.set_xlim(-0.8, len(WINDOWS) - 0.2)
    ax.set_xlabel("what the oracle knows about acceptance (logged cycles around this one, excluding it)")
    ax.set_ylabel("simulated speedup over vanilla\n(geomean, math / code / chat)")
    ax.grid(axis="y", color="#e5e5e5", lw=0.6)
    ax.legend(frameon=False, fontsize=7.5, loc="upper right")
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(f"{path}.{ext}", bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
