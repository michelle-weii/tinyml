"""One command: every policy and ablation in the simulator, every Person 5 table and figure.

    python -m sim.run_all --results results --out figures/sim --split test test_unseen \
        --predictors predictors --cost-table cost/cost_table.csv

Works with whatever logs exist: missing predictors skip the CoverSpec rows, a missing cost
table falls back to fitting the logs' own cycle times, and a missing best_fixed.json is
created from dev logs if they exist (otherwise from the evaluated split).
"""

import argparse
import json
import os

import pandas as pd

from .best_fixed import select_best_fixed
from .cost import CostModel
from .experiments import ExperimentRunner
from .figures import FigureMaker
from .replay import ReplayIndex


def fit_cost_models(index: ReplayIndex, cost_table: str, min_budget: int, log=print):
    models = {}
    for model in sorted({key[0] for key in index.groups}):
        if cost_table and os.path.exists(cost_table):
            models[model] = CostModel.from_cost_table(cost_table, model, min_budget)
            source = cost_table
        else:
            rows = pd.DataFrame([r for key, g in index.groups.items() if key[0] == model for r in g.cost_rows])
            models[model] = CostModel.fit(rows, min_budget)
            source = "logged cycle times"
        errors = ", ".join(f"k={k}: {100 * e:.1f}%" for k, e in sorted(models[model].fit_error.items()))
        log(f"cost model for {model} from {source}; fit error {errors}")
        if not models[model].has(0):
            log(f"  {model}: no vanilla (k = 0) timings in these logs; pass --cost-table or include a test split")
    return models


def load_best_fixed(path: str, results: str, split, log=print):
    if path and os.path.exists(path):
        with open(path) as handle:
            return json.load(handle)
    for selection_split in (["dev"], split):
        try:
            best = select_best_fixed(ReplayIndex.load(results, splits=selection_split))
        except SystemExit:
            continue
        log(f"best fixed selected on {selection_split}: "
            + "; ".join(f"{m}/{w} {c['policy']}" for m, ws in best.items() for w, c in ws.items()))
        return best
    return {}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", default="results")
    parser.add_argument("--out", default="figures/sim")
    parser.add_argument("--split", nargs="+", default=["test", "test_unseen"])
    parser.add_argument("--models", nargs="*", default=None)
    parser.add_argument("--predictors", default="predictors", help="dir with <model>/<variant>.npz")
    parser.add_argument("--cost-table", default=None, help="Person 2's cost table CSV")
    parser.add_argument("--best-fixed", default=None, help="JSON from sim.best_fixed")
    parser.add_argument("--min-budget", type=int, default=32, help="engine num_min_budget: 32 (run_meta.json min_budget); 0 for synthetic logs")
    args = parser.parse_args()

    os.makedirs(args.out, exist_ok=True)
    index = ReplayIndex.load(args.results, splits=args.split, models=args.models)
    cost_models = fit_cost_models(index, args.cost_table, args.min_budget)
    best_fixed = load_best_fixed(args.best_fixed, args.results, args.split)
    with open(os.path.join(args.out, "best_fixed.json"), "w") as handle:
        json.dump(best_fixed, handle, indent=2)

    tables = ExperimentRunner(index, cost_models, args.predictors, best_fixed).run()
    for name, table in tables.items():
        table.to_csv(os.path.join(args.out, f"{name}.csv"), index=False)
    for note in FigureMaker(tables["summary"], args.out).all():
        print(note)

    geomean = tables["geomean"]
    if not geomean.empty:
        print("\nGeometric-mean speedup over vanilla:")
        print(geomean.sort_values(["model", "source", "geomean_speedup"]).to_string(index=False))


if __name__ == "__main__":
    main()
