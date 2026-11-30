"""Pick the best fixed (k, b) per model and workload from measured runs, for the seed 2-3 jobs.

    python -m sim.best_fixed --results results --split dev --out results/best_fixed.json

Selecting on dev (the logging runs have all 9 configs) keeps the test set clean; --split test
reproduces the plan's original wording.
"""

import argparse
import json
from collections import defaultdict

from analysis.common import cfg_policy
from .replay import ReplayIndex


def select_best_fixed(index: ReplayIndex) -> dict:
    totals = defaultdict(lambda: [0, 0.0])  # (model, workload, config) -> tokens, ms
    for (model, workload, _split, _seed), group in index.groups.items():
        for config, batches in group.measured.items():
            if config[0] == 0:
                continue
            for tokens, milliseconds in batches.values():
                totals[model, workload, config][0] += tokens
                totals[model, workload, config][1] += milliseconds
    best = {}
    for (model, workload, config), (tokens, milliseconds) in totals.items():
        rate = 1000 * tokens / milliseconds
        current = best.setdefault(model, {}).get(workload)
        if current is None or rate > current["tokens_per_s"]:
            best[model][workload] = dict(k=config[0], b=config[1], policy=cfg_policy(*config),
                                         tokens_per_s=round(rate, 2))
    return best


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", default="results")
    parser.add_argument("--split", default="dev")
    parser.add_argument("--out", default="results/best_fixed.json")
    args = parser.parse_args()
    best = select_best_fixed(ReplayIndex.load(args.results, splits=[args.split]))
    with open(args.out, "w") as handle:
        json.dump(best, handle, indent=2)
    for model, workloads in best.items():
        for workload, choice in workloads.items():
            print(f"{model} {workload}: {choice['policy']} ({choice['tokens_per_s']} tok/s)")


if __name__ == "__main__":
    main()
