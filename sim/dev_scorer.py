"""Checkpoint scorer for Person 4's trainer: simulated dev tokens/s of one predictor export.

    SIM_RESULTS=results SIM_MODEL=Qwen3-8B python -m predictor.train ... --dev-scorer sim.dev_scorer:score

Optional: SIM_COST_TABLE (Person 2's CSV), SIM_MIN_BUDGET (default 128; 0 for synthetic logs).
Dev logs have no vanilla runs, so without a cost table the k = 0 option is unavailable and
candidates are scored with speculation always on (a warning says so).
The score is the geometric mean over workloads of simulated tokens/s, so no single workload
dominates checkpoint selection.
"""

import os
from functools import lru_cache

from predictor.model import Predictor
from .cost import CostModel
from .metrics import geometric_mean
from .policies import CoverSpecPolicy
from .replay import ReplayIndex
from .run_all import fit_cost_models
from .simulator import BatchSimulator


@lru_cache(maxsize=4)
def _dev_setup(results: str, model: str, cost_table: str, min_budget: int):
    # The trainer calls score() once per epoch and variant; load logs and fit costs only once.
    index = ReplayIndex.load(results, splits=["dev"], models=[model])
    cost_model: CostModel = fit_cost_models(index, cost_table or None, min_budget, log=lambda _: None)[model]
    if not cost_model.has(0):
        print("dev_scorer: no k = 0 cost measurements (pass SIM_COST_TABLE); scoring without the k = 0 option")
    return index, cost_model


def score(checkpoint_path: str) -> float:
    index, cost_model = _dev_setup(os.environ.get("SIM_RESULTS", "results"), os.environ["SIM_MODEL"],
                                   os.environ.get("SIM_COST_TABLE", ""), int(os.environ.get("SIM_MIN_BUDGET", "128")))
    predictor = Predictor(checkpoint_path)
    per_workload = {}
    for (_model, workload, _split, _seed), group in index.groups.items():
        policy = CoverSpecPolicy(cost_model, predictor, allow_no_speculation=cost_model.has(0))
        result = BatchSimulator(group, cost_model).run(policy)
        tokens, milliseconds = per_workload.get(workload, (0, 0.0))
        per_workload[workload] = (tokens + sum(result.batch_tokens.values()),
                                  milliseconds + sum(result.batch_ms.values()))
    return geometric_mean(1000 * t / m for t, m in per_workload.values())
