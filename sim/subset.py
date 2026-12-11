"""Run a chosen subset of policies over the logged groups (used by the what-if and robustness scripts).

Same simulator, cost models and predictors as run_all; only fewer policies, plus three knobs:
  cost_models  can be modified (whatif_kv.py scales the KV-read terms),
  reference    which logged run provides coverage and hidden states (robustness.py swaps it),
  drop         request ids to leave out (robustness.py drops repetition loops).
Speedups are paired over simulated vanilla with the same bootstrap as run_all.
"""

from collections import Counter, defaultdict
from typing import Dict, Iterable, Optional, Set

import numpy as np
import pandas as pd

from .experiments import load_predictors
from .metrics import geometric_mean, latency_summary, paired_speedup
from .policies import CoverSpecPolicy, FixedPolicy, OnlineAlphaPolicy, OraclePolicy
from .replay import REFERENCE_CONFIG, ReplayIndex
from .simulator import BatchSimulator

FACTORIES = {
    "vanilla": lambda c, p: FixedPolicy(0, 0.0),
    "fixed_k8_b5": lambda c, p: FixedPolicy(8, 0.05),
    "online_alpha": lambda c, p: OnlineAlphaPolicy(c),
    "oracle": lambda c, p: OraclePolicy(c),
    "coverspec": lambda c, p: CoverSpecPolicy(c, p["full"], name="coverspec"),
    "ablate_no_coverage": lambda c, p: CoverSpecPolicy(c, p["no_coverage"], name="ablate_no_coverage"),
    "ablate_prompt_only": lambda c, p: CoverSpecPolicy(c, p["prompt_only"], name="ablate_prompt_only"),
    "ablate_draft_only": lambda c, p: CoverSpecPolicy(c, p["full"], name="ablate_draft_only", budgets=(0.05,)),
    "ablate_sparsity_only": lambda c, p: CoverSpecPolicy(c, p["full"], name="ablate_sparsity_only",
                                                         draft_lengths=(8,), allow_no_speculation=False),
}


def run_subset(index: ReplayIndex, cost_models: Dict, predictor_dir: Optional[str], policies: Iterable[str],
               reference=None, drop: Optional[Dict[tuple, Set[str]]] = None, log=print) -> pd.DataFrame:
    """One row per (model, workload, policy): tok/s, speedup [95% CI], latency, k and b usage."""
    policies = ["vanilla"] + [p for p in policies if p != "vanilla"]
    pooled = defaultdict(lambda: ({}, {}, [], [], Counter(), Counter()))
    predictors = {}
    for key, group in sorted(index.groups.items()):
        model, workload, split, seed = key
        if not group.speculative_configs():
            continue
        if model not in predictors:
            predictors[model] = load_predictors(predictor_dir, model)
        original = group.batches
        if drop and drop.get(key):
            group.batches = {b: [r for r in rids if r not in drop[key]] for b, rids in original.items()}
            group.batches = {b: rids for b, rids in group.batches.items() if rids}
        try:
            sim = BatchSimulator(group, cost_models[model], reference=reference or REFERENCE_CONFIG)
            for name in policies:
                try:
                    policy = FACTORIES[name](cost_models[model], predictors[model])
                except KeyError:
                    continue                      # predictor variant not available
                res = sim.run(policy)
                tokens, ms, lat, w, ks, bs = pooled[model, workload, name]
                tokens.update({(split, seed, b): t for b, t in res.batch_tokens.items()})
                ms.update({(split, seed, b): m for b, m in res.batch_ms.items()})
                lat.extend(res.latency_ms)
                w.extend(res.latency_weight)
                ks.update(res.k_cycles)
                bs.update(res.budget_cycles)
        finally:
            group.batches = original
        log(f"  simulated {model} {workload} {split} seed {seed}")
    rows = []
    for (model, workload, name), (tokens, ms, lat, w, ks, bs) in pooled.items():
        base = pooled.get((model, workload, "vanilla"))
        sp, lo, hi = paired_speedup(tokens, ms, base[0], base[1])
        mean, p99 = latency_summary(lat, w)
        row = dict(model=model, workload=workload, policy=name, tokens_per_s=1000 * sum(tokens.values()) / sum(ms.values()),
                   speedup=sp, speedup_lo=lo, speedup_hi=hi, latency_mean_ms=mean, latency_p99_ms=p99,
                   batches=len(tokens))
        nk, nb = sum(ks.values()) or 1, sum(bs.values()) or 1
        row.update({f"k{k}_share": n / nk for k, n in sorted(ks.items())})
        row.update({f"b{int(round(b * 100))}_share": n / nb for b, n in sorted(bs.items())})
        rows.append(row)
    return pd.DataFrame(rows).sort_values(["model", "workload", "policy"]).reset_index(drop=True)


def geomean_table(table: pd.DataFrame, extra: Iterable[str] = ()) -> pd.DataFrame:
    keys = ["model", "policy", *extra]
    return (table.groupby(keys)["speedup"].apply(lambda s: geometric_mean(s)).rename("geomean_speedup")
            .reset_index())


def scale_kv(cost_model, scale: float):
    """Copy of a cost model with both KV-read terms (verification and draft) multiplied by `scale`;
    the fixed per-cycle term (weights) and the per-request term are unchanged."""
    from .cost import CostModel
    factor = np.array([1.0, scale, scale, 1.0])
    return CostModel({k: c * factor for k, c in cost_model.coefficients.items()}, cost_model.min_budget,
                     dict(cost_model.fit_error), dict(cost_model.batch_squared))
