"""Runs every policy and ablation over the logged groups and aggregates results.

Output tables (all speedups are over vanilla, from the same source: simulated policies
over simulated vanilla, measured runs over measured vanilla):
    per_run.csv     one row per (model, workload, seed, policy, source)
    summary.csv     seeds pooled: tokens/s, latency, speedup with 95% CI, fraction of oracle
    geomean.csv     geometric-mean speedup across workloads, per model and policy
    usage.csv       how often each k and b was chosen by adaptive policies
"""

import os
from collections import defaultdict
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from analysis.common import CONFIGS, cfg_policy
from .cost import CostModel
from .metrics import fraction_of_oracle, geometric_mean, latency_summary, paired_speedup
from .policies import (BUDGETS, CoverSpecPolicy, FixedPolicy, OnlineAlphaPolicy, OraclePolicy)
from .replay import ReplayIndex
from .simulator import BatchSimulator

PREDICTOR_VARIANTS = ("full", "no_coverage", "single_alpha", "prompt_only")
DEFAULT_POLICY = "fixed_k8_b5"


def load_predictors(predictor_dir: Optional[str], model: str) -> Dict[str, object]:
    if not predictor_dir:
        return {}
    from predictor.model import Predictor  # imported lazily so the simulator runs without Person 4's code

    found = {}
    for variant in PREDICTOR_VARIANTS:
        path = os.path.join(predictor_dir, model, f"{variant}.npz")
        if os.path.exists(path):
            found[variant] = Predictor(path)
    return found


def build_policies(cost_model: CostModel, predictors: Dict[str, object], best_fixed: Optional[dict]):
    """Fresh policy objects for one run (adaptive policies keep per-request state)."""
    if not cost_model.has(0):
        return []  # every scored policy needs the k = 0 cost; run_all stops earlier with a message
    policies = [FixedPolicy(k, b) for k, b in CONFIGS]
    if best_fixed:
        policies.append(FixedPolicy(best_fixed["k"], best_fixed["b"], name="best_fixed"))
    policies.append(OnlineAlphaPolicy(cost_model))
    policies.append(OraclePolicy(cost_model))
    if "full" in predictors:
        full = predictors["full"]
        policies += [
            CoverSpecPolicy(cost_model, full, name="coverspec"),
            CoverSpecPolicy(cost_model, full, name="ablate_draft_only", budgets=(0.05,)),
            CoverSpecPolicy(cost_model, full, name="ablate_sparsity_only", draft_lengths=(8,),
                            allow_no_speculation=False),
            CoverSpecPolicy(cost_model, full, name="ablate_no_k0", allow_no_speculation=False),
        ]
    for variant in ("no_coverage", "single_alpha", "prompt_only"):
        if variant in predictors:
            policies.append(CoverSpecPolicy(cost_model, predictors[variant], name=f"ablate_{variant}"))
    return policies


class ExperimentRunner:
    def __init__(self, index: ReplayIndex, cost_models: Dict[str, CostModel], predictor_dir: Optional[str] = None,
                 best_fixed: Optional[dict] = None, log=print):
        self.index = index
        self.cost_models = cost_models
        self.predictor_dir = predictor_dir
        self.best_fixed = best_fixed or {}
        self.log = log

    def run(self) -> Dict[str, pd.DataFrame]:
        rows, usage = [], []
        pooled = defaultdict(lambda: ({}, {}, [], []))  # (model, workload, policy, source) -> tokens, ms, lat, w
        predictors_by_model = {}
        for (model, workload, split, seed), group in sorted(self.index.groups.items()):
            if model not in predictors_by_model:
                predictors_by_model[model] = load_predictors(self.predictor_dir, model)
            cost_model = self.cost_models[model]
            best = self.best_fixed.get(model, {}).get(workload)
            if not group.speculative_configs():
                self._record_measured(rows, pooled, model, workload, split, seed, group, best)
                self.log(f"{model} {workload} {split} seed {seed}: no finished speculative runs yet; measured only")
                continue
            simulator = BatchSimulator(group, cost_model)
            # Adaptive policies may pick any (k, b), so they need the full grid and every k's cost.
            complete = all(group.has_config(k, b) and cost_model.has(k) for k, b in CONFIGS if k > 0)
            if not complete:
                self.log(f"{model} {workload} {split} seed {seed}: grid incomplete; adaptive policies skipped")
            for policy in build_policies(cost_model, predictors_by_model[model], best):
                if isinstance(policy, FixedPolicy):
                    if policy.k > 0 and not (group.has_config(policy.k, policy.budget) and cost_model.has(policy.k)):
                        continue
                elif not complete:
                    continue
                result = simulator.run(policy)
                self._record(rows, pooled, model, workload, split, seed, policy.name, "simulated",
                             result.batch_tokens, result.batch_ms, result.latency_ms, result.latency_weight)
                own_config = (policy.k, round(policy.budget, 2)) if isinstance(policy, FixedPolicy) else None
                if own_config in group.traces and policy.name != "best_fixed":
                    # Simulator check: replay the config at its own logged lengths, compare to measured.
                    replay = simulator.run(FixedPolicy(*own_config), own_lengths_of=own_config)
                    self._record(rows, pooled, model, workload, split, seed, policy.name, "replayed",
                                 replay.batch_tokens, replay.batch_ms)
                if policy.name in ("online_alpha", "oracle") or policy.name.startswith(("coverspec", "ablate")):
                    total = sum(result.k_cycles.values())
                    usage += [dict(model=model, workload=workload, seed=seed, policy=policy.name, knob="k",
                                   value=k, share=n / total) for k, n in sorted(result.k_cycles.items())]
                    spec = sum(result.budget_cycles.values()) or 1
                    usage += [dict(model=model, workload=workload, seed=seed, policy=policy.name, knob="b",
                                   value=b, share=n / spec) for b, n in sorted(result.budget_cycles.items())]
                if getattr(policy, "missing_hidden", 0):
                    self.log(f"  warning: {policy.name} had {policy.missing_hidden} cycles without a hidden state")
            self._record_measured(rows, pooled, model, workload, split, seed, group, best)
            self.log(f"simulated {model} {workload} {split} seed {seed}")
        per_run = pd.DataFrame(rows)
        summary = self._summarize(pooled)
        return dict(per_run=per_run, summary=summary, geomean=self._geomean(summary), usage=pd.DataFrame(usage))

    def _record_measured(self, rows, pooled, model, workload, split, seed, group, best):
        for config, batches in group.measured.items():
            names = [cfg_policy(*config)]
            if best and (best["k"], round(best["b"], 2)) == config:
                names.append("best_fixed")
            tokens = {b: t for b, (t, _) in batches.items()}
            milliseconds = {b: m for b, (_, m) in batches.items()}
            for name in names:
                self._record(rows, pooled, model, workload, split, seed, name, "measured", tokens, milliseconds)

    @staticmethod
    def _record(rows, pooled, model, workload, split, seed, policy, source, tokens, milliseconds,
                latency=None, weight=None):
        row = dict(model=model, workload=workload, split=split, seed=seed, policy=policy, source=source,
                   tokens=sum(tokens.values()), seconds=sum(milliseconds.values()) / 1000)
        row["tokens_per_s"] = row["tokens"] / row["seconds"]
        if latency:
            row["latency_mean_ms"], row["latency_p99_ms"] = latency_summary(latency, weight)
        rows.append(row)
        bucket = pooled[model, workload, policy, source]
        # Batch ids repeat across seeds and splits (test / test_unseen), so key pooled
        # batches by (split, seed, batch).
        bucket[0].update({(split, seed, b): t for b, t in tokens.items()})
        bucket[1].update({(split, seed, b): m for b, m in milliseconds.items()})
        if latency:
            bucket[2].extend(latency)
            bucket[3].extend(weight)

    @staticmethod
    def _summarize(pooled) -> pd.DataFrame:
        rows = []
        for (model, workload, policy, source), (tokens, milliseconds, latency, weight) in pooled.items():
            base = pooled.get((model, workload, "vanilla", source))
            row = dict(model=model, workload=workload, policy=policy, source=source,
                       tokens_per_s=1000 * sum(tokens.values()) / sum(milliseconds.values()), n_batches=len(tokens))
            if base:
                row["speedup"], row["speedup_lo"], row["speedup_hi"] = paired_speedup(tokens, milliseconds, *base[:2])
            if latency:
                row["latency_mean_ms"], row["latency_p99_ms"] = latency_summary(latency, weight)
            rows.append(row)
        summary = pd.DataFrame(rows)
        if summary.empty:
            return summary
        sim = summary[summary["source"] == "simulated"].set_index(["model", "workload", "policy"])["tokens_per_s"]
        fractions = []
        for r in summary.itertuples():
            key = (r.model, r.workload)
            try:
                fractions.append(fraction_of_oracle(sim[key + (r.policy,)], sim[key + (DEFAULT_POLICY,)],
                                                    sim[key + ("oracle",)]) if r.source == "simulated" else np.nan)
            except KeyError:
                fractions.append(np.nan)
        summary["fraction_of_oracle"] = fractions
        return summary.sort_values(["model", "workload", "source", "policy"]).reset_index(drop=True)

    @staticmethod
    def _geomean(summary: pd.DataFrame) -> pd.DataFrame:
        if summary.empty or "speedup" not in summary:
            return pd.DataFrame()
        rows = []
        for (model, policy, source), group in summary.dropna(subset=["speedup"]).groupby(["model", "policy", "source"]):
            rows.append(dict(model=model, policy=policy, source=source, workloads=len(group),
                             geomean_speedup=geometric_mean(group["speedup"]),
                             worst_speedup=float(group["speedup"].min())))
        return pd.DataFrame(rows)
