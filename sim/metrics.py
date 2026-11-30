"""Throughput, latency and speedup statistics with bootstrap confidence intervals.

Speedups compare two policies on the same batches, so the bootstrap resamples batches
(paired): cycles and batch-mates within a batch are correlated, batches are not.
"""

from typing import Dict, Tuple

import numpy as np

BOOTSTRAP_SAMPLES = 1000


def weighted_percentile(values, weights, percentile: float) -> float:
    order = np.argsort(values)
    values, weights = np.asarray(values)[order], np.asarray(weights)[order]
    cumulative = np.cumsum(weights)
    return float(values[np.searchsorted(cumulative, percentile / 100 * cumulative[-1])])


def latency_summary(latency_ms, weights) -> Tuple[float, float]:
    mean = float(np.average(latency_ms, weights=weights))
    return mean, weighted_percentile(latency_ms, weights, 99)


def throughput(batch_tokens: Dict, batch_ms: Dict) -> float:
    return 1000.0 * sum(batch_tokens.values()) / sum(batch_ms.values())


def paired_speedup(policy_tokens: Dict, policy_ms: Dict, base_tokens: Dict, base_ms: Dict, seed=0):
    """(speedup, low, high) of policy over base, 95% bootstrap over shared batches."""
    batches = sorted(set(policy_tokens) & set(base_tokens))
    pt = np.array([policy_tokens[b] for b in batches], float)
    pm = np.array([policy_ms[b] for b in batches], float)
    bt = np.array([base_tokens[b] for b in batches], float)
    bm = np.array([base_ms[b] for b in batches], float)
    estimate = (pt.sum() / pm.sum()) / (bt.sum() / bm.sum())
    if len(batches) < 2:
        return estimate, estimate, estimate
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(batches), (BOOTSTRAP_SAMPLES, len(batches)))
    samples = (pt[draws].sum(1) / pm[draws].sum(1)) / (bt[draws].sum(1) / bm[draws].sum(1))
    low, high = np.percentile(samples, [2.5, 97.5])
    return float(estimate), float(low), float(high)


def fraction_of_oracle(policy: float, default: float, oracle: float) -> float:
    """(T_policy - T_default) / (T_oracle - T_default), the proposal's headroom metric."""
    gap = oracle - default
    return float("nan") if abs(gap) < 1e-12 else (policy - default) / gap


def geometric_mean(values) -> float:
    values = np.asarray(list(values), float)
    return float(np.exp(np.log(values).mean()))
