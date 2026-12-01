"""Cycle-time model: how long one lockstep batch cycle takes for a given configuration.

Decode is memory-bound, so a cycle's time is close to linear in the KV tokens the whole
batch reads. Verification and draft reads go through different kernels, so they get separate
coefficients. We fit, per draft length k,

    cycle_ms = c0 + c_verify * sum(L_i) + c_draft * k * sum(budget_tokens(b_i, L_i)) + c_batch * batch_size

The logs give total tokens_read; verification reads are the batch's summed context lengths,
and draft reads are the remainder.
The fit comes from Person 2's cost table if given, otherwise from the logs' own timings.
"""

import math
from typing import Dict, List, Sequence

import numpy as np
import pandas as pd

COST_TABLE_COLUMNS = {"cycle ms": "cycle_ms", "batch size": "batch_size", "total tokens read": "tokens_read",
                      "context length": "context_len"}


class CostModel:
    def __init__(self, coefficients: Dict[int, np.ndarray], min_budget: int, fit_error: Dict[int, float]):
        self.coefficients = coefficients
        self.min_budget = min_budget
        self.fit_error = fit_error  # mean absolute % error of the fit, per k

    @classmethod
    def fit(cls, rows: pd.DataFrame, min_budget: int) -> "CostModel":
        coefficients, fit_error = {}, {}
        for k, group in rows.groupby("k"):
            draft_tokens = group["tokens_read"] - group["verify_tokens"]
            design = np.column_stack([np.ones(len(group)), group["verify_tokens"], draft_tokens,
                                      group["batch_size"]]).astype(float)
            target = group["cycle_ms"].to_numpy(float)
            solution, *_ = np.linalg.lstsq(design, target, rcond=None)
            coefficients[int(k)] = solution
            fit_error[int(k)] = float(np.mean(np.abs(design @ solution - target) / target))
        return cls(coefficients, min_budget, fit_error)

    @classmethod
    def from_cost_table(cls, path: str, model: str, min_budget: int) -> "CostModel":
        table = pd.read_csv(path).rename(columns=lambda c: COST_TABLE_COLUMNS.get(c.strip().lower(), c.strip().lower()))
        if "model" in table:
            table = table[table["model"] == model]
        if "verify_tokens" not in table:
            # The benchmark holds every request at one context length.
            table["verify_tokens"] = table["batch_size"] * table["context_len"]
        return cls.fit(table[["k", "tokens_read", "verify_tokens", "batch_size", "cycle_ms"]], min_budget)

    def budget_tokens(self, budget: float, context_len: int) -> int:
        # SparseSpec never drafts with fewer than num_min_budget tokens (32 in our engine; SparseSpec's own default is 128).
        return min(context_len, max(self.min_budget, math.ceil(budget * context_len)))

    def tokens_read(self, k: int, budgets: Sequence[float], contexts: Sequence[int]) -> int:
        verify = int(sum(contexts))
        if k == 0:
            return verify
        return verify + k * sum(self.budget_tokens(b, c) for b, c in zip(budgets, contexts))

    def cycle_ms(self, k: int, budgets: Sequence[float], contexts: Sequence[int]) -> float:
        draft_tokens = self.tokens_read(k, budgets, contexts) - sum(contexts)
        return self.fixed_ms(k, contexts) + self.marginal_ms_per_token(k) * draft_tokens

    def cycle_ms_from_reads(self, k: int, tokens_read: int, verify_tokens: int, batch_size: int) -> float:
        """Predicted time of a logged cycle from its own read counts (used to check extrapolation)."""
        c0, c_verify, c_draft, c_batch = self._coefficients(k)
        return float(c0 + c_verify * verify_tokens + c_draft * (tokens_read - verify_tokens) + c_batch * batch_size)

    def marginal_ms_per_token(self, k: int) -> float:
        """Cost of one more draft KV read, the only term the per-request budgets change."""
        return float(self._coefficients(k)[2])

    def fixed_ms(self, k: int, contexts: Sequence[int]) -> float:
        """Cycle time excluding the draft reads."""
        c0, c_verify, _, c_batch = self._coefficients(k)
        return float(c0 + c_verify * sum(contexts) + c_batch * len(contexts))

    def has(self, k: int) -> bool:
        return k in self.coefficients

    def _coefficients(self, k: int) -> np.ndarray:
        if k not in self.coefficients:
            raise KeyError(f"no cost measurements for k = {k}; available: {sorted(self.coefficients)}")
        return self.coefficients[k]
