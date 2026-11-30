"""Policies: each cycle, pick one draft length k for the batch and a budget b per request.

k is per batch because batch-mates run in lockstep, drafting and verifying in the same
forward passes (log-format rule 4); b is per request because it only changes which KV indices are read. The engine
and the simulator call the same `choose(state)`.
"""

from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence

import numpy as np

from .cost import CostModel

BUDGETS = (0.02, 0.05, 0.10)
DRAFT_LENGTHS = (4, 8, 16)
MAX_DRAFT = 16
ALPHA_PRIOR = (4.0, 1.0)  # matches Person 3's label extractor: alpha starts at 0.8
ALPHA_DECAY = 0.9


@dataclass
class RequestView:
    request_id: str
    context_len: int
    coverage: np.ndarray  # (3,) in BUDGETS order, from the preceding verification
    hidden: Optional[np.ndarray]
    alpha: float  # scalar decayed acceptance, the predictor's input
    prompt_coverage: np.ndarray
    prompt_hidden: Optional[np.ndarray]


@dataclass
class BatchState:
    requests: List[RequestView]
    # Simulation only: the logged accept count for (request, k, b) this cycle. Used by the oracle.
    lookahead: Optional[Callable[[str, int, float], int]] = None


@dataclass
class Decision:
    k: int
    budgets: Dict[str, float] = field(default_factory=dict)


class Policy:
    name = "policy"

    def choose(self, state: BatchState) -> Decision:
        raise NotImplementedError

    def observe(self, request_id: str, k: int, budget: float, num_accepted: int) -> None:
        """Called after each verification; adaptive policies update here."""


class FixedPolicy(Policy):
    def __init__(self, k: int, budget: float, name: Optional[str] = None):
        self.k, self.budget = k, budget
        self.name = name or ("vanilla" if k == 0 else f"fixed_k{k}_b{int(round(budget * 100))}")

    def choose(self, state: BatchState) -> Decision:
        return Decision(self.k, {r.request_id: self.budget for r in state.requests})


class ScoredPolicy(Policy):
    """Maximizes expected batch tokens per millisecond under the cost model.

    For a fixed k the cycle time is linear in each request's draft reads, so the best per-request
    budgets come from Dinkelbach iterations: pick b_i maximizing E_i(k, b) - rho * (draft ms of b),
    then set rho to the resulting tokens/ms. Each step is exact and it converges in a few rounds.
    """

    def __init__(self, cost_model: CostModel, name: str, draft_lengths: Sequence[int] = DRAFT_LENGTHS,
                 budgets: Sequence[float] = BUDGETS, allow_no_speculation: bool = True):
        self.cost_model = cost_model
        self.name = name
        self.draft_lengths = list(draft_lengths)
        self.budget_columns = [BUDGETS.index(b) for b in budgets]
        self.allow_no_speculation = allow_no_speculation

    def expected_tokens(self, state: BatchState, k: int) -> np.ndarray:
        """(requests, 3) expected tokens emitted this cycle at each budget, for draft length k."""
        raise NotImplementedError

    def choose(self, state: BatchState) -> Decision:
        contexts = [r.context_len for r in state.requests]
        draft_reads = np.array([[self.cost_model.budget_tokens(b, c) for b in BUDGETS] for c in contexts], float)
        best_rate, best = -1.0, None
        if self.allow_no_speculation:
            best_rate = len(contexts) / self.cost_model.cycle_ms(0, [], contexts)
            best = Decision(0, {r.request_id: 0.0 for r in state.requests})
        for k in self.draft_lengths:
            tokens = self.expected_tokens(state, k)[:, self.budget_columns]
            reads_ms = self.cost_model.marginal_ms_per_token(k) * k * draft_reads[:, self.budget_columns]
            fixed_ms = self.cost_model.fixed_ms(k, contexts)
            rate, choice = 0.0, None
            for _ in range(10):
                new_choice = np.argmax(tokens - rate * reads_ms, axis=1)
                rows = np.arange(len(contexts))
                rate = tokens[rows, new_choice].sum() / (fixed_ms + reads_ms[rows, new_choice].sum())
                if choice is not None and np.array_equal(choice, new_choice):
                    break
                choice = new_choice
            if rate > best_rate:
                best_rate = rate
                best = Decision(k, {r.request_id: BUDGETS[self.budget_columns[j]]
                                    for r, j in zip(state.requests, choice)})
        return best


def tokens_from_conditional(probabilities: np.ndarray, k: int) -> np.ndarray:
    """1 + E[accepted] from conditional acceptance (requests, 3, 16): chain rule over positions."""
    return 1.0 + np.cumprod(probabilities[..., :k], axis=-1).sum(axis=-1)


class OnlineAlphaPolicy(ScoredPolicy):
    """Training-free baseline: decayed accept/reject counts per request and budget."""

    def __init__(self, cost_model: CostModel, name: str = "online_alpha", decay: float = ALPHA_DECAY, **kwargs):
        super().__init__(cost_model, name, **kwargs)
        self.decay = decay
        self.counts: Dict[tuple, List[float]] = {}

    def _counts(self, request_id: str, budget: float) -> List[float]:
        return self.counts.setdefault((request_id, round(budget, 2)), list(ALPHA_PRIOR))

    def expected_tokens(self, state: BatchState, k: int) -> np.ndarray:
        alpha = np.array([[a / (a + r) for a, r in (self._counts(v.request_id, b) for b in BUDGETS)]
                          for v in state.requests])
        return tokens_from_conditional(np.repeat(alpha[..., None], MAX_DRAFT, axis=-1), k)

    def observe(self, request_id: str, k: int, budget: float, num_accepted: int) -> None:
        if k == 0:
            return
        counts = self._counts(request_id, budget)
        # Count the one rejection, not k - n misses: positions after it were never checked.
        counts[0] = self.decay * counts[0] + num_accepted
        counts[1] = self.decay * counts[1] + (1.0 if num_accepted < k else 0.0)


class CoverSpecPolicy(ScoredPolicy):
    """Acceptance from Person 4's predictor export, one batched call per cycle."""

    def __init__(self, cost_model: CostModel, predictor, name: str = "coverspec", **kwargs):
        super().__init__(cost_model, name, **kwargs)
        self.predictor = predictor
        self.prompt_only = getattr(predictor, "variant", "") == "prompt_only"
        self.missing_hidden = 0
        # Cache one predictor call per cycle. Keep the state object itself, not id(state):
        # Python reuses ids of freed objects, which served stale predictions to later cycles.
        self._cache_state, self._cache = None, None

    def _probabilities(self, state: BatchState) -> np.ndarray:
        if state is not self._cache_state:
            if self.prompt_only:
                hidden = [r.prompt_hidden for r in state.requests]
                coverage = np.stack([r.prompt_coverage for r in state.requests])
                alpha = np.full(len(state.requests), ALPHA_PRIOR[0] / sum(ALPHA_PRIOR))
            else:
                hidden = [r.hidden for r in state.requests]
                coverage = np.stack([r.coverage for r in state.requests])
                alpha = np.array([r.alpha for r in state.requests])
            self.missing_hidden += sum(h is None for h in hidden)
            width = next((len(h) for h in hidden if h is not None), 256)
            hidden = np.stack([np.zeros(width, np.float32) if h is None else h for h in hidden])
            self._cache_state, self._cache = state, self.predictor.predict(hidden, coverage, alpha)
        return self._cache

    def expected_tokens(self, state: BatchState, k: int) -> np.ndarray:
        return tokens_from_conditional(self._probabilities(state), k)


class OraclePolicy(ScoredPolicy):
    """Upper bound: scores every (k, b) with the accept count actually logged for it here."""

    def __init__(self, cost_model: CostModel, name: str = "oracle", **kwargs):
        super().__init__(cost_model, name, **kwargs)

    def expected_tokens(self, state: BatchState, k: int) -> np.ndarray:
        return np.array([[1.0 + state.lookahead(r.request_id, k, b) for b in BUDGETS] for r in state.requests])
