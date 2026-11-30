"""Replays one (model, workload, split, seed) group under a policy, batch by batch in lockstep."""

from dataclasses import dataclass, field
from typing import Dict, List

import numpy as np

from .cost import CostModel
from .policies import ALPHA_DECAY, ALPHA_PRIOR, BatchState, Policy, RequestView
from .replay import REFERENCE_CONFIG, RunGroup, config_of


@dataclass
class SimResult:
    batch_tokens: Dict[int, int] = field(default_factory=dict)
    batch_ms: Dict[int, float] = field(default_factory=dict)
    # Per-token latency samples, stored as (ms per token, tokens) to keep memory small.
    latency_ms: List[float] = field(default_factory=list)
    latency_weight: List[int] = field(default_factory=list)
    k_cycles: Dict[int, int] = field(default_factory=dict)  # how often each k was chosen
    budget_cycles: Dict[float, int] = field(default_factory=dict)

    @property
    def tokens_per_s(self) -> float:
        return 1000.0 * sum(self.batch_tokens.values()) / sum(self.batch_ms.values())


class BatchSimulator:
    def __init__(self, group: RunGroup, cost_model: CostModel, reference=REFERENCE_CONFIG, max_cycles=200_000):
        self.group = group
        self.cost_model = cost_model
        self.reference = reference if reference in group.traces else group.speculative_configs()[0]
        self.max_cycles = max_cycles

    def run(self, policy: Policy, own_lengths_of=None) -> SimResult:
        """own_lengths_of: a logged config whose request lengths to use (validation replay)."""
        result = SimResult()
        for batch_id, request_ids in sorted(self.group.batches.items()):
            tokens, milliseconds = self._run_batch(policy, request_ids, result, own_lengths_of)
            result.batch_tokens[batch_id] = tokens
            result.batch_ms[batch_id] = milliseconds
        return result

    def _run_batch(self, policy: Policy, request_ids: List[str], result: SimResult, own_lengths_of):
        group = self.group
        context = {r: group.start_context(r, own_lengths_of) for r in request_ids}
        remaining = {r: group.output_length(r, own_lengths_of) for r in request_ids}
        alpha_counts = {r: list(ALPHA_PRIOR) for r in request_ids}
        prompt_obs = {r: group.observation(r, context[r], self.reference) for r in request_ids}
        batch_tokens, batch_ms = 0, 0.0

        for _ in range(self.max_cycles):
            live = [r for r in request_ids if remaining[r] > 0]
            if not live:
                return batch_tokens, batch_ms
            views = []
            for r in live:
                coverage, hidden = group.observation(r, context[r], self.reference)
                accepts, rejects = alpha_counts[r]
                views.append(RequestView(r, context[r], coverage, hidden, accepts / (accepts + rejects),
                                         prompt_obs[r][0], prompt_obs[r][1]))
            state = BatchState(views, lookahead=lambda rid, k, b: group.accepted(config_of(k, b), rid, context[rid]))
            decision = policy.choose(state)
            k = decision.k
            budgets = [decision.budgets[r] for r in live]
            cycle_ms = self.cost_model.cycle_ms(k, budgets, [context[r] for r in live])
            batch_ms += cycle_ms
            result.k_cycles[k] = result.k_cycles.get(k, 0) + 1

            for r, budget in zip(live, budgets):
                accepted = 0 if k == 0 else group.accepted(config_of(k, budget), r, context[r])
                emitted = min(accepted + 1, remaining[r])
                policy.observe(r, k, budget, accepted)
                if k > 0:
                    # Same scalar decay as the label extractor, so the predictor sees what it trained on.
                    counts = alpha_counts[r]
                    counts[0] = ALPHA_DECAY * counts[0] + accepted
                    counts[1] = ALPHA_DECAY * counts[1] + (1.0 if accepted < k else 0.0)
                    result.budget_cycles[budget] = result.budget_cycles.get(budget, 0) + 1
                context[r] += emitted
                remaining[r] -= emitted
                batch_tokens += emitted
                result.latency_ms.append(cycle_ms / emitted)
                result.latency_weight.append(emitted)
        raise RuntimeError("simulation did not finish; check request lengths and policy")
