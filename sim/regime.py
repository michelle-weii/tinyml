"""Shared pieces for the "when does adapting sparse self-speculation pay off?" experiments.

Used by sim.granularity, sim.crossover, sim.batch_regime and sim.acceptance_structure:
  load_index        the main logs (results/) plus optional extra-budget runs (results_grid/) and
                    batch-size timing runs (results_cost/), with request lengths pinned to the main grid
  fixed_table       every request replayed alone under every fixed (k, b)
  static optimum    exact best fixed choice per batch / per request (see below)
  RulePolicy        a simple deployable rule (exp. 5)
  alias_group       random batches of any size drawn from a group's requests (exp. 3)
  MODEL_SPECS etc.  bytes per token and per weight read, GPU memory (exp. 2)

Why the static optimum is exact: under a fixed (k, b) a request's trajectory depends only on its own
context (replay looks up its own logged acceptance), and the cost model is linear, so a batch's time is

    c0(k) * max_i n_i  +  sum_i own_ms_i,   own_ms_i = sum over i's cycles of c_batch + c_verify L + c_draft k reads(b, L)

where n_i is request i's number of cycles. With k shared by the batch and b fixed per request, the best
assignment is found by trying every cycle count T as the batch's length: each request takes its cheapest
budget that finishes within T. sim.tests (engine/tests/test_cpu.py) checks this equals BatchSimulator.
"""

import math
import os
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

from analysis.common import CONFIGS
from .cost import CostModel
from .policies import Decision, Policy
from .replay import Config, HiddenStates, ReplayIndex, RunGroup, config_of

MAIN_CONFIGS: List[Config] = [config_of(k, b) for k, b in CONFIGS]

# Bytes per KV token and per decode-step weight read (bf16/fp16). From the Hugging Face configs:
#   Qwen3-1.7B: 28 layers, 8 KV heads x 128, tied embeddings, ~1.72B parameters
#   Qwen3-8B:   36 layers, 8 KV heads x 128, untied; a decode step reads ~7.57B (all but the input embedding)
MODEL_SPECS = {
    "Qwen3-1.7B": dict(layers=28, kv_heads=8, head_dim=128, weight_params=1.72e9, gpu="A6000"),
    "Qwen3-8B": dict(layers=36, kv_heads=8, head_dim=128, weight_params=7.57e9, gpu="A100-80GB"),
}
GPU_SPECS = {"A6000": dict(memory_gib=48, bandwidth_gbs=768), "A100-80GB": dict(memory_gib=80, bandwidth_gbs=2039)}
DTYPE_BYTES = 2


def kv_bytes_per_token(model: str) -> int:
    s = MODEL_SPECS[model]
    return 2 * s["layers"] * s["kv_heads"] * s["head_dim"] * DTYPE_BYTES


def weight_bytes(model: str) -> float:
    return MODEL_SPECS[model]["weight_params"] * DTYPE_BYTES


def kv_capacity_tokens(model: str, gpu: Optional[str] = None, mem_fraction: float = 0.92) -> int:
    """KV tokens the engine can hold on the logged GPU (engine/spec_engine.py's memory check)."""
    gpu = gpu or MODEL_SPECS[model]["gpu"]
    free = GPU_SPECS[gpu]["memory_gib"] * 2**30 * mem_fraction - weight_bytes(model) - 6 * 2**30
    return int(free / kv_bytes_per_token(model) / 1.02)


# ---------------------------------------------------------------- loading

def load_index(results: str, extra_roots: Sequence[str] = (), splits=None, models=None, log=print) -> ReplayIndex:
    """Main logs plus extra-budget runs. Every group's output lengths stay those of the main grid."""
    index = ReplayIndex.load(results, splits=splits, models=models)
    for group in index.groups.values():
        group.length_configs = [c for c in MAIN_CONFIGS if c in group.traces]
    for root in extra_roots:
        if not root or not os.path.isdir(root):
            continue
        try:
            extra = ReplayIndex.load(root, splits=splits, models=models)
        except SystemExit:
            log(f"no finished runs under {root}; skipped")
            continue
        added = 0
        for key, group in extra.groups.items():
            if key not in index.groups:
                continue
            target = index.groups[key]
            for config, traces in group.traces.items():
                if config in target.traces:
                    continue
                target.traces[config] = traces
                target.hidden[config] = group.hidden[config]
                target.measured[config] = group.measured[config]
                added += 1
        log(f"added {added} extra-budget runs from {root}")
    return index


def configs_of(group: RunGroup, grid: str = "main") -> List[Config]:
    """Fixed configs available for every request of the group: the main grid, or all logged ones."""
    configs = [c for c in group.traces if grid == "all" or c in MAIN_CONFIGS]
    requests = {r for rids in group.batches.values() for r in rids}
    return sorted(c for c in configs if requests <= set(group.traces[c]))


# ---------------------------------------------------------------- exact fixed-config replay

@dataclass
class Alone:
    cycles: int
    own_ms: float


def replay_alone(group: RunGroup, cost: CostModel, request_id: str, config: Config) -> Alone:
    """One request under a fixed config, with the per-request part of the cycle-time model."""
    k, b = config
    c0, c_verify, c_draft, c_batch = cost._coefficients(k)
    context = group.start_context(request_id)
    remaining = group.output_length(request_id)
    trace = group.trace(config, request_id) if k else None
    cycles, own = 0, 0.0
    while remaining > 0:
        own += c_batch + c_verify * context
        if k:
            own += c_draft * k * cost.budget_tokens(b, context)
            accepted = min(int(trace.num_accepted[trace.row_at(context)]), k)
        else:
            accepted = 0
        emitted = min(accepted + 1, remaining)
        context += emitted
        remaining -= emitted
        cycles += 1
    return Alone(cycles, own)


@dataclass
class FixedTable:
    """Every request of a group alone under every fixed config, plus each batch's token count."""
    alone: Dict[str, Dict[Config, Alone]] = field(default_factory=dict)
    tokens: Dict[int, int] = field(default_factory=dict)
    configs: List[Config] = field(default_factory=list)


def fixed_table(group: RunGroup, cost: CostModel, configs: Iterable[Config]) -> FixedTable:
    table = FixedTable(configs=[c for c in configs if cost.has(c[0])])
    for batch_id, rids in group.batches.items():
        table.tokens[batch_id] = sum(group.output_length(r) for r in rids)
        for r in rids:
            table.alone[r] = {c: replay_alone(group, cost, r, c) for c in table.configs}
    return table


def batch_ms_fixed(table: FixedTable, cost: CostModel, rids: Sequence[str], config: Config) -> float:
    """Exact simulated time of one batch under one fixed config (equals BatchSimulator + FixedPolicy)."""
    rows = [table.alone[r][config] for r in rids]
    return cost._coefficients(config[0])[0] * max(a.cycles for a in rows) + sum(a.own_ms for a in rows)


def batch_ms_per_request(table: FixedTable, cost: CostModel, rids: Sequence[str],
                         configs: Sequence[Config]) -> Tuple[float, Dict[str, Config]]:
    """Best time for one batch when k is shared and fixed, and each request keeps its own b for its whole life."""
    best_ms, best_choice = math.inf, {}
    for k in sorted({c[0] for c in configs}):
        options = [c for c in configs if c[0] == k]
        c0 = cost._coefficients(k)[0]
        per_request = {r: [(table.alone[r][c].cycles, table.alone[r][c].own_ms, c) for c in options] for r in rids}
        for horizon in sorted({n for opts in per_request.values() for n, _, _ in opts}):
            total, choice = c0 * horizon, {}
            for r, opts in per_request.items():
                feasible = [(ms, c) for n, ms, c in opts if n <= horizon]
                if not feasible:
                    break
                ms, c = min(feasible)
                total += ms
                choice[r] = c
            else:
                if total < best_ms:
                    best_ms, best_choice = total, choice
    return best_ms, best_choice


# ---------------------------------------------------------------- deployable rule (exp. 5)

class RulePolicy(Policy):
    """Fixed (k, b) per workload, but no speculation while the batch's total context is below a threshold.

    Physical reason: a draft step re-reads all the weights, so speculation only pays once the KV reads it
    saves (the batch's total context) are a sizeable share of a decode step.
    """

    def __init__(self, k: int, budget: float, min_total_context: int, name: Optional[str] = None):
        self.k, self.budget, self.min_total_context = k, budget, min_total_context
        self.name = name or f"rule_k{k}_b{int(round(budget * 100))}_ctx{min_total_context}"

    def choose(self, state) -> Decision:
        total = sum(r.context_len for r in state.requests)
        k = 0 if (self.k == 0 or total < self.min_total_context) else self.k
        return Decision(k, {r.request_id: (self.budget if k else 0.0) for r in state.requests})


# ---------------------------------------------------------------- random batches of any size (exp. 3)

class _AliasHidden:
    def __init__(self, inner: HiddenStates):
        self.inner = inner

    def get(self, request_id: str, cycle: int):
        return self.inner.get(request_id.split("@", 1)[0], cycle)


def alias_group(group: RunGroup, batch_size: int, n_batches: int, seed: int = 0) -> RunGroup:
    """A copy of `group` whose batches are n_batches random draws (with replacement) of batch_size requests.

    Acceptance depends only on which KV positions a request's draft reads, not on its batch-mates, so a
    bigger batch is replayed by putting more logged requests side by side; only the cycle time changes.
    Each draw is renamed "<id>@<j>" so repeated requests stay distinct.
    """
    rng = np.random.default_rng(seed)
    pool = sorted({r for rids in group.batches.values() for r in rids})
    new = RunGroup(length_configs=group.length_configs)
    new.traces = {c: {} for c in group.traces}
    new.hidden = {c: _AliasHidden(h) for c, h in group.hidden.items()}
    alias = 0
    for batch_id in range(n_batches):
        members = []
        for r in rng.choice(pool, size=batch_size, replace=True):
            name = f"{r}@{alias}"
            alias += 1
            members.append(name)
            new.prompt_len[name] = group.prompt_len[r]
            for c, traces in group.traces.items():
                if r in traces:
                    new.traces[c][name] = traces[r]
        new.batches[batch_id] = members
    return new


# ---------------------------------------------------------------- misc

def parallel_map(fn, items: List, workers: int):
    """map() over processes (CPU job has 16 cores); falls back to serial for workers <= 1."""
    if workers <= 1 or len(items) <= 1:
        return [fn(x) for x in items]
    with ProcessPoolExecutor(max_workers=min(workers, len(items))) as pool:
        return list(pool.map(fn, items))


def budget_label(b: float) -> str:
    return f"{int(round(b * 100))}%"
