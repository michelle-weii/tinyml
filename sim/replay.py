"""Index of logged runs that the simulator replays.

The engine logs each fixed (k, b) configuration as a separate sampled run, so the same prompt
follows a different trace under each configuration. To ask "what would (k, b) have accepted
here?", we look up that configuration's run of the same prompt at the nearest logged context
length at or before the current one. This matching is approximate (see README); the
predicted-vs-measured check is what makes it credible.
"""

import os
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np

from analysis.common import HS_EVERY, read_meta, read_positions, run_dirs, to_cycles

Config = Tuple[int, float]
GroupKey = Tuple[str, str, str, int]  # model, workload, split, seed
REFERENCE_CONFIG: Config = (8, 0.05)


def config_of(k, b) -> Config:
    return (int(k), 0.0 if int(k) == 0 else round(float(b), 2))


@dataclass
class RequestTrace:
    """One request's cycles in one fixed-configuration run, sorted by context length."""

    context_len: np.ndarray
    cycle: np.ndarray
    num_accepted: np.ndarray
    coverage: np.ndarray  # (cycles, 3) in 2%, 5%, 10% order
    total_emitted: int

    def row_at(self, context_len: int) -> int:
        # Latest logged cycle at or before this context; clamp so requests that run longer
        # here than in the logged run reuse that run's final cycles.
        row = int(np.searchsorted(self.context_len, context_len, side="right")) - 1
        return min(max(row, 0), len(self.context_len) - 1)


class HiddenStates:
    """Lazily loaded hidden.npz of one run, with the trainer's carry-forward rule."""

    def __init__(self, path: str):
        self.path = path
        self.rows: Optional[Dict[Tuple[str, int], int]] = None
        self.vectors: Optional[np.ndarray] = None

    def get(self, request_id: str, cycle: int) -> Optional[np.ndarray]:
        if self.rows is None:
            if not os.path.exists(self.path):
                self.rows, self.vectors = {}, np.zeros((0, 0), dtype=np.float32)
            else:
                with np.load(self.path, allow_pickle=False) as snapshots:
                    self.vectors = snapshots["h"].astype(np.float32)
                    self.rows = {(str(r), int(c)): i for i, (r, c) in
                                 enumerate(zip(snapshots["request_id"], snapshots["cycle"]))}
        row = self.rows.get((request_id, cycle - cycle % HS_EVERY))
        return None if row is None else self.vectors[row]


@dataclass
class RunGroup:
    """All configurations of one (model, workload, split, seed)."""

    traces: Dict[Config, Dict[str, RequestTrace]] = field(default_factory=dict)
    hidden: Dict[Config, HiddenStates] = field(default_factory=dict)
    measured: Dict[Config, Dict[int, Tuple[int, float]]] = field(default_factory=dict)  # batch -> (tokens, ms)
    cost_rows: List[dict] = field(default_factory=list)
    batches: Dict[int, List[str]] = field(default_factory=dict)
    prompt_len: Dict[str, int] = field(default_factory=dict)
    # configs whose runs set the common output length (None = all); sim.regime pins this to the main
    # grid so that adding extra-budget runs does not change any request's length
    length_configs: Optional[List[Config]] = None

    def output_length(self, request_id: str, own_config: Optional[Config] = None) -> int:
        # Policies are compared at equal work, so by default every policy generates the mean
        # length across logged configs. Validation replays a fixed config at its own run's length.
        if own_config is not None:
            return self.traces[own_config][request_id].total_emitted
        configs = self.length_configs if self.length_configs is not None else list(self.traces)
        lengths = [self.traces[c][request_id].total_emitted for c in configs
                   if c in self.traces and request_id in self.traces[c]]
        return int(round(float(np.mean(lengths))))

    def speculative_configs(self) -> List[Config]:
        return sorted(c for c in self.traces if c[0] > 0)

    def start_context(self, request_id: str, own_config: Optional[Config] = None) -> int:
        """Prompt length. Identical across real runs; per-run in synthetic logs, so validation uses its own."""
        if own_config is not None:
            return int(self.traces[own_config][request_id].context_len[0])
        return self.prompt_len[request_id]

    def has_config(self, k: int, budget: float) -> bool:
        config = config_of(k, budget)
        return config in self.traces or (16, config[1]) in self.traces

    def trace(self, config: Config, request_id: str) -> RequestTrace:
        if config in self.traces:
            return self.traces[config][request_id]
        # Shorter drafts are prefixes of a k = 16 draft at the same budget, so fall back to it.
        return self.traces[(16, config[1])][request_id]

    def accepted(self, config: Config, request_id: str, context_len: int) -> int:
        trace = self.trace(config, request_id)
        return min(int(trace.num_accepted[trace.row_at(context_len)]), config[0])

    def observation(self, request_id: str, context_len: int, reference: Config):
        """Coverage and hidden state at this point, always from one reference run.

        Taking them from a fixed reference run (not from whichever config was simulated last)
        keeps every policy's inputs identical at the same point of the same request.
        """
        trace = self.trace(reference, request_id)
        row = trace.row_at(context_len)
        hidden = self.hidden[reference].get(request_id, int(trace.cycle[row])) if reference in self.hidden else None
        return trace.coverage[row], hidden


class ReplayIndex:
    def __init__(self, groups: Dict[GroupKey, RunGroup]):
        self.groups = groups

    @classmethod
    def load(cls, results_root: str, splits=None, models=None) -> "ReplayIndex":
        groups: Dict[GroupKey, RunGroup] = {}
        for directory in run_dirs(results_root):
            if not os.path.exists(os.path.join(directory, "DONE")):
                continue
            meta = read_meta(directory)
            if (splits and meta["split"] not in splits) or (models and meta["model"] not in models):
                continue
            key = (meta["model"], meta["workload"], meta["split"], int(meta["seed"]))
            group = groups.setdefault(key, RunGroup())
            cls._add_run(group, directory, to_cycles(read_positions(directory)))
        if not groups:
            raise SystemExit(f"no finished runs for splits={splits} under {results_root}")
        return cls(groups)

    @staticmethod
    def _add_run(group: RunGroup, directory: str, cycles) -> None:
        first = cycles.iloc[0]
        config = config_of(first["k"], first["b"])
        cycles = cycles.sort_values(["request_id", "cycle"])
        traces = {}
        for request_id, rows in cycles.groupby("request_id", sort=False):
            request_id = str(request_id)
            traces[request_id] = RequestTrace(
                context_len=rows["context_len"].to_numpy(np.int64),
                cycle=rows["cycle"].to_numpy(np.int64),
                num_accepted=rows["n_accepted"].to_numpy(np.int64),
                coverage=rows[["cov_2", "cov_5", "cov_10"]].to_numpy(np.float32),
                total_emitted=int(rows["emitted"].sum()),
            )
            group.prompt_len.setdefault(request_id, int(rows["context_len"].iloc[0]))
            group.batches.setdefault(int(rows["batch_id"].iloc[0]), [])
            if request_id not in group.batches[int(rows["batch_id"].iloc[0])]:
                group.batches[int(rows["batch_id"].iloc[0])].append(request_id)
        group.traces[config] = traces
        group.hidden[config] = HiddenStates(os.path.join(directory, "hidden.npz"))

        # Batch-mates share one cycle time, so time is counted once per (batch, cycle).
        verify_tokens = cycles.groupby(["batch_id", "cycle"])["context_len"].sum().rename("verify_tokens")
        batch_cycles = cycles.drop_duplicates(["batch_id", "cycle"]).join(verify_tokens, on=["batch_id", "cycle"])
        tokens = cycles.groupby("batch_id")["emitted"].sum()
        milliseconds = batch_cycles.groupby("batch_id")["cycle_time_ms"].sum()
        group.measured[config] = {int(b): (int(tokens[b]), float(milliseconds[b])) for b in tokens.index}
        group.cost_rows.extend(
            dict(k=config[0], tokens_read=int(r.tokens_read), verify_tokens=int(r.verify_tokens),
                 batch_size=int(r.batch_size), cycle_ms=float(r.cycle_time_ms))
            for r in batch_cycles.itertuples(index=False)
        )
