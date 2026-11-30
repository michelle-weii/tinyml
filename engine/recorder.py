"""Turns per-cycle engine outcomes into the agreed log format (LOG_FORMAT.md).

Nothing here touches a GPU: the real engine (engine/spec_engine.py) and the CPU tests
(engine/tests/) both drive the same BatchRecorder, so the tests check the exact code
that writes real logs.

One BatchRecorder per batch. Lockstep means every request still running is in the same
cycle, so one cycle is closed for the whole batch at once with `end_cycle`.
"""
import json
import math
import os
from dataclasses import dataclass
from typing import Dict, Optional, Sequence

import numpy as np
import pandas as pd

from analysis.common import HS_EVERY, POSITION_COLUMNS, cfg_policy

NAN3 = (math.nan, math.nan, math.nan)


@dataclass
class Outcome:
    """What happened to one request in the cycle that just ended."""
    n_accepted: Optional[int]          # A, accepted drafted tokens (None for k = 0)
    emitted: int                       # tokens this request emitted this cycle
    is_last: bool                      # request finished (EOS or the token cap)
    next_coverage: Sequence[float] = NAN3   # (cov_2, cov_5, cov_10) for the next cycle
    next_hidden: object = None         # hidden state for the next cycle, if it is logged


class BatchRecorder:
    def __init__(self, batch_id: int, k: int, b: float, hs_every: int = HS_EVERY):
        self.batch_id, self.k, self.b, self.hs_every = int(batch_id), int(k), float(b), hs_every
        self.cols = {c: [] for c in POSITION_COLUMNS}
        self.state: Dict[str, dict] = {}       # request_id -> cycle, context_len, coverage
        self.hs_rid, self.hs_cycle, self.hs = [], [], []
        self._ms, self._reads, self._iters = 0.0, 0, 0
        self.cycles = 0
        self._cycle_k, self._cycle_b = None, {}     # live runs: k and per-request b of this cycle

    # ------------------------------------------------------------ requests
    def start(self, request_id: str, context_len: int, coverage=NAN3, hidden=None):
        """Register a request at cycle 0 (straight after prefill)."""
        assert request_id not in self.state, request_id
        self.state[request_id] = dict(cycle=0, context_len=int(context_len),
                                      coverage=tuple(float(c) for c in coverage))
        if hidden is not None:
            self._add_hidden(request_id, 0, hidden)

    def active(self):
        return list(self.state)

    def cycle_of(self, request_id: str) -> int:
        return self.state[request_id]["cycle"]

    def context_len(self, request_id: str) -> int:
        return self.state[request_id]["context_len"]

    def next_needs_hidden(self, request_id: str) -> bool:
        return (self.state[request_id]["cycle"] + 1) % self.hs_every == 0

    # ------------------------------------------------------------ cycles
    def set_cycle(self, k: int, budgets: Optional[Dict[str, float]] = None):
        """Live runs: the configuration of the coming cycle (k for the batch, b per request).
        Fixed runs never call this and use the recorder's own k and b."""
        self._cycle_k, self._cycle_b = int(k), dict(budgets or {})

    def add_iteration(self, ms: float, tokens_read: int):
        """One forward pass of the current cycle (k drafts + 1 verify, or 1 plain step)."""
        self._ms += float(ms)
        self._reads += int(tokens_read)
        self._iters += 1

    def end_cycle(self, outcomes: Dict[str, Outcome]):
        if set(outcomes) != set(self.state):
            raise ValueError(f"end_cycle needs exactly the running requests: "
                             f"missing {set(self.state) - set(outcomes)}, extra {set(outcomes) - set(self.state)}")
        k = self.k if self._cycle_k is None else self._cycle_k
        expected_iters = 1 if k == 0 else k + 1
        if self._iters != expected_iters:
            raise ValueError(f"cycle had {self._iters} forward passes, expected {expected_iters} (lockstep broken?)")
        batch_size, ms, reads = len(outcomes), self._ms, self._reads
        for rid, o in outcomes.items():
            s = self.state[rid]
            b = 0.0 if k == 0 else float(self._cycle_b.get(rid, self.b))
            if k == 0:
                if o.n_accepted not in (None, 0):
                    raise ValueError("k = 0 cycles have no drafted tokens")
                rows = [(0, -1)]
                max_emit = 1
            else:
                a = int(o.n_accepted)
                if not 0 <= a <= k:
                    raise ValueError(f"{rid}: accepted {a} outside 0..{k}")
                rows = [(j, 1) for j in range(1, a + 1)] + ([(a + 1, 0)] if a < k else [])
                max_emit = a + 1
            if not (1 <= o.emitted <= max_emit) or (o.emitted != max_emit and not o.is_last):
                raise ValueError(f"{rid}: emitted {o.emitted} with max {max_emit}, is_last={o.is_last}")
            cov = (math.nan,) * 3 if k == 0 else s["coverage"]
            for position, accepted in rows:
                c = self.cols
                c["request_id"].append(rid); c["cycle"].append(s["cycle"])
                c["k"].append(k); c["b"].append(b)
                c["position"].append(position); c["accepted"].append(accepted)
                c["cov_2"].append(cov[0]); c["cov_5"].append(cov[1]); c["cov_10"].append(cov[2])
                c["context_len"].append(s["context_len"]); c["batch_size"].append(batch_size)
                c["tokens_read"].append(reads); c["cycle_time_ms"].append(ms)
                c["batch_id"].append(self.batch_id); c["emitted"].append(int(o.emitted))
                c["is_last"].append(bool(o.is_last))
            if o.is_last:
                del self.state[rid]
                continue
            s["cycle"] += 1
            s["context_len"] += int(o.emitted)
            s["coverage"] = tuple(float(x) for x in o.next_coverage)
            if s["cycle"] % self.hs_every == 0:
                if o.next_hidden is None:
                    raise ValueError(f"{rid}: hidden state required for cycle {s['cycle']}")
                self._add_hidden(rid, s["cycle"], o.next_hidden)
        self._ms, self._reads, self._iters = 0.0, 0, 0
        self._cycle_k, self._cycle_b = None, {}
        self.cycles += 1

    # ------------------------------------------------------------ output
    def _add_hidden(self, rid, cycle, h):
        self.hs_rid.append(rid); self.hs_cycle.append(int(cycle)); self.hs.append(h)

    def frame(self) -> pd.DataFrame:
        df = pd.DataFrame(self.cols)
        return df.astype({c: t for c, t in POSITION_COLUMNS.items()}) if len(df) else df

    def hidden_arrays(self):
        if not self.hs:
            return np.array([], dtype=str), np.array([], dtype=np.int64), np.zeros((0, 0), np.float16)
        first = self.hs[0]
        if hasattr(first, "detach"):          # torch tensors: one device-to-host copy per batch
            import torch
            h = torch.stack([x.reshape(-1) for x in self.hs]).to(torch.float16).cpu().numpy()
        else:
            h = np.stack([np.asarray(x, dtype=np.float16).reshape(-1) for x in self.hs])
        return np.array(self.hs_rid), np.array(self.hs_cycle, dtype=np.int64), h


class RunWriter:
    """One run directory: results/<model>/<workload>/<policy>/seed<s>/<split>/.

    Each finished batch is written to parts/ straight away, so a restarted job skips it.
    `finish` merges the parts into positions.parquet + hidden.npz and writes DONE last.
    """

    def __init__(self, out: str, meta: dict):
        self.out = out
        self.parts = os.path.join(out, "parts")
        os.makedirs(self.parts, exist_ok=True)
        path = os.path.join(out, "run_meta.json")
        if os.path.exists(path):
            old = json.load(open(path))
            keys = ("model", "workload", "policy", "k", "b", "seed", "split", "batch_size",
                    "min_budget", "temperature", "cycle0", "merge_batches")
            diff = {k: (old.get(k), meta.get(k)) for k in keys if old.get(k) != meta.get(k)}
            if diff:
                raise SystemExit(f"{out} holds a run with different settings {diff}; refusing to mix them")
        _atomic_json(path, meta)

    @staticmethod
    def policy_name(k, b):
        return cfg_policy(k, b)

    def done(self) -> bool:
        return os.path.exists(os.path.join(self.out, "DONE"))

    def _part(self, batch_id, suffix):
        return os.path.join(self.parts, f"batch{int(batch_id):05d}{suffix}")

    def has_batch(self, batch_id) -> bool:
        return os.path.exists(self._part(batch_id, ".ok"))

    def write_batch(self, batch_id, rec: BatchRecorder, summary: dict):
        if rec.state:
            raise ValueError(f"batch {batch_id} still has running requests: {list(rec.state)[:3]}")
        df = rec.frame()
        rid, cyc, h = rec.hidden_arrays()
        _atomic(self._part(batch_id, ".parquet"), lambda p: df.to_parquet(p, index=False))
        _atomic(self._part(batch_id, ".npz"), lambda p: np.savez(p, request_id=rid, cycle=cyc, h=h),
                suffix=".npz")
        _atomic_json(self._part(batch_id, ".json"), summary)
        open(self._part(batch_id, ".ok"), "w").write("ok\n")

    def finish(self, extra_summary: dict):
        oks = sorted(f[:-3] for f in os.listdir(self.parts) if f.endswith(".ok"))
        frames = [pd.read_parquet(os.path.join(self.parts, f + ".parquet")) for f in oks]
        pos = pd.concat([f for f in frames if len(f)], ignore_index=True) if frames else pd.DataFrame()
        rids, cycles, hs = [], [], []
        for f in oks:
            with np.load(os.path.join(self.parts, f + ".npz")) as z:
                if len(z["cycle"]):
                    rids.append(z["request_id"]); cycles.append(z["cycle"]); hs.append(z["h"])
        _atomic(os.path.join(self.out, "positions.parquet"), lambda p: pos.to_parquet(p, index=False))
        _atomic(os.path.join(self.out, "hidden.npz"),
                lambda p: np.savez(p, request_id=np.concatenate(rids) if rids else np.array([], str),
                                   cycle=np.concatenate(cycles) if cycles else np.array([], np.int64),
                                   h=np.concatenate(hs) if hs else np.zeros((0, 0), np.float16)),
                suffix=".npz")
        batches = [json.load(open(os.path.join(self.parts, f + ".json"))) for f in oks]
        _atomic_json(os.path.join(self.out, "summary.json"), summarize(batches, extra_summary))
        open(os.path.join(self.out, "DONE"), "w").write("ok\n")
        return len(pos)


def summarize(batches, extra):
    tokens = sum(b["output_tokens"] for b in batches)
    cycle_s = sum(b["cycle_ms"] for b in batches) / 1000
    wall_s = sum(b["wall_s"] for b in batches)
    return dict(extra, batches=len(batches), requests=sum(b["requests"] for b in batches),
                output_tokens=tokens, logged_tokens=sum(b["logged_tokens"] for b in batches),
                cycle_s=cycle_s, prefill_s=sum(b["prefill_ms"] for b in batches) / 1000,
                logging_s=sum(b["logging_ms"] for b in batches) / 1000, wall_s=wall_s,
                tok_per_s_cycles=sum(b["logged_tokens"] for b in batches) / cycle_s if cycle_s else None,
                tok_per_s_wall=tokens / wall_s if wall_s else None,
                per_batch=batches)


def _atomic(path, write, suffix=".tmp"):
    tmp = path + ".partial" + suffix          # np.savez appends .npz unless the name ends with it
    write(tmp)
    os.replace(tmp, path)


def _atomic_json(path, obj):
    def write(p):
        with open(p, "w") as f:
            json.dump(obj, f, indent=2, default=_jsonable)
    _atomic(path, write)


def _jsonable(x):
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.floating,)):
        return float(x)
    raise TypeError(type(x))
