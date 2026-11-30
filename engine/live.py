"""Live adaptive policies: the engine calls the simulator's own policy objects every cycle.

Everything a policy sees is built the way the simulator builds it (sim/simulator.py), so a live
run and its simulated counterpart make decisions from the same inputs and the same code:
  * coverage (cov_2, cov_5, cov_10) from the most recent full-attention verification
    (prompt coverage at cycle 0; unchanged through k = 0 steps, which do not rank anything),
  * the dense hidden state projected to 256 dimensions with predictor/reduce_hidden.py's
    projection, refreshed on cycles with cycle % 4 == 0 and carried forward in between,
  * the scalar decayed acceptance alpha (prior 4:1, decay 0.9), updated after speculative cycles,
  * the cost model fitted from the fixed-configuration logs (engine/live_cost.py), i.e. the
    same coefficients the simulator uses.

Policies (`--live`):
    coverspec     CoverSpecPolicy with Person 4's predictor (default: predictors/<model>/full.npz)
    online_alpha  OnlineAlphaPolicy (training-free)
    draft_only    CoverSpecPolicy with b fixed at 5% (the simulator's ablate_draft_only)
`--live_k` / `--live_b` / `--no_k0` restrict the choices (e.g. `--live_k 8` with k = 0 allowed is
the speculation on/off demo).
"""
import json
import os
from typing import List, Optional, Sequence

import numpy as np

from predictor.reduce_hidden import projection
from sim.cost import CostModel
from sim.policies import (ALPHA_DECAY, ALPHA_PRIOR, BUDGETS, DRAFT_LENGTHS, BatchState, CoverSpecPolicy,
                          OnlineAlphaPolicy, RequestView)

LIVE_POLICIES = ("coverspec", "online_alpha", "draft_only")


def load_cost_model(path: str) -> CostModel:
    d = json.load(open(path))
    coefficients = {int(k): np.asarray(v, dtype=float) for k, v in d["coefficients"].items()}
    return CostModel(coefficients, int(d["min_budget"]), {int(k): float(v) for k, v in d["fit_error"].items()})


def policy_label(name: str, draft_lengths: Sequence[int], budgets: Sequence[float], allow_k0: bool) -> str:
    """Directory name for a live run, e.g. live_coverspec or live_coverspec_k0-8."""
    label = f"live_{name}"
    if tuple(draft_lengths) != DRAFT_LENGTHS or not allow_k0:
        label += "_k" + "-".join(str(k) for k in ([0] if allow_k0 else []) + sorted(draft_lengths))
    if tuple(budgets) != BUDGETS and name != "draft_only":
        label += "_b" + "-".join(str(int(round(b * 100))) for b in budgets)
    return label


class LiveController:
    def __init__(self, name: str, cost_path: str, predictor_path: Optional[str] = None,
                 draft_lengths: Sequence[int] = DRAFT_LENGTHS, budgets: Sequence[float] = BUDGETS,
                 allow_k0: bool = True):
        if name not in LIVE_POLICIES:
            raise ValueError(f"--live must be one of {LIVE_POLICIES}")
        self.name = name
        self.cost_model = load_cost_model(cost_path)
        self.draft_lengths = tuple(sorted(int(k) for k in draft_lengths))
        self.budgets = tuple(sorted(round(float(b), 2) for b in budgets))
        if name == "draft_only":
            self.budgets = (0.05,)
        self.allow_k0 = allow_k0
        missing = [k for k in self.draft_lengths + ((0,) if allow_k0 else ()) if not self.cost_model.has(k)]
        if missing:
            raise SystemExit(f"cost model {cost_path} has no coefficients for k = {missing}")
        self.predictor = None
        if name in ("coverspec", "draft_only"):
            from predictor.model import Predictor
            if not predictor_path or not os.path.exists(predictor_path):
                raise SystemExit(f"--live {name} needs --predictor (not found: {predictor_path})")
            self.predictor = Predictor(predictor_path)
        self.reset()
        variant = getattr(self.predictor, "variant", None)
        self.uses_coverage = self.predictor is not None and variant != "no_coverage"
        self.uses_hidden = self.predictor is not None
        self._proj = None
        self.decide_calls = 0

    def reset(self):
        """Fresh policy object and per-request state (adaptive policies keep per-request memory)."""
        kw = dict(draft_lengths=self.draft_lengths, budgets=self.budgets, allow_no_speculation=self.allow_k0)
        if self.predictor is not None:
            self.policy = CoverSpecPolicy(self.cost_model, self.predictor, name=self.name, **kw)
        else:
            self.policy = OnlineAlphaPolicy(self.cost_model, **kw)
        self.state = {}

    # ------------------------------------------------------------ inputs
    def project(self, hidden_rows: List[object]) -> List[np.ndarray]:
        """Full-width hidden states (torch, on GPU) -> 256-d float32 numpy, as reduce_hidden.py stores them."""
        if not hidden_rows:
            return []
        import torch
        h = torch.stack([x.reshape(-1) for x in hidden_rows]).float()
        if self._proj is None or self._proj.shape[0] != h.shape[1]:
            self._proj = torch.from_numpy(projection(h.shape[1])).to(h.device)
        return list((h @ self._proj).half().float().cpu().numpy())

    def start(self, pid: str, context_len: int, coverage: Sequence[float], hidden256: Optional[np.ndarray]):
        cov = np.asarray(coverage, dtype=np.float32)
        self.state[pid] = dict(context=int(context_len), coverage=cov, hidden=hidden256, counts=list(ALPHA_PRIOR),
                               prompt_coverage=cov, prompt_hidden=hidden256)

    def update(self, pid: str, context_len: int, coverage=None, hidden256=None):
        s = self.state[pid]
        s["context"] = int(context_len)
        if coverage is not None:
            s["coverage"] = np.asarray(coverage, dtype=np.float32)
        if hidden256 is not None:
            s["hidden"] = hidden256

    def coverage_of(self, pid: str):
        return [float(x) for x in self.state[pid]["coverage"]]

    def observe(self, pid: str, k: int, budget: float, accepted: Optional[int]):
        """After a cycle: the policy's own update, then the scalar alpha the predictor reads."""
        a = int(accepted or 0)
        self.policy.observe(pid, k, budget, a)
        if k > 0 and pid in self.state:
            c = self.state[pid]["counts"]
            c[0] = ALPHA_DECAY * c[0] + a
            c[1] = ALPHA_DECAY * c[1] + (1.0 if a < k else 0.0)

    def finish(self, pid: str):
        self.state.pop(pid, None)

    # ------------------------------------------------------------ decision
    def decide(self, pids: List[str]):
        """(k for the batch, {pid: b}). b is 0.0 for every request when k = 0."""
        views = []
        for pid in pids:
            s = self.state[pid]
            a, r = s["counts"]
            views.append(RequestView(pid, s["context"], s["coverage"], s["hidden"], a / (a + r),
                                     s["prompt_coverage"], s["prompt_hidden"]))
        decision = self.policy.choose(BatchState(views))
        self.decide_calls += 1
        k = int(decision.k)
        if k == 0:
            return 0, {pid: 0.0 for pid in pids}
        return k, {pid: round(float(decision.budgets[pid]), 2) for pid in pids}
