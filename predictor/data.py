"""Load Person 3's verified-position labels and causal cycle features."""

import json
from dataclasses import dataclass

import numpy as np
import pandas as pd

from analysis.common import CONFIGS, HS_EVERY, run_key
from .model import HIDDEN_DIM, MAX_DRAFT, features

KEYS = ["request_id", "cycle"]
LABEL_COLUMNS = KEYS + ["position", "accepted", "b", "coverage", "alpha_online"]


@dataclass
class Examples:
    hidden: np.ndarray
    snapshot: np.ndarray
    prompt_snapshot: np.ndarray
    budget: np.ndarray
    coverage: np.ndarray
    alpha: np.ndarray
    prompt_coverage: np.ndarray
    prompt_alpha: np.ndarray
    targets: np.ndarray

    def batch(self, rows, variant):
        if variant == "prompt_only":
            hidden = self.hidden[self.prompt_snapshot[rows]]
            coverage, alpha = self.prompt_coverage[rows], self.prompt_alpha[rows]
        else:
            hidden = self.hidden[self.snapshot[rows]]
            coverage, alpha = self.coverage[rows], self.alpha[rows]
        return features(hidden, self.budget[rows], coverage, alpha, variant), self.targets[rows]


def load_run(labels_path, hidden_path):
    labels = pd.read_parquet(labels_path, columns=LABEL_COLUMNS)
    cycles = labels.drop_duplicates(KEYS)
    cycle_keys = pd.MultiIndex.from_frame(cycles[KEYS])
    rows = cycle_keys.get_indexer(pd.MultiIndex.from_frame(labels[KEYS]))
    positions = labels["position"].to_numpy(dtype=np.int64) - 1
    outcomes = labels["accepted"].to_numpy()
    if (not len(cycles) or np.any((positions < 0) | (positions >= MAX_DRAFT))
            or not np.isin(outcomes, [0, 1]).all()
            or labels.duplicated([*KEYS, "position"]).any()):
        raise ValueError(f"Invalid supervised labels in {labels_path}")
    targets = np.full((len(cycles), MAX_DRAFT), -1, dtype=np.int8)
    targets[rows, positions] = outcomes

    requests = cycles["request_id"].astype(str)
    cycle = cycles["cycle"].to_numpy()
    with np.load(hidden_path, allow_pickle=False) as snapshots:
        hidden = snapshots["h"]
        hidden_keys = pd.MultiIndex.from_arrays([snapshots["request_id"].astype(str), snapshots["cycle"]])
    if hidden.shape != (len(hidden_keys), HIDDEN_DIM):
        raise ValueError(f"Expected reduced hidden states in {hidden_path}")
    snapshot = hidden_keys.get_indexer(pd.MultiIndex.from_arrays([requests, cycle - cycle % HS_EVERY]))
    prompt_snapshot = hidden_keys.get_indexer(pd.MultiIndex.from_arrays([requests, np.zeros_like(cycle)]))
    prompt = cycles[cycles["cycle"] == 0].set_index("request_id").reindex(cycles["request_id"])
    if np.any(snapshot < 0) or np.any(prompt_snapshot < 0):
        raise ValueError(f"Missing required hidden snapshots in {hidden_path}")
    values = [series.to_numpy(dtype=np.float32) for series in (
        cycles["b"], cycles["coverage"], cycles["alpha_online"], prompt["coverage"], prompt["alpha_online"]
    )]
    if not all(np.isfinite(value).all() for value in values):
        raise ValueError(f"Nonfinite cycle features in {labels_path}")
    return Examples(hidden, snapshot, prompt_snapshot, *values, targets)


def load_split(results, processed, model, split, *, require_grid):
    runs = []
    configurations = {}
    offset = 0
    for path in sorted((results / model).glob(f"*/*/seed*/{split}/run_meta.json")):
        run = path.parent
        meta = json.loads(path.read_text())
        if not meta["k"]:
            continue
        group = (meta["workload"], meta["seed"])
        configurations.setdefault(group, set()).add((meta["k"], round(meta["b"], 2)))
        key = run_key(meta)
        report = processed / "reports" / f"{key}.json"
        labels = processed / "labels" / f"{key}.parquet"
        if not ((run / "DONE").exists() and report.exists() and labels.exists()):
            raise ValueError(f"Training inputs are incomplete for {run}")
        if json.loads(report.read_text())["status"] != "PASS":
            raise ValueError(f"Log checks failed for {run}: {report}")
        examples = load_run(labels, run / "hidden.npz")
        examples.snapshot += offset
        examples.prompt_snapshot += offset
        offset += len(examples.hidden)
        runs.append(examples)
    if not runs:
        raise ValueError(f"No {split} runs for {model} under {results}")
    if require_grid:
        expected = {(k, b) for k, b in CONFIGS if k}
        seeds = {seed for _, seed in configurations}
        for workload in ("math", "code", "chat"):
            for seed in sorted(seeds):
                missing = expected - configurations.get((workload, seed), set())
                if missing:
                    raise ValueError(f"{model} {split} {workload} seed {seed} is missing {sorted(missing)}")
    return Examples(**{
        name: np.concatenate([getattr(run, name) for run in runs])
        for name in vars(runs[0])
    })
