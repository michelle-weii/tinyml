"""Shared definitions for Person 3's scripts: log format, grid, results layout.
The human-readable version of this contract is LOG_FORMAT.md.

Layout (one directory per run):
    results/<model>/<workload>/<policy>/<seed>/<split>/
        run_meta.json        model, gpu, workload, policy, seed, split, batch_size
        positions.parquet    (or positions.jsonl) one row per drafted position
        hidden.npz           every 4th cycle: request_id, cycle, h (n x d)
        DONE                 written last, only after a clean finish
"""
import glob, json, os
import numpy as np
import pandas as pd

K_GRID = (4, 8, 16)
B_GRID = (0.02, 0.05, 0.10)
CONFIGS = [(0, 0.0)] + [(k, b) for k in K_GRID for b in B_GRID]
COV_COL = {0.02: "cov_2", 0.05: "cov_5", 0.10: "cov_10"}
MAX_NEW_TOKENS = 16384
HS_EVERY = 4
CTX_BINS = [0, 1024, 2048, 4096, 8192, 16384 + 4096]
CTX_LABELS = ["<1K", "1-2K", "2-4K", "4-8K", "8-16K"]

# One row per drafted position (k>0), or one row per plain step (k=0, position 0).
POSITION_COLUMNS = {
    # from the plan
    "request_id": str,      # = prompt_id from data/<workload>_<split>.jsonl
    "cycle": int,           # 0, 1, 2, ... per request
    "k": int, "b": float,   # config this cycle (k=0: plain step, b=0)
    "position": int,        # 1..k for drafted tokens; 0 for a k=0 step
    "accepted": int,        # 1 accepted, 0 first rejection; -1 for k=0 rows
    "cov_2": float, "cov_5": float, "cov_10": float,  # from the preceding verification
    "context_len": int,     # KV length at the start of the cycle
    "batch_size": int,      # requests still running in the batch this cycle
    "tokens_read": int,     # KV tokens read by the whole batch this cycle
    "cycle_time_ms": float, # whole batch's cycle time (same for all batch-mates)
    # small additions needed to check and replay logs
    "batch_id": int,        # from the data file
    "emitted": int,         # tokens this request emitted this cycle (repeated on its rows)
    "is_last": bool,        # this is the request's final cycle (EOS or cap)
}
META_KEYS = ("model", "gpu", "workload", "policy", "seed", "split", "batch_size")


def cfg_policy(k, b):
    return "vanilla" if k == 0 else f"fixed_k{k}_b{int(round(b * 100))}"


def run_dir(root, model, workload, policy, seed, split):
    return os.path.join(root, model, workload, policy, f"seed{seed}", split)


def run_dirs(root):
    return sorted(os.path.dirname(p) for p in
                  glob.glob(os.path.join(root, "*", "*", "*", "*", "*", "run_meta.json")))


def run_key(meta):
    return f"{meta['model']}__{meta['workload']}__{meta['policy']}__seed{meta['seed']}__{meta['split']}"


def read_meta(d):
    return json.load(open(os.path.join(d, "run_meta.json")))


def read_positions(d):
    p = os.path.join(d, "positions.parquet")
    if os.path.exists(p):
        return pd.read_parquet(p)
    return pd.read_json(os.path.join(d, "positions.jsonl"), lines=True)


def to_cycles(pos):
    """Collapse position rows to one row per (request, cycle)."""
    g = pos.groupby(["request_id", "cycle"], sort=False)
    cyc = g.agg(k=("k", "first"), b=("b", "first"), batch_id=("batch_id", "first"),
                context_len=("context_len", "first"), batch_size=("batch_size", "first"),
                tokens_read=("tokens_read", "first"), cycle_time_ms=("cycle_time_ms", "first"),
                emitted=("emitted", "first"), is_last=("is_last", "first"),
                cov_2=("cov_2", "first"), cov_5=("cov_5", "first"), cov_10=("cov_10", "first"),
                n_accepted=("accepted", "max")).reset_index()   # placeholder, fixed below
    acc = pos.loc[pos["accepted"] == 1].groupby(["request_id", "cycle"]).size()
    cyc["n_accepted"] = acc.reindex(pd.MultiIndex.from_frame(cyc[["request_id", "cycle"]])).fillna(0).astype(int).to_numpy()
    return cyc


def load_runs(root, level="cycles", finished_only=True, splits=None):
    """All runs under root, with run metadata as columns."""
    frames = []
    for d in run_dirs(root):
        if finished_only and not os.path.exists(os.path.join(d, "DONE")):
            continue
        meta = read_meta(d)
        if splits and meta["split"] not in splits:
            continue
        df = read_positions(d)
        if level == "cycles":
            df = to_cycles(df)
        frames.append(df.assign(**{k: meta[k] for k in ("model", "workload", "policy", "seed", "split")}))
    if not frames:
        raise SystemExit(f"no finished runs under {root}")
    return pd.concat(frames, ignore_index=True)


def load_prompts(data_dir):
    rows = [pd.read_json(f, lines=True) for f in glob.glob(os.path.join(data_dir, "*.jsonl"))]
    return pd.concat(rows, ignore_index=True)[["prompt_id", "workload", "split", "source", "seen"]]


def context_bin(x):
    return pd.cut(x, CTX_BINS, right=False, labels=CTX_LABELS)
