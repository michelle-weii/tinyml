"""Small W&B logging for engine runs: per-batch progress plus a compact end-of-run summary
(tens of rows, not the raw logs). Never raises: a W&B problem must not kill a GPU job.

Online when $WANDB_API_KEY is set (engine/env.sh reads $COVERSPEC_HOME/wandb_api_key);
otherwise offline under $COVERSPEC_HOME/wandb, uploadable later with `wandb sync`.
Requeued jobs resume the same W&B run (id = hash of the results path).
"""
import hashlib
import os
import sys

_run = None


def _warn(e):
    print(f"[wandb] disabled: {type(e).__name__}: {e}", file=sys.stderr)


def start(meta: dict, out: str):
    global _run
    if os.environ.get("WANDB_MODE") == "disabled":
        return
    try:
        import wandb
        full = os.path.abspath(out)
        if f"{os.sep}selftest{os.sep}" in full:
            kind = "selftest"
        elif f"{os.sep}results_smoke{os.sep}" in full:
            kind = "smoke"
        else:
            kind = "logging" if meta.get("split") in ("train", "dev") else "test"
        rid = hashlib.sha1(os.path.abspath(out).encode()).hexdigest()[:16]
        _run = wandb.init(
            project=os.environ.get("WANDB_PROJECT", "coverspec"), entity=os.environ.get("WANDB_ENTITY") or None,
            id=rid, resume="allow", job_type=kind,
            group=f"{kind}/{meta['model']}/{meta['workload']}/{meta['split']}",
            name=f"{meta['model']}-{meta['workload']}-{meta['split']}-{meta['policy']}-s{meta['seed']}",
            tags=[kind, meta["model"], meta["workload"], meta["split"], meta["policy"], str(meta.get("gpu"))],
            config=dict(meta, out=out, slurm_job=os.environ.get("SLURM_JOB_ID")),
            dir=os.environ.get("WANDB_DIR"), settings=wandb.Settings(console="off", _disable_stats=False))
    except Exception as e:  # noqa: BLE001
        _warn(e)
        _run = None


def log_batch(batch_id: int, s: dict, rec=None):
    if _run is None:
        return
    try:
        d = {"batch/id": batch_id, "batch/requests": s.get("requests"), "batch/tokens": s.get("logged_tokens"),
             "batch/cycles": s.get("cycles"), "batch/wall_s": s.get("wall_s"), "batch/capped": s.get("capped"),
             "batch/logging_s": s.get("logging_ms", 0) / 1000, "batch/prefill_s": s.get("prefill_ms", 0) / 1000}
        if s.get("cycle_ms"):
            d["batch/tok_per_s_cycles"] = s["logged_tokens"] / (s["cycle_ms"] / 1000)
        if rec is not None:
            acc = [a for a in rec.cols["accepted"] if a >= 0]
            if acc:
                d["batch/accept_rate_per_position"] = sum(acc) / len(acc)
        _run.log(d)
    except Exception as e:  # noqa: BLE001
        _warn(e)


def finish(out: str):
    """Compact summary from the finished run's files."""
    global _run
    if _run is None:
        return
    try:
        import json
        import numpy as np
        import pandas as pd
        import wandb
        summ = json.load(open(os.path.join(out, "summary.json")))
        flat = {f"summary/{k}": v for k, v in summ.items() if isinstance(v, (int, float, str, bool))}
        pos = pd.read_parquet(os.path.join(out, "positions.parquet"))
        first = pos.drop_duplicates(["request_id", "cycle"])
        flat["summary/rows"] = len(pos)
        flat["summary/tokens"] = int(first["emitted"].sum())
        batch_ms = first.drop_duplicates(["batch_id", "cycle"])["cycle_time_ms"].sum()
        if batch_ms:
            flat["summary/tok_per_s_cycles"] = flat["summary/tokens"] / (batch_ms / 1000)
        flat["summary/emitted_per_cycle"] = float(first["emitted"].mean())
        spec = pos[pos["k"] > 0]
        if len(spec):
            flat["summary/accept_rate_per_position"] = float((spec["accepted"] == 1).mean())
            byp = spec.groupby("position")["accepted"].agg(lambda a: float((a == 1).mean())).reset_index()
            _run.log({"tables/accept_by_position": wandb.Table(dataframe=byp.rename(columns={"accepted": "p_accept"}))})
            cyc = spec.groupby(["request_id", "cycle"]).agg(
                acc=("accepted", lambda a: int((a == 1).sum())), cov_2=("cov_2", "first"),
                cov_5=("cov_5", "first"), cov_10=("cov_10", "first"), ctx=("context_len", "first")).reset_index()
            for c in ("cov_2", "cov_5", "cov_10"):
                flat[f"summary/mean_{c}"] = float(cyc[c].mean())
            b_cfg = _run.config.get("b")
            b_cov = float(b_cfg) if b_cfg not in (None, 0, 0.0) else 0.10   # live runs: no single b; use 10%
            covb = pd.cut(cyc[f"cov_{int(round(b_cov * 100))}"], np.linspace(0, 1, 11))
            cva = cyc.groupby(covb, observed=True)["acc"].agg(["mean", "size"]).reset_index()
            cva["cov_bin"] = cva.iloc[:, 0].astype(str)
            _run.log({"tables/accepted_vs_coverage": wandb.Table(dataframe=cva[["cov_bin", "mean", "size"]])})
        bins = [0, 1024, 2048, 4096, 8192, 1 << 30]
        labels = ["<1K", "1-2K", "2-4K", "4-8K", "8K+"]
        bc = first.drop_duplicates(["batch_id", "cycle"]).copy()
        bc["ctx_bin"] = pd.cut(bc["context_len"], bins, right=False, labels=labels).astype(str)
        cost = bc.groupby(["ctx_bin", "batch_size"]).agg(
            cycle_ms=("cycle_time_ms", "mean"), tokens_read=("tokens_read", "mean"), n=("cycle", "size")).reset_index()
        _run.log({"tables/cycle_time_by_context": wandb.Table(dataframe=cost)})
        _run.summary.update(flat)
        _run.finish()
    except Exception as e:  # noqa: BLE001
        _warn(e)
        try:
            _run.finish(exit_code=1)
        except Exception:  # noqa: BLE001
            pass
    _run = None
