"""Fit the cycle-time model a live policy needs, from the fixed-configuration logs.

    python -m engine.live_cost --results results --model Qwen3-1.7B --out cost/Qwen3-1.7B.json

Same rows and the same fit as the simulator (sim/replay.py `_add_run` + sim/cost.py `CostModel.fit`):
one row per (batch, cycle) of every finished run of this model in the given splits (default
test + test_unseen, which include vanilla, so k = 0 gets a cost too). CPU only; reads 7 columns
of each positions.parquet. Run it where the logs are (the cluster's results tree).
"""
import argparse
import glob
import json
import os
import sys

import pandas as pd

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO not in sys.path:
    sys.path.insert(0, REPO)

from sim.cost import CostModel  # noqa: E402

COLUMNS = ["request_id", "batch_id", "cycle", "k", "context_len", "tokens_read", "batch_size", "cycle_time_ms"]


def cost_rows(run_dir: str) -> pd.DataFrame:
    pos = pd.read_parquet(os.path.join(run_dir, "positions.parquet"), columns=COLUMNS)
    cyc = pos.drop_duplicates(["request_id", "cycle"])
    verify = cyc.groupby(["batch_id", "cycle"])["context_len"].sum().rename("verify_tokens")
    per = cyc.drop_duplicates(["batch_id", "cycle"]).join(verify, on=["batch_id", "cycle"])
    return pd.DataFrame(dict(k=per["k"].astype(int), tokens_read=per["tokens_read"], verify_tokens=per["verify_tokens"],
                             batch_size=per["batch_size"], cycle_ms=per["cycle_time_ms"]))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", default="results")
    ap.add_argument("--model", required=True)
    ap.add_argument("--splits", nargs="+", default=["test", "test_unseen"])
    ap.add_argument("--min_budget", type=int, default=32)
    ap.add_argument("--out", required=True)
    ap.add_argument("--batch_squared", action="store_true",
                    help="add a batch_size^2 term per k (cost growing faster than linearly at large batches)")
    args = ap.parse_args()

    frames, runs = [], 0
    for split in args.splits:
        for meta_path in sorted(glob.glob(os.path.join(args.results, args.model, "*", "*", "seed*", split, "run_meta.json"))):
            d = os.path.dirname(meta_path)
            meta = json.load(open(meta_path))
            if meta.get("live") or not os.path.exists(os.path.join(d, "DONE")):
                continue
            frames.append(cost_rows(d))
            runs += 1
    if not frames:
        raise SystemExit(f"no finished {args.model} runs for splits {args.splits} under {args.results}")
    rows = pd.concat(frames, ignore_index=True)
    model = CostModel.fit(rows, args.min_budget, batch_squared=args.batch_squared)
    out = dict(model=args.model, min_budget=args.min_budget, splits=args.splits, runs=runs, rows=len(rows),
               coefficients={str(k): [float(x) for x in v] for k, v in model.coefficients.items()},
               fit_error={str(k): float(v) for k, v in model.fit_error.items()},
               columns=["c0_ms", "ms_per_verify_token", "ms_per_draft_token", "ms_per_request"])
    if args.batch_squared:
        out["batch_squared"] = {str(k): v for k, v in model.batch_squared.items()}   # ms per request^2
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    tmp = f"{args.out}.{os.getpid()}.tmp"          # several live jobs may fit at once: write atomically
    with open(tmp, "w") as f:
        json.dump(out, f, indent=2)
    os.replace(tmp, args.out)
    errs = ", ".join(f"k={k}: {100 * e:.1f}%" for k, e in sorted(model.fit_error.items()))
    print(f"{args.model}: {runs} runs, {len(rows)} cycles; fit error {errs} -> {args.out}")


if __name__ == "__main__":
    main()
