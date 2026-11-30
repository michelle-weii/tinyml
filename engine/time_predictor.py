"""Time CoverSpec's per-cycle decision next to a measured decoding step (plan job 12).

    python -m engine.time_predictor --model Qwen3-8B \
        --predictor predictors/Qwen3-8B/full.npz \
        --results results --batch 16 --out results/timing/predictor_Qwen3-8B.json

What is timed, per cycle, for a whole batch (the work the live policy would add):
  1. project the dense hidden state to 256 dimensions (predictor/reduce_hidden.py's projection),
  2. the MLP on (batch x 3 budgets) rows (predictor/model.py's architecture and export),
  3. scoring all 9 (k, b) pairs: cumulative products, expected accepted tokens, argmax.
Each is timed on the GPU (torch, CUDA events, what a live engine would run) and on the CPU
(Person 4's NumPy `Predictor.predict`, what the simulator runs).

The decoding step it is compared with comes from the real engine's logs: the median
cycle_time_ms of each logged configuration at that batch size, divided by its forward passes
(k + 1), plus the whole-cycle time. Without logs, pass --step_ms. Without a predictor export,
random weights of the exported shapes are used (timing does not depend on the values).
"""
import argparse
import glob
import json
import os
import sys
import time

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO not in sys.path:
    sys.path.insert(0, REPO)

from predictor.model import BUDGETS, HIDDEN_DIM, MAX_DRAFT, Predictor, features  # noqa: E402
from predictor.reduce_hidden import projection  # noqa: E402

MODEL_DIM = {"Qwen3-8B": 4096, "Qwen3-1.7B": 2048}
K_GRID = (4, 8, 16)


def load_weights(path):
    if path and os.path.exists(path):
        p = Predictor(path)
        return p, p.weights, p.variant
    rng = np.random.default_rng(0)
    width = HIDDEN_DIM + 3                       # hidden, budget, alpha, coverage
    w = (rng.standard_normal((width, 32)).astype(np.float32) * 0.05, np.zeros(32, np.float32),
         rng.standard_normal((32, MAX_DRAFT)).astype(np.float32) * 0.05, np.zeros(MAX_DRAFT, np.float32))
    return None, w, "full"


def score_numpy(prob, cost_ms):
    """prob (B, 3, 16) conditional acceptance -> best (k, budget) per batch (k shared, b per request)."""
    surv = np.cumprod(prob, axis=-1)
    best = None
    for k in K_GRID:
        expected = 1 + surv[..., :k].sum(-1)              # (B, 3)
        per_request = expected.max(-1)                    # best budget per request
        score = per_request.sum() / cost_ms[k]
        if best is None or score > best[0]:
            best = (score, k, expected.argmax(-1))
    return best


def time_cpu(predictor, weights, variant, batch, dim, reps):
    rng = np.random.default_rng(1)
    dense = rng.standard_normal((batch, dim)).astype(np.float16)
    proj = projection(dim)
    cov = np.sort(rng.random((batch, 3)), axis=-1).astype(np.float32)
    alpha = rng.random(batch).astype(np.float32)
    cost = {k: 1.0 + k for k in K_GRID}
    w1, b1, w2, b2 = weights

    def run():
        h = dense.astype(np.float32) @ proj
        if predictor is not None:
            p = predictor.predict(h, cov, alpha)
        else:
            x = features(np.repeat(h, 3, 0), np.tile(np.array(BUDGETS, np.float32), batch), cov.ravel(),
                         np.repeat(alpha, 3), variant)
            p = (1 / (1 + np.exp(-(np.maximum(x @ w1 + b1, 0) @ w2 + b2)))).reshape(batch, 3, MAX_DRAFT)
        return score_numpy(p, cost)

    for _ in range(20):
        run()
    t = []
    for _ in range(reps):
        t0 = time.perf_counter()
        run()
        t.append((time.perf_counter() - t0) * 1000)
    return float(np.median(t)), float(np.percentile(t, 90))


def time_gpu(weights, variant, batch, dim, reps):
    import torch
    dev = "cuda"
    w1, b1, w2, b2 = [torch.tensor(w, device=dev) for w in weights]
    proj = torch.tensor(projection(dim), device=dev, dtype=torch.float16)
    dense = torch.randn(batch, dim, device=dev, dtype=torch.float16)
    cov = torch.rand(batch, 3, device=dev).sort(-1).values
    alpha = torch.rand(batch, device=dev)
    budgets = torch.tensor(BUDGETS, device=dev)
    cost = torch.tensor([1.0 + k for k in K_GRID], device=dev)
    ks = torch.tensor(K_GRID, device=dev)

    def run():
        h = (dense @ proj).float()                                     # (B, 256)
        cols = [h.repeat_interleave(3, 0), (budgets.repeat(batch) * 10)[:, None],
                alpha.repeat_interleave(3)[:, None]]
        if variant != "no_coverage":
            cols.append(cov.reshape(-1, 1))
        x = torch.cat(cols, 1)
        p = torch.sigmoid(torch.relu(x @ w1 + b1) @ w2 + b2).reshape(batch, 3, MAX_DRAFT)
        surv = torch.cumprod(p, -1)
        csum = torch.cumsum(surv, -1)                                  # (B, 3, 16)
        expected = 1 + csum[..., ks - 1]                               # (B, 3, 3 ks)
        per_k = expected.max(1).values.sum(0) / cost                   # (3 ks,)
        k_idx = per_k.argmax()
        b_idx = expected[:, :, k_idx].argmax(1)
        return k_idx, b_idx

    for _ in range(50):
        run()
    torch.cuda.synchronize()
    t = []
    for _ in range(reps):
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        k_idx, b_idx = run()
        k_idx.item()                       # the engine needs k on the CPU to launch the cycle
        end.record()
        torch.cuda.synchronize()
        t.append(start.elapsed_time(end))
    return float(np.median(t)), float(np.percentile(t, 90)), torch.cuda.get_device_name(0)


def step_times(results, model, batch):
    """Median per-forward-pass and per-cycle time of each logged run at this batch size."""
    import pandas as pd
    out = []
    for meta_path in glob.glob(os.path.join(results, model, "*", "*", "*", "*", "run_meta.json")):
        d = os.path.dirname(meta_path)
        if not os.path.exists(os.path.join(d, "DONE")):
            continue
        meta = json.load(open(meta_path))
        pos = pd.read_parquet(os.path.join(d, "positions.parquet"),
                              columns=["batch_id", "cycle", "k", "batch_size", "cycle_time_ms"])
        cyc = pos.drop_duplicates(["batch_id", "cycle"])
        cyc = cyc[cyc["batch_size"] == batch]
        if cyc.empty:
            continue
        k = int(meta["k"])
        med = float(cyc["cycle_time_ms"].median())
        out.append(dict(run=os.path.relpath(d, results), k=k, b=meta["b"], cycles=len(cyc),
                        cycle_ms=med, step_ms=med / (k + 1)))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="Qwen3-8B", choices=sorted(MODEL_DIM))
    ap.add_argument("--predictor", default=None, help="Person 4's export (.npz); random weights if missing")
    ap.add_argument("--results", default="results")
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--step_ms", type=float, default=None, help="decode step time if there are no logs")
    ap.add_argument("--reps", type=int, default=500)
    ap.add_argument("--cpu_only", action="store_true")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    dim = MODEL_DIM[args.model]
    predictor, weights, variant = load_weights(args.predictor)
    report = dict(model=args.model, batch=args.batch, variant=variant,
                  weights=args.predictor if predictor is not None else "random (shape only)")
    cpu = time_cpu(predictor, weights, variant, args.batch, dim, args.reps)
    report["cpu_ms_median"], report["cpu_ms_p90"] = cpu
    if not args.cpu_only:
        gpu = time_gpu(weights, variant, args.batch, dim, args.reps)
        report["gpu_ms_median"], report["gpu_ms_p90"], report["gpu"] = gpu
    steps = step_times(args.results, args.model, args.batch) if os.path.isdir(args.results) else []
    if args.step_ms:
        steps.append(dict(run="--step_ms", k=0, b=0, cycles=0, cycle_ms=args.step_ms, step_ms=args.step_ms))
    decision = report.get("gpu_ms_median", report["cpu_ms_median"])
    for s in steps:
        s["share_of_step_pct"] = 100 * decision / s["step_ms"]
        s["share_of_cycle_pct"] = 100 * decision / s["cycle_ms"]
    report["steps"] = steps

    print(f"{args.model}, batch {args.batch}: decision {decision:.3f} ms "
          f"(GPU {report.get('gpu_ms_median', float('nan')):.3f}, CPU {report['cpu_ms_median']:.3f})")
    for s in sorted(steps, key=lambda s: (s["k"], s["b"])):
        print(f"  {s['run']:<55} step {s['step_ms']:7.2f} ms  cycle {s['cycle_ms']:8.2f} ms  "
              f"-> {s['share_of_step_pct']:5.2f}% of a step, {s['share_of_cycle_pct']:5.2f}% of a cycle")
    if not steps:
        print("  (no logged runs at this batch size; pass --results or --step_ms)")
    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        json.dump(report, open(args.out, "w"), indent=2)
        print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
