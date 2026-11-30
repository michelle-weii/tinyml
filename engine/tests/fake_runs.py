"""Write run directories through the real BatchRecorder/RunWriter with a fake engine on CPU.

The fake follows the lockstep engine's contract exactly (k drafts + 1 verify per cycle,
emitted = A + 1 except on the last cycle, the prefill token counts towards the cap, coverage
nested, hidden state every 4th cycle), but outcomes are random. Used by test_cpu.py to push
"engine" output through Persons 3, 4 and 5's tools.

    python -m engine.tests.fake_runs --out /tmp/fake --prompts 8
"""
import argparse

import numpy as np

from analysis.common import CONFIGS, cfg_policy, run_dir
from engine.coverage import budget_tokens
from engine.recorder import BatchRecorder, Outcome, RunWriter

MODEL = "Qwen3-1.7B"


def fake_run(out, k, b, prompts, rng, *, max_new=400, dim=512, batch=4, seed=0, split="test",
             workload="math", min_budget=32, stop_after_batches=None):
    meta = dict(model=MODEL, gpu="A6000", workload=workload, policy=cfg_policy(k, b), k=k, b=b, seed=seed,
                split=split, batch_size=batch, min_budget=min_budget, temperature=0.65, schedule="lockstep",
                cycle0="prefill", merge_batches=1, fake=True)
    w = RunWriter(out, meta)
    batches = {}
    for p in prompts:
        batches.setdefault(p["batch_id"], []).append(p)
    written = 0
    for bid, rows in batches.items():
        if w.has_batch(bid):
            continue
        if stop_after_batches is not None and written >= stop_after_batches:
            return w
        rec = BatchRecorder(bid, k, b)
        made, target, L = {}, {}, {}
        for p in rows:
            pid = p["prompt_id"]
            L[pid] = int(rng.integers(30, 120))
            target[pid] = int(rng.integers(20, max_new + 200))     # some hit the cap
            made[pid] = 1                                          # the prefill token
            rec.start(pid, L[pid], sorted(rng.random(3)), rng.standard_normal(dim).astype(np.float16))
        cycles = 0
        while rec.active():
            live = rec.active()
            ctx = [rec.context_len(p) for p in live]
            for j in range(1 if k == 0 else k + 1):
                if k == 0 or j == k:
                    reads = sum(c + 1 for c in ctx) if k == 0 else sum(c + k + 1 for c in ctx)
                else:
                    reads = sum(budget_tokens(b, c, min_budget) + j + 1 for c in ctx)
                rec.add_iteration(ms=float(rng.normal(20, 1)) if j < k else 30.0, tokens_read=reads)
            outcomes = {}
            for p in live:
                a = None if k == 0 else int(min(k, rng.geometric(0.25) - 1))
                full = 1 if k == 0 else a + 1
                emitted, last = full, False
                for limit in (target[p], max_new):
                    if made[p] + emitted >= limit:
                        emitted, last = min(emitted, max(1, limit - made[p])), True
                o = Outcome(n_accepted=a, emitted=emitted, is_last=last,
                            next_coverage=sorted(rng.random(3)))
                if not last and rec.next_needs_hidden(p):
                    o.next_hidden = rng.standard_normal(dim).astype(np.float16)
                made[p] += emitted
                outcomes[p] = o
            rec.end_cycle(outcomes)
            cycles += 1
        df = rec.frame()
        first = df["position"] <= 1
        logged = int(df.loc[first, "emitted"].sum())
        cyc_ms = float(df.drop_duplicates("cycle")["cycle_time_ms"].sum())
        w.write_batch(bid, rec, dict(batch_id=bid, requests=len(rows), output_tokens=logged + len(rows),
                                     max_output=0, wall_s=cyc_ms / 1000 + 0.1, capped=0, cycles=cycles,
                                     cycle_ms=cyc_ms, logged_tokens=logged, prefill_ms=50.0, logging_ms=5.0))
        written += 1
    w.finish(dict(fake=True))
    return w


def prompts_for(workload, split, n, batch):
    return [dict(prompt_id=f"{workload}-{split}-{i:04d}", batch_id=i // batch) for i in range(n)]


def write_tree(root, n_prompts=8, batch=4, max_new=400, dim=512, seed=0):
    """Train/dev logging runs (9 configs) and test sweeps (9 + vanilla) for three workloads."""
    rng = np.random.default_rng(seed)
    dirs = []
    for workload in ("math", "code", "chat"):
        for split in ("train", "dev", "test"):
            for k, b in CONFIGS:
                if k == 0 and split != "test":
                    continue
                d = run_dir(root, MODEL, workload, cfg_policy(k, b), 0, split)
                fake_run(d, k, b, prompts_for(workload, split, n_prompts, batch), rng, max_new=max_new,
                         dim=dim, batch=batch, split=split, workload=workload)
                dirs.append(d)
    return dirs


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--prompts", type=int, default=8)
    a = ap.parse_args()
    print(len(write_tree(a.out, a.prompts)), "runs")
