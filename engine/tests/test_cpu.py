"""CPU tests for the engine's GPU-free parts. Run from the repository root:

    python -m engine.tests.test_cpu            # ~1-2 min
    python -m engine.tests.test_cpu --quick    # skips the simulator integration

They check (1) the coverage math against brute force, (2) that our budget/selection sizes
match SparseSpec's PillarCachePtr formula, (3) lockstep prefill chunking, and (4) that logs
written through the real recorder pass Person 3's checker and load in Person 4's trainer
and Person 5's simulator. The CUDA parts (engine/spec_engine.py) need the GPU session.
"""
import argparse
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile

import numpy as np
import torch

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.join(REPO, "analysis"))     # watch_logs.py imports `common` directly

from engine.coverage import BUDGETS, coverage, prompt_scores, selection_sizes  # noqa: E402
from engine.lockstep import prefill_chunk, prefill_passes  # noqa: E402
from engine.recorder import BatchRecorder, Outcome  # noqa: E402


def test_selection_sizes_match_pillar():
    """PillarCachePtr.get_select_metadata, transcribed from SparseSpec @5c9616c."""
    def pillar(len_kv, accepted_tokens, b, min_budget):
        num_accepted_tokens = accepted_tokens + 1
        token_budget = max(min_budget, math.ceil(len_kv * b))
        token_budget = min(token_budget, len_kv)
        return max(0, token_budget - num_accepted_tokens), max(0, len_kv - num_accepted_tokens)

    for len_kv in [5, 31, 32, 33, 100, 641, 1000, 4097, 16000, 17407]:
        for a in [0, 1, 3, 8, 16]:
            for mb in [0, 32, 128]:
                n_hist, n_sel = selection_sizes(len_kv, a + 2, mb)
                for b, ns in zip(BUDGETS, n_sel):
                    want_sel, want_hist = pillar(len_kv, a + 1, b, mb)   # verify_outputs passes A + 1
                    assert (ns, n_hist) == (want_sel, want_hist), (len_kv, a, mb, b, ns, want_sel)
                assert n_sel == sorted(n_sel)


def brute_coverage(h, m):
    h = np.asarray(h, dtype=np.float64)
    if h.shape[1] == 0:
        return 1.0
    s = -np.sort(-h, axis=1)
    sel = s[:, :m].sum(1)
    tot = h.sum(1)
    return float(np.mean(np.where(tot > 0, sel / np.maximum(tot, 1e-30), 1.0)))


def test_coverage_brute_force():
    g = torch.Generator().manual_seed(0)
    rows = 12
    lens = [0, 1, 5, 64, 300, 1000]
    hists, sizes, want = [], [], []
    for n in lens:
        x = torch.rand(rows, n, generator=g) ** 4         # peaky, like attention
        hists.append(x)
        _, ns = selection_sizes(n + 3, 3, 8)
        sizes.append(ns)
        want.append(ns[1])
    cov, idx = coverage(hists, sizes, want_index=want, chunk_elems=rows * 700)  # forces several groups
    for r, (h, ns) in enumerate(zip(hists, sizes)):
        for bi, m in enumerate(ns):
            assert abs(cov[r, bi].item() - brute_coverage(h.numpy(), m)) < 1e-5, (r, bi)
        assert cov[r, 0] <= cov[r, 1] + 1e-6 <= cov[r, 2] + 2e-6
        if want[r] and h.shape[1]:
            picked = torch.gather(h, 1, idx[r]).sum(1)
            best = torch.topk(h, want[r], dim=1).values.sum(1)
            assert torch.allclose(picked, best), r


def test_prompt_scores():
    g = torch.Generator().manual_seed(1)
    layers, hq, hkv, d, n = 3, 8, 2, 16, 40
    q = [torch.randn(hq, d, generator=g) for _ in range(layers)]
    k = [torch.randn(n, hkv, d, generator=g) for _ in range(layers)]
    s = prompt_scores(q, k, 1 / math.sqrt(d))
    assert s.shape == (layers * hkv, n)
    assert torch.allclose(s.sum(1), torch.ones(layers * hkv), atol=1e-5)
    l, h = 1, 1
    group = hq // hkv
    manual = torch.stack([torch.softmax(q[l][h * group + j] @ k[l][:, h].T / math.sqrt(d), 0)
                          for j in range(group)]).mean(0)
    assert torch.allclose(s[l * hkv + h], manual, atol=1e-5)


def test_prefill_chunks():
    rng = np.random.default_rng(0)
    for _ in range(300):
        lens = list(rng.integers(1, 3000, size=int(rng.integers(1, 40))))
        per_pass = int(rng.integers(16, 4096))
        passes = prefill_passes(lens, per_pass)
        rem = list(lens)
        for left in range(passes, 0, -1):
            chunks = [prefill_chunk(r, left) for r in rem]
            assert all(c >= 1 for c in chunks)
            rem = [r - c for r, c in zip(rem, chunks)]
            assert all(r >= 0 for r in rem)
        assert all(r == 0 for r in rem), (lens, per_pass)


def test_recorder_rules():
    rec = BatchRecorder(batch_id=3, k=4, b=0.05)
    rec.start("a", 100, (0.5, 0.6, 0.7), hidden=np.zeros(8, np.float16))
    rec.start("b", 50, (0.1, 0.2, 0.3), hidden=np.zeros(8, np.float16))
    for _ in range(5):
        rec.add_iteration(10.0, 1000)
    rec.end_cycle({"a": Outcome(2, 3, False, (0.4, 0.5, 0.6)), "b": Outcome(4, 5, False, (0.2, 0.3, 0.4))})
    df = rec.frame()
    assert list(df[df.request_id == "a"]["accepted"]) == [1, 1, 0]
    assert list(df[df.request_id == "b"]["accepted"]) == [1, 1, 1, 1]
    assert rec.context_len("a") == 103 and rec.context_len("b") == 55
    assert set(df["cycle_time_ms"]) == {50.0} and set(df["tokens_read"]) == {5000}
    for bad in [dict(iters=4), dict(emit=2)]:
        r = BatchRecorder(0, 4, 0.05)
        r.start("a", 10)
        for _ in range(bad.get("iters", 5)):
            r.add_iteration(1.0, 1)
        try:
            r.end_cycle({"a": Outcome(2, bad.get("emit", 3), False)})
        except ValueError:
            continue
        raise AssertionError(f"recorder accepted a broken cycle {bad}")


def test_tools_accept_logs(quick):
    from engine.tests.fake_runs import MODEL, write_tree
    import watch_logs
    from predictor.reduce_hidden import reduce_file
    from pathlib import Path

    tmp = tempfile.mkdtemp(prefix="coverspec_engine_test_")
    try:
        root = os.path.join(tmp, "results")
        dirs = write_tree(root, n_prompts=8, batch=4, max_new=400, dim=512)
        # Person 3: every check passes, labels are written
        processed = os.path.join(tmp, "processed")
        for sub in ("labels", "reports"):
            os.makedirs(os.path.join(processed, sub))
        for d in dirs:
            meta = json.load(open(os.path.join(d, "run_meta.json")))
            pos = watch_logs.read_positions(d)
            checks, _ = watch_logs.check(pos, meta, d)
            failed = {k: v for k, v in checks.items() if not v["ok"]}
            assert not failed, (d, failed)
            watch_logs.process(d, processed)
        # Person 4: hidden states shrink to 256 and the trainer's loader reads them
        for d in dirs:
            reduce_file(Path(d) / "hidden.npz")
        from predictor.data import load_split
        ex = load_split(Path(root), Path(processed), MODEL, "train", require_grid=True)
        assert ex.targets.shape[1] == 16 and len(ex.hidden) > 0
        print(f"  predictor loader: {len(ex.targets)} training cycles")
        if quick:
            return
        # Person 4's trainer in smoke mode, then Person 5's whole pipeline on these logs
        preds = os.path.join(tmp, "predictors", MODEL)
        subprocess.run([sys.executable, "-m", "predictor.train", "--results", root, "--processed", processed,
                        "--model", MODEL, "--out", preds, "--smoke"], cwd=REPO, check=True,
                       stdout=subprocess.DEVNULL)
        out = os.path.join(tmp, "figures")
        # No --predictors: sim/policies.py's CoverSpecPolicy caches by id(state), which Python
        # reuses, so with predictors it can crash (or silently reuse stale predictions).
        # Reported to Person 5; add the predictors back once that is fixed.
        res = subprocess.run([sys.executable, "-m", "sim.run_all", "--results", root, "--out", out,
                              "--split", "test", "--min-budget", "32"], cwd=REPO, capture_output=True, text=True)
        if res.returncode:
            raise AssertionError(f"sim.run_all failed:\n{res.stdout[-3000:]}\n{res.stderr[-3000:]}")
        assert os.path.exists(os.path.join(out, "summary.csv"))
        print("  simulator ran on engine-format logs; outputs:", sorted(os.listdir(out))[:6], "...")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_resume():
    from engine.tests.fake_runs import fake_run, prompts_for
    tmp = tempfile.mkdtemp(prefix="coverspec_resume_")
    try:
        d = os.path.join(tmp, "run")
        ps = prompts_for("math", "dev", 12, 4)
        w = fake_run(d, 8, 0.05, ps, np.random.default_rng(0), split="dev", stop_after_batches=2)
        assert not w.done() and w.has_batch(0) and w.has_batch(1) and not w.has_batch(2)
        before = os.path.getmtime(os.path.join(d, "parts", "batch00000.parquet"))
        w = fake_run(d, 8, 0.05, ps, np.random.default_rng(1), split="dev")      # "restarted job"
        assert w.done()
        assert os.path.getmtime(os.path.join(d, "parts", "batch00000.parquet")) == before
        import pandas as pd
        assert pd.read_parquet(os.path.join(d, "positions.parquet"))["batch_id"].nunique() == 3
        try:
            fake_run(d, 4, 0.05, ps, np.random.default_rng(0), split="dev")
        except SystemExit:
            pass
        else:
            raise AssertionError("writer mixed runs with different settings")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    quick = ap.parse_args().quick
    tests = [test_selection_sizes_match_pillar, test_coverage_brute_force, test_prompt_scores,
             test_prefill_chunks, test_recorder_rules, test_resume]
    for t in tests:
        t()
        print(f"ok  {t.__name__}")
    test_tools_accept_logs(quick)
    print("ok  test_tools_accept_logs")
    print("all engine CPU tests passed")


if __name__ == "__main__":
    main()
