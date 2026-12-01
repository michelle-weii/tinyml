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
import pandas as pd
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


def test_extra_budget_sizes():
    from engine.coverage import BUDGETS, selection_size, selection_sizes
    for kv, recent in [(100, 1), (5000, 10), (16000, 18)]:
        n_hist, n_sel = selection_sizes(kv, recent, 32)
        for b in BUDGETS:
            assert selection_size(kv, recent, 32, b, n_sel) == n_sel[BUDGETS.index(b)]
            assert selection_size(kv, recent, 32, b) == n_sel[BUDGETS.index(b)]
        assert selection_size(kv, recent, 32, 0.30) == min(n_hist, max(0, max(32, -(-kv * 3 // 10)) - recent))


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
        res = subprocess.run([sys.executable, "-m", "sim.run_all", "--results", root, "--out", out,
                              "--split", "test", "--predictors", os.path.join(tmp, "predictors"),
                              "--min-budget", "32"], cwd=REPO, capture_output=True, text=True)
        if res.returncode:
            raise AssertionError(f"sim.run_all failed:\n{res.stdout[-3000:]}\n{res.stderr[-3000:]}")
        assert os.path.exists(os.path.join(out, "summary.csv"))
        print("  simulator ran on engine-format logs; outputs:", sorted(os.listdir(out))[:6], "...")
        check_live(tmp, root, processed, preds, out)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def check_live(tmp, root, processed, preds, sim_out):
    """Live mode on CPU: cost fit, controller decisions == the simulator's, logs pass the checker."""
    import watch_logs
    from engine.live import LiveController
    from engine.live_cost import main as fit_main
    from engine.tests.fake_runs import MODEL, fake_live_run, prompts_for
    from sim.policies import BatchState, CoverSpecPolicy, RequestView

    cost = os.path.join(tmp, "cost", f"{MODEL}.json")
    sys.argv = ["live_cost", "--results", root, "--model", MODEL, "--out", cost]
    fit_main()
    full = os.path.join(preds, "full.npz")

    # 1. the controller decides exactly like the simulator's policy object on the same inputs
    ctl = LiveController("coverspec", cost, full)
    ref = CoverSpecPolicy(ctl.cost_model, ctl.predictor, name="coverspec")
    rng = np.random.default_rng(3)
    for trial in range(30):
        pids = [f"p{i}" for i in range(int(rng.integers(1, 6)))]
        ctl.reset()
        views = []
        for p in pids:
            cov, h, ctx = np.sort(rng.random(3)).astype(np.float32), rng.standard_normal(256).astype(np.float32), int(rng.integers(50, 16000))
            ctl.start(p, ctx, cov, h)
            views.append(RequestView(p, ctx, cov, h, 0.8, cov, h))
        k, budgets = ctl.decide(pids)
        d = ref.choose(BatchState(views))
        assert k == d.k and (k == 0 or all(abs(budgets[p] - d.budgets[p]) < 1e-9 for p in pids)), trial

    # 2. fake live runs through the real recorder pass Person 3's checker; k and b really vary
    live_root = os.path.join(tmp, "results_live")
    for name, kw in [("coverspec", {}), ("online_alpha", {}), ("coverspec", dict(draft_lengths=(8,)))]:
        ctl = LiveController(name, cost, full, **kw)
        from engine.live import policy_label
        label = policy_label(name, ctl.draft_lengths, ctl.budgets, ctl.allow_k0)
        d = os.path.join(live_root, MODEL, "math", label, "seed0", "test")
        used = fake_live_run(d, ctl, prompts_for("math", "test", 8, 4), np.random.default_rng(5))
        meta = json.load(open(os.path.join(d, "run_meta.json")))
        checks, _ = watch_logs.check(watch_logs.read_positions(d), meta, d)
        failed = {c: v for c, v in checks.items() if not v["ok"]}
        assert not failed, (label, failed)
        assert set(used) <= {0} | set(ctl.draft_lengths), used
        print(f"  live {label}: k chosen per cycle {dict(sorted(used.items()))}, checker PASS")
    # 2b. the live simple rule: speculation off below the threshold, the fixed (k, b) above it; checker passes
    ctl = LiveController("rule", cost, None, draft_lengths=(4,), budgets=(0.10,), rule_ctx=300)
    label = policy_label("rule", ctl.draft_lengths, ctl.budgets, ctl.allow_k0, rule_ctx=300)
    assert label == "live_rule_k4_b10_ctx300", label
    for ctxs, want in [((50, 60), 0), ((200, 150), 4)]:
        ctl.reset()
        for i, c in enumerate(ctxs):
            ctl.start(f"r{i}", c, np.zeros(3, np.float32), None)
        k, budgets = ctl.decide([f"r{i}" for i in range(len(ctxs))])
        assert k == want and all(b == (0.10 if want else 0.0) for b in budgets.values()), (ctxs, k, budgets)
    d = os.path.join(live_root, MODEL, "math", label, "seed0", "test")
    used = fake_live_run(d, ctl, prompts_for("math", "test", 8, 4), np.random.default_rng(6))
    checks, _ = watch_logs.check(watch_logs.read_positions(d), json.load(open(os.path.join(d, "run_meta.json"))), d)
    assert all(v["ok"] for v in checks.values()) and set(used) <= {0, 4}, (used, checks)
    assert policy_label("coverspec", (4, 8), (0.02, 0.05, 0.10), True,
                        predictor_path="predictors/x/no_coverage.npz") == "live_coverspec_k0-4-8_no_coverage"
    print(f"  live {label}: k chosen per cycle {dict(sorted(used.items()))}, checker PASS")
    # 3. with costs where every option is competitive, k, b and on/off switches all get exercised
    tight = os.path.join(tmp, "cost", "tight.json")
    json.dump(dict(min_budget=32, coefficients={"0": [16.0, 1e-4, 0.0, 0.0], "4": [26.0, 1e-4, 4e-4, 0.0],
                                                "8": [33.0, 1e-4, 4e-4, 0.0], "16": [47.0, 1e-4, 4e-4, 0.0]},
                   fit_error={"0": 0, "4": 0, "8": 0, "16": 0}), open(tight, "w"))
    ctl = LiveController("online_alpha", tight)
    d = os.path.join(live_root, MODEL, "code", "live_online_alpha", "seed0", "test")
    used = fake_live_run(d, ctl, prompts_for("code", "test", 8, 4), np.random.default_rng(9), max_new=600)
    pos = watch_logs.read_positions(d)
    checks, _ = watch_logs.check(pos, json.load(open(os.path.join(d, "run_meta.json"))), d)
    assert all(v["ok"] for v in checks.values()), {c: v for c, v in checks.items() if not v["ok"]}
    spec_b = set(pos.loc[pos["k"] > 0, "b"].round(2))
    switches = (pos.drop_duplicates(["request_id", "cycle"]).groupby("request_id")["k"]
                .apply(lambda x: int((x.diff().fillna(0) != 0).sum())).sum())
    assert len([k for k in used if k > 0]) >= 2 and 0 in used and len(spec_b) >= 2 and switches > 0, (used, spec_b)
    print(f"  live online_alpha (tight costs): k {dict(sorted(used.items()))}, b {sorted(spec_b)}, "
          f"{switches} k switches, checker PASS")
    res = subprocess.run([sys.executable, "-m", "engine.demo_live", d, "--out", os.path.join(tmp, "demo")], cwd=REPO,
                         capture_output=True, text=True)
    assert res.returncode == 0 and any(f.endswith(".png") for f in os.listdir(os.path.join(tmp, "demo"))), res.stderr[-2000:]
    print("  demo_live figure written")

    # extra analyses: KV-cost what-if and robustness variants (small settings)
    for cmd in (["sim.whatif_kv", "--scales", "1", "4"], ["sim.robustness"]):
        res = subprocess.run([sys.executable, "-m", *cmd, "--results", root, "--predictors", os.path.dirname(preds),
                              "--split", "test", "--out", os.path.join(tmp, cmd[0])], cwd=REPO,
                             capture_output=True, text=True)
        assert res.returncode == 0, (cmd, res.stdout[-1500:], res.stderr[-2000:])
    print("  whatif_kv and robustness ran")
    check_regime(tmp, root, preds)
    res = subprocess.run([sys.executable, "-m", "engine.compare_live", "--live", live_root, "--sim", sim_out,
                          "--results", root, "--out", os.path.join(tmp, "live_fig")], cwd=REPO,
                         capture_output=True, text=True)
    if res.returncode:
        raise AssertionError(f"compare_live failed:\n{res.stdout[-2000:]}\n{res.stderr[-2000:]}")
    assert os.path.exists(os.path.join(tmp, "live_fig", "live_vs_sim.csv"))
    print("  compare_live table written")


def check_regime(tmp, root, preds):
    """The 'when does adapting pay off?' scripts: exact static optimum == simulator, all four scripts run."""
    from analysis.common import run_dir
    from engine.tests.fake_runs import MODEL, fake_run, prompts_for
    from sim.policies import FixedPolicy
    from sim.regime import alias_group, batch_ms_fixed, batch_ms_per_request, configs_of, fixed_table, load_index
    from sim.run_all import fit_cost_models
    from sim.simulator import BatchSimulator

    rng = np.random.default_rng(11)
    grid, cost_root = os.path.join(tmp, "results_grid"), os.path.join(tmp, "results_cost")
    for workload in ("math", "code", "chat"):
        for b in (0.01, 0.20, 0.30):
            fake_run(run_dir(grid, MODEL, workload, f"fixed_k8_b{int(round(b * 100))}", 0, "test"), 8, b,
                     prompts_for(workload, "test", 8, 4), rng, max_new=400, dim=512, workload=workload)
    for k, b in [(0, 0.0), (4, 0.02), (8, 0.1), (16, 0.1)]:
        fake_run(run_dir(cost_root, MODEL, "math", "vanilla" if k == 0 else f"fixed_k{k}_b{int(round(b * 100))}", 0,
                         "train_bs8"), k, b, prompts_for("math", "train", 16, 8), rng, max_new=300, dim=512, batch=8,
                 split="train_bs8")
    index = load_index(root, [grid], splits=["test"], log=lambda *_: None)
    costs = fit_cost_models(index, None, 32, log=lambda *_: None)
    worst = 0.0
    for key, group in index.groups.items():
        cost = costs[key[0]]
        configs = configs_of(group, "all")
        assert any(c[1] in (0.2, 0.3) for c in configs), configs
        table = fixed_table(group, cost, configs)
        sim = BatchSimulator(group, cost)
        for c in configs:
            res = sim.run(FixedPolicy(*c))
            for b, rids in group.batches.items():
                worst = max(worst, abs(res.batch_ms[b] - batch_ms_fixed(table, cost, rids, c)) / res.batch_ms[b])
        for b, rids in group.batches.items():
            same_k = [c for c in configs if c[0] == 8]
            assert batch_ms_per_request(table, cost, rids, same_k)[0] <= \
                min(batch_ms_fixed(table, cost, rids, c) for c in same_k) + 1e-6
        big = alias_group(group, 6, 2, seed=1)
        res = BatchSimulator(big, cost).run(FixedPolicy(8, 0.05))
        big_table = fixed_table(big, cost, [(8, 0.05)])
        for b, rids in big.batches.items():
            assert abs(res.batch_ms[b] - batch_ms_fixed(big_table, cost, rids, (8, 0.05))) <= 1e-9 * res.batch_ms[b]
    assert worst < 1e-9, worst
    print(f"  static optimum matches the simulator (max rel. diff {worst:.1e}); random batches replay exactly")
    predictors = os.path.dirname(preds)
    for cmd in (["sim.granularity", "--results", root, "--extra-results", grid, "--predictors", predictors,
                 "--split", "test", "--workers", "2"],
                ["sim.crossover", "--results", root, "--cost-results", cost_root, "--split", "test"],
                ["sim.batch_regime", "--results", root, "--extra-results", grid, "--cost-results", cost_root,
                 "--predictors", predictors, "--batch-sizes", "4", "8", "--requests", "16", "--workers", "2"],
                ["sim.acceptance_structure", "--results", root, "--split", "test", "--workers", "2"],
                ["sim.headroom", "--results", root, "--predictors", predictors, "--split", "test", "--workers", "2"],
                ["sim.kb_regime", "--results", root, "--cost-results", cost_root, "--predictors", predictors,
                 "--split", "test", "--batch-sizes", "4", "8", "--kv-scales", "4", "--requests", "16", "--workers", "2"]):
        out = os.path.join(tmp, cmd[0])
        res = subprocess.run([sys.executable, "-m", *cmd, "--out", out], cwd=REPO, capture_output=True, text=True)
        assert res.returncode == 0, (cmd[0], res.stdout[-1500:], res.stderr[-2500:])
        assert any(f.endswith(".png") for f in os.listdir(out)), (cmd[0], os.listdir(out))
    table = pd.read_csv(os.path.join(tmp, "sim.granularity", "granularity_geomean.csv"))
    assert {"global", "workload", "batch", "request", "cycle"} <= set(table.level), set(table.level)
    deploy = pd.read_csv(os.path.join(tmp, "sim.granularity", "deployable_geomean.csv"))
    assert {"coverspec", "rule"} <= set(deploy.policy), set(deploy.policy)
    regime = pd.read_csv(os.path.join(tmp, "sim.batch_regime", "batch_regime.csv"))
    assert {"coverspec", "oracle", "best_fixed_wide"} <= set(regime.policy), set(regime.policy)
    head = pd.read_csv(os.path.join(tmp, "sim.headroom", "headroom_geomean.csv")).set_index("policy")
    assert {"oracle", "oracle_pm1", "oracle_request", "coverspec"} <= set(head.index), set(head.index)
    kb = pd.read_csv(os.path.join(tmp, "sim.kb_regime", "kb_regime_geomean.csv"))
    assert {"coverspec_gain_vs_best_b_pct", "oracle_gain_vs_best_b_pct", "static_gain_vs_best_b_pct"} <= set(kb.columns)
    print("  granularity, crossover, batch_regime, acceptance_structure, headroom and kb_regime ran")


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
             test_extra_budget_sizes, test_prefill_chunks, test_recorder_rules, test_resume]
    for t in tests:
        t()
        print(f"ok  {t.__name__}")
    test_tools_accept_logs(quick)
    print("ok  test_tools_accept_logs")
    print("all engine CPU tests passed")


if __name__ == "__main__":
    main()
