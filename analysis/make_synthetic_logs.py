"""Realistic synthetic logs in the agreed format, for Persons 4 and 5 (by 11 am).

    python make_synthetic_logs.py --out synth                   # Qwen3-1.7B only, ~1 min
    python make_synthetic_logs.py --out synth --models both     # both models
    python make_synthetic_logs.py --out synth --prompts 8       # smaller/faster

Writes synth/data/<workload>_<split>.jsonl (fake prompts with seen flags) and
synth/results/<model>/<workload>/<policy>/seed<s>/<split>/ exactly as the engine
will (see LOG_FORMAT.md):
  * logging runs: 9 fixed configs on train/dev
  * test sweeps: 9 configs + vanilla on test / test_unseen
  * hidden.npz every 4th cycle (d=256, i.e. already shrunk like Person 4's script)

Realism: math ~10K tokens (some hit the 16K cap), code ~8K, chat ~500; a
drifting per-request difficulty shared by coverage and acceptance (routine vs
"wait, let me reconsider" stretches); coverage rises with budget and falls with
context; acceptance rises with coverage and falls along the draft; cycle time
from a memory-bandwidth model of the GPU; batch-mates run in lockstep.
Ground truth is in synth/TRUTH.json, so predictors can be sanity-checked.
"""
import argparse, json, os
import numpy as np
import pandas as pd

from common import CONFIGS, B_GRID, MAX_NEW_TOKENS, HS_EVERY, cfg_policy, run_dir

TRUTH = dict(
    acc_intercept=1.2, acc_cov_slope=1.0, acc_cov_center=2.0, acc_pos_slope=-0.05,
    acc_diff_slope=-0.8, cov_base=2.6, cov_budget_gain=1.1, cov_ctx_slope=-0.45,
    cov_diff_slope=-0.9, verify_overhead=1.1,
)
MODELS = {  # weights GB, KV KiB/token, GPU, effective bandwidth GB/s
    "Qwen3-1.7B": dict(weights=3.4, kv_kib=112, gpu="A6000", bw=600),
    "Qwen3-8B": dict(weights=16.4, kv_kib=144, gpu="A100-80GB", bw=1500),
}
LEN = {"math": (9.1, 0.5), "code": (8.85, 0.5), "chat": (6.1, 0.6)}    # lognormal params
PROMPT_LEN = {"math": (120, 400), "code": (250, 900), "chat": (20, 400)}
HS_DIM = 256
BATCH = 16


def sig(x):
    return 1 / (1 + np.exp(-x))


def logit(p):
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


def coverages(d, L, rng):
    T = TRUTH
    base = T["cov_base"] + T["cov_ctx_slope"] * np.log(L / 1000) + T["cov_diff_slope"] * d
    c = [float(sig(base + T["cov_budget_gain"] * i + rng.normal(0, 0.15))) for i in range(3)]
    c[1], c[2] = max(c[1], c[0]), max(c[2], max(c[1], c[0]))   # nested top-b sets
    return dict(zip(B_GRID, c))


def accept_prob(cov, j, d):
    T = TRUTH
    return sig(T["acc_intercept"] + T["acc_cov_slope"] * (logit(cov) - T["acc_cov_center"])
               + T["acc_pos_slope"] * (j - 1) + T["acc_diff_slope"] * d)


def cycle_cost(model, k, b, contexts):
    """Returns (tokens_read across batch, cycle ms) from a bandwidth model."""
    m = MODELS[model]
    full = int(np.sum(contexts))
    gb = lambda toks: toks * m["kv_kib"] / 2**20
    step_ms = lambda toks: (m["weights"] + gb(toks)) / m["bw"] * 1000
    if k == 0:
        return full, step_ms(full)
    sparse = int(np.sum(np.ceil(b * np.asarray(contexts))))
    return k * sparse + full, k * step_ms(sparse) + TRUTH["verify_overhead"] * step_ms(full)


def simulate(model, k, b, prompts, rng, out, seed, split, workload):
    rows, hs_rid, hs_cyc, hs = [], [], [], []
    batches = {}
    for p in prompts:
        batches.setdefault(p["batch_id"], []).append(p)
    for bid, reqs in batches.items():
        n = len(reqs)
        target = [min(MAX_NEW_TOKENS, int(rng.lognormal(*LEN[workload]))) for _ in reqs]
        L = [int(rng.integers(*PROMPT_LEN[workload])) for _ in reqs]
        made, alive = [0] * n, [True] * n
        d = rng.normal(0, 1, n)
        t = 0
        while any(alive):
            d = 0.97 * d + rng.normal(0, 0.25, n)
            live = [i for i in range(n) if alive[i]]
            covs = {i: coverages(d[i], L[i], rng) for i in live}
            tokens_read, ms = cycle_cost(model, k, b, [L[i] for i in live])
            ms *= rng.normal(1, 0.03)
            for i in live:
                rid = reqs[i]["prompt_id"]
                c = covs[i]
                base = dict(request_id=rid, cycle=t, k=k, b=b if k else 0.0,
                            cov_2=round(c[0.02], 5), cov_5=round(c[0.05], 5), cov_10=round(c[0.10], 5),
                            context_len=L[i], batch_size=len(live), tokens_read=tokens_read,
                            cycle_time_ms=round(float(ms), 4), batch_id=bid)
                drafted = []
                if k == 0:
                    drafted = [(0, -1)]
                    acc = 0
                else:
                    acc = 0
                    for j in range(1, k + 1):
                        ok = rng.random() < accept_prob(c[b], j, d[i])
                        drafted.append((j, int(ok)))
                        if not ok:
                            break
                        acc += 1
                emitted = 1 if k == 0 else acc + 1
                last = made[i] + emitted >= target[i]
                if last:
                    emitted = target[i] - made[i]
                for j, a in drafted:
                    rows.append(dict(base, position=j, accepted=a, emitted=emitted, is_last=last))
                if t % HS_EVERY == 0:
                    h = rng.normal(0, 1, HS_DIM).astype(np.float16)
                    h[0] = np.float16(d[i] + rng.normal(0, 0.5))      # weak difficulty signal
                    hs_rid.append(rid); hs_cyc.append(t); hs.append(h)
                L[i] += emitted
                made[i] += emitted
                alive[i] = not last
            t += 1
    os.makedirs(out, exist_ok=True)
    pd.DataFrame(rows).to_parquet(os.path.join(out, "positions.parquet"), index=False)
    np.savez_compressed(os.path.join(out, "hidden.npz"), request_id=np.array(hs_rid),
                        cycle=np.array(hs_cyc), h=np.stack(hs))
    meta = dict(model=model, gpu=MODELS[model]["gpu"], workload=workload,
                policy=cfg_policy(k, b), k=k, b=b, seed=seed, split=split,
                batch_size=BATCH, synthetic=True)
    json.dump(meta, open(os.path.join(out, "run_meta.json"), "w"), indent=2)
    open(os.path.join(out, "DONE"), "w").write("ok\n")
    return len(rows)


def fake_prompts(data_dir, n):
    os.makedirs(data_dir, exist_ok=True)
    out = {}
    for wl in ("math", "code", "chat"):
        for sp in ["train", "dev", "test"] + (["test_unseen"] if wl == "math" else []):
            seen = not (sp == "test_unseen" or (wl == "code" and sp == "test"))
            rows = [dict(prompt_id=f"{wl}-{sp}-{i:04d}", workload=wl, split=sp, source="synthetic",
                         seen=seen, batch_id=i // BATCH, messages=[], prompt="", answer=None)
                    for i in range(n)]
            with open(os.path.join(data_dir, f"{wl}_{sp}.jsonl"), "w") as f:
                f.writelines(json.dumps(r) + "\n" for r in rows)
            out[wl, sp] = rows
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="synth")
    ap.add_argument("--models", default="Qwen3-1.7B", help="Qwen3-1.7B, Qwen3-8B, or both")
    ap.add_argument("--prompts", type=int, default=16, help="prompts per split")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)
    models = list(MODELS) if args.models == "both" else [args.models]
    prompts = fake_prompts(os.path.join(args.out, "data"), args.prompts)
    root = os.path.join(args.out, "results")
    total = 0
    for model in models:
        for (wl, sp), ps in prompts.items():
            test = sp.startswith("test")
            for k, b in CONFIGS:
                if k == 0 and not test:
                    continue            # logging runs: 9 configs; test sweeps: + vanilla
                out = run_dir(root, model, wl, cfg_policy(k, b), 0, sp)
                total += simulate(model, k, b, ps, rng, out, 0, sp, wl)
    json.dump(dict(TRUTH, models=MODELS), open(os.path.join(args.out, "TRUTH.json"), "w"), indent=2)
    print(f"wrote {total:,} position rows under {root}")


if __name__ == "__main__":
    main()
