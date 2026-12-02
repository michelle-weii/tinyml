"""Live results table from whatever runs have finished (runner, 2026-12-01).

    python analysis/live_table.py            # writes figures/live/live_table.csv and prints a markdown table

Speedup = tok/s (cycle time only) over vanilla at the SAME seed, so each seed is a paired comparison.
Over seeds we report the mean and the range. "no-capped" drops every batch in which either run has a
request that hit the 16K output cap (a repetition loop), so one looping request cannot decide the result.
Fixed-configuration baselines come from results_control/ (same engine and night as the live runs), not
from results/ (last night's fixed runs were ~10% slower; see docs/LIVE_OVERHEAD.md).
"""
import glob
import json
import os

import pandas as pd

MODELS = ["Qwen3-1.7B", "Qwen3-8B"]
SPLITS = [("math", "test"), ("math", "test_unseen"), ("code", "test"), ("chat", "test")]
LIVE = {"live_coverspec": "CoverSpec (k, b)", "live_coverspec_b10": "k only (b 10%)",
        "live_coverspec_k8": "b only (k 8)", "live_online_alpha": "online α"}
CAP = 16384


def run_dir(root, model, wl, policy, seed, split):
    d = f"{root}/{model}/{wl}/{policy}/seed{seed}/{split}"
    return d if os.path.exists(f"{d}/DONE") else None


def tps(d):
    return json.load(open(f"{d}/summary.json"))["tok_per_s_cycles"]


def batches(d):
    """Per batch: tokens, ms, capped (any request reached the output cap)."""
    df = pd.read_parquet(f"{d}/positions.parquet", columns=["request_id", "batch_id", "cycle", "emitted", "cycle_time_ms"])
    ms = df.groupby(["batch_id", "cycle"]).cycle_time_ms.first().groupby("batch_id").sum()
    df = df.drop_duplicates(["request_id", "cycle"])   # emitted is per cycle, repeated on every draft position
    tok = df.groupby("batch_id").emitted.sum()
    capped = df.groupby(["batch_id", "request_id"]).emitted.sum().ge(CAP - 8).groupby("batch_id").any()
    return pd.DataFrame({"tok": tok, "ms": ms, "capped": capped})


def no_capped_speedup(d_pol, d_van):
    a, v = batches(d_pol), batches(d_van)
    keep = a.index.intersection(v.index)
    keep = [b for b in keep if not a.capped[b] and not v.capped[b]]
    if not keep:
        return None, 0, len(a)
    sp = (a.tok[keep].sum() / a.ms[keep].sum()) / (v.tok[keep].sum() / v.ms[keep].sum())
    return sp, len(keep), len(a)


def seeds_speedup(m, wl, sp, pol, van):
    """Per-seed live/vanilla speedups (paired by seed)."""
    out = []
    for s in (0, 1, 2):
        d = run_dir("results_live", m, wl, pol, s, sp)
        if d and van[s]:
            out.append(tps(d) / tps(van[s]))
    return out


def main():
    dev_best = json.load(open("figures/sim/best_fixed.json"))   # fixed config selected on dev (fair baseline)
    rows = []
    for m in MODELS:
        for wl, sp in SPLITS:
            van = {s: run_dir("results", m, wl, "vanilla", s, sp) for s in (0, 1, 2)}
            row = dict(model=m, workload=wl if sp == "test" else "aime26")
            for key, pol in (("v1", "live_coverspec"), ("v2", "live_coverspec_k0-4-8_v2")):
                xs = seeds_speedup(m, wl, sp, pol, van)
                row[f"{key}_seeds"] = len(xs)
                row[f"{key}_mean"] = sum(xs) / len(xs) if xs else None
                row[f"{key}_min"], row[f"{key}_max"] = (min(xs), max(xs)) if xs else (None, None)
            for key, pol in (("konly_v1", "live_coverspec_b10"), ("konly_v2", "live_coverspec_k0-4-8_b10_v2"),
                             ("bonly_v1", "live_coverspec_k8"), ("alpha_v1", "live_online_alpha"),
                             ("alpha_v2", "live_online_alpha_k0-4-8_v2")):
                d = run_dir("results_live", m, wl, pol, 0, sp)
                row[key] = tps(d) / tps(van[0]) if d and van[0] else None
            d = run_dir("results_live", m, wl, "live_coverspec_k0-4-8_v2", 0, sp)
            if d and van[0]:
                row["v2_nocapped_s0"], row["kept_batches"], row["batches"] = no_capped_speedup(d, van[0])
            # same-night fixed baselines (seed 0): dev-selected (fair) and hindsight best of the controls run
            dev = dev_best[m][wl]["policy"]
            xs = [tps(run_dir("results_control", m, wl, dev, s, sp)) / tps(van[s]) for s in (0, 1, 2)
                  if run_dir("results_control", m, wl, dev, s, sp) and van[s]]
            row["dev_fixed"], row["dev_fixed_speedup"] = dev, (sum(xs) / len(xs) if xs else None)
            row["dev_fixed_seeds"] = len(xs)
            best = None
            for d in glob.glob(f"results_control/{m}/{wl}/fixed_*/seed0/{sp}"):
                if os.path.exists(f"{d}/DONE") and van[0]:
                    s_ = tps(d) / tps(van[0])
                    if best is None or s_ > best[1]:
                        best = (d.split("/")[3], s_)
                    if d.split("/")[3] == "fixed_k8_b5":
                        row["sparsespec_default"] = s_
            row["best_fixed_tonight"], row["best_fixed_speedup"] = best if best else (None, None)
            rows.append(row)
    t = pd.DataFrame(rows)
    os.makedirs("figures/live", exist_ok=True)
    t.to_csv("figures/live/live_table.csv", index=False)

    def f(x):
        return "-" if x is None or (isinstance(x, float) and pd.isna(x)) else f"{x:.2f}x"

    def rng(r, key):
        return f"{f(r[key + '_mean'])} ({r[key + '_min']:.2f}-{r[key + '_max']:.2f})" if r[key + "_seeds"] > 1 else f(r[key + "_mean"])
    print("| model | workload | CoverSpec v1, 3 seeds | **CoverSpec v2**, 3 seeds | k only v1 / v2 | b only v1 | "
          "online α v1 / v2 | fixed, dev-selected (seed mean) | fixed, best in hindsight (seed 0) | SparseSpec default |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    for r in t.to_dict("records"):
        bf = (f"{f(r['best_fixed_speedup'])} ({r['best_fixed_tonight'].replace('fixed_', '')})"
              if isinstance(r.get("best_fixed_tonight"), str) else "-")
        dv = f"{f(r['dev_fixed_speedup'])} ({r['dev_fixed'].replace('fixed_', '')}, {r['dev_fixed_seeds']} seed{'s' if r['dev_fixed_seeds'] != 1 else ''})"
        print(f"| {r['model'].replace('Qwen3-', '')} | {r['workload']} | {rng(r, 'v1')} | **{rng(r, 'v2')}** | "
              f"{f(r['konly_v1'])} / {f(r['konly_v2'])} | {f(r['bonly_v1'])} | {f(r['alpha_v1'])} / {f(r['alpha_v2'])} | "
              f"{dv} | {bf} | {f(r.get('sparsespec_default'))} |")


if __name__ == "__main__":
    main()
