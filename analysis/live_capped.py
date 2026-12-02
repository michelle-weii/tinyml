"""Live runs: how much do requests that hit the 16K cap drive the measured speedups?

    python analysis/live_capped.py      # writes figures/capped/live_cutoff.csv and capped_share.csv

Cutoff N: each batch is scored only until every request has N output tokens or has finished, i.e. roughly what a
run with --max_new_tokens N would have measured (tokens emitted so far / cycle time so far). Same runs, same text.
"""
import os

import pandas as pd

from live_table import CAP, MODELS, SPLITS, run_dir, tps
import json

CUTS = [2048, 4096, 8192, CAP]


def load(d):
    df = pd.read_parquet(f"{d}/positions.parquet", columns=["request_id", "batch_id", "cycle", "emitted", "cycle_time_ms"])
    df = df.drop_duplicates(["request_id", "cycle"]).sort_values(["batch_id", "request_id", "cycle"])
    df["cum"] = df.groupby("request_id").emitted.cumsum()
    df["total"] = df.groupby("request_id").emitted.transform("sum")
    return df


def score(df, n):
    """Pooled tok/s up to the cycle where the slowest request of each batch reaches min(n, its own length)."""
    need = df[df.cum >= df.total.clip(upper=n)].groupby(["batch_id", "request_id"]).cycle.min()
    stop = need.groupby("batch_id").max()
    part = df[df.cycle <= df.batch_id.map(stop)]
    return 1000 * part.emitted.sum() / part.drop_duplicates(["batch_id", "cycle"]).cycle_time_ms.sum()


def main():
    dev = json.load(open("figures/sim/best_fixed.json"))
    rows, share = [], []
    for m in MODELS:
        for wl, sp in SPLITS:
            name = wl if sp == "test" else "aime26"
            for s in (0, 1, 2):
                v = run_dir("results", m, wl, "vanilla", s, sp)
                if not v:
                    continue
                dv = load(v)
                base = {n: score(dv, n) for n in CUTS}
                assert abs(base[CAP] / tps(v) - 1) < 0.01, (v, base[CAP], tps(v))
                cap = dv[dv.total >= CAP - 20]
                ms = dv.drop_duplicates(["batch_id", "cycle"])
                last_fin = dv[dv.total < CAP - 20].groupby("batch_id").cycle.max()
                only = ms[ms.cycle > ms.batch_id.map(last_fin).fillna(-1)].cycle_time_ms.sum()
                share.append(dict(model=m, workload=name, seed=s, capped_requests=cap.request_id.nunique() / dv.request_id.nunique(),
                                  capped_tokens=cap.emitted.sum() / dv.emitted.sum(), time_only_capped_left=only / ms.cycle_time_ms.sum()))
                for label, root, pol in (("coverspec_v2", "results_live", "live_coverspec_k0-4-8_v2"),
                                         ("dev_fixed", "results_control", dev[m][wl]["policy"])):
                    d = run_dir(root, m, wl, pol, s, sp)
                    if d:
                        x = load(d)
                        rows += [dict(model=m, workload=name, seed=s, policy=label, cutoff=n, speedup=score(x, n) / base[n]) for n in CUTS]
    os.makedirs("figures/capped", exist_ok=True)
    t, sh = pd.DataFrame(rows), pd.DataFrame(share)
    t.to_csv("figures/capped/live_cutoff.csv", index=False)
    sh.to_csv("figures/capped/capped_share.csv", index=False)
    print(sh.groupby(["model", "workload"], sort=False).mean().drop(columns="seed").round(3).to_string())
    print(t.groupby(["model", "workload", "policy", "cutoff"], sort=False).speedup.agg(["mean", "min", "max", "count"]).round(2).unstack("cutoff")["mean"].to_string())


if __name__ == "__main__":
    main()
