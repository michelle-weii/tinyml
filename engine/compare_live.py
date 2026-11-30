"""Compare live adaptive runs with measured fixed configurations and with the simulator.

    python -m engine.compare_live --live results_live --sim figures/sim --out figures/live

For every finished live run (results_live/<model>/<workload>/<policy>/seed<s>/<split>/):
  live tok/s           logged tokens / summed cycle times (the policy's own cost is inside the
                       cycle times; logging is not), the same definition as every measured number
  measured vanilla     and measured best fixed, from figures/sim/per_run.csv
  simulated            the simulator's speedup for the same policy (coverspec, online_alpha,
                       ablate_draft_only), from the same per_run.csv
plus how often each k was chosen and the mean output length (live and vanilla runs sample
their own text, so lengths differ: one request that loops to the 16K cap can dominate a batch).
Writes live_vs_sim.csv and prints a table.
"""
import argparse
import glob
import json
import os

import pandas as pd

SIM_NAME = {"live_coverspec": "coverspec", "live_online_alpha": "online_alpha", "live_draft_only": "ablate_draft_only"}


def k_usage(run_dir):
    p = os.path.join(run_dir, "positions.parquet")
    if not os.path.exists(p):
        return {}
    cyc = pd.read_parquet(p, columns=["request_id", "cycle", "k"]).drop_duplicates(["request_id", "cycle"])
    share = cyc["k"].value_counts(normalize=True).sort_index()
    return {f"k{int(k)}_share": round(float(v), 3) for k, v in share.items()}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--live", default="results_live")
    ap.add_argument("--sim", default="figures/sim", help="directory with the simulator's per_run.csv")
    ap.add_argument("--results", default="results", help="fixed-config results (for vanilla output lengths)")
    ap.add_argument("--out", default="figures/live")
    args = ap.parse_args()

    per_run = pd.read_csv(os.path.join(args.sim, "per_run.csv"))
    key = ["model", "workload", "split", "seed"]

    def value(row, policy, source):
        m = per_run
        for c in key:
            m = m[m[c] == row[c]]
        m = m[(m["policy"] == policy) & (m["source"] == source)]
        return float(m["tokens_per_s"].iloc[0]) if len(m) else float("nan")

    rows = []
    for meta_path in sorted(glob.glob(os.path.join(args.live, "*", "*", "*", "seed*", "*", "run_meta.json"))):
        d = os.path.dirname(meta_path)
        if not os.path.exists(os.path.join(d, "summary.json")):
            continue
        meta, summ = json.load(open(meta_path)), json.load(open(os.path.join(d, "summary.json")))
        r = dict(model=meta["model"], workload=meta["workload"], split=meta["split"], seed=int(meta["seed"]),
                 policy=meta["policy"])
        live = summ["tok_per_s_cycles"]
        van = value(r, "vanilla", "measured")
        best = value(r, "best_fixed", "measured")
        sim_policy = SIM_NAME.get(meta["policy"])
        sim = value(r, sim_policy, "simulated") / value(r, "vanilla", "simulated") if sim_policy else float("nan")
        van_dir = os.path.join(args.results, r["model"], r["workload"], "vanilla", f"seed{r['seed']}", r["split"])
        van_len = float("nan")
        if os.path.exists(os.path.join(van_dir, "summary.json")):
            vs = json.load(open(os.path.join(van_dir, "summary.json")))
            van_len = vs["output_tokens"] / max(vs["requests"], 1)
        rows.append(dict(r, live_tok_s=round(live, 1), vanilla_tok_s=round(van, 1),
                         live_speedup=round(live / van, 3), best_fixed_speedup=round(best / van, 3),
                         simulated_speedup=round(sim, 3), live_mean_len=round(summ["output_tokens"] / summ["requests"]),
                         vanilla_mean_len=round(van_len), **k_usage(d)))
    if not rows:
        raise SystemExit(f"no finished live runs under {args.live}")
    table = pd.DataFrame(rows).sort_values(key + ["policy"])
    os.makedirs(args.out, exist_ok=True)
    table.to_csv(os.path.join(args.out, "live_vs_sim.csv"), index=False)
    print(table.to_string(index=False))
    print(f"\nwrote {os.path.join(args.out, 'live_vs_sim.csv')}")
    print("speedups are over measured vanilla; simulated_speedup is the simulator's equal-work number for the "
          "same policy. Different output lengths (sampling, repetition loops) make measured speedups noisy.")


if __name__ == "__main__":
    main()
