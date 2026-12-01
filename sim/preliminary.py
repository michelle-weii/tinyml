"""Preliminary answers from what is already on disk (figures/sim/summary.csv and results/*/summary.json).

    python -m sim.preliminary --out figures/preliminary

No per-cycle logs needed. Covers the parts of the regime experiments that the simulator summary already
determines: exp. 1 at the global / per-workload / per-cycle levels, exp. 4 inside the 2-10% grid, where
CoverSpec's gain over the best static setting comes from, the bytes-only crossover of exp. 2, and how many
requests hit the 16K cap. The full versions (per batch / per request levels, wider grid, larger batches,
acceptance structure) need the logs: jobs/regime/README.md.
"""
import argparse
import glob
import json
import os

import numpy as np
import pandas as pd

from .regime import kv_bytes_per_token, kv_capacity_tokens, weight_bytes, MODEL_SPECS

DEPLOYABLE = ["coverspec", "ablate_no_coverage", "ablate_prompt_only", "ablate_draft_only", "online_alpha",
              "ablate_no_k0", "best_fixed", "fixed_k8_b5"]


def gm(x):
    return float(np.exp(np.log(np.asarray(list(x), float)).mean()))


def headroom(sim):
    rows = []
    for model, g in sim.groupby("model"):
        sp = g.pivot(index="policy", columns="workload", values="speedup")
        fixed = sp.loc[[p for p in sp.index if p.startswith("fixed_") or p == "vanilla"]]
        oracle = gm(sp.loc["oracle"])

        def add(level, knobs, value, choice):
            rows.append(dict(model=model, level=level, knobs=knobs, geomean_speedup=value, choice=choice,
                             share_of_oracle_gain=(value - 1) / (oracle - 1)))

        knob_sets = {"k+b": list(fixed.index),
                     "k only (b=10%)": [p for p in fixed.index if p == "vanilla" or p.endswith("_b10")]}
        for knobs, options in knob_sets.items():
            sub = fixed.loc[options]
            best = sub.apply(gm, axis=1).idxmax()
            add("one setting for all", knobs, gm(sub.loc[best]), best)
            add("per workload", knobs, gm(sub.max()), "; ".join(f"{w}: {sub[w].idxmax()}" for w in sub.columns))
        # b only: k pinned to each workload's best speculative k
        spec = fixed.drop(index="vanilla")
        k_of = {w: spec[w].idxmax().split("_")[1] for w in spec.columns}
        per_w = {w: spec.loc[[p for p in spec.index if p.split("_")[1] == k_of[w]], w] for w in spec.columns}
        budgets = sorted({p.split("_")[2] for p in spec.index})
        glob_b = max(budgets, key=lambda b: gm(per_w[w][f"fixed_{k_of[w]}_{b}"] for w in spec.columns))
        add("one setting for all", f"b only (k per workload: {k_of})",
            gm(per_w[w][f"fixed_{k_of[w]}_{glob_b}"] for w in spec.columns), glob_b)
        add("per workload", "b only", gm(per_w[w].max() for w in spec.columns),
            "; ".join(f"{w}: {per_w[w].idxmax()}" for w in spec.columns))
        add("per cycle (oracle)", "k+b", oracle, "")
        for p in DEPLOYABLE:
            if p in sp.index:
                add("deployable", p, gm(sp.loc[p]), "")
    return pd.DataFrame(rows)


def budgets(summary):
    rows = []
    for (model, workload, source), g in summary[summary.policy.str.startswith("fixed_")].groupby(
            ["model", "workload", "source"]):
        if source not in ("simulated", "measured"):
            continue
        g = g.assign(k=g.policy.str.split("_").str[1], b=g.policy.str.split("_").str[2])
        for k, part in g.groupby("k"):
            s = part.set_index("b")
            rows.append(dict(model=model, workload=workload, source=source, k=k,
                             b2=s.speedup.get("b2"), b5=s.speedup.get("b5"), b10=s.speedup.get("b10"),
                             best=s.speedup.idxmax(), b10_ci=f"[{s.speedup_lo.get('b10'):.2f}, {s.speedup_hi.get('b10'):.2f}]"))
    return pd.DataFrame(rows)


def adaptive_gain(sim):
    rows = []
    for (model, workload), g in sim.groupby(["model", "workload"]):
        s = g.set_index("policy").speedup
        static = s[[p for p in s.index if p.startswith("fixed_") or p == "vanilla"]].max()
        rows.append(dict(model=model, workload=workload, best_static_hindsight=static,
                         adaptive_without_k0=s.get("ablate_no_k0"), coverspec=s.get("coverspec"),
                         oracle=s.get("oracle")))
    return pd.DataFrame(rows)


def crossover():
    rows = []
    for model in MODEL_SPECS:
        n = weight_bytes(model) / kv_bytes_per_token(model)
        cap = kv_capacity_tokens(model)
        row = dict(model=model, gpu=MODEL_SPECS[model]["gpu"], weight_gb=weight_bytes(model) / 1e9,
                   kv_kb_per_token=kv_bytes_per_token(model) / 1024, draft_kv_tokens_equal_to_weights=n,
                   kv_capacity_tokens=cap, batch16_x_16k_tokens=16 * 16384)
        for b in (0.02, 0.05, 0.10, 0.20, 0.30):
            row[f"crossover_total_context_b{int(b * 100)}"] = n / b
            row[f"max_kv_share_full_memory_b{int(b * 100)}"] = b * cap / (b * cap + n)
        rows.append(row)
    return pd.DataFrame(rows)


def capped(results):
    rows = []
    for f in glob.glob(os.path.join(results, "*", "*", "*", "*", "*", "summary.json")):
        meta = json.load(open(os.path.join(os.path.dirname(f), "run_meta.json")))
        j = json.load(open(f))
        if "per_batch" not in j or not meta["split"].startswith("test"):
            continue
        rows.append(dict(model=meta["model"], workload=meta["workload"],
                         capped=sum(b.get("capped", 0) for b in j["per_batch"]),
                         requests=sum(b["requests"] for b in j["per_batch"])))
    d = pd.DataFrame(rows).groupby(["model", "workload"])[["capped", "requests"]].sum().reset_index()
    d["capped_share"] = d.capped / d.requests
    return d


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--summary", default="figures/sim/summary.csv")
    ap.add_argument("--results", default="results")
    ap.add_argument("--out", default="figures/preliminary")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    summary = pd.read_csv(args.summary)
    sim = summary[summary.source == "simulated"]
    for name, table in [("headroom", headroom(sim)), ("budgets", budgets(summary)),
                        ("adaptive_gain", adaptive_gain(sim)), ("crossover_bytes", crossover()),
                        ("capped", capped(args.results))]:
        table.to_csv(os.path.join(args.out, f"{name}.csv"), index=False)
        print(f"\n{name}\n" + table.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
