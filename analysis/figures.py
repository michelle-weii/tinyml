"""Paper figures from logs and extracted labels.

    python figures.py --results results --processed processed --data data --out figures

  fig_coverage_vs_acceptance.pdf  conditional acceptance vs coverage, per budget
                                  (from labels; does coverage predict acceptance?)
  fig_acceptance_by_position.pdf  P(accept position j | positions < j accepted),
                                  per budget (does acceptance decay along a draft?)
  fig_speedup_by_context.pdf      throughput speedup over vanilla vs context length,
                                  per policy (where do the gains come from?)
  fig_seen_vs_unseen.pdf          speedup over vanilla on seen vs unseen prompts,
                                  per policy (does memorization inflate speedups?)
Each figure also writes a CSV of the plotted numbers next to it, so numbers in the
text can be copied from the CSVs.

Which runs feed which figure
  * The first two use label files from every run with k>0 (logging runs).
    Pass --label-split train to restrict them to one split.
  * The last two use test runs (split starts with "test"), comparing each policy
    with vanilla on the same prompts. Throughput per bin = tokens emitted /
    batch-cycle time, so the speedup is the per-bin ratio to vanilla.

Error bars: 95% intervals from a bootstrap over prompts (cycles from the same
prompt are correlated, so resampling cycles would overstate precision).
"""
import argparse, glob, os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from common import load_runs, load_prompts, context_bin, CTX_LABELS

BUDGET_NAMES = {0.02: "b = 2%", 0.05: "b = 5%", 0.10: "b = 10%"}
COLORS = {0.02: "#4C78A8", 0.05: "#F58518", 0.10: "#54A24B"}
RNG = np.random.default_rng(0)

plt.rcParams.update({"font.size": 10, "axes.spines.top": False,
                     "axes.spines.right": False, "figure.dpi": 150})


def boot_ratio(df, num, den, by="prompt_id", n=300):
    """Bootstrap CI over prompts for sum(num)/sum(den)."""
    g = df.groupby(by, observed=True)[[num, den]].sum()
    if len(g) < 2:
        v = g[num].sum() / g[den].sum()
        return v, v, v
    a, b = g[num].to_numpy(), g[den].to_numpy()
    idx = RNG.integers(0, len(g), (n, len(g)))
    s = a[idx].sum(1) / b[idx].sum(1)
    return a.sum() / b.sum(), *np.percentile(s, [2.5, 97.5])


def load_labels(processed, split):
    files = glob.glob(os.path.join(processed, "labels", "*.parquet"))
    if not files:
        raise SystemExit("no label files: run watch_logs.py first")
    cols = ["model", "split", "request_id", "b", "position", "accepted", "coverage"]
    parts = []
    for f in files:
        p = pd.read_parquet(f, columns=cols)
        if split:
            p = p[p["split"] == split]
        p["position"] = p["position"].astype("int8")
        p["accepted"] = p["accepted"].astype("int8")
        p["coverage"] = p["coverage"].astype("float32")
        parts.append(p)
    lab = pd.concat(parts, ignore_index=True)
    for c in ("model", "split", "request_id"):
        lab[c] = lab[c].astype("category")
    lab["b"] = lab["b"].round(2)
    lab["label"] = lab["accepted"].astype(int)
    lab["prompt_id"] = lab["request_id"]
    lab["one"] = 1
    return lab


def fig_coverage(lab, out, tag):
    fig, ax = plt.subplots(figsize=(4.2, 3.2))
    rows = []
    edges = np.quantile(lab["coverage"], np.linspace(0, 1, 13))
    edges = np.unique(edges)
    lab = lab.assign(cbin=pd.cut(lab["coverage"], edges, include_lowest=True))
    for b, g in lab.groupby("b"):
        for cb, h in g.groupby("cbin", observed=True):
            if len(h) < 50:
                continue
            m, lo, hi = boot_ratio(h, "label", "one")
            rows.append(dict(b=b, coverage_mid=h["coverage"].median(), accept=m,
                             lo=lo, hi=hi, n=len(h)))
    df = pd.DataFrame(rows)
    for b, g in df.groupby("b"):
        ax.errorbar(g["coverage_mid"], g["accept"], yerr=[g["accept"] - g["lo"], g["hi"] - g["accept"]],
                    marker="o", ms=3, lw=1.5, capsize=2, color=COLORS.get(b), label=BUDGET_NAMES.get(b, b))
    ax.set_xlabel("attention coverage $c_b$")
    ax.set_ylabel("conditional acceptance rate")
    ax.legend(frameon=False)
    ax.set_title(f"Coverage vs. acceptance ({tag})", fontsize=10)
    fig.tight_layout()
    fig.savefig(os.path.join(out, f"fig_coverage_vs_acceptance_{tag}.pdf"))
    df.to_csv(os.path.join(out, f"fig_coverage_vs_acceptance_{tag}.csv"), index=False)
    # one number for the text: rank correlation at the cycle level
    samp = lab[["coverage", "label"]].sample(min(len(lab), 500_000), random_state=0)
    rho = samp.corr(method="spearman").iloc[0, 1]
    return f"[{tag}] coverage-acceptance Spearman rho = {rho:.3f} (n = {len(lab):,} positions)"


def fig_position(lab, out, tag):
    fig, ax = plt.subplots(figsize=(4.2, 3.2))
    rows = []
    for b, g in lab.groupby("b"):
        for j, h in g.groupby("position"):
            if len(h) < 50:
                continue
            m, lo, hi = boot_ratio(h, "label", "one")
            rows.append(dict(b=b, position=j, accept=m, lo=lo, hi=hi, n=len(h)))
    df = pd.DataFrame(rows)
    for b, g in df.groupby("b"):
        ax.plot(g["position"], g["accept"], marker="o", ms=3, lw=1.5,
                color=COLORS.get(b), label=BUDGET_NAMES.get(b, b))
        ax.fill_between(g["position"], g["lo"], g["hi"], color=COLORS.get(b), alpha=0.15, lw=0)
    ax.set_xlabel("draft position $j$")
    ax.set_ylabel("P(accept $j$ | earlier accepted)")
    ax.set_xticks([1, 4, 8, 12, 16])
    ax.legend(frameon=False)
    ax.set_title(f"Acceptance by draft position ({tag})", fontsize=10)
    fig.tight_layout()
    fig.savefig(os.path.join(out, f"fig_acceptance_by_position_{tag}.pdf"))
    df.to_csv(os.path.join(out, f"fig_acceptance_by_position_{tag}.csv"), index=False)
    return f"acceptance by position written ({tag})"


def per_bin_throughput(cyc):
    """Tokens and time per (policy, prompt, context bin). Time = batch-cycle time."""
    cyc = cyc.assign(cbin=context_bin(cyc["context_len"]), prompt_id=cyc["request_id"])
    return (cyc.groupby(["policy", "workload", "split", "prompt_id", "cbin"], observed=True)
               .agg(tokens=("emitted", "sum"), ms=("cycle_time_ms", "sum")).reset_index())


def speedup_table(tp, keys):
    van = tp[tp["policy"] == "vanilla"]
    rows = []
    for key, g in tp[tp["policy"] != "vanilla"].groupby(["policy"] + keys, observed=True):
        key = key if isinstance(key, tuple) else (key,)
        sel = van
        for k, v in zip(keys, key[1:]):
            sel = sel[sel[k] == v]
        common = set(g["prompt_id"]) & set(sel["prompt_id"])
        if len(common) < 2:
            continue
        a = g[g["prompt_id"].isin(common)].groupby("prompt_id")[["tokens", "ms"]].sum()
        v = sel[sel["prompt_id"].isin(common)].groupby("prompt_id")[["tokens", "ms"]].sum()
        # speedup = (tok/ms policy) / (tok/ms vanilla), bootstrap over prompts
        ids = a.index.to_numpy()
        def stat(ix):
            return (a.loc[ix, "tokens"].sum() / a.loc[ix, "ms"].sum()) / \
                   (v.loc[ix, "tokens"].sum() / v.loc[ix, "ms"].sum())
        est = stat(ids)
        bs = [stat(ids[RNG.integers(0, len(ids), len(ids))]) for _ in range(200)]
        rows.append(dict(zip(["policy"] + keys, key), speedup=est,
                         lo=np.percentile(bs, 2.5), hi=np.percentile(bs, 97.5), n_prompts=len(ids)))
    return pd.DataFrame(rows)


def fig_context(tp, out, tag):
    df = speedup_table(tp, ["cbin"])
    order = {l: i for i, l in enumerate(CTX_LABELS)}
    df["x"] = df["cbin"].map(order)
    fig, ax = plt.subplots(figsize=(4.6, 3.2))
    for pol, g in df.groupby("policy"):
        g = g.sort_values("x")
        ax.plot(g["x"], g["speedup"], marker="o", ms=3, lw=1.5, label=pol)
        ax.fill_between(g["x"], g["lo"], g["hi"], alpha=0.12, lw=0)
    ax.axhline(1, color="grey", lw=0.8, ls="--")
    ax.set_xticks(range(len(CTX_LABELS)))
    ax.set_xticklabels(CTX_LABELS)
    ax.set_xlabel("context length (tokens)")
    ax.set_ylabel("speedup over vanilla")
    ax.legend(frameon=False, fontsize=7, ncol=2)
    ax.set_title(f"Speedup by context length ({tag})", fontsize=10)
    fig.tight_layout()
    fig.savefig(os.path.join(out, f"fig_speedup_by_context_{tag}.pdf"))
    df.drop(columns=["x"]).to_csv(os.path.join(out, f"fig_speedup_by_context_{tag}.csv"), index=False)
    return f"speedup by context written ({tag})"


def fig_seen(tp, prompts, out, tag):
    tp = tp.merge(prompts[["prompt_id", "seen"]], on="prompt_id", how="left")
    if tp["seen"].isna().any():
        print(f"warning: {tp['seen'].isna().mean():.0%} of rows have no seen flag; dropped")
        tp = tp.dropna(subset=["seen"])
    df = speedup_table(tp, ["workload", "seen"])
    fig, ax = plt.subplots(figsize=(5.0, 3.2))
    pols = sorted(df["policy"].unique())
    groups = [(w, s) for w in sorted(df["workload"].unique()) for s in (True, False)
              if ((df["workload"] == w) & (df["seen"] == s)).any()]
    width = 0.8 / max(len(pols), 1)
    for i, pol in enumerate(pols):
        g = df[df["policy"] == pol].set_index(["workload", "seen"])
        ys = [g.loc[gr, "speedup"] if gr in g.index else np.nan for gr in groups]
        lo = [g.loc[gr, "speedup"] - g.loc[gr, "lo"] if gr in g.index else 0 for gr in groups]
        hi = [g.loc[gr, "hi"] - g.loc[gr, "speedup"] if gr in g.index else 0 for gr in groups]
        ax.bar(np.arange(len(groups)) + i * width, ys, width, yerr=[lo, hi], capsize=2, label=pol)
    ax.set_xticks(np.arange(len(groups)) + width * (len(pols) - 1) / 2)
    ax.set_xticklabels([f"{w}\n{'seen' if s else 'unseen'}" for w, s in groups], fontsize=8)
    ax.axhline(1, color="grey", lw=0.8, ls="--")
    ax.set_ylabel("speedup over vanilla")
    ax.legend(frameon=False, fontsize=7, ncol=2)
    ax.set_title(f"Possibly-seen vs. unseen prompts ({tag})", fontsize=10)
    fig.tight_layout()
    fig.savefig(os.path.join(out, f"fig_seen_vs_unseen_{tag}.pdf"))
    df.to_csv(os.path.join(out, f"fig_seen_vs_unseen_{tag}.csv"), index=False)
    return f"seen vs unseen written ({tag})"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    ap.add_argument("--processed", default="processed")
    ap.add_argument("--data", default="data")
    ap.add_argument("--out", default="figures")
    ap.add_argument("--label-split", default=None, help="e.g. train")
    ap.add_argument("--policies", nargs="*", default=None,
                    help="policies to show in the speedup figures, e.g. fixed_k8_b5 coverspec")
    ap.add_argument("--only", nargs="*", default=None,
                    help="subset of: coverage position context seen")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    want = set(args.only or ["coverage", "position", "context", "seen"])
    notes = []
    if want & {"coverage", "position"}:
        lab = load_labels(args.processed, args.label_split)
        for model, g in lab.groupby("model"):
            if "coverage" in want:
                notes.append(fig_coverage(g, args.out, model))
            if "position" in want:
                notes.append(fig_position(g, args.out, model))
    if want & {"context", "seen"}:
        cyc = load_runs(args.results, level="cycles")
        cyc = cyc[cyc["split"].str.startswith("test")]
        if args.policies:
            cyc = cyc[cyc["policy"].isin(set(args.policies) | {"vanilla"})]
        prompts = load_prompts(args.data) if "seen" in want else None
        for model, g in cyc.groupby("model"):
            if "vanilla" not in set(g["policy"]):
                notes.append(f"[{model}] skipped context/seen figures: no vanilla test runs")
                continue
            tp = per_bin_throughput(g)
            if "context" in want:
                notes.append(fig_context(tp, args.out, model))
            if "seen" in want:
                notes.append(fig_seen(tp, prompts, args.out, model))
    for n in notes:
        print(n)


if __name__ == "__main__":
    main()
