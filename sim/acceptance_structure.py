"""Exp. 6: why do per-cycle decisions add little? How acceptance varies across and within requests. (CPU)

    python -m sim.acceptance_structure --results results --out figures/acceptance_structure

For every fixed speculative run, per-cycle acceptance a = accepted / k (each request's final cycle is
dropped: it is cut short by EOS or the cap). Reported per model, workload and config:
  variance shares   between workloads / between requests (within a workload) / within a request.
                    If most variance is between requests, a choice made once per request (or from the
                    prompt) captures most of what a per-cycle choice could.
  autocorrelation   of within-request deviations (a minus the request's mean) at lags 1..64 cycles: how
                    long an easy or hard stretch lasts.
  run lengths       mean length of consecutive full-acceptance cycles, observed vs the same cycles
                    shuffled within each request (ratio > 1 = stretches are real).
  R^2               of a_t predicted by: the request's mean (hindsight, = between-request share), the
                    decayed online alpha (the simulator's ALPHA_DECAY / ALPHA_PRIOR), the previous cycle.
Outputs: acceptance_structure.csv, acceptance_autocorr.csv, fig_acceptance_variance.png/pdf,
fig_acceptance_autocorr.png/pdf (for --figure-config, default SparseSpec's k8/b5).
"""
import argparse
import os
from collections import defaultdict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from analysis.common import read_meta, read_positions, run_dirs, to_cycles  # noqa: E402
from .policies import ALPHA_DECAY, ALPHA_PRIOR  # noqa: E402
from .regime import parallel_map  # noqa: E402

MAX_LAG = 64
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 150})


def online_alpha(n_accepted: np.ndarray, k: int) -> np.ndarray:
    """The decayed acceptance estimate available before each cycle (same update as the simulator)."""
    out = np.empty(len(n_accepted))
    acc, rej = ALPHA_PRIOR
    for t, n in enumerate(n_accepted):
        out[t] = acc / (acc + rej)
        acc = ALPHA_DECAY * acc + n
        rej = ALPHA_DECAY * rej + (1.0 if n < k else 0.0)
    return out


def run_lengths(flags: np.ndarray) -> list:
    """Lengths of consecutive True runs."""
    if not len(flags):
        return []
    padded = np.r_[False, flags, False].astype(int)
    edges = np.flatnonzero(np.diff(padded))
    return list(edges[1::2] - edges[::2])


def analyse_run(directory):
    meta = read_meta(directory)
    cycles = to_cycles(read_positions(directory))
    cycles = cycles[(cycles.k > 0) & (~cycles.is_last.astype(bool))].sort_values(["request_id", "cycle"])
    if cycles.empty:
        return None
    k = int(cycles.k.iloc[0])
    rng = np.random.default_rng(0)
    requests, lag_num, lag_den = [], np.zeros(MAX_LAG + 1), np.zeros(MAX_LAG + 1)
    runs_obs, runs_shuf = [], []
    pred_alpha, pred_prev, actual_prev, actual = [], [], [], []
    for _, rows in cycles.groupby("request_id", sort=False):
        n = rows.n_accepted.to_numpy(float)
        a = n / k
        m = a.mean()
        requests.append((len(a), m, float(((a - m) ** 2).sum())))
        d = a - m
        for lag in range(0, min(MAX_LAG, len(d) - 1) + 1):
            lag_num[lag] += float((d[:len(d) - lag] * d[lag:]).sum())
            lag_den[lag] += float((d[:len(d) - lag] ** 2).sum()) if lag else float((d ** 2).sum())
        full = n >= k
        runs_obs += run_lengths(full)
        runs_shuf += run_lengths(rng.permutation(full))
        pred_alpha.append(online_alpha(n, k))
        actual.append(a)
        if len(a) > 1:
            pred_prev.append(a[:-1])
            actual_prev.append(a[1:])
    actual = np.concatenate(actual)
    r2 = lambda x, y: float(np.corrcoef(x, y)[0, 1] ** 2) if len(x) > 2 and np.std(x) > 0 and np.std(y) > 0 else np.nan
    return dict(model=meta["model"], workload=meta["workload"], split=meta["split"], k=k, b=round(float(cycles.b.iloc[0]), 2),
                requests=requests, lag_num=lag_num, lag_den=lag_den, runs_obs=runs_obs, runs_shuf=runs_shuf,
                r2_alpha=r2(np.concatenate(pred_alpha), actual),
                r2_prev=r2(np.concatenate(pred_prev), np.concatenate(actual_prev)) if pred_prev else np.nan,
                cycles=len(actual))


def decompose(groups):
    """groups: {workload: [(n, mean, within_ss), ...]} -> (total var, between-workload, between-request, within)."""
    all_req = [(w, n, m, ss) for w, reqs in groups.items() for n, m, ss in reqs]
    N = sum(n for _, n, _, _ in all_req)
    grand = sum(n * m for _, n, m, _ in all_req) / N
    wl_mean = {w: sum(n * m for n, m, _ in reqs) / sum(n for n, _, _ in reqs) for w, reqs in groups.items()}
    between_wl = sum(n * (wl_mean[w] - grand) ** 2 for w, n, _, _ in all_req) / N
    between_req = sum(n * (m - wl_mean[w]) ** 2 for w, n, m, _ in all_req) / N
    within = sum(ss for _, _, _, ss in all_req) / N
    return between_wl + between_req + within, between_wl, between_req, within


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", default="results")
    ap.add_argument("--split", nargs="+", default=["test", "test_unseen"])
    ap.add_argument("--figure-config", type=float, nargs=2, default=[8, 0.05], metavar=("K", "B"))
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    ap.add_argument("--out", default="figures/acceptance_structure")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    dirs = [d for d in run_dirs(args.results) if os.path.exists(os.path.join(d, "DONE"))
            and read_meta(d)["split"] in args.split and not read_meta(d)["policy"].startswith(("vanilla", "live"))]
    runs = [r for r in parallel_map(analyse_run, dirs, args.workers) if r is not None]
    pooled = defaultdict(list)
    for r in runs:
        pooled[r["model"], r["k"], r["b"]].append(r)

    rows, lags = [], []
    for (model, k, b), entries in sorted(pooled.items()):
        by_wl = defaultdict(list)
        for r in entries:
            by_wl[r["workload"]].append(r)
        groups = {w: [q for r in rs for q in r["requests"]] for w, rs in by_wl.items()}
        total, b_wl, b_req, within = decompose(groups)
        rows.append(dict(model=model, workload="all", k=k, b=b, cycles=sum(r["cycles"] for r in entries),
                         between_workload_share=b_wl / total, between_request_share=b_req / total,
                         within_request_share=within / total))
        for w, rs in sorted(by_wl.items()):
            t, _, br, wi = decompose({w: groups[w]})
            num = sum(r["lag_num"] for r in rs)
            den = sum(r["lag_den"] for r in rs)
            ac = num / np.where(den > 0, den, np.nan)
            obs = [x for r in rs for x in r["runs_obs"]]
            shuf = [x for r in rs for x in r["runs_shuf"]]
            weights = [r["cycles"] for r in rs]
            rows.append(dict(model=model, workload=w, k=k, b=b, cycles=sum(weights),
                             mean_acceptance=sum(n * m for n, m, _ in groups[w]) / sum(n for n, _, _ in groups[w]),
                             between_workload_share=0.0, between_request_share=br / t, within_request_share=wi / t,
                             autocorr_lag1=ac[1], autocorr_lag8=ac[min(8, MAX_LAG)], autocorr_lag32=ac[min(32, MAX_LAG)],
                             full_run_mean_observed=float(np.mean(obs)) if obs else np.nan,
                             full_run_mean_shuffled=float(np.mean(shuf)) if shuf else np.nan,
                             r2_request_mean=br / t,
                             r2_online_alpha=float(np.average([r["r2_alpha"] for r in rs], weights=weights)),
                             r2_previous_cycle=float(np.nanmean([r["r2_prev"] for r in rs]))))
            lags += [dict(model=model, workload=w, k=k, b=b, lag=lag, autocorr=float(ac[lag]))
                     for lag in range(1, MAX_LAG + 1)]
    table = pd.DataFrame(rows)
    table["full_run_ratio"] = table["full_run_mean_observed"] / table["full_run_mean_shuffled"]
    table.to_csv(os.path.join(args.out, "acceptance_structure.csv"), index=False)
    lags = pd.DataFrame(lags)
    lags.to_csv(os.path.join(args.out, "acceptance_autocorr.csv"), index=False)

    fk, fb = int(args.figure_config[0]), round(args.figure_config[1], 2)
    sel = table[(table.k == fk) & (table.b == fb)]
    if sel.empty:
        print(f"no runs at k={fk}, b={fb}: figures skipped")
    else:
        models = sorted(sel.model.unique())
        fig, axes = plt.subplots(1, len(models), figsize=(4.4 * len(models), 2.6), squeeze=False, sharex=True)
        parts = [("between_workload_share", "#f2a600", "between workloads"),
                 ("between_request_share", "#257de0", "between requests"),
                 ("within_request_share", "#f47230", "within a request")]
        for ax, model in zip(axes[0], models):
            m = sel[sel.model == model].set_index("workload")
            order = [w for w in sorted(m.index) if w != "all"] + ["all"]
            m = m.reindex(order)
            left = np.zeros(len(m))
            for col, color, label in parts:
                vals = m[col].fillna(0).to_numpy()
                ax.barh(range(len(m)), vals, left=left, color=color, height=0.6, label=label,
                        edgecolor="white", linewidth=2)
                left += vals
            ax.set_yticks(range(len(m)))
            ax.set_yticklabels(["all workloads" if w == "all" else w for w in m.index])
            ax.set_xlim(0, 1)
            ax.set_xlabel("share of per-cycle acceptance variance")
            ax.set_title(f"{model} (k={fk}, b={int(fb * 100)}%)", fontsize=9, loc="left")
        axes[0][-1].legend(frameon=False, fontsize=7, loc="center left", bbox_to_anchor=(1.0, 0.5))
        fig.tight_layout()
        for ext in ("png", "pdf"):
            fig.savefig(os.path.join(args.out, f"fig_acceptance_variance.{ext}"), bbox_inches="tight")
        plt.close(fig)

        lsel = lags[(lags.k == fk) & (lags.b == fb)]
        colors = {"math": "#257de0", "code": "#f47230", "chat": "#00b894"}
        fig, axes = plt.subplots(1, len(models), figsize=(4.4 * len(models), 2.8), squeeze=False, sharey=True)
        for ax, model in zip(axes[0], models):
            for w, part in lsel[lsel.model == model].groupby("workload"):
                ax.plot(part.lag, part.autocorr, color=colors.get(w, "#6a4ce2"), linewidth=2, label=w)
            ax.axhline(0, color="#999999", linewidth=1)
            ax.set_xscale("log", base=2)
            ax.set_xlabel("lag (cycles)")
            ax.set_title(f"{model} (k={fk}, b={int(fb * 100)}%)", fontsize=9, loc="left")
            ax.grid(axis="y", color="#e5e5e5", linewidth=0.8)
        axes[0][0].set_ylabel("autocorrelation of acceptance\n(minus the request's mean)")
        axes[0][-1].legend(frameon=False, fontsize=7, loc="center left", bbox_to_anchor=(1.0, 0.5))
        fig.tight_layout()
        for ext in ("png", "pdf"):
            fig.savefig(os.path.join(args.out, f"fig_acceptance_autocorr.{ext}"), bbox_inches="tight")
        plt.close(fig)
    cols = ["model", "workload", "between_workload_share", "between_request_share", "within_request_share",
            "autocorr_lag1", "autocorr_lag8", "full_run_ratio", "r2_online_alpha", "r2_previous_cycle"]
    print(sel[[c for c in cols if c in sel]].round(3).to_string(index=False))
    print(f"wrote {args.out}/")


if __name__ == "__main__":
    main()
