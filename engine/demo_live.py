"""Demo: what a live adaptive run did, cycle by cycle (for the poster and the demo criterion).

    python -m engine.demo_live results_live/Qwen3-1.7B/math/live_coverspec/seed0/test --out figures/live

Picks the batch with the most k switches (or --batch) and plots, against the cycle number:
  1. k chosen for the batch (0 = speculation off),
  2. tokens emitted per request that cycle (batch mean; 1 when speculation is off),
  3. coverage at each request's chosen budget (batch mean, speculative cycles only).
Three panels with a shared x axis (no dual axes). Also prints how often each k and b was picked.
Writes fig_demo_<run>.png/pdf and the plotted numbers as demo_<run>.csv.
"""
import argparse
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 150})
COV = {0.02: "cov_2", 0.05: "cov_5", 0.10: "cov_10"}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run", help="a live run directory (results_live/<model>/<workload>/<policy>/seed<s>/<split>)")
    ap.add_argument("--batch", type=int, default=None)
    ap.add_argument("--out", default="figures/live")
    args = ap.parse_args()

    pos = pd.read_parquet(os.path.join(args.run, "positions.parquet"))
    cyc = pos.drop_duplicates(["request_id", "cycle"]).copy()
    spec = pos[pos.k > 0].copy()
    spec["b"] = spec["b"].round(2)
    print("k chosen (share of cycles):", cyc.drop_duplicates(["batch_id", "cycle"])["k"].value_counts(normalize=True)
          .sort_index().round(3).to_dict())
    if len(spec):
        print("b chosen (share of speculative request-cycles):",
              spec.drop_duplicates(["request_id", "cycle"])["b"].value_counts(normalize=True).sort_index().round(3).to_dict())

    per_batch = cyc.drop_duplicates(["batch_id", "cycle"]).sort_values(["batch_id", "cycle"])
    switches = per_batch.groupby("batch_id")["k"].apply(lambda k: int((k.diff().fillna(0) != 0).sum()))
    batch = args.batch if args.batch is not None else int(switches.idxmax())
    c = cyc[cyc.batch_id == batch].copy()
    c["b"] = c["b"].round(2)
    c["cov_at_b"] = [getattr(r, COV[r.b]) if r.k > 0 and r.b in COV else np.nan for r in c.itertuples()]
    t = c.groupby("cycle").agg(k=("k", "first"), emitted=("emitted", "mean"), coverage=("cov_at_b", "mean"),
                               requests=("request_id", "size"), context=("context_len", "mean")).reset_index()
    parts = os.path.normpath(args.run).split(os.sep)[-5:]
    name = "_".join(parts)
    os.makedirs(args.out, exist_ok=True)
    t.to_csv(os.path.join(args.out, f"demo_{name}.csv"), index=False)

    fig, axes = plt.subplots(3, 1, figsize=(7.2, 5.4), sharex=True, gridspec_kw=dict(height_ratios=[1.1, 1, 1]))
    axes[0].step(t.cycle, t.k, where="post", color="#257de0", linewidth=2)
    axes[0].set_yticks(sorted(set(t.k) | {0}))
    axes[0].set_ylabel("k chosen")
    axes[0].set_title(f"{' / '.join(parts)} · batch {batch} · {switches.get(batch, 0)} switches of k",
                      fontsize=9, loc="left")
    axes[1].plot(t.cycle, t.emitted, color="#f47230", linewidth=1.5)
    axes[1].set_ylabel("tokens / request\nper cycle")
    axes[1].axhline(1, color="#999999", linewidth=1, linestyle="--")
    axes[2].plot(t.cycle, t.coverage, color="#00b894", linewidth=1.5)
    axes[2].set_ylabel("coverage at\nchosen b")
    axes[2].set_xlabel("cycle (whole batch, lockstep)")
    for ax in axes:
        ax.grid(axis="y", color="#e5e5e5", linewidth=0.8)
        off = t.k == 0
        for start, end in _runs(t.cycle[off].to_numpy()):
            ax.axvspan(start, end + 1, color="#efefef", zorder=0, linewidth=0)
    from matplotlib.patches import Patch
    axes[0].legend(handles=[Patch(color="#efefef", label="speculation off (k = 0)")], frameon=False, fontsize=7,
                   loc="upper right", bbox_to_anchor=(1.0, 1.0))
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(args.out, f"fig_demo_{name}.{ext}"))
    plt.close(fig)
    print(f"batch {batch}: {len(t)} cycles, {switches.get(batch, 0)} switches -> {args.out}/fig_demo_{name}.png")


def _runs(cycles):
    """Contiguous runs of cycle numbers -> [(start, end), ...]."""
    if len(cycles) == 0:
        return []
    breaks = np.where(np.diff(cycles) != 1)[0]
    starts = np.r_[cycles[0], cycles[breaks + 1]]
    ends = np.r_[cycles[breaks], cycles[-1]]
    return list(zip(starts, ends))


if __name__ == "__main__":
    main()
