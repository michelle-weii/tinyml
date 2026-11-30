"""Log checker + label extractor; runs by itself on every new log.

    python watch_logs.py --results results --out processed          # watch forever
    python watch_logs.py --results results --out processed --once   # process and exit

A run directory (results/<model>/<workload>/<policy>/seed<s>/<split>/) is
processed once its DONE file exists (or its log has not changed for
--stable-secs, if the engine never writes DONE), and again whenever the log
changes. Outputs:

    processed/reports/<key>.json     PASS/FAIL per check, summary numbers
    processed/labels/<key>.parquet   training rows for Person 4 (k>0 runs only)
    processed/STATUS.md              one line per run; post it in the team chat

Label rows: the run's position rows plus
    model, workload, policy, seed, split,
    coverage      coverage at this cycle's own budget b
    log_context   log of context length
    alpha_online  decayed acceptance of earlier cycles of this request (causal)
    has_hidden    whether hidden.npz has this (request, cycle) (every 4th cycle)
Labels are written even for FAIL runs (the report says why); Person 4 filters.
"""
import argparse, json, os, time
import numpy as np
import pandas as pd

from common import (POSITION_COLUMNS, COV_COL, K_GRID, B_GRID, MAX_NEW_TOKENS, HS_EVERY,
                    read_meta, read_positions, run_dirs, run_key, to_cycles)

DECAY = 0.9         # same lambda as the online-alpha policy
PRIOR = (4.0, 1.0)  # alpha starts at 0.8


# ------------------------------------------------------------------ checks
def check(pos, meta, run_dir):
    res = {}

    def add(name, ok, detail=""):
        res[name] = {"ok": bool(ok), "detail": str(detail)[:300]}

    missing = [c for c in POSITION_COLUMNS if c not in pos.columns]
    add("columns_present", not missing, missing)
    if missing or pos.empty:
        add("nonempty", not pos.empty)
        return res, None
    add("no_nulls", not pos[["request_id", "cycle", "k", "position", "accepted", "context_len",
                             "cycle_time_ms", "emitted"]].isna().any().any())
    add("meta_complete", all(k in meta for k in ("model", "gpu", "workload", "policy",
                                                  "seed", "split", "batch_size")))

    ks = set(pos["k"].unique())
    add("k_in_grid", ks <= {0, *K_GRID}, sorted(ks))
    spec = pos[pos["k"] > 0]
    bad_b = set(spec["b"].round(4)) - {round(b, 4) for b in B_GRID}
    add("b_in_grid", not bad_b, sorted(bad_b)[:5])
    k0 = pos[pos["k"] == 0]
    add("k0_rows_wellformed", ((k0["b"] == 0) & (k0["position"] == 0) & (k0["accepted"] == -1)).all())

    # Within a (request, cycle): positions 1..m, all accepted except possibly the last.
    g = spec.sort_values("position").groupby(["request_id", "cycle"])
    shape = g.agg(m=("position", "size"), first=("position", "min"), last=("position", "max"),
                  k=("k", "first"), n_acc=("accepted", "sum"),
                  last_acc=("accepted", "last"), emitted=("emitted", "first"),
                  is_last=("is_last", "first"),
                  amin=("accepted", "min"), amax=("accepted", "max"))
    contiguous = (shape["first"] == 1) & (shape["last"] == shape["m"]) & (shape["m"] <= shape["k"])
    add("positions_contiguous", contiguous.all(), shape.index[~contiguous][:3].tolist())
    pattern = (shape["amin"] >= 0) & (shape["amax"] <= 1) & (shape["n_acc"] >= shape["m"] - 1) & \
        ((shape["last_acc"] == 0) | (shape["m"] == shape["k"]))
    add("accept_pattern", pattern.all(),
        "rows after a rejection, or stopped early without a rejection: "
        + str(shape.index[~pattern][:3].tolist()))
    exp = shape["n_acc"] + 1
    emit_ok = (shape["emitted"] == exp) | (shape["is_last"] & (shape["emitted"] >= 1)
                                           & (shape["emitted"] <= exp))
    add("emitted_matches", emit_ok.all(), shape.index[~emit_ok][:3].tolist())

    cov = spec[["cov_2", "cov_5", "cov_10"]]
    add("coverage_in_0_1", ((cov >= 0) & (cov <= 1)).all().all())
    viol = ~((cov["cov_2"] <= cov["cov_5"] + 1e-4) & (cov["cov_5"] <= cov["cov_10"] + 1e-4))
    add("coverage_monotone_in_b", not viol.any(), f"{viol.mean():.4%} of rows violate c2<=c5<=c10")

    cyc = to_cycles(pos)
    add("cycle_time_positive", (cyc["cycle_time_ms"] > 0).all())
    add("tokens_read_positive", (cyc["tokens_read"] > 0).all())
    c = cyc.sort_values(["request_id", "cycle"]).reset_index(drop=True)
    first = c["request_id"] != c["request_id"].shift()
    nxt_same = ~first.shift(-1, fill_value=True)          # next row is same request
    seq = []
    bad_cycle = c["cycle"] != c.groupby("request_id").cumcount()
    if bad_cycle.any():
        seq.append((c.loc[bad_cycle, "request_id"].iloc[0], "cycles not 0..n-1"))
    grow = (c["context_len"] + c["emitted"]).shift()
    bad_ctx = ~first & (c["context_len"] != grow)
    if bad_ctx.any():
        seq.append((c.loc[bad_ctx, "request_id"].iloc[0], "context_len does not grow by emitted"))
    bad_last = (c["is_last"] & nxt_same) | (~c["is_last"] & ~nxt_same)
    if bad_last.any():
        seq.append((c.loc[bad_last, "request_id"].iloc[0], "is_last missing or not on the final cycle"))
    tot = c.groupby("request_id")["emitted"].sum()
    if (tot > MAX_NEW_TOKENS).any():
        seq.append((tot.index[tot > MAX_NEW_TOKENS][0], "more tokens than the cap"))
    add("per_request_sequences", not seq, seq[:3])

    lock = cyc.groupby(["batch_id", "cycle"]).agg(
        nk=("k", "nunique"), nt=("cycle_time_ms", "nunique"), nr=("tokens_read", "nunique"),
        nb=("batch_size", "first"), n=("request_id", "size"))
    add("batch_lockstep", ((lock["nk"] == 1) & (lock["nt"] == 1) & (lock["nr"] == 1)).all(),
        "batch-mates must share k, cycle time and tokens_read at each cycle")
    add("batch_size_matches", (lock["nb"] == lock["n"]).all(),
        "batch_size should equal the number of requests still running")
    add("batch_size_le_meta", (cyc["batch_size"] <= meta.get("batch_size", 10**9)).all())

    hs_path = os.path.join(run_dir, "hidden.npz")
    hs_keys = None
    if os.path.exists(hs_path):
        z = np.load(hs_path)
        hs_keys = set(zip(z["request_id"].tolist(), z["cycle"].tolist()))
        want = set(map(tuple, cyc.loc[cyc["cycle"] % HS_EVERY == 0, ["request_id", "cycle"]]
                       .itertuples(index=False, name=None)))
        miss = len(want - hs_keys) / max(len(want), 1)
        add("hidden_every_4th_cycle", miss == 0, f"{miss:.1%} of expected cycles missing; d={z['h'].shape[1]}")
    else:
        add("hidden_every_4th_cycle", False, "hidden.npz not found")
    return res, hs_keys


def summarize(pos):
    cyc = to_cycles(pos)
    spec = pos[pos["k"] > 0]
    batch_time = cyc.groupby(["batch_id", "cycle"])["cycle_time_ms"].first().sum() / 1000
    per_req = cyc.groupby("request_id")["emitted"].sum()
    return dict(
        requests=int(per_req.size), cycles=int(len(cyc)), tokens=int(per_req.sum()),
        mean_output_len=float(per_req.mean()),
        capped_requests=int((per_req >= MAX_NEW_TOKENS).sum()),
        tok_per_s=float(per_req.sum() / batch_time) if batch_time > 0 else None,
        cond_accept_rate=float(spec["accepted"].mean()) if len(spec) else None,
        mean_accepted_per_cycle=float(cyc.loc[cyc["k"] > 0, "n_accepted"].mean()) if len(spec) else None,
    )


# ------------------------------------------------------------------ labels
def online_alpha(cyc):
    """Decayed acceptance from *earlier* cycles of the same request."""
    c = cyc.sort_values(["request_id", "cycle"])
    acc, k, rid = c["n_accepted"].to_numpy(float), c["k"].to_numpy(), c["request_id"].to_numpy()
    out = np.empty(len(c))
    A, R = PRIOR
    for i in range(len(c)):
        if i == 0 or rid[i] != rid[i - 1]:
            A, R = PRIOR
        out[i] = A / (A + R)
        if k[i] > 0:
            A = DECAY * A + acc[i]
            R = DECAY * R + (1.0 if acc[i] < k[i] else 0.0)
    return c.assign(alpha_online=out)[["request_id", "cycle", "alpha_online"]]


def extract_labels(pos, meta, hs_keys):
    spec = pos[pos["k"] > 0]
    if spec.empty:
        return pd.DataFrame()
    lab = spec.merge(online_alpha(to_cycles(pos)), on=["request_id", "cycle"], how="left")
    br = lab["b"].round(2)
    lab["coverage"] = np.select([br == b for b in COV_COL], [lab[c] for c in COV_COL.values()], np.nan)
    lab["log_context"] = np.log(lab["context_len"])
    lab["has_hidden"] = [(r, c) in hs_keys for r, c in zip(lab["request_id"], lab["cycle"])] \
        if hs_keys is not None else False
    for key in ("model", "workload", "policy", "seed", "split"):
        lab[key] = meta[key]
    return lab


# ------------------------------------------------------------------ driver
def fingerprint(d):
    for name in ("positions.parquet", "positions.jsonl"):
        p = os.path.join(d, name)
        if os.path.exists(p):
            st = os.stat(p)
            return f"{st.st_size}:{int(st.st_mtime)}", st.st_mtime
    return None, None


def ready(d, stable_secs):
    fp, mtime = fingerprint(d)
    if fp and (os.path.exists(os.path.join(d, "DONE")) or time.time() - mtime > stable_secs):
        return fp
    return None


def process(d, out):
    meta = read_meta(d)
    key = run_key(meta)
    pos = read_positions(d)
    checks, hs_keys = check(pos, meta, d)
    ok = all(c["ok"] for c in checks.values())
    report = dict(key=key, dir=d, status="PASS" if ok else "FAIL", meta=meta, checks=checks,
                  summary=summarize(pos) if "columns_present" in checks and checks["columns_present"]["ok"] else {},
                  processed_at=time.strftime("%Y-%m-%d %H:%M:%S"))
    if checks.get("columns_present", {}).get("ok"):
        lab = extract_labels(pos, meta, hs_keys)
        if not lab.empty:
            lab.to_parquet(os.path.join(out, "labels", f"{key}.parquet"), index=False)
            report["label_rows"] = int(len(lab))
    json.dump(report, open(os.path.join(out, "reports", f"{key}.json"), "w"), indent=2)
    return report


def write_status(out):
    lines = ["| run | status | failed checks | tok/s | accept | mean len |",
             "|---|---|---|---|---|---|"]
    for f in sorted(os.listdir(os.path.join(out, "reports"))):
        r = json.load(open(os.path.join(out, "reports", f)))
        s = r.get("summary", {})
        failed = ", ".join(k for k, v in r["checks"].items() if not v["ok"]) or "-"
        acc = s.get("cond_accept_rate")
        lines.append(f"| {r['key']} | {r['status']} | {failed} | {s.get('tok_per_s') or 0:.0f} | "
                     f"{'-' if acc is None else f'{acc:.3f}'} | {s.get('mean_output_len', 0):.0f} |")
    open(os.path.join(out, "STATUS.md"), "w").write("\n".join(lines) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    ap.add_argument("--out", default="processed")
    ap.add_argument("--once", action="store_true")
    ap.add_argument("--poll-secs", type=int, default=60)
    ap.add_argument("--stable-secs", type=int, default=300)
    args = ap.parse_args()
    for sub in ("reports", "labels"):
        os.makedirs(os.path.join(args.out, sub), exist_ok=True)
    state_path = os.path.join(args.out, "state.json")
    state = json.load(open(state_path)) if os.path.exists(state_path) else {}
    while True:
        changed = False
        for d in run_dirs(args.results):
            fp = ready(d, args.stable_secs)
            if fp is None or state.get(d) == fp:
                continue
            try:
                r = process(d, args.out)
                print(f"{r['status']}  {r['key']}  ({r.get('label_rows', 0):,} label rows)", flush=True)
                for k, v in r["checks"].items():
                    if not v["ok"]:
                        print(f"      x {k}: {v['detail']}", flush=True)
            except Exception as e:      # a broken log must never stop the watcher
                print(f"ERROR {d}: {e!r}", flush=True)
            state[d] = fp
            changed = True
        if changed:
            json.dump(state, open(state_path, "w"), indent=2)
            write_status(args.out)
        if args.once:
            break
        time.sleep(args.poll_secs)


if __name__ == "__main__":
    main()
