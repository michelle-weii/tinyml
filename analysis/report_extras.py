"""Result tables for the two report experiments in jobs/make_report_jobs.py (CPU, reads only summary.json files).

    python analysis/report_extras.py       # -> figures/report_extras/rule_transfer.md, costsq.md

Speedup = decode tokens/s over vanilla at the same seed on the same GPU and batch size (as in
analysis/a100_batch_sizes.py); mean and range over seeds 0-2. Missing runs are left blank.

rule_transfer.md   the simple rule with its own GPU's threshold vs the other GPU's, next to CoverSpec
costsq.md          CoverSpec with the linear A100 timing model vs with the batch-squared term, per batch size
"""
import json
import os

import numpy as np

M = "Qwen3-1.7B"
OUT = "figures/report_extras"
SEEDS = (0, 1, 2)
V2 = "live_coverspec_k0-4-8_v2"


def tps(d):
    f = f"{d}/summary.json"
    return json.load(open(f))["tok_per_s_cycles"] if os.path.exists(f) else np.nan


def speedup(run_root, van_root, wl, label):
    r = [tps(f"{run_root}/{M}/{wl}/{label}/seed{s}/test") / tps(f"{van_root}/{M}/{wl}/vanilla/seed{s}/test")
         for s in SEEDS]
    r = [x for x in r if np.isfinite(x)]
    return f"{np.mean(r):.2f}x ({min(r):.2f}-{max(r):.2f}, {len(r)} seeds)" if r else ""


def rule(ctx):
    return "vanilla" if ctx is None else f"live_rule_k4_b10_ctx{ctx}_v2"


os.makedirs(OUT, exist_ok=True)
# (GPU, run root, vanilla root, {workload: (own dev-tuned threshold, the other GPU's)})
GPUS = [("A6000", "results_live", "results", {"math": (32768, 32768), "code": (32768, 65536), "chat": (16384, None)}),
        ("A100", "a100/results_live", "a100/results", {"math": (32768, 32768), "code": (65536, 32768), "chat": (None, 16384)})]
lines = ["| GPU | workload | rule, own threshold | rule, other GPU's threshold | CoverSpec |", "|---|---|---|---|---|"]
for gpu, root, van, wls in GPUS:
    for wl, (own, other) in wls.items():
        cell = lambda ctx: ("never: " if ctx is None else f"{ctx // 1024}K: ") + speedup(
            van if ctx is None else root, van, wl, rule(ctx))
        lines.append(f"| {gpu} | {wl} | {cell(own)} | {'same' if own == other else cell(other)} | "
                     f"{speedup(root, van, wl, V2)} |")
lines += ["", "Batch 16, Qwen3-1.7B. Speedup in decode tokens/s over vanilla at the same seed; mean (range)."]
open(f"{OUT}/rule_transfer.md", "w").write("\n".join(lines) + "\n")
print("\n".join(lines), "\n")

lines = ["| batch | workload | CoverSpec, linear timing model | CoverSpec, + batch-squared term |", "|---|---|---|---|"]
for bs in (16, 64, 128):
    root, van = (f"a100/results_bs{bs}",) * 2 if bs > 16 else ("a100/results_live", "a100/results")
    for wl in ("math", "code"):
        lines.append(f"| {bs} | {wl} | {speedup(root, van, wl, V2)} | {speedup(root, van, wl, V2 + '_costsq')} |")
lines += ["", "A100, Qwen3-1.7B, same predictor and settings; only the timing model differs. Speedup over vanilla at the "
          "same seed and batch size; mean (range)."]
open(f"{OUT}/costsq.md", "w").write("\n".join(lines) + "\n")
print("\n".join(lines))
