"""Check that the two Qwen3-1.7B pipelines never mix GPUs: every run's GPU, predictor and timing model.

    python analysis/check_gpu_separation.py      # exits 1 if anything is mixed

A100 pipeline:  a100/results*           gpu A100, predictor a100/predictors/, timing cost_a100/
A6000 pipeline: results, results_live, results_control, results_grid (repo root, Qwen3-1.7B)
                                        gpu A6000, predictor predictors/, timing cost/ or cost_v2/
Qwen3-8B runs only on the A100 and is checked for that.
"""
import collections
import glob
import json
import os
import sys

os.chdir(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
ROOT = ["results", "results_live", "results_control", "results_grid"]
PIPES = {"1.7B A100": (glob.glob("a100/results*"), "Qwen3-1.7B", "A100-80GB", ("a100/predictors/",), ("cost_a100/",)),
         "1.7B A6000": (ROOT, "Qwen3-1.7B", "A6000", ("predictors/",), ("cost/", "cost_v2/")),
         "8B A100": (ROOT, "Qwen3-8B", "A100-80GB", ("predictors/",), ("cost/", "cost_v2/"))}
bad = []
for name, (roots, model, gpu, preds, costs) in PIPES.items():
    n = collections.Counter()
    for root in roots:
        for f in glob.glob(f"{root}/{model}/*/*/seed*/*/run_meta.json"):
            d = os.path.dirname(f)
            if not os.path.exists(d + "/DONE"):
                continue
            s = {**json.load(open(d + "/summary.json")), **json.load(open(f))}
            n[root] += 1
            if s["gpu"] != gpu:
                bad.append(f"{name}: {d} ran on {s['gpu']}")
            if s.get("predictor") and not s["predictor"].startswith(preds):
                bad.append(f"{name}: {d} used predictor {s['predictor']}")
            if s.get("cost_model") and not s["cost_model"].startswith(costs):
                bad.append(f"{name}: {d} used timings {s['cost_model']}")
    print(f"{name}: {sum(n.values())} finished runs {dict(n)}")
print("\n".join(bad) if bad else "OK: no run mixes GPUs")
sys.exit(bool(bad))
