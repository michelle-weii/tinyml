"""Slurm scripts for the smoke test, logging runs and test sweeps (jobs 1, 3, 4, 6, 7).

    python make_jobs.py --kind smoke      --a100 slurm_a100.tmpl --a6000 slurm_a6000.tmpl
    python make_jobs.py --kind logging    --a100 slurm_a100.tmpl --a6000 slurm_a6000.tmpl
    python make_jobs.py --kind test_sweep --a100 slurm_a100.tmpl --a6000 slurm_a6000.tmpl
    # A100s are 40GB?  add  --batch-8b 8

Person 2 owns the two templates: a full sbatch script each (A100 and A6000),
with any of these placeholders:
    {job_name} {hours} {model} {model_id} {gpu} {workload} {split} {prompts}
    {policy} {k} {b} {seed} {batch_size} {max_new_tokens} {max_prompts} {out}
The template must run the engine with --out {out} and resume if restarted.

Writes, per kind:
    jobs/<kind>/<job_name>.sbatch  one script per job; exits at once if {out}/DONE exists
    jobs/<kind>/submit.sh          the runner runs this; skips finished jobs, slowest first
    jobs/<kind>/jobs.csv           job list with estimated hours (for the plan's job table)

Model -> GPU (fixed by the plan): Qwen3-8B on A100-80GB, Qwen3-1.7B on A6000.
"""
import argparse, csv, glob, json, os

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

from common import CONFIGS, MAX_NEW_TOKENS, cfg_policy, run_dir

MODELS = {"Qwen3-8B": dict(gpu="a100", model_id="Qwen/Qwen3-8B"),
          "Qwen3-1.7B": dict(gpu="a6000", model_id="Qwen/Qwen3-1.7B")}
# Rough decode rates (tokens/s at batch 16) from the plan; rescale after day 1.
TOK_S = {"vanilla": 700, "spec": 1100}
MEAN_LEN = {"math": 10000, "code": 8000, "chat": 500}
MARGIN = 1.5


def files_for(kind, data):
    names = {f: os.path.basename(f)[:-6] for f in sorted(glob.glob(os.path.join(data, "*.jsonl")))}
    if kind == "smoke":
        return [f for f, n in names.items() if n == "math_dev"]
    if kind == "logging":
        return [f for f, n in names.items() if n.endswith(("_train", "_dev"))]
    return [f for f, n in names.items() if "_test" in n]


def n_prompts(path):
    with open(path) as f:
        return sum(1 for _ in f)


def guard(script, out):
    """Insert an early exit after the #SBATCH header if the run already finished."""
    lines = script.splitlines()
    i = max((j for j, l in enumerate(lines) if l.startswith("#SBATCH")), default=0) + 1
    lines.insert(i, f'[ -f "{out}/DONE" ] && {{ echo "already done: {out}"; exit 0; }}')
    return "\n".join(lines) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kind", choices=("smoke", "logging", "test_sweep"), required=True)
    ap.add_argument("--a100", required=True, help="Person 2's A100 sbatch template")
    ap.add_argument("--a6000", required=True, help="Person 2's A6000 sbatch template")
    ap.add_argument("--models", nargs="+", default=list(MODELS))
    ap.add_argument("--data", default="data")
    ap.add_argument("--results", default="results")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--batch-8b", type=int, default=16, help="use 8 on 40GB A100s")
    ap.add_argument("--out", default="jobs")
    args = ap.parse_args()

    templates = {"a100": open(args.a100).read(), "a6000": open(args.a6000).read()}
    files = files_for(args.kind, args.data)
    if not files:
        raise SystemExit(f"no data files for {args.kind} in {args.data}")
    smoke = args.kind == "smoke"
    if smoke and args.results == "results":
        # smoke runs math/dev with 5 prompts; in results/ its DONE files would make the real
        # math/dev logging jobs skip themselves
        args.results = "results_smoke"
    configs = [c for c in CONFIGS if args.kind == "test_sweep" or c[0] > 0]

    jobs = []
    for model in args.models:
        m = MODELS[model]
        bs = args.batch_8b if model == "Qwen3-8B" else 16
        for f in files:
            wl, split = os.path.basename(f)[:-6].split("_", 1)
            n = 5 if smoke else n_prompts(f)
            for seed in args.seeds:
                for k, b in configs:
                    policy = cfg_policy(k, b)
                    out = run_dir(args.results, model, wl, policy, seed, split)
                    cap = 2048 if smoke else MAX_NEW_TOKENS
                    tokens = n * min(MEAN_LEN[wl], cap)
                    est = MARGIN * tokens / TOK_S["vanilla" if k == 0 else "spec"] / 3600
                    name = f"{args.kind}-{model}-{wl}-{split}-{policy}-s{seed}".replace(".", "p")
                    fields = dict(job_name=name, hours=max(1, int(2 * est + 1)), model=model,
                                  model_id=m["model_id"], gpu=m["gpu"], workload=wl, split=split,
                                  prompts=f, policy=policy, k=k, b=b, seed=seed, batch_size=bs,
                                  max_new_tokens=cap, max_prompts=n if smoke else 0, out=out)
                    try:
                        script = templates[m["gpu"]].format(**fields).replace(
                            "/data/cl/u/mjwei/tinyml", REPO_ROOT)   # run in this checkout
                    except KeyError as e:
                        raise SystemExit(f"{m['gpu']} template uses unknown placeholder {e}")
                    jobs.append(dict(fields, est_hours=round(est, 2), script=guard(script, out)))
    jobs.sort(key=lambda j: -j["est_hours"])

    d = os.path.join(args.out, args.kind)
    os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, "submit.sh"), "w") as sub:
        sub.write("#!/bin/bash\n# Generated by make_jobs.py; safe to rerun (finished jobs are skipped).\n")
        for j in jobs:
            path = os.path.join(d, j["job_name"] + ".sbatch")
            open(path, "w").write(j["script"])
            sub.write(f'[ -f "{j["out"]}/DONE" ] || sbatch "{path}"\n')
    os.chmod(os.path.join(d, "submit.sh"), 0o755)
    with open(os.path.join(d, "jobs.csv"), "w", newline="") as fcsv:
        w = csv.DictWriter(fcsv, ["job_name", "model", "gpu", "workload", "split", "policy",
                                  "seed", "batch_size", "est_hours", "out"], extrasaction="ignore")
        w.writeheader()
        w.writerows(jobs)
    by_gpu = {}
    for j in jobs:
        by_gpu[j["gpu"]] = by_gpu.get(j["gpu"], 0) + j["est_hours"]
    print(f"{len(jobs)} {args.kind} jobs -> {d}/ ; estimated GPU-hours: "
          + ", ".join(f"{g} {h:.1f}" for g, h in by_gpu.items()))


if __name__ == "__main__":
    main()
