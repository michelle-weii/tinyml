"""Live runs at larger batches (Qwen3-1.7B on the A100-80GB), plus the live ablations still missing at batch 16.

    python jobs/make_bigbatch_jobs.py        # writes jobs/bigbatch/*.sbatch and jobs/bigbatch/submit.sh
    sbatch jobs/bigbatch/debug.sbatch        # ~20 min: new live policies + a batch-64 memory check; prints BIGBATCH DEBUG OK
    bash jobs/bigbatch/submit.sh 1           # tier 1 only (~16 jobs); `submit.sh` alone submits tiers 1-3

Why the A100-80GB: on the A6000 the 1.7B model holds 321K KV tokens, below the ~458K total batch context
where a b = 10% draft step's KV reads match its weight reads (figures/crossover). The A100-80GB holds ~591K,
so a batch of 64 x 8K or 32 x 16K gets past that point; that is where adapting b and coverage should start
to matter (figures/batch_regime). 8B is skipped: its crossover (1.45M tokens) is out of reach on any GPU here.

The policy needs a timing model for this GPU, so submit.sh first runs timing jobs (fixed configs on math
train prompts at batch 16/32/64), refits cost_a100/Qwen3-1.7B.json, and holds every live job until the refit
has finished (afterok). Vanilla and fixed runs start right away.

Settings per batch size (KV must fit: batch x (prompt + max new) <= ~591K tokens):
  bs128: 8 data batches merged, 3K cap -> results_bs128/  (most KV-heavy step that fits; code has 100 prompts -> one batch of 100)
  bs64: 4 data batches merged, outputs capped at 8K -> results_bs64/   (main point)
  bs32: 2 merged, 16K cap (same outputs as every batch-16 run) -> results_bs32/
  bs16: same GPU, 16K cap -> results_bs16_a100/   (the batch-16 reference on this GPU)
Batch-16 ablations on the usual GPUs (A6000 for 1.7B, A100 for 8B; cost_v2/) -> results_live/:
  live no-coverage and the live simple rule. Neither has a live run yet.

Tiers (submit.sh <max tier>):
  1  bs64, math + code: vanilla, CoverSpec v2, no coverage, k only (b 10%), dev-selected fixed, simple rule (seed 0);
     bs128, math + code: vanilla, CoverSpec v2, no coverage, k only (seed 0)
  2  bs64 seeds 1-2 for vanilla / CoverSpec / no coverage / k only, seeds 3-4 for vanilla / CoverSpec / k only; bs64 chat; bs16 A100 reference; 1.7B batch-16 ablations
  3  bs64 SparseSpec default (k8/b5) and fixed k4/b20; bs32; 8B batch-16 ablations
  4  more seeds (runner, 2026-12-02): every math/code comparison above at seeds 0-2 at bs32, bs64, bs128 and bs16 on the
     A100, and the batch-16 live ablations (no coverage, rule, k only, online alpha; both models) at seeds 1-2
"""
import csv
import json
import os
import re

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
ORIGINAL_REPO = "/data/cl/u/mjwei/tinyml"   # where the template jobs were first generated
M = "Qwen3-1.7B"
COST = f"cost_a100/{M}.json"
TIMING_CONFIGS = [(0, 0.0), (4, 0.02), (4, 0.10), (8, 0.02), (8, 0.10)]
# batch size -> (merge, prompts, max new tokens) for the timing runs: the same KV sizes as the live runs
TIMING = {16: (1, 32, 16384), 32: (2, 64, 16384), 64: (4, 128, 8192), 128: (8, 128, 3072)}
# batch size -> (merge, max new tokens, results root) for the evaluation runs
SETTINGS = {128: (8, 3072, "results_bs128"), 64: (4, 8192, "results_bs64"), 32: (2, 16384, "results_bs32"),
            16: (1, 16384, "results_bs16_a100")}
WORKLOADS = ["math", "code", "chat"]
LIVE_COMMON = "--live_k 4 8 --live_v2"


def fixed_label(k, b):
    return "vanilla" if k == 0 else f"fixed_k{k}_b{int(round(b * 100))}"


def header(job_name, gpu_model="Qwen3-8B", time_limit="6:00:00"):
    """#SBATCH header of a test-sweep job (gpu_model picks the GPU: Qwen3-8B -> A100, Qwen3-1.7B -> A6000)."""
    tag = {"Qwen3-8B": "8B", "Qwen3-1.7B": "1p7B"}[gpu_model]
    path = os.path.join(HERE, "test_sweep", f"test_sweep-Qwen3-{tag}-math-test-vanilla-s0.sbatch")
    head = open(path).read().partition("python -m engine.run")[0]
    keep = [l for l in head.splitlines() if not l.startswith("[ -f ") and not l.startswith("# ")]
    text = re.sub(r"--job-name=\S+", f"--job-name={job_name}", "\n".join(keep))
    text = re.sub(r"#SBATCH --time=\S+", f"#SBATCH --time={time_limit}", text)
    return text.replace(ORIGINAL_REPO, REPO) + "\n"   # point the job at this checkout, wherever it is


def engine_cmd(model, workload, split, prompts, flags, out, seed=0, batch=16, merge=1, max_new=16384, max_prompts=0):
    return (f'[ -f "{out}/DONE" ] && echo "already done: {out}" || \\\n'
            f"python -m engine.run {flags} --model {model} --model_id Qwen/{model} --workload {workload} "
            f"--split {split} \\\n    --prompts {prompts} --seed {seed} --batch_size {batch} --merge_batches {merge} "
            f"--max_new_tokens {max_new} --max_prompts {max_prompts} --out {out}\n")


def rule_thresholds():
    """Dev-tuned simple rule per (model, workload) from sim.granularity (figures/granularity/rule_choice.csv)."""
    path = os.path.join(REPO, "figures", "granularity", "rule_choice.csv")
    out = {}
    for r in csv.DictReader(open(path)):
        out[r["model"], r["workload"]] = (int(r["k"]), float(r["b"]), int(r["min_total_context"]))
    return out


def policies(model, workload, cost):
    """name -> (directory label, engine flags, needs the new timing model)."""
    best = json.load(open(os.path.join(REPO, "figures", "sim", "best_fixed.json")))[model][workload]
    k, b, ctx = rule_thresholds()[model, workload]
    live = f"--cost {cost} {LIVE_COMMON}"
    return {
        "vanilla": ("vanilla", "--policy vanilla --k 0 --b 0.0", False),
        "coverspec": ("live_coverspec_k0-4-8_v2", f"--live coverspec {live}", True),
        "no_coverage": ("live_coverspec_k0-4-8_no_coverage_v2",
                        f"--live coverspec {live} --predictor predictors/{model}/no_coverage.npz", True),
        "k_only": ("live_coverspec_k0-4-8_b10_v2", f"--live coverspec {live} --live_b 0.10", True),
        "online_alpha": ("live_online_alpha_k0-4-8_v2", f"--live online_alpha {live}", True),
        "rule": (f"live_rule_k{k}_b{int(round(b * 100))}_ctx{ctx}_v2",
                 f"--live rule --cost {cost} --live_v2 --live_k {k} --live_b {b} --rule_ctx {ctx}", True),
        "fixed_dev": (best["policy"], f"--k {best['k']} --b {best['b']}", False),
        "fixed_k8_b5": ("fixed_k8_b5", "--k 8 --b 0.05", False),
        "fixed_k4_b20": ("fixed_k4_b20", "--k 4 --b 0.20", False),
    }


def plan():
    """(tier, job name, needs refit, out dir, gpu model for the header, command)."""
    jobs = []

    def add(tier, name, model, workload, pol, seed, bs, root, cost, gpu_model):
        label, flags, needs = policies(model, workload, cost)[pol]
        merge, max_new = (SETTINGS[bs][0], SETTINGS[bs][1]) if bs != "bs16" else (1, 16384)
        batch = bs if bs != "bs16" else 16
        out = f"{root}/{model}/{workload}/{label}/seed{seed}/test"
        cmd = engine_cmd(model, workload, "test", f"data/{workload}_test.jsonl", flags, out, seed=seed,
                         batch=batch, merge=merge, max_new=max_new)
        jobs.append((tier, name, needs and cost == COST, out, gpu_model, cmd))

    core = ["vanilla", "coverspec", "no_coverage", "k_only"]
    for wl in ["math", "code"]:
        for pol in core + ["fixed_dev", "rule"]:
            add(1, f"bb64-{wl}-{pol}-s0", M, wl, pol, 0, 64, "results_bs64", COST, "Qwen3-8B")
    for wl in ["math", "code"]:              # bs128 (3K cap): the most KV-heavy step that fits on one GPU
        for pol in core:
            add(1, f"bb128-{wl}-{pol}-s0", M, wl, pol, 0, 128, "results_bs128", COST, "Qwen3-8B")
    for wl in ["math", "code"]:
        for pol in core:
            for s in (1, 2):
                add(2, f"bb64-{wl}-{pol}-s{s}", M, wl, pol, s, 64, "results_bs64", COST, "Qwen3-8B")
    for wl in ["math", "code"]:              # seeds 3-4 for the k+b vs k-only comparison at bs64
        for pol in ["vanilla", "coverspec", "k_only"]:
            for s in (3, 4):
                add(2, f"bb64-{wl}-{pol}-s{s}", M, wl, pol, s, 64, "results_bs64", COST, "Qwen3-8B")
    for pol in core + ["fixed_dev", "rule"]:
        add(2, f"bb64-chat-{pol}-s0", M, "chat", pol, 0, 64, "results_bs64", COST, "Qwen3-8B")
    for wl in ["math", "code"]:
        for pol in ["vanilla", "coverspec", "no_coverage", "k_only"]:
            add(2, f"bb16a100-{wl}-{pol}-s0", M, wl, pol, 0, 16, "results_bs16_a100", COST, "Qwen3-8B")
    for wl in WORKLOADS:                          # batch-16 live ablations, usual GPU and timing model
        for pol in ["no_coverage", "rule"]:
            add(2, f"bb-abl-1p7B-{wl}-{pol}", M, wl, pol, 0, "bs16", "results_live", f"cost_v2/{M}.json",
                "Qwen3-1.7B")
    for wl in WORKLOADS:
        for pol in ["fixed_k8_b5", "fixed_k4_b20"]:
            add(3, f"bb64-{wl}-{pol}-s0", M, wl, pol, 0, 64, "results_bs64", COST, "Qwen3-8B")
        for pol in core + ["fixed_dev", "rule"]:
            add(3, f"bb32-{wl}-{pol}-s0", M, wl, pol, 0, 32, "results_bs32", COST, "Qwen3-8B")
        for pol in ["no_coverage", "rule"]:
            add(3, f"bb-abl-8B-{wl}-{pol}", "Qwen3-8B", wl, pol, 0, "bs16", "results_live",
                "cost_v2/Qwen3-8B.json", "Qwen3-8B")
    # tier 4: more seeds, most useful first
    for s in (1, 2):
        for wl in ["math", "code"]:
            for pol in ["fixed_dev", "rule", "fixed_k8_b5"]:
                add(4, f"bb64-{wl}-{pol}-s{s}", M, wl, pol, s, 64, "results_bs64", COST, "Qwen3-8B")
            for pol in core + ["fixed_dev", "rule"]:
                add(4, f"bb32-{wl}-{pol}-s{s}", M, wl, pol, s, 32, "results_bs32", COST, "Qwen3-8B")
    for s in (0, 1, 2):
        for wl in ["math", "code"]:
            for pol in (core if s else []) + ["fixed_dev", "rule"]:
                add(4, f"bb128-{wl}-{pol}-s{s}", M, wl, pol, s, 128, "results_bs128", COST, "Qwen3-8B")
                add(4, f"bb16a100-{wl}-{pol}-s{s}", M, wl, pol, s, 16, "results_bs16_a100", COST, "Qwen3-8B")
    for s in (1, 2):
        for model, tag in [(M, "1p7B"), ("Qwen3-8B", "8B")]:
            for wl in WORKLOADS:
                for pol in ["no_coverage", "rule", "k_only", "online_alpha"]:
                    add(4, f"bb-abl-{tag}-{wl}-{pol}-s{s}", model, wl, pol, s, "bs16", "results_live",
                        f"cost_v2/{model}.json", model)
    return jobs


def main():
    d = os.path.join(HERE, "bigbatch")
    os.makedirs(d, exist_ok=True)
    # timing runs -> refit
    timing_names = []
    for bs, (merge, prompts, max_new) in TIMING.items():
        name = f"bb-timing-bs{bs}"
        body = header(name, time_limit="4:00:00") + "\n".join(
            engine_cmd(M, "math", f"train_bs{bs}", "data/math_train.jsonl", f"--k {k} --b {b}",
                       f"results_cost_a100/{M}/math/{fixed_label(k, b)}/seed0/train_bs{bs}", batch=bs, merge=merge,
                       max_new=max_new, max_prompts=prompts) for k, b in TIMING_CONFIGS)
        open(os.path.join(d, name + ".sbatch"), "w").write(body)
        timing_names.append((name, f"results_cost_a100/{M}/math/{fixed_label(*TIMING_CONFIGS[-1])}/seed0/train_bs{bs}"))
    splits = " ".join(f"train_bs{bs}" for bs in TIMING)
    refit = header("bb-refit", time_limit="0:30:00") + f"""mkdir -p cost_a100
python -m engine.live_cost --results results_cost_a100 --model {M} --splits {splits} --out {COST}
python - <<'PY'
import json
n = json.load(open("{COST}")); o = json.load(open("cost_v2/{M}.json"))
print("A100 vs A6000 (cost_v2) coefficients [c0 ms, per verify token, per draft token, per request]:")
for k in sorted(n["coefficients"], key=int):
    print("  k", k, "A100", [round(x, 5) for x in n["coefficients"][k]], "A6000", [round(x, 5) for x in o["coefficients"].get(k, [])])
print("fit error", n["fit_error"])
PY
echo REFIT DONE
"""
    open(os.path.join(d, "refit.sbatch"), "w").write(refit)

    submit = ["#!/bin/bash", "# Generated by jobs/make_bigbatch_jobs.py. Usage: bash jobs/bigbatch/submit.sh [max tier 1-4, default 3]",
              "# Safe to rerun: finished runs are skipped, and the timing/refit step is skipped once the cost model exists.",
              'cd "$(dirname "$0")/../.."', "TIER=${1:-3}", 'dep=""',
              f'if [ ! -f {COST} ]; then', "  t=()"]
    for name, last in timing_names:
        submit.append(f'  [ -f "{last}/DONE" ] || t+=($(sbatch --parsable jobs/bigbatch/{name}.sbatch))')
    submit += ['  tdep=""; [ ${#t[@]} -gt 0 ] && tdep="--dependency=afterok:$(IFS=:; echo "${t[*]}")"',
               '  refit=$(sbatch --parsable $tdep jobs/bigbatch/refit.sbatch)',
               '  dep="--dependency=afterok:$refit"', '  echo "timing jobs: ${t[*]}  refit: $refit (live jobs wait for it)"',
               "fi", "n=0",
               'go() { [ "$1" -le "$TIER" ] && [ ! -f "$3/DONE" ] || return 0; '
               'if [ "$2" = 1 ]; then sbatch $dep "$4"; else sbatch "$4"; fi; n=$((n+1)); }']
    counts = {}
    for tier, name, needs, out, gpu_model, cmd in plan():
        open(os.path.join(d, name + ".sbatch"), "w").write(header(name, gpu_model) + cmd)
        submit.append(f'go {tier} {int(needs)} "{out}" jobs/bigbatch/{name}.sbatch')
        counts[tier] = counts.get(tier, 0) + 1
    submit.append('echo "submitted $n evaluation jobs (tiers <= $TIER)"')
    open(os.path.join(d, "submit.sh"), "w").write("\n".join(submit) + "\n")
    os.chmod(os.path.join(d, "submit.sh"), 0o755)

    # debug (A100): the two new live variants on 4 prompts, then one batch of 64 x 8K code prompts (memory check)
    dbg = header("bb-debug", time_limit="1:00:00")
    for pol in ("rule", "no_coverage"):
        label, flags, _ = policies(M, "math", f"cost_v2/{M}.json")[pol]
        dbg += engine_cmd(M, "math", "test", "data/math_test.jsonl", flags,
                          f"results_bigbatch_debug/{M}/math/{label}/seed0/test", max_new=512, max_prompts=4)
    dbg += engine_cmd(M, "code", "test", "data/code_test.jsonl", "--k 4 --b 0.10",
                      f"results_bigbatch_debug/{M}/code/fixed_k4_b10/seed0/test", batch=64, merge=4, max_new=8192,
                      max_prompts=64)
    dbg += engine_cmd(M, "math", "test", "data/math_test.jsonl", "--k 4 --b 0.10",
                      f"results_bigbatch_debug/{M}/math/fixed_k4_b10/seed0/test", batch=128, merge=8, max_new=3072,
                      max_prompts=128)
    dbg += ("(cd analysis && python watch_logs.py --results ../results_bigbatch_debug --out "
            "../results_bigbatch_debug/processed --once) || true\n"
            "[ $(ls results_bigbatch_debug/*/*/*/seed0/test/DONE | wc -l) -eq 4 ] && echo BIGBATCH DEBUG OK\n")
    open(os.path.join(d, "debug.sbatch"), "w").write(dbg)
    print(f"jobs/bigbatch/: {len(TIMING)} timing + refit, evaluation jobs per tier {dict(sorted(counts.items()))}; "
          "run debug.sbatch first")


if __name__ == "__main__":
    main()
