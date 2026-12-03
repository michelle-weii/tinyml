"""A complete, separate A100 pipeline for Qwen3-1.7B: its own training logs, predictor, timing model, baselines and runs.

    python jobs/make_a100_jobs.py <stage>     # writes jobs/a100/*.sbatch and submit_<stage>.sh (finished runs skipped)
    setsid nohup bash jobs/a100_redo.sh &     # runs every stage in order

Everything is written to a100/ (same layout as the repo root). The A6000 pipeline stays in the repo root: results*/,
predictors/Qwen3-1.7B, cost*/Qwen3-1.7B.json. No step reads the other GPU's data; analysis/check_gpu_separation.py checks.

Stage train:     the 9-config grid on the train and dev prompts -> a100/predictors/Qwen3-1.7B (predictor.sbatch)
Stage eval:      runs without a predictor: test and AIME 2026 grids, vanilla, budget grid, online alpha
Stage predictor: live CoverSpec, k only and no coverage with the A100 predictor, batch 16-128, seeds 0-2
Stage baselines: the dev-chosen fixed config and the dev-tuned rule, chosen from A100 runs (choose.sbatch), batch 16-128
Stage a6000:     b only (seeds 0-2) and the few live AIME 2026 runs the A6000 pipeline is missing, so both pipelines have the same batch-16 set

Finished A100 runs that use no predictor are hard-linked from results_bs*/ instead of rerun. Earlier A100 runs that used the
A6000-trained predictor stay out of a100/ (cross_gpu/, results_bs*/). Qwen3-8B runs only on the A100 (too big for the A6000).
"""
import csv
import glob
import json
import os
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from make_bigbatch_jobs import COST, HERE, LIVE_COMMON, M, REPO, SETTINGS, engine_cmd, fixed_label, header, policies  # noqa: E402

OUT = "a100"
EVAL = [("math", "test"), ("code", "test"), ("chat", "test"), ("math", "test_unseen")]
GRID = [(k, b) for k in (4, 8, 16) for b in (0.02, 0.05, 0.10)]
WIDE = [(k, b) for k in (4, 8) for b in (0.01, 0.20, 0.30)]
PRED = f"{OUT}/predictors/{M}"
BIG = {32: "results_bs32", 64: "results_bs64", 128: "results_bs128"}
V2 = "live_coverspec_k0-4-8"


def predictor_policies(cost=COST, pred=PRED):
    base = f"--live coverspec --cost {cost} {LIVE_COMMON}"
    return {f"{V2}_v2": f"{base} --predictor {pred}/full.npz",
            f"{V2}_b10_v2": f"{base} --live_b 0.10 --predictor {pred}/full.npz",
            f"{V2}_no_coverage_v2": f"{base} --predictor {pred}/no_coverage.npz"}


def b_only(k, cost=COST, pred=PRED):
    """Speculation always on with k fixed at the dev-chosen value; only b adapts (compare with the dev-chosen fixed config)."""
    return (f"live_coverspec_k{k}_v2",
            f"--live coverspec --cost {cost} --live_k {k} --no_k0 --live_v2 --predictor {pred}/full.npz")


ONLINE = ("live_online_alpha_k0-4-8_v2", f"--live online_alpha --cost {COST} {LIVE_COMMON}")


def fixed_flags(k, b):
    return f"--k {k} --b {b}"


def big_seeds(bs, wl):
    return () if wl == "chat" and bs == 128 else (0, 1, 2)


def stage_train():
    for split in ("train", "dev"):
        for wl in ("math", "code", "chat"):
            for k, b in GRID:
                yield 16, "results", wl, split, fixed_label(k, b), 0, fixed_flags(k, b)


def stage_eval():
    for s in (0, 1, 2):
        for wl, sp in EVAL:
            yield 16, "results", wl, sp, "vanilla", s, fixed_flags(0, 0.0)
            yield 16, "results_live", wl, sp, ONLINE[0], s, ONLINE[1]
    for bs, root in BIG.items():
        for wl in ("math", "code", "chat"):
            for s in big_seeds(bs, wl):
                yield bs, root, wl, "test", "vanilla", s, fixed_flags(0, 0.0)
    for wl, sp in EVAL:
        for k, b in GRID:
            yield 16, "results", wl, sp, fixed_label(k, b), 0, fixed_flags(k, b)
    for wl in ("math", "code", "chat"):
        for k, b in WIDE:
            yield 16, "results_grid", wl, "test", fixed_label(k, b), 0, fixed_flags(k, b)


def stage_predictor():
    for s in (0, 1, 2):
        for label, flags in predictor_policies().items():
            for wl, sp in EVAL:
                yield 16, "results_live", wl, sp, label, s, flags
            for bs, root in BIG.items():
                for wl in ("math", "code", "chat"):
                    if s in big_seeds(bs, wl):
                        yield bs, root, wl, "test", label, s, flags


def stage_a6000():
    """Into the repo root's results_live/, with the A6000 timing model, predictor and rule."""
    cost = f"cost_v2/{M}.json"
    runs = dict(predictor_policies(cost, f"predictors/{M}"))
    runs[ONLINE[0]] = f"--live online_alpha --cost {cost} {LIVE_COMMON}"
    label, flags, _ = policies(M, "math", cost)["rule"]
    runs[label] = flags
    best = json.load(open("figures/sim/best_fixed.json"))[M]
    for s in (0, 1, 2):
        for label, flags in runs.items():
            yield 16, "results_live", "math", "test_unseen", label, s, flags
        for wl, sp in EVAL:
            label, flags = b_only(best[wl]["k"], cost, f"predictors/{M}")
            yield 16, "results_live", wl, sp, label, s, flags


def choices():
    """Per workload: the dev-selected fixed config and the dev-tuned rule, both from A100 runs (choose.sbatch)."""
    best = json.load(open(os.path.join(REPO, OUT, "best_fixed.json")))[M]
    rules = {r["workload"]: r for r in csv.DictReader(open(os.path.join(REPO, OUT, "figures/granularity/rule_choice.csv")))
             if r["model"] == M}
    out = {}
    for wl in ("math", "code", "chat"):
        k, b = best[wl]["k"], best[wl]["b"]
        r = rules[wl]
        rk, rb, ctx = int(r["k"]), float(r["b"]), int(r["min_total_context"])
        rule = (f"live_rule_k{rk}_b{int(round(rb * 100))}_ctx{ctx}_v2",
                f"--live rule --cost {COST} --live_v2 --live_k {rk} --live_b {rb} --rule_ctx {ctx}")
        if rk == 0:
            rule = None                  # "never speculate" is vanilla, which stage eval already ran
        out[wl] = [(fixed_label(k, b), fixed_flags(k, b)), rule]
    return out


def stage_baselines():
    ch = choices()
    best = json.load(open(f"{OUT}/best_fixed.json"))[M]
    for s in (0, 1, 2):
        for wl, sp in EVAL:
            label, flags = b_only(best[wl]["k"])
            yield 16, "results_live", wl, sp, label, s, flags
            (fl, ff), rule = ch[wl]
            yield 16, "results_control", wl, sp, fl, s, ff
            if rule:
                yield 16, "results_live", wl, sp, rule[0], s, rule[1]
        for bs, root in BIG.items():
            for wl in ("math", "code", "chat"):
                if s in big_seeds(bs, wl):
                    for label, flags in filter(None, ch[wl]):
                        yield bs, root, wl, "test", label, s, flags


def link_existing():
    """Hard-link finished A100 runs that use no predictor into a100/ (and the test grid's seed-0 runs into the controls)."""
    def link(src, dst):
        if os.path.exists(f"{src}/DONE") and not os.path.exists(dst):
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            subprocess.run(["cp", "-al", src, dst], check=True)
            return 1
        return 0
    n = 0
    for bs, root in [(16, "results_bs16_a100"), *BIG.items()]:
        for src in sorted(glob.glob(f"{root}/{M}/*/*/seed*/test")):
            _, _, wl, label, seed, sp = src.split("/")
            if label.startswith("live_coverspec"):
                continue                 # used the A6000-trained predictor
            if bs > 16:
                roots = [root]
            elif label.startswith("live_"):
                roots = ["results_live"]
            elif label == "vanilla":
                roots = ["results"]
            else:
                roots = ["results_control"] + (["results"] if seed == "seed0" else [])
            n += sum(link(src, f"{OUT}/{r}/{M}/{wl}/{label}/{seed}/{sp}") for r in roots)
    for wl, sp in EVAL:
        for k, b in GRID:
            tail = f"{M}/{wl}/{fixed_label(k, b)}/seed0/{sp}"
            n += link(f"{OUT}/results/{tail}", f"{OUT}/results_control/{tail}")
    print(f"linked {n} existing runs")


STAGES = dict(train=stage_train, eval=stage_eval, predictor=stage_predictor, baselines=stage_baselines, a6000=stage_a6000)


def main():
    stage = sys.argv[1]
    os.chdir(REPO)
    a6000 = stage == "a6000"
    if not a6000:
        link_existing()
    d = os.path.join(HERE, "a100")
    jobs = []
    for bs, root, wl, sp, label, seed, flags in STAGES[stage]():
        merge, max_new = SETTINGS[bs][:2]
        out = f"{'' if a6000 else OUT + '/'}{root}/{M}/{wl}/{label}/seed{seed}/{sp}"
        if os.path.exists(f"{out}/DONE"):
            continue
        cmd = engine_cmd(M, wl, sp, f"data/{wl}_{sp}.jsonl", flags, out, seed=seed, batch=bs, merge=merge, max_new=max_new)
        if root in ("results", "results_grid", "results_control"):   # read by the trainer and simulator: keep 256-d hidden states
            cmd += f"if [ -f {out}/hidden.npz ]; then python -m predictor.reduce_hidden {out}/hidden.npz; fi\n"
        jobs.append((f"{'a6000' if a6000 else 'a100'}-{root.replace('results', 'r')}-{wl}-{sp}-{label}-s{seed}", out, cmd))
    lines = ["#!/bin/bash", "# Generated by jobs/make_a100_jobs.py. Finished and already queued runs are skipped.",
             'cd "$(dirname "$0")/../.."', "n=0", "q=$(squeue -h -u \"$USER\" -o %j) || exit 1",
             'go() { [ -f "$1/DONE" ] && return 0; grep -qxF -- "$2" <<< "$q" && return 0; '
             'sbatch ${NICE:+--nice=$NICE} "jobs/a100/$2.sbatch"; n=$((n+1)); }']
    for name, out, cmd in jobs:
        text = header(name, M if a6000 else "Qwen3-8B") + cmd
        assert f"gpu:{'a6000' if a6000 else 'a100'}:1" in text, name
        if not a6000:
            assert "a6000" not in text and " predictors/" not in text and "cost_v2" not in text and " cost/" not in text, name
        open(os.path.join(d, name + ".sbatch"), "w").write(text)
        lines.append(f'go "{out}" {name}')
    lines.append('echo "submitted $n jobs"')
    open(os.path.join(d, f"submit_{stage}.sh"), "w").write("\n".join(lines) + "\n")
    print(f"stage {stage}: {len(jobs)} runs to do -> jobs/a100/submit_{stage}.sh")


if __name__ == "__main__":
    main()
