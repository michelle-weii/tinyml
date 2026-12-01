"""Run one fixed configuration over one data file and write its logs.

    python -m engine.run --model Qwen3-8B --model_id Qwen/Qwen3-8B --workload math --split dev \
        --prompts data/math_dev.jsonl --policy fixed_k8_b5 --k 8 --b 0.05 --seed 0 \
        --batch_size 16 --max_new_tokens 16384 --out results/Qwen3-8B/math/fixed_k8_b5/seed0/dev

Takes every placeholder that analysis/make_jobs.py fills in, so Person 2's Slurm template can
pass them straight through. Run from the repository root. k = 0 (with b = 0) is vanilla.

Output (LOG_FORMAT.md): run_meta.json, positions.parquet, hidden.npz, summary.json, DONE.
Resumable: each finished batch is saved under <out>/parts/ at once and skipped on restart;
an existing DONE makes the command exit immediately.

--schedule stock runs SparseSpec's own staggered scheduler instead, for throughput only:
it writes <out>/stock_summary.json and nothing that the log tools would pick up.
"""
import argparse
import json
import os
import sys
import time
from collections import OrderedDict

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO not in sys.path:
    sys.path.insert(0, REPO)

from analysis.common import CONFIGS, cfg_policy  # noqa: E402

ENGINE_VERSION = "coverspec-engine-1"


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    # the make_jobs.py placeholders
    ap.add_argument("--model", required=True, help="Qwen3-8B or Qwen3-1.7B (name used in the results tree)")
    ap.add_argument("--model_id", default=None, help="Hugging Face id or local path (default Qwen/<model>)")
    ap.add_argument("--gpu", default=None, help="ignored except for the log; the real GPU is detected")
    ap.add_argument("--workload", required=True)
    ap.add_argument("--split", required=True)
    ap.add_argument("--prompts", required=True, help="data/<workload>_<split>.jsonl")
    ap.add_argument("--policy", default=None, help="vanilla or fixed_k<k>_b<pct>; must match --k/--b")
    ap.add_argument("--k", type=int, default=None, help="draft length; 0 = vanilla (not used with --live)")
    ap.add_argument("--b", type=float, default=None, help="KV budget as a fraction (0.05) or percent (5)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--max_new_tokens", type=int, default=16384)
    ap.add_argument("--max_prompts", type=int, default=0, help="0 = all; >0 keeps the first n prompts")
    ap.add_argument("--out", required=True)
    # engine settings
    ap.add_argument("--min_budget", type=int, default=32, help="SparseSpec num_min_budget (its default: 128)")
    ap.add_argument("--temperature", type=float, default=0.65)
    ap.add_argument("--schedule", choices=("lockstep", "stock"), default="lockstep")
    ap.add_argument("--cycle0", choices=("prefill", "full"), default="prefill",
                    help="prefill: cycle 0 drafts sparsely from the prompt's ranking; full: stock SparseSpec")
    ap.add_argument("--merge_batches", type=int, default=1,
                    help="merge n consecutive batch_ids into one batch (batch-size sweep)")
    ap.add_argument("--prefill_tokens", type=int, default=2048, help="tokens per prefill forward pass")
    ap.add_argument("--warmup_tokens", type=int, default=128,
                    help="untimed warm-up: the first batch for this many tokens before timing (0 = off)")
    ap.add_argument("--mem_fraction", type=float, default=0.92)
    ap.add_argument("--no_cuda_graph", action="store_true")
    # live adaptive mode (engine/live.py)
    ap.add_argument("--live", choices=("coverspec", "online_alpha", "draft_only", "rule"), default=None,
                    help="choose (k, b) every cycle with this policy instead of running one fixed config")
    ap.add_argument("--cost", default=None, help="cost model from engine/live_cost.py (default cost/<model>.json)")
    ap.add_argument("--predictor", default=None, help="predictor export (default predictors/<model>/full.npz)")
    ap.add_argument("--live_k", type=int, nargs="+", default=[4, 8, 16], help="draft lengths the policy may pick")
    ap.add_argument("--live_b", type=float, nargs="+", default=[0.02, 0.05, 0.10], help="budgets it may pick")
    ap.add_argument("--no_k0", action="store_true", help="do not allow turning speculation off")
    ap.add_argument("--rule_ctx", type=int, default=None,
                    help="--live rule: speculation off while the batch's total context is below this many tokens")
    ap.add_argument("--live_v2", action="store_true",
                    help="v2 live overhead fixes (docs/LIVE_OVERHEAD.md): k = 0 steps keep the request's cache pointer "
                         "instead of building a throw-away one, and the policy re-decides every 4th cycle while "
                         "speculation is off. Off by default so v1 runs (and their requeues) are unchanged.")
    args = ap.parse_args(argv)
    args.model_id = args.model_id or f"Qwen/{args.model}"
    if args.max_new_tokens < 2:
        ap.error("--max_new_tokens must be at least 2")
    if args.live:
        from engine.live import policy_label
        if args.schedule != "lockstep" or args.cycle0 != "prefill":
            ap.error("--live runs with --schedule lockstep --cycle0 prefill")
        if not set(args.live_k) <= {4, 8, 16} or not set(round(b, 2) for b in args.live_b) <= {0.02, 0.05, 0.1}:
            ap.error("--live_k must be from 4 8 16 and --live_b from 0.02 0.05 0.10")
        if os.path.normpath(args.out).split(os.sep)[0] == "results":
            ap.error("write live runs outside results/ (e.g. results_live/...): the simulator reads every run "
                     "under results/ as a fixed configuration")
        args.cost = args.cost or os.path.join("cost", f"{args.model}.json")
        args.predictor = args.predictor or os.path.join("predictors", args.model, "full.npz")
        if args.live == "rule" and (len(args.live_k) != 1 or len(args.live_b) != 1 or args.rule_ctx is None):
            ap.error("--live rule needs one --live_k, one --live_b and --rule_ctx")
        expected = policy_label(args.live, args.live_k, args.live_b, not args.no_k0, rule_ctx=args.rule_ctx,
                                predictor_path=args.predictor)
        if args.live_v2:
            expected += "_v2"
        if args.policy and args.policy != expected:
            ap.error(f"--policy {args.policy} does not match the live settings (expected {expected})")
        args.policy, args.k, args.b = expected, None, None
        return args
    if args.k is None or args.b is None:
        ap.error("--k and --b are required (or use --live)")
    if args.b > 1:
        args.b = args.b / 100.0
    args.b = round(args.b, 4)
    if args.k == 0:
        args.b = 0.0
    if (args.k, args.b) not in [(k, round(b, 4)) for k, b in CONFIGS]:
        from engine.coverage import EXTRA_BUDGETS
        if not (args.k > 0 and args.b in EXTRA_BUDGETS):
            ap.error(f"(k, b) = ({args.k}, {args.b}) is not in the grid {CONFIGS} (extra budgets: {EXTRA_BUDGETS})")
        if os.path.normpath(args.out).split(os.sep)[0] == "results":
            ap.error("write extra-budget runs outside results/ (e.g. results_grid/...): the main simulator "
                     "averages request lengths over every run under results/")
    expected = cfg_policy(args.k, args.b)
    if args.policy and args.policy != expected:
        ap.error(f"--policy {args.policy} does not match --k {args.k} --b {args.b} (expected {expected})")
    args.policy = expected
    return args


def load_batches(path, max_prompts, merge):
    rows = [json.loads(line) for line in open(path) if line.strip()]
    if max_prompts > 0:
        rows = rows[:max_prompts]
    batches = OrderedDict()
    for r in rows:
        batches.setdefault(int(r["batch_id"]) // merge, []).append(r)
    return batches


def main(argv=None):
    args = parse_args(argv)
    if os.path.exists(os.path.join(args.out, "DONE")):
        print(f"already done: {args.out}")
        return 0
    os.makedirs(args.out, exist_ok=True)
    batches = load_batches(args.prompts, args.max_prompts, args.merge_batches)
    largest = max(len(v) for v in batches.values())
    if largest > args.batch_size:
        raise SystemExit(f"a batch has {largest} prompts but --batch_size is {args.batch_size} "
                         f"(data files group prompts in 16s; use --merge_batches for bigger batches)")

    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(args.model_id)
    for rows in batches.values():
        for r in rows:
            r["token_ids"] = tok(r["prompt"], add_special_tokens=False)["input_ids"]
    max_prompt = max(len(r["token_ids"]) for rows in batches.values() for r in rows)
    max_context = max_prompt + args.max_new_tokens
    k_build = max(args.live_k) if args.live else args.k
    capacity = max(sum(len(r["token_ids"]) + args.max_new_tokens + k_build + 10 for r in rows)
                   for rows in batches.values())

    from engine.spec_engine import Engine, gpu_label
    from engine.recorder import RunWriter

    live = None
    if args.live:
        from engine.live import LiveController
        live = LiveController(args.live, args.cost, args.predictor, draft_lengths=args.live_k,
                              budgets=args.live_b, allow_k0=not args.no_k0, rule_ctx=args.rule_ctx)
        live.v2 = bool(args.live_v2)
    t_load = time.perf_counter()
    eng = Engine(args.model_id, args.k or 0, args.b or 0.0, max_batch=args.batch_size, max_context=max_context,
                 max_prompt=max_prompt, capacity_tokens=capacity, min_budget=args.min_budget,
                 temperature=args.temperature, schedule=args.schedule, cycle0=args.cycle0,
                 prefill_tokens=args.prefill_tokens, mem_fraction=args.mem_fraction,
                 cuda_graph=not args.no_cuda_graph, live=live)
    load_s = time.perf_counter() - t_load
    gpu = gpu_label()
    settings = dict(min_budget=args.min_budget, temperature=args.temperature, schedule=args.schedule,
                    cycle0=args.cycle0, merge_batches=args.merge_batches, max_new_tokens=args.max_new_tokens,
                    prefill_tokens=args.prefill_tokens, engine=ENGINE_VERSION, sparsespec_commit="5c9616c",
                    model_id=args.model_id, prompts_file=os.path.basename(args.prompts),
                    max_prompts=args.max_prompts)
    if live is not None:
        settings.update(live=True, live_policy=args.live, live_k=sorted(args.live_k),
                        live_b=sorted(round(b, 2) for b in args.live_b), live_k0=not args.no_k0,
                        cost_model=args.cost, predictor=args.predictor if live.predictor is not None else None,
                        live_v2=bool(args.live_v2), rule_ctx=args.rule_ctx)

    first_id, first_rows = next(iter(batches.items()))
    if args.warmup_tokens > 0:
        res = eng.run_batch(first_id, first_rows, args.warmup_tokens, seed=12345)
        print(f"warm-up done: {res['summary']['wall_s']:.1f}s")

    if args.schedule == "stock":
        per_batch = []
        for bid, rows in batches.items():
            res = eng.run_batch(bid, rows, args.max_new_tokens, seed=args.seed * 1_000_003 + bid)
            per_batch.append(res["summary"])
            print(f"[stock] batch {bid}: {res['summary']['output_tokens']} tokens in {res['summary']['wall_s']:.1f}s")
        tokens, wall = sum(b["output_tokens"] for b in per_batch), sum(b["wall_s"] for b in per_batch)
        summary = dict(settings, model=args.model, gpu=gpu, workload=args.workload, split=args.split,
                       policy=args.policy, k=args.k, b=args.b, seed=args.seed, batch_size=args.batch_size,
                       output_tokens=tokens, wall_s=wall, tok_per_s_wall=tokens / wall if wall else None,
                       per_batch=per_batch)
        json.dump(summary, open(os.path.join(args.out, "stock_summary.json"), "w"), indent=2)
        print(f"stock: {tokens} tokens, {tokens / wall:.1f} tok/s")
        return 0

    meta = dict(model=args.model, gpu=gpu, workload=args.workload, policy=args.policy, k=args.k, b=args.b,
                seed=args.seed, split=args.split, batch_size=args.batch_size, **settings)
    writer = RunWriter(args.out, meta)
    from engine import wandb_log
    wandb_log.start(meta, args.out)
    for bid, rows in batches.items():
        if writer.has_batch(bid):
            print(f"batch {bid}: already logged, skipping")
            continue
        res = eng.run_batch(bid, rows, args.max_new_tokens, seed=args.seed * 1_000_003 + bid)
        s = res["summary"]
        writer.write_batch(bid, res["recorder"], s)
        wandb_log.log_batch(bid, s, res["recorder"])
        print(f"batch {bid}: {s['requests']} requests, {s['logged_tokens']} tokens, {s['cycles']} cycles, "
              f"{s['logged_tokens'] / (s['cycle_ms'] / 1000):.1f} tok/s (cycles), wall {s['wall_s']:.1f}s, "
              f"logging {s['logging_ms'] / 1000:.1f}s")
    n = writer.finish(dict(settings, model_load_s=load_s))
    wandb_log.finish(args.out)
    print(f"done: {n} position rows -> {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
