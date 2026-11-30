"""Download and split every dataset; apply the Qwen3 chat template.

    pip install datasets huggingface_hub transformers
    python make_data.py --out data

Writes data/<workload>_<split>.jsonl and data/manifest.json. Fixed seed (0).
Counts follow the proposal (Section 3.3):
    math : train 150, dev 50 (MATH Level 5 + OlympiadBench, half each)
           test 160 (100 held-out OlympiadBench + 60 AIME 2024-25)
           test_unseen 30 (AIME 2026, released after Qwen3)
    code : LiveCodeBench, split by release date
           train 100, dev 30 (before cutoff); test 100 (after cutoff, unseen)
    chat : ShareGPT first human turns, train 100, dev 30, test 100

Each row: prompt_id, workload, split, source, seen, batch_id, messages,
prompt (chat-templated text, ready for the engine), answer.

Thinking mode: on for math and code, off for chat (short answers, the "turn
speculation off" case in the proposal). Change THINKING if the team decides
otherwise; it is recorded in the manifest.

Never regenerate after the first logging run: commit data/ and the manifest.
"""
import argparse, hashlib, json, os, random

SEED = 0
BATCH = 16
QWEN3_CUTOFF = "2025-04-29"           # Qwen3 release date
THINKING = {"math": True, "code": True, "chat": False}
MATH_INSTR = "Please reason step by step, and put your final answer within \\boxed{}."
CODE_INSTR = ("Write a correct and efficient Python solution. "
              "Return the final code in a single ```python code block.")
COUNTS = {"math": {"train": 150, "dev": 50, "olymp_test": 100},
          "code": {"train": 100, "dev": 30, "test": 100},
          "chat": {"train": 100, "dev": 30, "test": 100}}


# ---------------------------------------------------------------- templating
class Templater:
    """Qwen3 chat template via the real tokenizer; exact-format fallback offline."""

    def __init__(self, model):
        try:
            from transformers import AutoTokenizer
            self.tok = AutoTokenizer.from_pretrained(model)
            self.kind = f"tokenizer:{model}"
        except Exception as e:  # offline: hand-written Qwen3 format
            print(f"WARNING: tokenizer unavailable ({e}); using fallback template")
            self.tok, self.kind = None, "fallback-qwen3"

    def __call__(self, messages, thinking):
        if self.tok is not None:
            return self.tok.apply_chat_template(messages, tokenize=False,
                                                add_generation_prompt=True,
                                                enable_thinking=thinking)
        text = "".join(f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n"
                       for m in messages)
        text += "<|im_start|>assistant\n"
        if not thinking:
            text += "<think>\n\n</think>\n\n"
        return text


# ---------------------------------------------------------------- loaders
def _first(d, *keys):
    for k in keys:
        if d.get(k) not in (None, "", []):
            return d[k]
    raise KeyError(f"none of {keys} in {sorted(d)}")


def load_math_l5():
    from datasets import load_dataset, get_dataset_config_names
    out = []
    for cfg in get_dataset_config_names("EleutherAI/hendrycks_math"):
        for ex in load_dataset("EleutherAI/hendrycks_math", cfg, split="train"):
            if ex["level"] == "Level 5":
                out.append(dict(source=f"MATH/{cfg}", text=ex["problem"],
                                answer=ex["solution"], seen=True))
    return out


def load_olympiad():
    from datasets import load_dataset
    ds = load_dataset("Hothan/OlympiadBench", "OE_TO_maths_en_COMP", split="train")
    out = []
    for ex in ds:
        a = ex.get("final_answer")
        out.append(dict(source="OlympiadBench", text=_first(ex, "question", "problem"),
                        answer=a[0] if isinstance(a, list) and a else a, seen=True))
    return out


def _boxed(text):
    """Last \\boxed{...} in a solution, handling nested braces."""
    i = text.rfind("\\boxed{")
    if i < 0:
        return text.strip()
    j, depth = i + len("\\boxed{"), 1
    for k in range(j, len(text)):
        depth += {"{": 1, "}": -1}.get(text[k], 0)
        if depth == 0:
            return text[j:k].strip()
    return text[j:].strip()


def load_aime(repo, tag, seen, split=None):
    from datasets import load_dataset
    ds = load_dataset(repo)
    ds = ds[split] if split in ds else ds[list(ds)[0]]   # use whatever split exists
    out = []
    for ex in ds:
        ans = ex.get("answer")
        if ans in (None, ""):
            ans = _boxed(_first(ex, "solution"))
        out.append(dict(source=tag, text=_first(ex, "problem", "question"),
                        answer=str(ans), seen=seen))
    return out


def load_livecodebench():
    from datasets import load_dataset
    ds = load_dataset("livecodebench/code_generation_lite", version_tag="release_v6",
                      split="test", trust_remote_code=True)
    out = []
    for ex in ds:
        text = ex["question_content"]
        if ex.get("starter_code"):
            text += f"\n\nStarter code:\n```python\n{ex['starter_code']}\n```"
        date = str(ex["contest_date"])[:10]
        out.append(dict(source=f"LiveCodeBench/{date}", text=text, answer=None,
                        date=date, seen=date < QWEN3_CUTOFF))
    return out


def load_sharegpt():
    from huggingface_hub import hf_hub_download
    path = hf_hub_download("anon8231489123/ShareGPT_Vicuna_unfiltered",
                           "ShareGPT_V3_unfiltered_cleaned_split.json",
                           repo_type="dataset")
    seen_text, out = set(), []
    for conv in json.load(open(path)):
        turns = conv.get("conversations") or []
        if not turns or turns[0].get("from") != "human":
            continue
        t = turns[0]["value"].strip()
        if not 20 <= len(t) <= 2000 or t in seen_text:
            continue
        if sum(c.isascii() for c in t) / len(t) < 0.95:
            continue
        seen_text.add(t)
        out.append(dict(source="ShareGPT", text=t, answer=None, seen=True))
    return out


# ---------------------------------------------------------------- splitting
def take(pool, n, rng, used):
    avail = [r for r in pool if r["text"] not in used]
    rng.shuffle(avail)
    if len(avail) < n:
        raise ValueError(f"need {n}, only {len(avail)} available")
    used.update(r["text"] for r in avail[:n])
    return avail[:n]


def user_message(workload, text):
    if workload == "math":
        return f"{text}\n\n{MATH_INSTR}"
    if workload == "code":
        return f"{text}\n\n{CODE_INSTR}"
    return text


def build(sources, rng):
    used = set()
    c = COUNTS
    s = {}
    # Reserve test sets first so train/dev can never take them.
    s["math", "test"] = take(sources["olymp"], c["math"]["olymp_test"], rng, used) + sources["aime"]
    s["math", "test_unseen"] = sources["aime26"]
    used.update(r["text"] for r in sources["aime"] + sources["aime26"])
    for sp in ("train", "dev"):
        half = c["math"][sp] // 2
        s["math", sp] = take(sources["math"], half, rng, used) + \
            take(sources["olymp"], c["math"][sp] - half, rng, used)
    code = sorted(sources["code"], key=lambda r: r["date"])
    n_test = c["code"]["test"]
    print(f"code test = {n_test} most recent LiveCodeBench problems "
          f"({code[-n_test]['date']} to {code[-1]['date']}); all predate Qwen3")
    code_new = code[-n_test:]   # most recent -> test
    code_old = code[:-n_test]   # older -> train/dev
    s["code", "test"] = take(code_new, c["code"]["test"], rng, used)
    for sp in ("train", "dev"):
        s["code", sp] = take(code_old, c["code"][sp], rng, used)
    for sp in ("test", "train", "dev"):
        s["chat", sp] = take(sources["chat"], c["chat"][sp], rng, used)
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data")
    ap.add_argument("--model", default="Qwen/Qwen3-8B",
                    help="tokenizer for the chat template (same for 1.7B and 8B)")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    rng = random.Random(SEED)
    templ = Templater(args.model)

    sources = dict(math=load_math_l5(), olymp=load_olympiad(),
                   aime=load_aime("math-ai/aime24", "AIME2024", True, split="test")
                   + load_aime("MathArena/aime_2025", "AIME2025", True),
                   aime26=load_aime("MathArena/aime_2026", "AIME2026", False),
                   code=load_livecodebench(), chat=load_sharegpt())
    splits = build(sources, rng)

    manifest = dict(seed=SEED, batch_size=BATCH, template=templ.kind,
                    thinking=THINKING, qwen3_cutoff=QWEN3_CUTOFF, files={})
    all_text = {}
    for (wl, sp), rows in sorted(splits.items()):
        rng.shuffle(rows)                        # fixed batch order
        path = os.path.join(args.out, f"{wl}_{sp}.jsonl")
        with open(path, "w") as f:
            for i, r in enumerate(rows):
                assert r["text"] not in all_text, f"overlap {wl}_{sp} / {all_text[r['text']]}"
                all_text[r["text"]] = f"{wl}_{sp}"
                msgs = [{"role": "user", "content": user_message(wl, r["text"])}]
                f.write(json.dumps(dict(
                    prompt_id=f"{wl}-{sp}-{i:04d}", workload=wl, split=sp,
                    source=r["source"], seen=bool(r["seen"]), batch_id=i // BATCH,
                    messages=msgs, prompt=templ(msgs, THINKING[wl]),
                    answer=r["answer"])) + "\n")
        digest = hashlib.sha256(open(path, "rb").read()).hexdigest()[:16]
        manifest["files"][os.path.basename(path)] = dict(
            n=len(rows), n_batches=(len(rows) + BATCH - 1) // BATCH,
            n_unseen=sum(not r["seen"] for r in rows), sha256=digest)
        print(f"{path}: {len(rows)} prompts ({manifest['files'][os.path.basename(path)]['n_unseen']} unseen)")
    json.dump(manifest, open(os.path.join(args.out, "manifest.json"), "w"), indent=2)
    print("all splits disjoint; manifest written")


if __name__ == "__main__":
    main()
