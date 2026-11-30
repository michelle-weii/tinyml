"""Overnight watchdog for the runner. Start on the login node (from the repo root):

    source engine/env.sh
    nohup setsid python jobs/watchdog.py > jobs/logs/watchdog.out 2>&1 &

Every TICK seconds:
  * submits any job of an active stage that is neither DONE nor in the queue (max MAX_TRIES times);
    a failed job's log tail goes to jobs/FAILURES.md; OOM failures retry with --prefill_tokens 1024
  * stage gate: smoke (results_smoke/) must finish and pass the checker before stage 1
    (logging + test_sweep) is submitted
  * runs Sophia's checker on results/ (processed/STATUS.md, labels for Rachel)
  * uploads offline W&B runs once $COVERSPEC_HOME/wandb_api_key exists
  * writes jobs/STATUS.md; exits when stage 1 is all DONE
Stop it with:  pkill -f jobs/watchdog.py     Touch jobs/PAUSE to pause submissions.
"""
import csv
import glob
import json
import os
import re
import subprocess
import sys
import time
from datetime import datetime

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(REPO)
TICK = int(os.environ.get("WATCHDOG_TICK", 120))
MAX_TRIES = int(os.environ.get("WATCHDOG_MAX_TRIES", 3))
STATE = "jobs/watchdog_state.json"
STAGES = {"smoke": ["smoke"], "stage1": ["test_sweep", "logging"]}
PY = sys.executable
# never leak login-node GPU settings into jobs (env.sh detects them on the node)
JOB_ENV = {k: v for k, v in os.environ.items()
           if k not in ("CUDA_ARCH", "TORCH_CUDA_ARCH_LIST", "FLASHINFER_CUDA_ARCH_LIST")}


def log(msg):
    print(f"[{datetime.now():%m-%d %H:%M:%S}] {msg}", flush=True)


def load_state():
    try:
        return json.load(open(STATE))
    except Exception:
        return {"tries": {}, "stage": "install", "failures_logged": {}, "wandb_synced": [], "last_check": 0}


def save_state(s):
    tmp = STATE + ".tmp"
    json.dump(s, open(tmp, "w"), indent=1)
    os.replace(tmp, STATE)


def queue():
    r = subprocess.run(["squeue", "-u", os.environ.get("USER", ""), "-h", "-o", "%j|%T|%i|%R"],
                       capture_output=True, text=True)
    if r.returncode != 0:      # controller hiccup: an empty queue would resubmit everything
        raise RuntimeError(f"squeue failed: {r.stderr.strip()}")
    out = r.stdout
    q = {}
    for line in out.splitlines():
        name, st, jid, reason = line.split("|", 3)
        q[name] = (st, jid, reason)
    return q


def jobs_of(kind):
    with open(f"jobs/{kind}/jobs.csv") as f:
        return [dict(r, kind=kind) for r in csv.DictReader(f)]


def tail(path, n=40):
    try:
        with open(path, errors="replace") as f:
            return "".join(f.readlines()[-n:])
    except FileNotFoundError:
        return "(no log)"


def auto_fix(job, log_tail):
    """Cheap fixes applied to the .sbatch before a retry."""
    path = f"jobs/{job['kind']}/{job['job_name']}.sbatch"
    s = open(path).read()
    if re.search(r"out of memory|OutOfMemory|batch needs ~", log_tail) and "--prefill_tokens" not in s:
        s = s.replace(" --out ", " --prefill_tokens 1024 --out ", 1)
        open(path, "w").write(s)
        return "OOM -> --prefill_tokens 1024"
    return None


def submit(job):
    path = f"jobs/{job['kind']}/{job['job_name']}.sbatch"
    r = subprocess.run(["sbatch", "--parsable", path], capture_output=True, text=True, env=JOB_ENV)
    if r.returncode:
        log(f"sbatch failed for {job['job_name']}: {r.stderr.strip()}")
        return None
    return r.stdout.strip()


def checker(results, processed):
    r = subprocess.run([checker_python(), "watch_logs.py", "--results", os.path.join("..", results),
                        "--out", os.path.join("..", processed), "--once"],
                       cwd="analysis", capture_output=True, text=True)
    status = os.path.join(processed, "STATUS.md")
    text = open(status).read() if os.path.exists(status) else ""
    return r.returncode, text


def wandb_sync(state):
    key = os.path.join(os.environ.get("COVERSPEC_HOME", ""), "wandb_api_key")
    api_key = os.environ.get("WANDB_API_KEY") or (open(key).read().strip() if os.path.exists(key) else "")
    if not api_key:
        return
    env = dict(os.environ, WANDB_API_KEY=api_key)
    env.pop("WANDB_MODE", None)
    for d in sorted(glob.glob(os.path.join(os.environ.get("WANDB_DIR", ""), "wandb", "offline-run-*"))):
        if d in state["wandb_synced"]:
            continue
        # only sync finished runs (run-*.wandb file not being written for 10 min)
        files = glob.glob(os.path.join(d, "*.wandb"))
        if not files or time.time() - max(os.path.getmtime(f) for f in files) < 600:
            continue
        r = subprocess.run([os.path.join(os.path.dirname(PY), "wandb"), "sync", d],
                           capture_output=True, text=True, env=env)
        if r.returncode == 0:
            state["wandb_synced"].append(d)
            log(f"wandb synced {os.path.basename(d)}")
        else:
            log(f"wandb sync failed {d}: {r.stderr.strip()[-300:]}")
            return


def checker_python():
    v = os.path.join(os.environ.get("COVERSPEC_HOME", ""), "venv", "bin", "python")
    return v if os.path.exists(v) else PY


def install_ok():
    """engine/install.sh finished and its 1.7B self-test passed the checker."""
    if not os.path.exists(os.path.join(os.environ.get("COVERSPEC_HOME", ""), "venv")):
        return False
    for st in glob.glob("selftest/*/processed/STATUS.md"):
        text = open(st).read()
        if text.count("| PASS |") >= 4 and "| FAIL |" not in text:
            return True
    return False


def tick(state):
    q = queue()
    if state["stage"] == "install":
        if install_ok():
            log("install self-test passed: starting smoke")
            state["stage"] = "smoke"
        else:
            open("jobs/STATUS.md", "w").write(f"# Runner status {datetime.now():%Y-%m-%d %H:%M}\nstage: install "
                                              "(waiting for a selftest/*/processed/STATUS.md to PASS)\n")
            return False
    paused = os.path.exists("jobs/PAUSE")
    kinds = STAGES["smoke"] + (STAGES["stage1"] if state["stage"] == "stage1" else [])
    counts, gave_up = {}, []
    for kind in kinds:
        for job in jobs_of(kind):
            name, out = job["job_name"], job["out"]
            if os.path.exists(os.path.join(out, "DONE")):
                st = "done"
            elif name in q:
                st = q[name][0].lower()
            else:
                tries = state["tries"].get(name, 0)
                if tries >= MAX_TRIES:
                    st = "gave_up"
                    gave_up.append(name)
                elif paused:
                    st = "paused"
                else:
                    note = ""
                    if tries > 0:          # it ran and failed
                        lt = tail(f"jobs/logs/{name}.out")
                        fix = auto_fix(job, lt)
                        note = f" (retry {tries}; {fix or 'plain retry'})"
                        with open("jobs/FAILURES.md", "a") as f:
                            f.write(f"\n## {datetime.now():%m-%d %H:%M} {name} failed (try {tries})\n"
                                    f"fix: {fix}\n```\n{lt}\n```\n")
                    jid = submit(job)
                    if jid:
                        state["tries"][name] = tries + 1
                        log(f"submitted {name} -> {jid}{note}")
                    st = "submitted"
            counts.setdefault(kind, {}).setdefault(st, 0)
            counts[kind][st] += 1

    # stage gate
    if state["stage"] == "smoke":
        smoke = counts.get("smoke", {})
        if smoke.get("done", 0) == sum(smoke.values()):
            rc, text = checker("results_smoke", "results_smoke/processed")
            n_pass = text.count("| PASS |")
            if "| FAIL |" in text or rc != 0 or n_pass < sum(smoke.values()):
                if not state.get("smoke_fail_logged"):
                    log("smoke finished but the checker reports FAIL: stage 1 NOT launched (see results_smoke/processed/STATUS.md)")
                    state["smoke_fail_logged"] = True
            else:
                log("smoke passed the checker: launching stage 1 (logging + test_sweep)")
                state["stage"] = "stage1"

    # checker on the real results every 15 min
    if state["stage"] == "stage1" and time.time() - state.get("last_check", 0) > 900:
        if glob.glob("results/*/*/*/*/*/DONE"):
            checker("results", "processed")
        state["last_check"] = time.time()
    wandb_sync(state)

    lines = [f"# Runner status {datetime.now():%Y-%m-%d %H:%M}", f"stage: {state['stage']}" + ("  (PAUSED)" if paused else ""), ""]
    for kind, c in counts.items():
        lines.append(f"- {kind}: " + ", ".join(f"{k} {v}" for k, v in sorted(c.items())))
    if gave_up:
        lines += ["", f"gave up after {MAX_TRIES} tries: " + ", ".join(gave_up)]
    open("jobs/STATUS.md", "w").write("\n".join(lines) + "\n")
    s1 = [counts.get(k, {}) for k in STAGES["stage1"]]
    return state["stage"] == "stage1" and all(c and c.get("done", 0) == sum(c.values()) for c in s1)


def main():
    log(f"watchdog started (tick {TICK}s, max tries {MAX_TRIES})")
    while True:
        state = load_state()
        try:
            finished = tick(state)
        except Exception as e:  # noqa: BLE001
            log(f"tick error: {type(e).__name__}: {e}")
            finished = False
        save_state(state)
        if finished:
            log("stage 1 complete: all logging and test-sweep runs DONE")
            break
        time.sleep(TICK)


if __name__ == "__main__":
    main()
