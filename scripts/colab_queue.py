"""Keep one Colab T4 busy with G34's remaining runs, in priority order. Resumable.

    python scripts/colab_queue.py                 # role auto (main if this Drive has the A1 training)
    python scripts/colab_queue.py --role helper --slots 3

Tasks come from scripts/g34_plan.json (re-read every minute after `git pull`, so the plan can be
re-balanced while it runs). Every task is the unchanged evaluator through scripts/g34_run.py,
one (version, seed) at a time, with the generation cache on (agent/gen_cache.py): a runtime
reset only costs the turn in progress, because the restarted run replays the cached turns.

Slots. Up to --slots processes share the GPU (each holds a 4-bit copy of the model, ~3.5 GB).
A free slot takes the next task that is not finished and not running. When none is left, it
helps the longest-running task by filling its cache from the last session backwards
(scripts/prefill.py --order reverse), so the last long runs finish in about half the time.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
from g34_run import done  # noqa: E402

PLAN = ROOT / "scripts" / "g34_plan.json"
AD = "adapters/a1"
DEFAULT_Q = {"test": "secret_test_questions.jsonl"}


def tid(t: dict) -> str:
    return f"{t.get('group', 'G34')}_{t['config']}_{t['split']}_s{t['seed']}"


def load_plan(role: str) -> list[dict]:
    """`<list>` = that list in priority order; `<list>-rev` = the same list from the end, so two
    accounts can share one list and only overlap where they meet."""
    subprocess.run(["git", "pull", "-q"], cwd=ROOT, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    name, rev = (role[:-4], True) if role.endswith("-rev") else (role, False)
    tasks = json.loads(PLAN.read_text())[name]
    return tasks[::-1] if rev else tasks


def questions(t: dict) -> str | None:
    q = t.get("questions") or DEFAULT_Q.get(t["split"])
    return q


def runnable(t: dict) -> bool:
    q = questions(t)
    if q and not (ROOT / q).exists():
        return False
    if not t["config"].endswith("A0") and not (ROOT / AD / "adapter_config.json").exists():
        return False
    return True


def official_cmd(t: dict) -> list[str]:
    cmd = [sys.executable, "scripts/g34_run.py", "--group", t.get("group", "G34"), "--split", t["split"],
           "--configs", t["config"], "--seeds", str(t["seed"])]
    if questions(t):
        cmd += ["--questions", questions(t)]
    if not t["config"].endswith("A0"):
        cmd += ["--adapter-path", AD]
    for kv in t.get("env", []):
        cmd += ["--env", kv]
    return cmd


def prefill_cmd(t: dict) -> list[str]:
    mem, ad = t["config"].split("+")
    cmd = [sys.executable, "scripts/prefill.py", "--memory", mem, "--adapter", ad, "--split", t["split"],
           "--seed", str(t["seed"]), "--order", "reverse", "--stop-after-hits", "3"]
    if questions(t):
        cmd += ["--questions", questions(t)]
    if ad != "A0":
        cmd += ["--adapter-path", AD]
    return cmd


def task_env(t: dict) -> dict:
    env = dict(os.environ, PYTHONUNBUFFERED="1")
    for kv in t.get("env", []):
        k, _, v = kv.partition("=")
        env[k] = v
    return env


def tail(fp: Path) -> str:
    try:
        txt = fp.read_text(errors="ignore")[-400:].replace("\r", "\n")
    except OSError:
        return ""
    lines = [x for x in txt.splitlines() if x.strip()]
    return lines[-1][:110] if lines else ""


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--role", default="auto")
    p.add_argument("--slots", type=int, default=3)
    p.add_argument("--cache", default=None, help="QA_GEN_CACHE directory (default: outputs/gen_cache, on Drive)")
    p.add_argument("--no-helpers", action="store_true", help="never start reverse prefill helpers")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--allow-cpu", action="store_true", help="start even without a CUDA GPU (not for real runs)")
    a = p.parse_args(argv)
    role = a.role
    role_file = ROOT / "outputs" / "ROLE"  # on Drive: pins this account's role (e.g. "helper-rev")
    if role == "auto" and role_file.exists() and role_file.read_text().strip():
        role = role_file.read_text().strip()
    if role == "auto":
        role = "main" if (ROOT / AD / "adapter_config.json").exists() or any((ROOT / "outputs" / "sft").glob("checkpoint-*")) else "helper"
    if not a.dry_run and not a.allow_cpu:
        try:
            import torch
            has_gpu = torch.cuda.is_available()
        except ImportError:
            has_gpu = False
        if not has_gpu:  # never generate official answers on a CPU runtime
            sys.exit("no CUDA GPU on this runtime: the queue is not started (use --allow-cpu to override)")
    os.environ["QA_GEN_CACHE"] = a.cache or str(ROOT / "outputs" / "gen_cache")
    logs = ROOT / "outputs" / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    print(f"role: {role} | slots: {a.slots} | cache: {os.environ['QA_GEN_CACHE']}", flush=True)

    running: dict[str, dict] = {}   # slot name -> {proc, task, kind, start, log}
    fails: dict[str, int] = {}
    last_status = 0.0
    while True:
        plan = load_plan(role)
        # reap finished processes
        for name, r in list(running.items()):
            rc = r["proc"].poll()
            if rc is None:
                continue
            del running[name]
            if r["kind"] == "run" and rc != 0:
                fails[tid(r["task"])] = fails.get(tid(r["task"]), 0) + 1
            print(f"[{time.strftime('%H:%M')}] finished {name} (exit {rc})", flush=True)
        todo = [t for t in plan if not done(t.get("group", "G34"), t["config"], t["split"], t["seed"], "hf")]
        # a finished run no longer needs its helper
        for name, r in list(running.items()):
            if r["kind"] == "prefill" and all(tid(t) != tid(r["task"]) for t in todo):
                r["proc"].terminate()
        if not todo and not running:
            print("all tasks in the plan are finished", flush=True)
            return
        busy = {tid(r["task"]) for r in running.values() if r["kind"] == "run"}
        helped = {tid(r["task"]) for r in running.values() if r["kind"] == "prefill"}
        while len(running) < a.slots:
            nxt = next((t for t in todo if tid(t) not in busy and runnable(t) and fails.get(tid(t), 0) < 3), None)
            kind = "run"
            if nxt is None and not a.no_helpers:
                cands = sorted((r for r in running.values() if r["kind"] == "run" and tid(r["task"]) not in helped
                                and r["task"]["split"] in ("test", "dev")), key=lambda r: r["start"])
                if cands:
                    nxt, kind = cands[0]["task"], "prefill"
            if nxt is None:
                break
            name = f"{kind}:{tid(nxt)}"
            cmd = official_cmd(nxt) if kind == "run" else prefill_cmd(nxt)
            log = logs / f"q_{tid(nxt)}_{kind}.txt"
            print(f"[{time.strftime('%H:%M')}] start {name}: {' '.join(cmd)}", flush=True)
            if a.dry_run:
                running[name] = {"proc": None, "task": nxt, "kind": kind, "start": time.time(), "log": log}
            else:
                fh = open(log, "a")
                proc = subprocess.Popen(cmd, cwd=ROOT, stdout=fh, stderr=subprocess.STDOUT, env=task_env(nxt))
                running[name] = {"proc": proc, "task": nxt, "kind": kind, "start": time.time(), "log": log}
            (busy if kind == "run" else helped).add(tid(nxt))
            if not a.dry_run:
                time.sleep(45)  # stagger model loading (CPU RAM)
        if a.dry_run:
            print("dry run: would run", list(running), flush=True)
            return
        if time.time() - last_status > 300:
            last_status = time.time()
            print(f"[{time.strftime('%H:%M')}] {len(todo)} task(s) left | " +
                  " | ".join(f"{n}: {tail(r['log'])}" for n, r in running.items()), flush=True)
        time.sleep(60)


if __name__ == "__main__":
    main()
