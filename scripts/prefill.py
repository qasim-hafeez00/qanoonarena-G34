"""Fill the generation cache (agent/gen_cache.py) for one run, without writing results.

The official run is always `python -m harness.evaluate` (through scripts/g34_run.py) with the
same QA_GEN_CACHE: it replays what is cached and generates the rest. This script lets a second
process work on the same run at the same time, from the other end (--order reverse) or on a
shard of the sessions (--shard k/n), so one long run can use more than one process.

It drives the agent exactly as harness/evaluate.py does (same build_agent, same retriever, same
per-session reset, same turn order inside a session), so every cached call is the call the
official run will make. Traces go to a scratch tracer, results are not written.

    QA_GEN_CACHE=... python scripts/prefill.py --memory M1 --adapter A0 --split test \
        --questions secret_test_questions.jsonl --seed 13 --order reverse
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from harness.common import Corpus, load_config  # noqa: E402
from harness.evaluate import load_sessions  # noqa: E402
from harness.retriever import BM25Retriever  # noqa: E402
from harness.tracing import NullTracer  # noqa: E402


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--memory", required=True)
    p.add_argument("--adapter", required=True)
    p.add_argument("--adapter-path", default=None)
    p.add_argument("--split", default="dev")
    p.add_argument("--questions", default=None)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--backend", default=None)
    p.add_argument("--order", choices=["forward", "reverse"], default="reverse")
    p.add_argument("--shard", default="0/1", help="k/n: only sessions with index %% n == k")
    p.add_argument("--stop-after-hits", type=int, default=0,
                   help="stop after this many sessions in a row that were already fully cached (0 = never)")
    a = p.parse_args(argv)
    if not os.environ.get("QA_GEN_CACHE"):
        sys.exit("prefill needs QA_GEN_CACHE (otherwise nothing is kept)")

    from agent import build_agent

    cfg = load_config()
    sessions = load_sessions(a.split, a.questions, cfg)
    k, n = (int(x) for x in a.shard.split("/"))
    idx = [i for i in range(len(sessions)) if i % n == k]
    if a.order == "reverse":
        idx.reverse()
    corpus = Corpus()
    agent = build_agent(a.memory.upper(), a.backend, a.adapter_path, a.seed, NullTracer(), cfg)
    agent.retriever = BM25Retriever(corpus, cfg)
    be = agent.backend
    streak, t0 = 0, time.time()
    for j, i in enumerate(idx, 1):
        sess = sessions[i]
        sid = sess["session_id"]
        misses_before = getattr(be, "misses", 0)
        agent.reset(sid)
        for ti, turn in enumerate(sess["turns"], 1):
            agent.respond(sid, ti, turn["user"])
        new = getattr(be, "misses", 0) - misses_before
        streak = streak + 1 if new == 0 else 0
        print(f"\r[prefill {a.memory}+{a.adapter} s{a.seed} {a.order} {a.shard}] {j}/{len(idx)} "
              f"hits={getattr(be, 'hits', 0)} misses={getattr(be, 'misses', 0)} "
              f"{(time.time() - t0) / 60:.0f} min", end="", file=sys.stderr, flush=True)
        if a.stop_after_hits and streak >= a.stop_after_hits:
            print(f"\n{streak} cached sessions in a row: the official run has reached this point; stopping.",
                  file=sys.stderr)
            break
    print(file=sys.stderr)


if __name__ == "__main__":
    main()
