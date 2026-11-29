"""Print each candidate failure (from scripts/error_candidates.py) with everything needed to label it by hand:
the conversation so far, the gold answer and sources, the bot's answer and citations, what was retrieved
and what memory was read (from the trace, when the trace file is present).

    python scripts/error_candidates.py --group G34 --split dev --n 80 > outputs/ERRORS_candidates.csv
    python scripts/error_review.py outputs/ERRORS_candidates.csv > outputs/ERRORS_review.txt
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from harness.common import read_jsonl  # noqa: E402


def trace_memory(group: str, cfg: str, seed: str, sid: str, turn: int) -> str:
    fps = sorted((ROOT / "traces").glob(f"{group}_{cfg}_dev_s{seed}_*.jsonl"))
    if not fps:
        return "(no trace here)"
    spans = [json.loads(l) for l in open(fps[-1], encoding="utf-8")]
    turns = {s["trace_id"]: s for s in spans if s["name"] == "turn"}
    for s in spans:
        if s["name"] == "memory_read":
            t = turns.get(s["trace_id"], {}).get("attributes", {})
            if t.get("session_id") == sid and int(t.get("turn", 0)) == turn:
                return (s["attributes"].get("text") or "(empty)")[:700]
    return "(span not found)"


def main(path: str, group: str = "G34"):
    sessions = {s["session_id"]: s for s in read_jsonl(ROOT / "harness" / "data" / "dev.jsonl")}
    for i, r in enumerate(csv.DictReader(open(path, encoding="utf-8")), 1):
        cfg, seed, sid, turn = r["config"], r["seed"], r["session_id"], int(r["turn"])
        s = sessions[sid]
        preds = {(p["session_id"], p["turn"]): p for p in
                 read_jsonl(ROOT / "results" / f"{group}_{cfg}_dev_s{seed}.pred.jsonl")}
        p = preds[(sid, turn)]
        g = s["turns"][turn - 1]["gold"]
        print(f"=== [{i}] {cfg} s{seed} {sid} turn {turn} ({s['type']})  suggested {r['code']} {r['secondary_code']}")
        for k, t in enumerate(s["turns"][:turn], 1):
            print(f"  U{k}: {t['user'][:220]}")
        print(f"  GOLD: {g.get('answer', '')[:260]} | cites {g.get('citations')} | abstain {g.get('abstain')} "
              f"| keywords {g.get('answer_keywords')} | memory_dependent {g.get('memory_dependent')}")
        a = p["answer"]
        print(f"  BOT : {str(a.get('answer'))[:300]} | cites {a.get('citations')} | abstain {a.get('abstain')}")
        print(f"  RETRIEVED: {p['retrieved']}")
        print(f"  MEMORY: {trace_memory(group, cfg, seed, sid, turn)[:400]!r}")
        print(f"  {r['note']}")


if __name__ == "__main__":
    main(*sys.argv[1:])
