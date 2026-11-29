"""Seeded generation cache: makes long runs resumable. Off unless QA_GEN_CACHE is set.

Why it is safe. The fixed HF backend calls torch.manual_seed(seed) before every generate, so
one model call depends only on (model + adapter, messages, seed, decoding settings). We key each
call on exactly those, store the output, and on a later identical call return the stored output
instead of generating again. The answer is the one this code produced; nothing is edited.

What it is for. Free Colab runtimes are reset every few hours, and the fixed evaluator writes
its results only at the end of a run (931 turns on the secret test, ~10 GPU-hours on a shared
T4). With the cache, a re-started run replays the finished turns in seconds and continues.
A second process may also fill the cache for the same run from the other end
(scripts/prefill.py), so one run can use two processes. See DEVIATIONS.md.

    QA_GEN_CACHE=/content/drive/MyDrive/qanoonarena_G34/gen_cache   # directory, shared by processes
    QA_GEN_CACHE_STRICT=1      # a miss is an error (check that a run is complete without a GPU)

Each process appends to its own file (<host>_<pid>.jsonl), so writers never collide. A miss
first re-reads the other files (another process may have just written the entry).

Latency. A replayed call takes ~0 ms, so `credit_ms` carries the generation time that was
measured when the entry was first written; agent/graph.py adds it to the turn latency, and
the trace marks the call as `cache_hit`. Token counts are the stored ones.

The model is loaded lazily, on the first miss: a fully cached run needs no GPU at all.
"""
from __future__ import annotations

import hashlib
import json
import os
import socket
import time
from pathlib import Path

ENV_DIR = "QA_GEN_CACHE"
ENV_STRICT = "QA_GEN_CACHE_STRICT"


def enabled() -> bool:
    return bool(os.environ.get(ENV_DIR))


class GenCache:
    def __init__(self, directory: str):
        self.dir = Path(directory)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.own = self.dir / f"{socket.gethostname()}_{os.getpid()}.jsonl"
        self.data: dict[str, dict] = {}
        self.offsets: dict[Path, int] = {}
        self.refresh()
        self._fh = open(self.own, "a", encoding="utf-8")

    def refresh(self) -> None:
        for fp in sorted(self.dir.glob("*.jsonl")):
            start = self.offsets.get(fp, 0)
            try:
                size = fp.stat().st_size
            except OSError:
                continue
            if size <= start:
                continue
            with open(fp, "rb") as f:
                f.seek(start)
                chunk = f.read()
            end = chunk.rfind(b"\n")
            if end < 0:  # only a partial line so far
                continue
            for line in chunk[: end + 1].splitlines():
                try:
                    r = json.loads(line)
                    self.data[r["k"]] = r
                except (ValueError, KeyError):
                    continue  # a line cut by a runtime reset
            self.offsets[fp] = start + end + 1

    def get(self, key: str) -> dict | None:
        if key in self.data:
            return self.data[key]
        self.refresh()
        return self.data.get(key)

    def put(self, key: str, rec: dict) -> None:
        rec = {"k": key, **rec}
        self.data[key] = rec
        self._fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
        self._fh.flush()
        try:
            os.fsync(self._fh.fileno())
        except OSError:
            pass


def make_key(kind: str, model_id: str, seed: int, settings: dict, messages: list[dict]) -> str:
    blob = json.dumps({"kind": kind, "model": model_id, "seed": seed, "settings": settings,
                       "messages": messages}, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


class CachedBackend:
    """Wraps a harness backend (built lazily by `factory`). Looks like the backend it wraps."""

    def __init__(self, factory, name: str, model_id: str, cfg: dict, cache: GenCache, tokenizer_id: str | None):
        self._factory, self._inner = factory, None
        self.name, self.model_id, self.cfg, self.cache = name, model_id, cfg, cache
        self._tok_id = tokenizer_id
        self._tok = None
        self.credit_ms = 0          # stored generation time of replayed calls in the current turn
        self.last_hit = False
        self.hits = self.misses = 0

    # -- the wrapped backend, built on first need ---------------------------------------------
    @property
    def inner(self):
        if self._inner is None:
            if os.environ.get(ENV_STRICT):
                raise RuntimeError("QA_GEN_CACHE_STRICT: cache miss, the run is not fully cached")
            self._inner = self._factory()
        return self._inner

    def __getattr__(self, attr):  # model, tok, torch ... (used by the M1 summariser on a miss)
        if attr.startswith("_"):
            raise AttributeError(attr)
        return getattr(self.inner, attr)

    # -- the Backend interface ---------------------------------------------------------------
    def count_tokens(self, text: str) -> int:
        if self._inner is not None:
            return self._inner.count_tokens(text)
        if self._tok_id is None:  # mock / openai: approximate count, no model needed
            from harness.common import approx_tokens
            return approx_tokens(text)
        if self._tok is None:  # same tokenizer as HFBackend.count_tokens, without the model
            from transformers import AutoTokenizer
            self._tok = AutoTokenizer.from_pretrained(self._tok_id)
        return len(self._tok(text, add_special_tokens=False)["input_ids"])

    def generate(self, messages: list[dict], seed: int):
        d = self.cfg["decoding"]
        settings = {"temperature": d["temperature"], "top_p": d["top_p"], "max_new_tokens": d["max_new_tokens"]}
        return self.cached("answer", messages, seed, settings, lambda: self.inner.generate(messages, seed))

    def cached(self, kind: str, messages: list[dict], seed: int, settings: dict, compute):
        key = make_key(kind, self.model_id, seed, settings, messages)
        rec = self.cache.get(key)
        if rec is not None:
            self.hits += 1
            self.last_hit = True
            self.credit_ms += int(rec.get("ms", 0))
            return rec["text"], int(rec["tin"]), int(rec["tout"])
        self.misses += 1
        self.last_hit = False
        t0 = time.perf_counter()
        text, tin, tout = compute()
        ms = int((time.perf_counter() - t0) * 1000)
        self.cache.put(key, {"kind": kind, "seed": seed, "text": text, "tin": int(tin), "tout": int(tout),
                             "ms": ms, "t": time.strftime("%Y-%m-%dT%H:%M:%S")})
        return text, tin, tout

    def take_credit(self) -> int:
        c, self.credit_ms = self.credit_ms, 0
        return c


def cached_backend(name: str | None, adapter_path: str | None, cfg: dict, make_backend):
    bname = (name or os.environ.get("QA_BACKEND") or "hf").lower()
    if not enabled():
        return make_backend(name, adapter_path, cfg)
    base = cfg["model"]["base_model"]
    adapter_id = "none"
    if adapter_path:
        from harness.common import file_hash
        weights = Path(adapter_path) / "adapter_model.safetensors"  # the weights only, not side files
        adapter_id = file_hash(weights) if weights.exists() else str(adapter_path)
    if bname == "openai":
        base = os.environ.get("QA_OPENAI_MODEL", base)
    model_id = f"{bname}|{base}|adapter={adapter_id}"
    return CachedBackend(lambda: make_backend(name, adapter_path, cfg), bname, model_id, cfg,
                         GenCache(os.environ[ENV_DIR]), base if bname == "hf" else None)
