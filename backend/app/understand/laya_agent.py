"""The run-time Laya agent (Phase 5, step 5.7): one-pass heads (laya_heads.py) behind a small, safe interface.

    agent = get_agent()                       # None when no checkpoint is on disk
    ans = agent.predict(state, qs)            # {qid: Answer}; raises LayaUnavailable on timeout or failure

Loads the shipped checkpoint named by config/settings.yaml `laya.agent`: the ONNX file when it exists (fp32 by
default, `onnx: w8` for the 8-bit copy), else the torch weights, else nothing (the router then runs rules only,
degradation level 2 in docs/12). Temperatures come from config/laya_calibration/<candidate>.json, one per question
type. A warm-up call runs at load. Answers are cached by message and state (LRU), and every call has a deadline:
past it the caller gets LayaUnavailable and degrades, while the late call finishes in its worker thread.

Answer shapes (calibrated probabilities):
  choice  {"choice": option, "confidence": p_top, "probs": {option: p}}
  score   {"choice": level (int), "confidence": p_top, "probs": {level: p}}
  noul    {"probability": p_true}
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import threading
import time
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FutureTimeout

from backend.app import config
from backend.app.understand import laya_heads as H

log = logging.getLogger("cartly.laya")


class LayaUnavailable(RuntimeError):
    """Laya is missing, failed or ran past its deadline. The router falls back to rules only."""


def _cfg() -> dict:
    return (config.settings().get("laya") or {}).get("agent") or {}


def softmax(z: list[float], t: float = 1.0) -> list[float]:
    m = max(z)
    e = [math.exp((v - m) / t) for v in z]
    s = sum(e)
    return [v / s for v in e]


def to_answer(qtype: str, opts: list[str], logits: list[float], t: float) -> dict:
    p = softmax(logits, t)
    if qtype == "noul":
        return {"probability": p[1]}
    i = max(range(len(p)), key=p.__getitem__)
    keys = [int(o) for o in opts] if qtype == "score" else list(opts)
    return {"choice": keys[i], "confidence": p[i], "probs": dict(zip(keys, p))}


class LayaAgent:
    def __init__(self, model_dir, onnx_path=None, temps: dict | None = None, threads: int = 2,
                 deadline_ms: float = 1500, cache_size: int = 2000):
        from transformers import AutoTokenizer

        self.cfg = json.load(open(model_dir / "heads_config.json", encoding="utf-8"))
        self.spec = [tuple(s) for s in self.cfg["spec"]]
        self.types = {q: t for q, t, _o in self.spec}
        self.tok = AutoTokenizer.from_pretrained(str(model_dir / "tokenizer"))
        self.temps = temps or {}
        self.deadline_s = deadline_ms / 1000
        self.cache: OrderedDict = OrderedDict()
        self.cache_size = cache_size
        self.lock = threading.Lock()
        self.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="laya")
        self.sess = self.model = None
        if onnx_path is not None:
            import onnxruntime as ort
            so = ort.SessionOptions()
            so.intra_op_num_threads, so.inter_op_num_threads = threads, 1
            self.sess = ort.InferenceSession(str(onnx_path), so, providers=["CPUExecutionProvider"])
            self.backend = f"onnx-{onnx_path.stem.split('_')[-1]}"
        else:
            import torch
            torch.set_num_threads(threads)
            self.model, _tok, _c = H.load(str(model_dir))
            self.backend = "torch"
        self._logits({"message": "warm up", "found": {}})

    def _logits(self, state: dict) -> dict:
        import numpy as np
        ids = H.encode(self.tok, state, self.cfg.get("max_len", H.MAX_LEN))
        if self.sess is not None:
            x = np.array([ids], dtype=np.int64)
            z = self.sess.run(["logits"], {"input_ids": x, "attention_mask": np.ones_like(x)})[0][0]
        else:
            import torch
            with torch.no_grad():
                x = torch.tensor([ids])
                z = self.model(x, torch.ones_like(x))[0].numpy()
        return H.split(z, self.spec)

    def _key(self, state: dict) -> str:
        msg = " ".join(str(state.get("message", "")).lower().split())
        return msg + "|" + hashlib.sha1(json.dumps(state, sort_keys=True, ensure_ascii=False).encode()).hexdigest()

    def predict(self, state: dict, questions) -> dict:
        """{qid: answer} for the asked questions (all heads run; the pack decides which are returned)."""
        key = self._key(state)
        with self.lock:
            z = self.cache.get(key)
            if z is not None:
                self.cache.move_to_end(key)
        if z is None:
            fut = self.pool.submit(self._logits, state)
            try:
                z = fut.result(timeout=self.deadline_s)
            except FutureTimeout as e:
                raise LayaUnavailable(f"over the {self.deadline_s * 1000:.0f} ms deadline") from e
            except Exception as e:  # noqa: BLE001 - any model failure degrades the same way
                raise LayaUnavailable(f"{type(e).__name__}: {e}") from e
            with self.lock:
                self.cache[key] = z
                if len(self.cache) > self.cache_size:
                    self.cache.popitem(last=False)
        opts = {q: o for q, _t, o in self.spec}
        return {q: to_answer(self.types[q], opts[q], z[q], self.temps.get(q, self.temps.get(self.types[q], 1.0)))
                for q in questions if q in z}


_AGENT: LayaAgent | None = None
_LOADED = False
_GET_LOCK = threading.Lock()


def load_agent() -> LayaAgent | None:
    """The agent from settings, or None (logged) when the checkpoint or its runtime is missing."""
    c = _cfg()
    root = config.ROOT
    model_dir = root / c.get("model_dir", "models/laya/heads")
    if not (model_dir / "heads_config.json").exists():
        log.warning("Laya checkpoint missing at %s: rules-only routing", model_dir)
        return None
    onnx = None
    if c.get("onnx"):
        p = root / c.get("onnx_dir", "models/onnx/laya") / f"{c.get('candidate', 'heads')}_{c['onnx']}.onnx"
        onnx = p if p.exists() else None
    temps = {}
    cal = root / "config" / "laya_calibration" / f"{c.get('candidate', 'heads')}.json"
    if cal.exists():
        temps = json.load(open(cal, encoding="utf-8")).get("temperatures", {})
    t0 = time.perf_counter()
    try:
        agent = LayaAgent(model_dir, onnx, temps, threads=int(c.get("threads", 2)),
                          deadline_ms=float(c.get("deadline_ms", 1500)), cache_size=int(c.get("cache_size", 2000)))
    except Exception as e:  # noqa: BLE001 - e.g. onnxruntime or torch not installed
        log.warning("Laya failed to load (%s: %s): rules-only routing", type(e).__name__, e)
        return None
    log.info("Laya loaded (%s) in %.1f s", agent.backend, time.perf_counter() - t0)
    return agent


def get_agent() -> LayaAgent | None:
    global _AGENT, _LOADED
    with _GET_LOCK:
        if not _LOADED:
            _AGENT, _LOADED = load_agent(), True
        return _AGENT
