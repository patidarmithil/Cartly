"""Client for llama.cpp's llama-server (docs/06 "Runtime"; Phase 6, step 6.1).

    client = get_client()
    async for ev in client.stream(messages, "note"):      # {"token": str} ..., then {"done": Usage}
        ...
    text, usage = client.complete(messages, "rewrite", schema=REWRITE_SCHEMA)   # sync, for the router's slow path

It speaks the OpenAI-compatible /v1/chat/completions endpoint with server-sent events, and sends llama.cpp's own
extras: `cache_prompt` (reuse the cached fixed opening), `chat_template_kwargs` (Qwen3's thinking switch, off) and
`response_format` with a JSON schema (grammar-constrained output, rewrite only).

Failures raise QwenUnavailable. After a refused or timed-out connection the client marks itself down for
`down_for_s`, so a missing server costs one failed connection per window, not one per turn. The deadlines:
connect_s, first_token_s (also the longest gap between two tokens) and total_s, past which the stream stops with
finish_reason "deadline" and the caller keeps what it has.
"""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass
from typing import AsyncIterator

import httpx

from backend.app import config


class QwenUnavailable(RuntimeError):
    pass


@dataclass
class Usage:
    prompt_tokens: int | None = None     # read on this request (the cached opening excluded)
    cached_tokens: int | None = None     # served from the prompt cache
    output_tokens: int = 0
    first_token_ms: float | None = None
    total_ms: float = 0.0
    prompt_tps: float | None = None
    gen_tps: float | None = None
    finish_reason: str | None = None     # stop, length, deadline

    def to_dict(self) -> dict:
        return {k: (round(v, 1) if isinstance(v, float) else v) for k, v in asdict(self).items()}


def _cfg() -> dict:
    return config.settings()["qwen"]


class LlamaClient:
    def __init__(self, cfg: dict | None = None, transport: httpx.BaseTransport | httpx.AsyncBaseTransport | None = None):
        self.cfg = cfg or _cfg()
        self.url = self.cfg["url"].rstrip("/")
        self.t = self.cfg["timeouts"]
        model = self.cfg["candidates"].get(self.cfg["model"], {})
        self.thinking_kwarg = bool(model.get("thinking_kwarg", True))
        self.transport = transport       # tests pass httpx.MockTransport
        self._down_until = 0.0

    # ---- state

    @property
    def down(self) -> bool:
        return time.monotonic() < self._down_until

    def _mark_down(self) -> None:
        self._down_until = time.monotonic() + float(self.cfg.get("down_for_s", 30))

    def _check_up(self) -> None:
        if not self.cfg.get("enabled", True):
            raise QwenUnavailable("Qwen switched off in settings")
        if self.down:
            raise QwenUnavailable("Qwen server marked down after a failed connection")

    # ---- request body

    def payload(self, messages: list[dict], task: str, stream: bool, schema: dict | None = None) -> dict:
        s = self.cfg["tasks"][task]
        body = {"messages": messages, "stream": stream, "max_tokens": s["max_tokens"],
                "temperature": s["temperature"], "top_p": s["top_p"], "top_k": s["top_k"], "cache_prompt": True}
        if self.thinking_kwarg:
            body["chat_template_kwargs"] = {"enable_thinking": False}
        if schema is not None:
            body["response_format"] = {"type": "json_schema", "json_schema": {"name": task, "schema": schema}}
        return body

    def _timeout(self, read_s: float) -> httpx.Timeout:
        return httpx.Timeout(self.t["total_s"], connect=self.t["connect_s"], read=read_s)

    @staticmethod
    def _usage_from(obj: dict, u: Usage) -> None:
        tm = obj.get("timings") or {}
        if tm:
            u.prompt_tokens = tm.get("prompt_n", u.prompt_tokens)
            u.cached_tokens = tm.get("cache_n", u.cached_tokens)
            u.prompt_tps = tm.get("prompt_per_second", u.prompt_tps)
            u.gen_tps = tm.get("predicted_per_second", u.gen_tps)
        us = obj.get("usage") or {}
        if us.get("prompt_tokens") is not None and u.prompt_tokens is None:
            u.prompt_tokens = us["prompt_tokens"]

    # ---- streaming (the note path)

    async def stream(self, messages: list[dict], task: str) -> AsyncIterator[dict]:
        self._check_up()
        u, t0 = Usage(), time.perf_counter()
        body = self.payload(messages, task, stream=True)
        try:
            async with httpx.AsyncClient(transport=self.transport, timeout=self._timeout(self.t["first_token_s"])) as c:
                async with c.stream("POST", f"{self.url}/v1/chat/completions", json=body) as r:
                    if r.status_code != 200:
                        await r.aread()
                        raise QwenUnavailable(f"llama-server answered {r.status_code}: {r.text[:200]}")
                    async for line in r.aiter_lines():
                        if not line.startswith("data:"):
                            continue
                        data = line[5:].strip()
                        if data == "[DONE]":
                            break
                        obj = json.loads(data)
                        self._usage_from(obj, u)
                        ch = (obj.get("choices") or [{}])[0]
                        tok = (ch.get("delta") or {}).get("content")
                        if tok:
                            if u.first_token_ms is None:
                                u.first_token_ms = (time.perf_counter() - t0) * 1000
                            u.output_tokens += 1
                            yield {"token": tok}
                        if ch.get("finish_reason"):
                            u.finish_reason = ch["finish_reason"]
                        if time.perf_counter() - t0 > self.t["total_s"]:
                            u.finish_reason = "deadline"
                            break
        except (httpx.ConnectError, httpx.ConnectTimeout) as e:
            self._mark_down()
            raise QwenUnavailable(f"cannot reach llama-server at {self.url}: {e}") from e
        except httpx.TimeoutException as e:
            if u.first_token_ms is None:
                raise QwenUnavailable(f"no first token within {self.t['first_token_s']} s") from e
            u.finish_reason = "deadline"
        except httpx.HTTPError as e:
            raise QwenUnavailable(f"llama-server stream failed: {e}") from e
        u.total_ms = (time.perf_counter() - t0) * 1000
        yield {"done": u}

    # ---- one-shot (the rewrite path, warm-up, benchmarks)

    def complete(self, messages: list[dict], task: str, schema: dict | None = None,
                 timeout_s: float | None = None) -> tuple[str, Usage]:
        self._check_up()
        t0 = time.perf_counter()
        body = self.payload(messages, task, stream=False, schema=schema)
        read = timeout_s or self.t["total_s"]
        try:
            with httpx.Client(transport=self.transport, timeout=httpx.Timeout(read, connect=self.t["connect_s"])) as c:
                r = c.post(f"{self.url}/v1/chat/completions", json=body)
        except (httpx.ConnectError, httpx.ConnectTimeout) as e:
            self._mark_down()
            raise QwenUnavailable(f"cannot reach llama-server at {self.url}: {e}") from e
        except httpx.HTTPError as e:
            raise QwenUnavailable(f"llama-server call failed: {e}") from e
        if r.status_code != 200:
            raise QwenUnavailable(f"llama-server answered {r.status_code}: {r.text[:200]}")
        obj = r.json()
        ch = (obj.get("choices") or [{}])[0]
        text = (ch.get("message") or {}).get("content") or ""
        u = Usage(finish_reason=ch.get("finish_reason"), total_ms=(time.perf_counter() - t0) * 1000)
        self._usage_from(obj, u)
        u.output_tokens = (obj.get("usage") or {}).get("completion_tokens", 0)
        return text, u

    def health(self) -> bool:
        try:
            with httpx.Client(transport=self.transport, timeout=httpx.Timeout(2.0, connect=self.t["connect_s"])) as c:
                r = c.get(f"{self.url}/health")
            return r.status_code == 200 and (r.json() or {}).get("status") == "ok"
        except (httpx.HTTPError, ValueError):
            return False


_CLIENT: LlamaClient | None = None


def get_client() -> LlamaClient:
    global _CLIENT
    if _CLIENT is None:
        _CLIENT = LlamaClient()
    return _CLIENT
