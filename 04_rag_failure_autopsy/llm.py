"""Tiny Ollama client shared by every project (each project keeps its own copy
so it can live in its own GitHub repo).

Talks to the local Ollama server over HTTP. No API key, no cost.
Configure with environment variables:
    OLLAMA_URL    default http://localhost:11434
    OLLAMA_MODEL  default qwen2.5:14b   (fits in 16 GB VRAM at Q4)
    EMBED_MODEL   default nomic-embed-text
"""
from __future__ import annotations

import json
import os
import re
import time

import requests

OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434").rstrip("/")
DEFAULT_MODEL = os.getenv("OLLAMA_MODEL", "qwen2.5:14b")
EMBED_MODEL = os.getenv("EMBED_MODEL", "nomic-embed-text")

_THINK_RE = re.compile(r"<think>.*?</think>", re.S)


def strip_think(text: str) -> str:
    """Remove <think>...</think> blocks that reasoning models (qwen3, deepseek-r1) emit."""
    return _THINK_RE.sub("", text).strip()


def extract_json(text: str):
    """Pull the first JSON object/array out of a model reply, tolerating code fences
    and chatter around it. Raises ValueError if nothing parses."""
    text = strip_think(text)
    fenced = re.search(r"```(?:json)?\s*(.*?)```", text, re.S)
    if fenced:
        text = fenced.group(1)
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    for open_ch, close_ch in (("{", "}"), ("[", "]")):
        start = text.find(open_ch)
        end = text.rfind(close_ch)
        if start != -1 and end > start:
            try:
                return json.loads(text[start : end + 1])
            except json.JSONDecodeError:
                continue
    raise ValueError(f"No JSON found in model output: {text[:300]!r}")


class LLM:
    """Minimal chat + embedding wrapper around Ollama's REST API."""

    def __init__(self, model: str | None = None, temperature: float = 0.2,
                 num_ctx: int = 8192, timeout: int = 600):
        self.model = model or DEFAULT_MODEL
        self.temperature = temperature
        self.num_ctx = num_ctx
        self.timeout = timeout
        self.calls = 0  # simple usage counter, handy for eval reports

    # ---- chat -------------------------------------------------------------
    def chat(self, messages: list[dict], json_mode: bool = False,
             temperature: float | None = None) -> str:
        payload = {
            "model": self.model,
            "messages": messages,
            "stream": False,
            "options": {
                "temperature": self.temperature if temperature is None else temperature,
                "num_ctx": self.num_ctx,
            },
        }
        if json_mode:
            payload["format"] = "json"
        last_err = None
        for attempt in range(3):
            try:
                r = requests.post(f"{OLLAMA_URL}/api/chat", json=payload, timeout=self.timeout)
                r.raise_for_status()
                self.calls += 1
                return strip_think(r.json()["message"]["content"])
            except requests.ConnectionError as e:
                raise RuntimeError(
                    f"Can't reach Ollama at {OLLAMA_URL}. Is it running? (`ollama serve`)"
                ) from e
            except requests.RequestException as e:  # timeouts, 5xx -> retry
                last_err = e
                time.sleep(2 ** attempt)
        raise RuntimeError(f"Ollama call failed after retries: {last_err}")

    def complete(self, prompt: str, system: str | None = None,
                 json_mode: bool = False, temperature: float | None = None) -> str:
        msgs = []
        if system:
            msgs.append({"role": "system", "content": system})
        msgs.append({"role": "user", "content": prompt})
        return self.chat(msgs, json_mode=json_mode, temperature=temperature)

    def json(self, prompt: str, system: str | None = None, retries: int = 2,
             temperature: float | None = None):
        """Ask for JSON and parse it. On a parse failure, show the model its own
        broken output and ask it to fix it (cheap self-repair)."""
        msgs = []
        if system:
            msgs.append({"role": "system", "content": system})
        msgs.append({"role": "user", "content": prompt})
        reply = ""
        for _ in range(retries + 1):
            reply = self.chat(msgs, json_mode=True, temperature=temperature)
            try:
                return extract_json(reply)
            except ValueError as e:
                msgs += [
                    {"role": "assistant", "content": reply},
                    {"role": "user", "content": f"That was not valid JSON ({e}). Reply with valid JSON only."},
                ]
        raise ValueError(f"Model never produced valid JSON. Last reply: {reply[:300]!r}")

    # ---- embeddings -------------------------------------------------------
    def embed(self, texts: list[str], model: str | None = None,
              batch_size: int = 32) -> list[list[float]]:
        out: list[list[float]] = []
        for i in range(0, len(texts), batch_size):
            batch = texts[i : i + batch_size]
            try:
                r = requests.post(
                    f"{OLLAMA_URL}/api/embed",
                    json={"model": model or EMBED_MODEL, "input": batch},
                    timeout=self.timeout,
                )
            except requests.ConnectionError as e:
                raise RuntimeError(f"Can't reach Ollama at {OLLAMA_URL}.") from e
            r.raise_for_status()
            out.extend(r.json()["embeddings"])
        return out


class ScriptedLLM(LLM):
    """Fake LLM for tests and offline demos: returns queued replies in order,
    or calls a function(messages) -> str to decide the reply."""

    def __init__(self, replies=None, responder=None):
        super().__init__(model="scripted")
        self.replies = list(replies or [])
        self.responder = responder
        self.log: list[list[dict]] = []

    def chat(self, messages, json_mode=False, temperature=None):
        self.log.append(messages)
        self.calls += 1
        if self.responder:
            return self.responder(messages)
        if not self.replies:
            raise RuntimeError("ScriptedLLM ran out of replies")
        return self.replies.pop(0)

    def embed(self, texts, model=None, batch_size=32):
        # Deterministic bag-of-hashed-words vectors: good enough for tests.
        import hashlib
        dim = 256
        vecs = []
        for t in texts:
            v = [0.0] * dim
            for w in re.findall(r"[a-z0-9]+", t.lower()):
                v[int(hashlib.md5(w.encode()).hexdigest(), 16) % dim] += 1.0
            vecs.append(v)
        return vecs
