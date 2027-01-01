"""Provider-agnostic LLM access for judges and the reference RAG system.

`Completion` is the only thing the rest of Klaude depends on. `AnthropicCompletion` is
the shipped adapter (install with `pip install klaude[llm]`). `CachedCompletion` stores
every response on disk keyed by model + prompt, so reruns are reproducible even though
current models take no temperature setting.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

DEFAULT_MODEL = "claude-opus-5-5"


class CompletionRefused(RuntimeError):
    """The model declined the request (stop_reason == "refusal")."""


@runtime_checkable
class Completion(Protocol):
    name: str  # recorded in every JudgeRecord / system version

    def complete(self, system: str, prompt: str, schema: dict[str, Any] | None = None) -> str:
        """Single-turn completion. With `schema`, the text must be JSON matching it."""
        ...


class AnthropicCompletion:
    """Claude via the official SDK. Credentials come from the environment
    (`ant auth login`, or ANTHROPIC_API_KEY)."""

    def __init__(
        self,
        model: str = DEFAULT_MODEL,
        effort: str = "low",
        max_tokens: int = 16000,
        client: Any = None,
    ) -> None:
        if client is None:
            import anthropic  # optional dependency

            client = anthropic.Anthropic()
        self.client = client
        self.model = model
        self.effort = effort
        self.max_tokens = max_tokens
        self.name = f"anthropic:{model}:effort-{effort}"

    def complete(self, system: str, prompt: str, schema: dict[str, Any] | None = None) -> str:
        output_config: dict[str, Any] = {"effort": self.effort}
        if schema is not None:
            output_config["format"] = {"type": "json_schema", "schema": schema}
        resp = self.client.beta.messages.create(
            model=self.model,
            max_tokens=self.max_tokens,
            system=system,
            messages=[{"role": "user", "content": prompt}],
            output_config=output_config,
            # On a policy decline, the API retries on a fallback model in the same call.
            betas=["server-side-fallback-2026-07-01"],
            fallbacks="default",
        )
        if resp.stop_reason == "refusal":
            category = getattr(resp.stop_details, "category", None)
            raise CompletionRefused(f"model refused (category: {category})")
        return "".join(b.text for b in resp.content if b.type == "text")


class CachedCompletion:
    """Wraps a Completion; identical (model, system, prompt, schema) requests are served
    from `cache_dir`. Delete the directory to force fresh calls."""

    def __init__(self, inner: Completion, cache_dir: Path) -> None:
        self.inner = inner
        self.cache_dir = cache_dir
        self.name = inner.name
        self.hits = 0
        self.misses = 0

    def complete(self, system: str, prompt: str, schema: dict[str, Any] | None = None) -> str:
        key = hashlib.sha256(
            json.dumps([self.inner.name, system, prompt, schema], sort_keys=True).encode()
        ).hexdigest()
        path = self.cache_dir / key[:2] / f"{key}.json"
        if path.exists():
            self.hits += 1
            return json.loads(path.read_text(encoding="utf-8"))["text"]
        self.misses += 1
        text = self.inner.complete(system, prompt, schema)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"model": self.inner.name, "text": text}), encoding="utf-8")
        return text


# ---------------------------------------------------------------- Gemini

GEMINI_API = "https://generativelanguage.googleapis.com/v1beta"


class QuotaExhausted(RuntimeError):
    """A daily (or otherwise non-retryable) quota is used up. Completed calls are in the
    cache, so rerunning later resumes where this stopped."""


def gemini_key(key_file: Path | None = None) -> str:
    """The Gemini API key, from `key_file`, else GEMINI_API_KEY / GOOGLE_API_KEY.
    The key is never logged or written anywhere by Klaude."""
    import os

    if key_file is not None:
        key = key_file.read_text(encoding="utf-8").strip()
    else:
        key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY") or ""
    if not key:
        raise RuntimeError(
            "No Gemini API key: set GEMINI_API_KEY, or pass --gemini-key-file with a file "
            "that contains only the key."
        )
    return key


class GeminiCompletion:
    """Google Gemini via its REST API (no extra dependency).

    Temperature 0 for repeatable verdicts. With a schema, JSON output is requested and
    the schema is stated in the prompt (the judge validates what comes back). Calls are
    paced (`min_interval` seconds apart, for free-tier per-minute limits) and retried on
    rate limits; a per-day quota raises QuotaExhausted instead of waiting.
    """

    def __init__(
        self,
        model: str,
        key: str,
        min_interval: float = 4.5,
        max_retries: int = 6,
        client: Any = None,
    ) -> None:
        import httpx

        self.model = model.removeprefix("models/")
        self._key = key
        self.min_interval = min_interval
        self.max_retries = max_retries
        self.client = client or httpx.Client(timeout=120)
        self.name = f"gemini:{self.model}"
        self._last = 0.0

    def __repr__(self) -> str:  # never show the key
        return f"GeminiCompletion(model={self.model!r})"

    def _post(self, body: dict[str, Any]) -> dict[str, Any]:
        import time

        url = f"{GEMINI_API}/models/{self.model}:generateContent"
        for attempt in range(self.max_retries + 1):
            wait = self.min_interval - (time.monotonic() - self._last)
            if wait > 0:
                time.sleep(wait)
            resp = self.client.post(url, json=body, headers={"x-goog-api-key": self._key})
            self._last = time.monotonic()
            if resp.status_code == 200:
                return resp.json()
            text = resp.text
            if resp.status_code == 429:
                if "PerDay" in text or "per day" in text.lower():
                    raise QuotaExhausted(f"{self.name}: daily quota reached")
                time.sleep(_retry_delay(text, attempt))
                continue
            if resp.status_code in (500, 502, 503, 504) and attempt < self.max_retries:
                time.sleep(min(60.0, 2.0 * 2**attempt))
                continue
            raise RuntimeError(f"{self.name}: HTTP {resp.status_code}: {text[:300]}")
        raise QuotaExhausted(f"{self.name}: still rate-limited after {self.max_retries} retries")

    def complete(self, system: str, prompt: str, schema: dict[str, Any] | None = None) -> str:
        config: dict[str, Any] = {"temperature": 0}
        if schema is not None:
            config["responseMimeType"] = "application/json"
            prompt += (
                "\n\nRespond with only a JSON object that matches this JSON Schema:\n"
                + json.dumps(schema)
            )
        data = self._post({
            "systemInstruction": {"parts": [{"text": system}]},
            "contents": [{"role": "user", "parts": [{"text": prompt}]}],
            "generationConfig": config,
        })  # fmt: skip
        block = (data.get("promptFeedback") or {}).get("blockReason")
        if block:
            raise CompletionRefused(f"prompt blocked ({block})")
        cands = data.get("candidates") or []
        if not cands:
            raise CompletionRefused("no candidates returned")
        cand = cands[0]
        if cand.get("finishReason") in ("SAFETY", "BLOCKLIST", "PROHIBITED_CONTENT", "RECITATION"):
            raise CompletionRefused(f"response blocked ({cand['finishReason']})")
        parts = (cand.get("content") or {}).get("parts") or []
        return "".join(p.get("text", "") for p in parts if not p.get("thought"))


def _retry_delay(text: str, attempt: int) -> float:
    """Seconds to wait after a 429: the server's RetryInfo delay if given, else backoff."""
    import re

    m = re.search(r'"retryDelay":\s*"(\d+(?:\.\d+)?)s"', text)
    return float(m.group(1)) + 1 if m else min(60.0, 5.0 * 2**attempt)


def gemini_models(key: str, client: Any = None) -> list[str]:
    """Models this key can call with generateContent (a free metadata call)."""
    import httpx

    client = client or httpx.Client(timeout=30)
    out, token = [], None
    while True:
        params = {"pageSize": 100, **({"pageToken": token} if token else {})}
        resp = client.get(f"{GEMINI_API}/models", params=params, headers={"x-goog-api-key": key})
        resp.raise_for_status()
        data = resp.json()
        out += [
            m["name"].removeprefix("models/")
            for m in data.get("models", [])
            if "generateContent" in m.get("supportedGenerationMethods", [])
        ]
        token = data.get("nextPageToken")
        if not token:
            return out


# ---------------------------------------------------------------- Ollama (local models)


class OllamaCompletion:
    """A model running locally in Ollama: free, offline, temperature 0 with a fixed seed.
    Thinking is switched off, so answers are the model's direct replies."""

    def __init__(
        self,
        model: str,
        url: str = "http://127.0.0.1:11434",
        num_ctx: int = 8192,
        client: Any = None,
    ) -> None:
        import httpx

        self.model = model
        self.url = url
        self.num_ctx = num_ctx
        self.client = client or httpx.Client(timeout=600)
        self.name = f"ollama:{model}"

    def complete(self, system: str, prompt: str, schema: dict[str, Any] | None = None) -> str:
        body: dict[str, Any] = {
            "model": self.model,
            "stream": False,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": prompt},
            ],
            "options": {"temperature": 0, "seed": 0, "num_ctx": self.num_ctx},
        }
        if self.model.startswith("qwen3:"):
            body["think"] = False
        if schema is not None:
            body["format"] = schema
        resp = self.client.post(f"{self.url}/api/chat", json=body)
        if resp.status_code != 200:
            raise RuntimeError(f"{self.name}: HTTP {resp.status_code}: {resp.text[:300]}")
        return resp.json()["message"]["content"]
