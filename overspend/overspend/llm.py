"""One call to any service that speaks the OpenAI chat format."""
from __future__ import annotations

import json
import os

import httpx


class ModelUnavailable(Exception):
    pass


class Model:
    def __init__(self, url: str | None = None, name: str | None = None, key: str | None = None, timeout: float = 60):
        self.url = (url or os.environ.get("MODEL_URL", "")).rstrip("/")
        self.name = name or os.environ.get("MODEL_NAME", "")
        self.key = key or os.environ.get("MODEL_KEY", "")
        self.timeout = timeout
        # Services differ in which settings they accept, so MODEL_OPTIONS can replace these.
        self.options = json.loads(os.environ.get("MODEL_OPTIONS", "null")) or {
            "temperature": 0, "max_tokens": 300, "response_format": {"type": "json_object"}}

    @property
    def ready(self) -> bool:
        return bool(self.url and self.name)

    def __call__(self, messages: list[dict]) -> str:
        if not self.ready:
            raise ModelUnavailable("no model is set up")
        try:
            r = httpx.post(f"{self.url}/chat/completions", timeout=self.timeout,
                           headers={"Authorization": f"Bearer {self.key}"} if self.key else {},
                           json={"model": self.name, "messages": messages, **self.options})
            r.raise_for_status()
            return r.json()["choices"][0]["message"]["content"] or ""
        except (httpx.HTTPError, KeyError, IndexError, TypeError, ValueError) as e:
            raise ModelUnavailable(type(e).__name__) from e
