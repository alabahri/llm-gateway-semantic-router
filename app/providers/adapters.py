from __future__ import annotations

import json
import time
from collections.abc import AsyncIterator
from dataclasses import dataclass
from typing import Protocol

import httpx

from app.models import ChatMessage


class ProviderError(Exception):
    """Raised when an upstream LLM provider fails or times out."""


@dataclass
class ProviderResult:
    content: str
    prompt_tokens: int
    completion_tokens: int
    model: str
    latency_ms: float


class ProviderAdapter(Protocol):
    async def complete(
        self,
        provider: str,
        model: str,
        messages: list[ChatMessage],
        temperature: float,
        max_tokens: int,
    ) -> ProviderResult: ...

    async def stream(
        self,
        provider: str,
        model: str,
        messages: list[ChatMessage],
        temperature: float,
        max_tokens: int,
    ) -> AsyncIterator[str]: ...


class MockProviderAdapter:
    """Deterministic provider simulator for offline E2E, chaos, and failover tests."""

    def __init__(self, fail_providers: set[str] | None = None) -> None:
        self.fail_providers: set[str] = set(fail_providers or set())
        self.calls: list[str] = []

    async def complete(
        self,
        provider: str,
        model: str,
        messages: list[ChatMessage],
        temperature: float,
        max_tokens: int,
    ) -> ProviderResult:
        start = time.perf_counter()
        self.calls.append(provider)
        if provider in self.fail_providers:
            raise ProviderError(f"upstream {provider} returned 503 Service Unavailable")
        last_user = next((m.content for m in reversed(messages) if m.role == "user"), "")
        content = f"[{provider}/{model}] Processed ({len(last_user)} chars): {last_user[:120]}"
        prompt_tokens = max(1, sum(len(m.content) for m in messages) // 4)
        completion_tokens = max(1, len(content) // 4)
        latency_ms = max(0.5, (time.perf_counter() - start) * 1000.0 + 4.0)
        return ProviderResult(
            content=content,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            model=model,
            latency_ms=latency_ms,
        )

    async def stream(
        self,
        provider: str,
        model: str,
        messages: list[ChatMessage],
        temperature: float,
        max_tokens: int,
    ) -> AsyncIterator[str]:
        res = await self.complete(provider, model, messages, temperature, max_tokens)
        words = res.content.split(" ")
        for idx, word in enumerate(words):
            suffix = "" if idx == len(words) - 1 else " "
            yield word + suffix


class OpenAICompatibleAdapter:
    """Async httpx adapter supporting OpenAI, OpenRouter, Groq, or vLLM endpoints."""

    def __init__(self, base_url: str, api_key: str, timeout_s: float = 30.0) -> None:
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.timeout_s = timeout_s

    async def complete(
        self,
        provider: str,
        model: str,
        messages: list[ChatMessage],
        temperature: float,
        max_tokens: int,
    ) -> ProviderResult:
        start = time.perf_counter()
        headers = {"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"}
        payload = {
            "model": model,
            "messages": [m.model_dump() for m in messages],
            "temperature": temperature,
            "max_tokens": max_tokens,
            "stream": False,
        }
        try:
            async with httpx.AsyncClient(timeout=self.timeout_s) as client:
                resp = await client.post(
                    f"{self.base_url}/chat/completions", headers=headers, json=payload
                )
                resp.raise_for_status()
                data = resp.json()
        except httpx.HTTPError as exc:
            raise ProviderError(f"{provider} HTTP error: {exc}") from exc

        usage = data.get("usage", {})
        content = data["choices"][0]["message"]["content"]
        return ProviderResult(
            content=content,
            prompt_tokens=int(usage.get("prompt_tokens", 0)),
            completion_tokens=int(usage.get("completion_tokens", 0)),
            model=data.get("model", model),
            latency_ms=(time.perf_counter() - start) * 1000.0,
        )

    async def stream(
        self,
        provider: str,
        model: str,
        messages: list[ChatMessage],
        temperature: float,
        max_tokens: int,
    ) -> AsyncIterator[str]:
        headers = {"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"}
        payload = {
            "model": model,
            "messages": [m.model_dump() for m in messages],
            "temperature": temperature,
            "max_tokens": max_tokens,
            "stream": True,
        }
        async with httpx.AsyncClient(timeout=self.timeout_s) as client:
            async with client.stream(
                "POST", f"{self.base_url}/chat/completions", headers=headers, json=payload
            ) as resp:
                if resp.status_code >= 400:
                    raise ProviderError(f"{provider} stream returned {resp.status_code}")
                async for line in resp.aiter_lines():
                    if not line.startswith("data: "):
                        continue
                    raw = line[6:].strip()
                    if raw == "[DONE]":
                        break
                    chunk = json.loads(raw)
                    delta = chunk["choices"][0].get("delta", {}).get("content")
                    if delta:
                        yield delta
