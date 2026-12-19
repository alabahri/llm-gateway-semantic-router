from __future__ import annotations

import threading
import time
from collections import deque
from typing import Literal

from app.models import ModelTier, ProviderHealth


class ProviderCircuitBreaker:
    """Thread-safe 3-state circuit breaker with EWMA latency tracking."""

    def __init__(
        self,
        provider: str,
        model: str,
        tier: ModelTier,
        input_micro_usd_per_1k: int,
        output_micro_usd_per_1k: int,
        error_threshold: float = 0.5,
        min_samples: int = 4,
        window_size: int = 20,
        open_seconds: float = 15.0,
        ewma_alpha: float = 0.25,
    ) -> None:
        self.provider = provider
        self.model = model
        self.tier = tier
        self.input_micro_usd_per_1k = input_micro_usd_per_1k
        self.output_micro_usd_per_1k = output_micro_usd_per_1k
        self.error_threshold = error_threshold
        self.min_samples = min_samples
        self.open_seconds = open_seconds
        self.ewma_alpha = ewma_alpha

        self._lock = threading.Lock()
        self._state: Literal["CLOSED", "OPEN", "HALF_OPEN"] = "CLOSED"
        self._open_until = 0.0
        self._outcomes: deque[bool] = deque(maxlen=window_size)
        self._ewma_latency_ms = 0.0
        self._total_requests = 0
        self._total_failures = 0

    def allow_request(self, now: float | None = None) -> bool:
        ts = time.monotonic() if now is None else now
        with self._lock:
            if self._state == "OPEN":
                if ts >= self._open_until:
                    self._state = "HALF_OPEN"
                    return True
                return False
            return True

    def record_success(self, latency_ms: float) -> None:
        with self._lock:
            self._total_requests += 1
            self._outcomes.append(True)
            if self._ewma_latency_ms == 0.0:
                self._ewma_latency_ms = latency_ms
            else:
                self._ewma_latency_ms = (
                    self.ewma_alpha * latency_ms + (1.0 - self.ewma_alpha) * self._ewma_latency_ms
                )
            if self._state == "HALF_OPEN":
                self._state = "CLOSED"
                self._outcomes.clear()
                self._outcomes.append(True)

    def record_failure(self, now: float | None = None) -> None:
        ts = time.monotonic() if now is None else now
        with self._lock:
            self._total_requests += 1
            self._total_failures += 1
            self._outcomes.append(False)

            if self._state == "HALF_OPEN":
                self._state = "OPEN"
                self._open_until = ts + self.open_seconds
                return

            if len(self._outcomes) >= self.min_samples:
                failures = sum(1 for ok in self._outcomes if not ok)
                err_rate = failures / len(self._outcomes)
                if err_rate >= self.error_threshold:
                    self._state = "OPEN"
                    self._open_until = ts + self.open_seconds

    def snapshot(self) -> ProviderHealth:
        with self._lock:
            if not self._outcomes:
                err_rate = 0.0
            else:
                err_rate = sum(1 for ok in self._outcomes if not ok) / len(self._outcomes)
            return ProviderHealth(
                provider=self.provider,
                model=self.model,
                tier=self.tier,
                state=self._state,
                ewma_latency_ms=round(self._ewma_latency_ms, 2),
                error_rate=round(err_rate, 3),
                total_requests=self._total_requests,
                total_failures=self._total_failures,
                input_micro_usd_per_1k=self.input_micro_usd_per_1k,
                output_micro_usd_per_1k=self.output_micro_usd_per_1k,
            )
