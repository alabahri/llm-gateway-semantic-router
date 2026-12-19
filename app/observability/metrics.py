from __future__ import annotations

import threading
from collections import Counter


class MetricsRegistry:
    """Thread-safe Prometheus text exposition registry for LLM gateway telemetry."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.requests: Counter[tuple[str, str, str]] = Counter()
        self.fallbacks_total = 0
        self.guardrail_blocks_total = 0
        self.pii_redactions_total = 0
        self.budget_rejections_total = 0
        self.estimated_savings_micro_usd = 0

    def inc_request(self, tier: str, provider: str, status: str) -> None:
        with self._lock:
            self.requests[(tier, provider, status)] += 1

    def inc_fallback(self, count: int = 1) -> None:
        with self._lock:
            self.fallbacks_total += count

    def inc_guardrail_block(self) -> None:
        with self._lock:
            self.guardrail_blocks_total += 1

    def inc_pii_redactions(self, count: int) -> None:
        with self._lock:
            self.pii_redactions_total += count

    def inc_budget_rejection(self) -> None:
        with self._lock:
            self.budget_rejections_total += 1

    def add_savings(self, micro_usd: int) -> None:
        if micro_usd > 0:
            with self._lock:
                self.estimated_savings_micro_usd += micro_usd

    def render_prometheus(self) -> str:
        lines = [
            "# HELP llm_gateway_requests_total Total chat completion requests by tier, provider, status.",
            "# TYPE llm_gateway_requests_total counter",
        ]
        with self._lock:
            for (tier, provider, status), value in sorted(self.requests.items()):
                lines.append(
                    f'llm_gateway_requests_total{{tier="{tier}",provider="{provider}",status="{status}"}} {value}'
                )
            lines.extend(
                [
                    "# HELP llm_gateway_fallbacks_total Total automatic provider failovers.",
                    "# TYPE llm_gateway_fallbacks_total counter",
                    f"llm_gateway_fallbacks_total {self.fallbacks_total}",
                    "# HELP llm_gateway_guardrail_blocks_total Blocked prompt-injection requests.",
                    "# TYPE llm_gateway_guardrail_blocks_total counter",
                    f"llm_gateway_guardrail_blocks_total {self.guardrail_blocks_total}",
                    "# HELP llm_gateway_pii_redactions_total Total PII items redacted across ingress/egress.",
                    "# TYPE llm_gateway_pii_redactions_total counter",
                    f"llm_gateway_pii_redactions_total {self.pii_redactions_total}",
                    "# HELP llm_gateway_budget_rejections_total Requests rejected for insufficient tenant budget.",
                    "# TYPE llm_gateway_budget_rejections_total counter",
                    f"llm_gateway_budget_rejections_total {self.budget_rejections_total}",
                    "# HELP llm_gateway_estimated_savings_micro_usd Estimated savings vs always-frontier routing.",
                    "# TYPE llm_gateway_estimated_savings_micro_usd counter",
                    f"llm_gateway_estimated_savings_micro_usd {self.estimated_savings_micro_usd}",
                ]
            )
        return "\n".join(lines) + "\n"
