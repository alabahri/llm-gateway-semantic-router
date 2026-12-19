from __future__ import annotations

from enum import Enum
from typing import Any, Literal

from pydantic import BaseModel, Field


class ModelTier(str, Enum):
    FAST = "fast-tier"
    BALANCED = "balanced-tier"
    FRONTIER = "frontier-tier"


class RoutingPolicy(str, Enum):
    AUTO = "auto"
    COST_OPTIMIZED = "cost-optimized"
    LATENCY_OPTIMIZED = "latency-optimized"


class ChatMessage(BaseModel):
    role: Literal["system", "user", "assistant", "tool"]
    content: str


class ChatCompletionRequest(BaseModel):
    model: str = Field(default="auto", description="Set 'auto' for semantic tier routing.")
    messages: list[ChatMessage] = Field(min_length=1)
    temperature: float = Field(default=0.2, ge=0.0, le=2.0)
    max_tokens: int = Field(default=512, ge=1, le=32768)
    stream: bool = False
    routing_policy: RoutingPolicy = RoutingPolicy.AUTO
    tenant_id: str | None = None
    tools: list[dict[str, Any]] | None = None


class Usage(BaseModel):
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    cost_micro_usd: int = 0


class ChatChoice(BaseModel):
    index: int = 0
    message: ChatMessage
    finish_reason: str = "stop"


class ChatCompletionResponse(BaseModel):
    id: str
    object: str = "chat.completion"
    created: int
    model: str
    choices: list[ChatChoice]
    usage: Usage
    router_metadata: dict[str, Any] = Field(default_factory=dict)


class RouteDecision(BaseModel):
    tier: ModelTier
    complexity_score: float
    matched_signals: list[str]
    candidate_providers: list[str]
    canary_bucket: int
    estimated_cost_per_1k_input_micro_usd: int
    baseline_frontier_cost_per_1k_input_micro_usd: int
    reason: str


class GuardrailViolation(BaseModel):
    rule: str
    severity: Literal["warn", "block"]
    detail: str


class GuardrailResult(BaseModel):
    allowed: bool
    sanitized_text: str
    pii_redactions: dict[str, int] = Field(default_factory=dict)
    violations: list[GuardrailViolation] = Field(default_factory=list)


class TenantBudgetRequest(BaseModel):
    limit_micro_usd: int = Field(gt=0)
    max_tokens_per_minute: int = Field(default=200_000, gt=0)


class ProviderHealth(BaseModel):
    provider: str
    model: str
    tier: ModelTier
    state: Literal["CLOSED", "OPEN", "HALF_OPEN"]
    ewma_latency_ms: float
    error_rate: float
    total_requests: int
    total_failures: int
    input_micro_usd_per_1k: int
    output_micro_usd_per_1k: int
