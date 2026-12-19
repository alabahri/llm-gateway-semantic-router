from __future__ import annotations

import hashlib
import math
import re
from collections import Counter

from app.models import ChatCompletionRequest, ModelTier, RouteDecision, RoutingPolicy

TOKEN_RE = re.compile(r"[a-z0-9_+#]+")

FRONTIER_SIGNALS = (
    "prove",
    "theorem",
    "distributed consensus",
    "raft",
    "linearizability",
    "deadlock",
    "race condition",
    "architecture",
    "trade-off",
    "security audit",
    "exploit",
    "cryptograph",
    "zero-downtime",
    "multi-region",
    "sql query plan",
    "explain analyze",
    "system design",
    "refactor",
)

BALANCED_SIGNALS = (
    "python",
    "typescript",
    "golang",
    "sql",
    "api",
    "debug",
    "unittest",
    "pytest",
    "dockerfile",
    "regex",
    "function",
    "json",
    "compare",
    "summarize",
    "draft",
)

TIER_EXEMPLARS: dict[ModelTier, str] = {
    ModelTier.FAST: (
        "hello hi thanks classify sentiment extract date yes no short translation "
        "faq format bullet list tag label greeting"
    ),
    ModelTier.BALANCED: (
        "write python function parse json unit test debug api endpoint explain code "
        "summarize article sql select join docker compose"
    ),
    ModelTier.FRONTIER: (
        "design distributed consensus raft linearizability security audit cryptographic "
        "protocol race condition deadlock multi region architecture trade off proof theorem"
    ),
}

TIER_COST_PER_1K_INPUT: dict[ModelTier, int] = {
    ModelTier.FAST: 150,       # $0.00015 / 1k input tokens
    ModelTier.BALANCED: 1_500, # $0.0015  / 1k input tokens
    ModelTier.FRONTIER: 15_000,# $0.015   / 1k input tokens
}

TIER_FALLBACK_CHAINS: dict[ModelTier, list[str]] = {
    ModelTier.FAST: ["groq-llama-8b", "openai-gpt4o-mini", "anthropic-haiku"],
    ModelTier.BALANCED: ["openai-gpt4o-mini", "anthropic-sonnet", "gemini-flash"],
    ModelTier.FRONTIER: ["anthropic-opus", "openai-o3", "gemini-pro"],
}


FRONTIER_RES = [
    (phrase, re.compile(r"\b" + re.escape(phrase) + r"\b", re.I))
    for phrase in FRONTIER_SIGNALS
]
BALANCED_RES = [
    (phrase, re.compile(r"\b" + re.escape(phrase) + r"\b", re.I))
    for phrase in BALANCED_SIGNALS
]


def _cosine_similarity(a: Counter[str], b: Counter[str]) -> float:
    if not a or not b:
        return 0.0
    common = set(a) & set(b)
    dot = sum(a[t] * b[t] for t in common)
    norm_a = math.sqrt(sum(v * v for v in a.values()))
    norm_b = math.sqrt(sum(v * v for v in b.values()))
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return dot / (norm_a * norm_b)


class SemanticRouter:
    """Deterministic complexity & intent router with canary bucketing."""

    def __init__(self, canary_percent: int = 10) -> None:
        self.canary_percent = canary_percent
        self._exemplars = {
            tier: Counter(TOKEN_RE.findall(text)) for tier, text in TIER_EXEMPLARS.items()
        }

    def estimate_tokens(self, text: str) -> int:
        return max(1, len(text) // 4)

    def canary_bucket(self, key: str) -> int:
        digest = hashlib.sha256(key.encode("utf-8")).digest()
        return int.from_bytes(digest[:4], "big") % 100

    def decide(self, req: ChatCompletionRequest, routing_key: str) -> RouteDecision:
        joined = "\n".join(m.content for m in req.messages)
        lower = joined.lower()
        tokens_est = self.estimate_tokens(joined)
        bucket = self.canary_bucket(routing_key)

        signals: list[str] = []
        score = 0.0

        # Length contribution
        if tokens_est > 800:
            score += 0.30
            signals.append(f"long_context:{tokens_est}tok")
        elif tokens_est > 180:
            score += 0.14
            signals.append(f"medium_context:{tokens_est}tok")

        # Tool-calling or code blocks increase reasoning demand
        if req.tools:
            score += 0.28
            signals.append(f"tool_calling:{len(req.tools)}")
        if "```" in joined:
            score += 0.20
            signals.append("code_block")
        if len(req.messages) >= 6:
            score += 0.12
            signals.append(f"multi_turn:{len(req.messages)}")

        for phrase, pat in FRONTIER_RES:
            if pat.search(lower):
                score += 0.26
                signals.append(f"frontier:{phrase}")
        balanced_score = 0.0
        for phrase, pat in BALANCED_RES:
            if pat.search(lower):
                balanced_score += 0.12
                signals.append(f"balanced:{phrase}")
        score += min(0.36, balanced_score)

        prompt_vec = Counter(TOKEN_RE.findall(lower))
        sims = {t: _cosine_similarity(prompt_vec, vec) for t, vec in self._exemplars.items()}
        best_sim_tier = max(sims, key=lambda t: sims[t])
        if sims[best_sim_tier] > 0.15:
            signals.append(f"centroid:{best_sim_tier.value}:{sims[best_sim_tier]:.2f}")
            if best_sim_tier == ModelTier.FRONTIER:
                score += 0.22
            elif best_sim_tier == ModelTier.BALANCED:
                score += 0.10

        score = min(1.0, round(score, 3))

        # Policy adjustments
        if req.routing_policy == RoutingPolicy.COST_OPTIMIZED:
            tier = ModelTier.FRONTIER if score >= 0.80 else (
                ModelTier.BALANCED if score >= 0.38 else ModelTier.FAST
            )
            reason = "cost-optimized thresholds"
        elif req.routing_policy == RoutingPolicy.LATENCY_OPTIMIZED:
            tier = ModelTier.FAST if score < 0.45 else ModelTier.BALANCED
            reason = "latency-optimized cap"
        else:
            if score >= 0.58:
                tier = ModelTier.FRONTIER
            elif score >= 0.22:
                tier = ModelTier.BALANCED
            else:
                tier = ModelTier.FAST
            reason = "auto semantic complexity scoring"

        # Explicit model pinning bypasses semantic tiering
        if req.model and req.model not in ("auto", "default"):
            candidates = [req.model]
            for c in TIER_FALLBACK_CHAINS[tier]:
                if c != req.model:
                    candidates.append(c)
            reason = f"pinned model {req.model} with {tier.value} fallbacks"
        else:
            candidates = list(TIER_FALLBACK_CHAINS[tier])
            if bucket < self.canary_percent and len(candidates) >= 2:
                candidates[0], candidates[1] = candidates[1], candidates[0]
                signals.append(f"canary_swap:bucket={bucket}")

        return RouteDecision(
            tier=tier,
            complexity_score=score,
            matched_signals=signals[:8],
            candidate_providers=candidates,
            canary_bucket=bucket,
            estimated_cost_per_1k_input_micro_usd=TIER_COST_PER_1K_INPUT[tier],
            baseline_frontier_cost_per_1k_input_micro_usd=TIER_COST_PER_1K_INPUT[
                ModelTier.FRONTIER
            ],
            reason=reason,
        )
