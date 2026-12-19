from __future__ import annotations

import json
import secrets
import time
from collections.abc import AsyncIterator

from fastapi import FastAPI, Header, HTTPException, Response
from fastapi.responses import PlainTextResponse, StreamingResponse

from app.budget.ledger import BudgetExceededError, BudgetLedger
from app.guardrails.pipeline import GuardrailPipeline
from app.models import (
    ChatChoice,
    ChatCompletionRequest,
    ChatCompletionResponse,
    ChatMessage,
    ModelTier,
    ProviderHealth,
    RouteDecision,
    TenantBudgetRequest,
    Usage,
)
from app.observability.metrics import MetricsRegistry
from app.providers.adapters import MockProviderAdapter, ProviderAdapter, ProviderError
from app.resilience.circuit_breaker import ProviderCircuitBreaker
from app.router.semantic import TIER_COST_PER_1K_INPUT, SemanticRouter


def default_breakers() -> dict[str, ProviderCircuitBreaker]:
    specs = [
        ("groq-llama-8b", "llama-3.3-8b", ModelTier.FAST, 150, 300),
        ("openai-gpt4o-mini", "gpt-4o-mini", ModelTier.BALANCED, 1_500, 6_000),
        ("anthropic-haiku", "claude-3-5-haiku", ModelTier.FAST, 800, 4_000),
        ("anthropic-sonnet", "claude-3-7-sonnet", ModelTier.BALANCED, 3_000, 15_000),
        ("gemini-flash", "gemini-2.5-flash", ModelTier.BALANCED, 300, 2_500),
        ("anthropic-opus", "claude-opus-4", ModelTier.FRONTIER, 15_000, 75_000),
        ("openai-o3", "o3", ModelTier.FRONTIER, 10_000, 40_000),
        ("gemini-pro", "gemini-2.5-pro", ModelTier.FRONTIER, 1_250, 10_000),
    ]
    return {
        name: ProviderCircuitBreaker(
            provider=name,
            model=model,
            tier=tier,
            input_micro_usd_per_1k=inp,
            output_micro_usd_per_1k=out,
        )
        for name, model, tier, inp, out in specs
    }


def _extract_trace_id(traceparent: str | None) -> str:
    if traceparent:
        parts = traceparent.split("-")
        if len(parts) >= 4 and len(parts[1]) == 32:
            return parts[1]
    return secrets.token_hex(16)


def create_app(
    adapter: ProviderAdapter | None = None,
    ledger: BudgetLedger | None = None,
    breakers: dict[str, ProviderCircuitBreaker] | None = None,
    router: SemanticRouter | None = None,
    guardrails: GuardrailPipeline | None = None,
) -> FastAPI:
    app = FastAPI(title="LLM Gateway & Semantic Router", version="1.0.0")
    app.state.adapter = adapter or MockProviderAdapter()
    app.state.ledger = ledger or BudgetLedger(":memory:")
    app.state.breakers = breakers or default_breakers()
    app.state.router = router or SemanticRouter(canary_percent=10)
    app.state.guardrails = guardrails or GuardrailPipeline(block_injections=True, redact_pii=True)
    app.state.metrics = MetricsRegistry()

    @app.get("/healthz")
    def healthz() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/metrics", response_class=PlainTextResponse)
    def metrics() -> str:
        return app.state.metrics.render_prometheus()

    @app.get("/v1/providers/health", response_model=list[ProviderHealth])
    def providers_health() -> list[ProviderHealth]:
        return [b.snapshot() for b in app.state.breakers.values()]

    @app.post("/v1/tenants/{tenant_id}/budget")
    def set_tenant_budget(tenant_id: str, body: TenantBudgetRequest) -> dict[str, object]:
        app.state.ledger.set_budget(tenant_id, body.limit_micro_usd)
        return {"tenant_id": tenant_id, "limit_micro_usd": body.limit_micro_usd}

    @app.get("/v1/tenants/{tenant_id}/usage")
    def get_tenant_usage(tenant_id: str) -> dict[str, object]:
        return app.state.ledger.get_usage(tenant_id)

    @app.post("/v1/route/explain", response_model=RouteDecision)
    def explain_route(
        req: ChatCompletionRequest,
        x_tenant_id: str | None = Header(default=None),
    ) -> RouteDecision:
        key = req.tenant_id or x_tenant_id or "anonymous"
        return app.state.router.decide(req, routing_key=f"{key}:{req.messages[-1].content[:64]}")

    @app.post("/v1/chat/completions", response_model=None)
    async def chat_completions(
        req: ChatCompletionRequest,
        response: Response,
        x_tenant_id: str | None = Header(default=None),
        traceparent: str | None = Header(default=None),
    ) -> ChatCompletionResponse | StreamingResponse:
        trace_id = _extract_trace_id(traceparent)
        tenant_id = req.tenant_id or x_tenant_id or "anonymous"

        # 1. Ingress guardrails: prompt-injection check + PII redaction.
        sanitized_messages: list[ChatMessage] = []
        total_redactions = 0
        for msg in req.messages:
            g = app.state.guardrails.inspect_text(
                msg.content, check_injection=(msg.role != "system")
            )
            if not g.allowed:
                app.state.metrics.inc_guardrail_block()
                app.state.metrics.inc_request("blocked", "guardrails", "400")
                raise HTTPException(
                    status_code=400,
                    detail={
                        "error": "request blocked by prompt-injection guardrail",
                        "trace_id": trace_id,
                        "violations": [v.model_dump() for v in g.violations],
                    },
                )
            total_redactions += sum(g.pii_redactions.values())
            sanitized_messages.append(ChatMessage(role=msg.role, content=g.sanitized_text))
        if total_redactions:
            app.state.metrics.inc_pii_redactions(total_redactions)

        # 2. Semantic complexity routing.
        routing_key = f"{tenant_id}:{sanitized_messages[-1].content[:64]}"
        decision = app.state.router.decide(req, routing_key=routing_key)

        # 3. Budget pre-flight check (micro-USD).
        est_prompt_tok = max(1, sum(len(m.content) for m in sanitized_messages) // 4)
        est_cost = max(
            1, (est_prompt_tok * decision.estimated_cost_per_1k_input_micro_usd) // 1000
        )
        try:
            app.state.ledger.check_available(tenant_id, est_cost)
        except BudgetExceededError as exc:
            app.state.metrics.inc_budget_rejection()
            app.state.metrics.inc_request(decision.tier.value, "budget", "402")
            raise HTTPException(
                status_code=402,
                detail={"error": str(exc), "trace_id": trace_id},
            ) from exc

        # 4. SSE streaming path with circuit-breaker failover on initial connect.
        if req.stream:
            selected_provider = None
            for idx, prov in enumerate(decision.candidate_providers):
                br = app.state.breakers.get(prov)
                if br and not br.allow_request():
                    continue
                selected_provider = prov
                if idx > 0:
                    app.state.metrics.inc_fallback(idx)
                break
            if selected_provider is None:
                raise HTTPException(status_code=503, detail="all tier providers circuit-open")

            br = app.state.breakers[selected_provider]

            async def event_stream() -> AsyncIterator[str]:
                start = time.perf_counter()
                try:
                    async for token in app.state.adapter.stream(
                        selected_provider, br.model, sanitized_messages, req.temperature, req.max_tokens
                    ):
                        chunk = {
                            "id": f"chatcmpl-{trace_id[:12]}",
                            "object": "chat.completion.chunk",
                            "model": br.model,
                            "choices": [{"index": 0, "delta": {"content": token}, "finish_reason": None}],
                        }
                        yield f"data: {json.dumps(chunk)}\n\n"
                    br.record_success((time.perf_counter() - start) * 1000.0)
                    app.state.metrics.inc_request(decision.tier.value, selected_provider, "200")
                    yield "data: [DONE]\n\n"
                except ProviderError as exc:
                    br.record_failure()
                    app.state.metrics.inc_request(decision.tier.value, selected_provider, "502")
                    yield f"data: {json.dumps({'error': str(exc)})}\n\n"

            return StreamingResponse(
                event_stream(),
                media_type="text/event-stream",
                headers={
                    "X-Router-Tier": decision.tier.value,
                    "X-Router-Provider": selected_provider,
                    "X-Trace-ID": trace_id,
                },
            )

        # 5. Non-streaming execution with ordered fallback chain + circuit breakers.
        last_err: Exception | None = None
        fallback_count = 0
        for prov in decision.candidate_providers:
            br = app.state.breakers.get(prov)
            if br is None or not br.allow_request():
                fallback_count += 1
                continue
            try:
                res = await app.state.adapter.complete(
                    prov, br.model, sanitized_messages, req.temperature, req.max_tokens
                )
                br.record_success(res.latency_ms)

                # Egress PII redaction.
                egress = app.state.guardrails.inspect_text(res.content, check_injection=False)
                egress_redactions = sum(egress.pii_redactions.values())
                if egress_redactions:
                    app.state.metrics.inc_pii_redactions(egress_redactions)

                actual_cost = max(
                    1,
                    (res.prompt_tokens * br.input_micro_usd_per_1k) // 1000
                    + (res.completion_tokens * br.output_micro_usd_per_1k) // 1000,
                )
                frontier_cost = max(
                    actual_cost,
                    (res.prompt_tokens * TIER_COST_PER_1K_INPUT[ModelTier.FRONTIER]) // 1000
                    + (res.completion_tokens * 75_000) // 1000,
                )
                app.state.metrics.add_savings(frontier_cost - actual_cost)
                remaining = app.state.ledger.record_spend(
                    tenant_id=tenant_id,
                    provider=prov,
                    tier=decision.tier.value,
                    prompt_tokens=res.prompt_tokens,
                    completion_tokens=res.completion_tokens,
                    cost_micro_usd=actual_cost,
                )
                if fallback_count > 0:
                    app.state.metrics.inc_fallback(fallback_count)
                app.state.metrics.inc_request(decision.tier.value, prov, "200")

                response.headers["X-Router-Tier"] = decision.tier.value
                response.headers["X-Router-Provider"] = prov
                response.headers["X-Router-Fallback-Count"] = str(fallback_count)
                response.headers["X-Trace-ID"] = trace_id
                if remaining >= 0:
                    response.headers["X-Budget-Remaining-MicroUSD"] = str(remaining)

                return ChatCompletionResponse(
                    id=f"chatcmpl-{trace_id[:12]}",
                    created=int(time.time()),
                    model=res.model,
                    choices=[
                        ChatChoice(message=ChatMessage(role="assistant", content=egress.sanitized_text))
                    ],
                    usage=Usage(
                        prompt_tokens=res.prompt_tokens,
                        completion_tokens=res.completion_tokens,
                        total_tokens=res.prompt_tokens + res.completion_tokens,
                        cost_micro_usd=actual_cost,
                    ),
                    router_metadata={
                        "tier": decision.tier.value,
                        "provider": prov,
                        "complexity_score": decision.complexity_score,
                        "fallback_count": fallback_count,
                        "trace_id": trace_id,
                        "pii_redacted": total_redactions + egress_redactions,
                    },
                )
            except ProviderError as exc:
                br.record_failure()
                last_err = exc
                fallback_count += 1

        app.state.metrics.inc_request(decision.tier.value, "exhausted", "503")
        raise HTTPException(
            status_code=503,
            detail={
                "error": "all providers in fallback chain failed or circuit-open",
                "last_error": str(last_err) if last_err else "circuit_open",
                "trace_id": trace_id,
            },
        )

    return app


app = create_app()
