# llm-gateway-semantic-router

[![CI](https://github.com/alabahri/llm-gateway-semantic-router/actions/workflows/ci.yml/badge.svg)](https://github.com/alabahri/llm-gateway-semantic-router/actions/workflows/ci.yml)
![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB?style=flat-square&logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-0.115-009688?style=flat-square&logo=fastapi&logoColor=white)
![License MIT](https://img.shields.io/badge/license-MIT-blue?style=flat-square)

OpenAI-compatible multi-provider LLM proxy and **deterministic semantic cost-aware router** built with **FastAPI**, **Python 3.12**, and **SQLite WAL**. Routes requests across `fast-tier`, `balanced-tier`, and `frontier-tier` models in **sub-millisecond latency (`0.093ms p50`)**, protects upstream calls with **EWMA latency + 3-state circuit breakers**, enforces **integer micro-USD tenant budgets**, and redacts PII (including Luhn-validated credit cards) across ingress and egress.

---

## Architecture

```mermaid
flowchart LR
    C[Client / Agent] -->|POST /v1/chat/completions| G[FastAPI LLM Gateway]
    G --> IN[Ingress Guardrails: Injection + PII Redaction]
    IN -->|400 Blocked| C
    IN --> SR[Semantic Router + SHA-256 Canary]
    SR --> BL[(SQLite WAL micro-USD Ledger)]
    BL -->|402 Quota Exhausted| C
    BL --> CB[3-State Circuit Breaker + EWMA Fallback Chain]
    CB --> P1[fast-tier: Groq / Haiku / Mini]
    CB --> P2[balanced-tier: Sonnet / Mini / Flash]
    CB --> P3[frontier-tier: Opus / o3 / Pro]
    P1 & P2 & P3 --> OUT[Egress PII Filter + SSE Streamer]
    OUT --> C
    G --> MET[Prometheus /metrics & W3C Trace ID]
```

## Key Engineering Highlights

- **Zero-LLM Routing Overhead:** Word-boundary phrase scoring, structural signals (token count, code blocks, tool schemas, multi-turn depth), and TF cosine similarity against tier exemplars route prompts deterministically without adding an external classifier round-trip.
- **Deterministic Canary Splits:** SHA-256 hash bucketing (`canary_percent`) deterministically swaps primary/secondary providers so A/B latency and quality tests stay sticky per tenant/prompt key.
- **EWMA Circuit Breakers & Ordered Failover:** Each provider tracks `CLOSED -> OPEN -> HALF_OPEN` state plus exponentially weighted latency (`alpha=0.25`) so degraded providers stop receiving traffic automatically.
- **Prompt-Injection & PII Guardrails:** Blocks override/exfiltration/jailbreak payloads on ingress and redacts emails, SSNs, API keys, phone numbers, and Luhn-validated credit card numbers on both ingress and egress.
- **Fintech-Grade Spend Controls:** Tracks every prompt/completion charge in integer micro-USD (`1 USD = 1,000,000 micro-USD`) inside a SQLite WAL ledger (`402 Payment Required` when exhausted).
- **Real SSE Streaming + W3C Tracing:** Supports `stream=true` (`text/event-stream`) and propagates W3C `traceparent` trace IDs plus `X-Router-Tier`, `X-Router-Provider`, `X-Router-Fallback-Count`, and `X-Budget-Remaining-MicroUSD` headers.

---

## Verified Benchmarks

Captured inside `python:3.12-slim` (3,000 full iterations: ingress guardrail scan + semantic routing decision + micro-USD budget pre-flight check):

```text
iterations=3000 elapsed=0.336s throughput=8923.6 req/sec
latency_ms p50=0.093 p95=0.174 p99=0.295
tiers={'fast-tier': 1500, 'balanced-tier': 1000, 'frontier-tier': 500} estimated_input_cost_savings=79.5%
```

Test & lint suite: `ruff check` **All checks passed**, `pytest -v` **10/10 passed in 1.05s**.

---

## API Reference

| Method & Path | Purpose |
|---|---|
| `POST /v1/chat/completions` | OpenAI-compatible completion proxy (`stream=false` JSON or `stream=true` SSE). |
| `POST /v1/route/explain` | Dry-run inspector returning tier, score, matched signals, canary bucket, and fallback chain. |
| `GET /v1/providers/health` | Live circuit-breaker state, error rate, and EWMA latency per provider. |
| `POST /v1/tenants/{tenant_id}/budget` | Set/update tenant micro-USD spend ceiling. |
| `GET /v1/tenants/{tenant_id}/usage` | Retrieve spent/remaining micro-USD and total tokens. |
| `GET /metrics` | Prometheus metrics including `llm_gateway_estimated_savings_micro_usd`. |
| `GET /healthz` | Liveness probe. |

---

## Quickstart

```bash
pip install -r requirements.txt
ruff check app tests benchmarks
pytest -v
python benchmarks/router_bench.py

# Start gateway server
uvicorn app.main:app --host 0.0.0.0 --port 8000
```

## Design Decisions

See [ADR-001: Deterministic Semantic Tiering & EWMA Circuit Breakers](docs/ADR-001-ewma-circuit-breaker-and-semantic-tiers.md).

## License

MIT — Copyright (c) 2026 Ala Bahri.
