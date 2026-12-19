# ADR-001: Deterministic Semantic Tiering & EWMA Circuit Breakers

- **Status:** Accepted
- **Date:** 2026-12-19

## Context
Routing every LLM call to a frontier model burns 10–100x unnecessary API spend and increases tail latency. Conversely, adding an LLM-based classifier on the hot path adds 200–800ms of overhead and introduces an extra point of failure before the actual request begins.

## Decision
1. **Deterministic Sub-Millisecond Scoring:** Combine structural signals (token length, code blocks, tool schemas, multi-turn depth), phrase indicators, and TF cosine similarity against tier exemplars (`fast-tier`, `balanced-tier`, `frontier-tier`) to make routing decisions locally in under 1ms.
2. **Thread-Safe 3-State Circuit Breaker + EWMA Latency:** Every upstream provider maintains its own `CLOSED -> OPEN -> HALF_OPEN` state machine backed by a bounded outcome ring and exponentially weighted moving average latency (`alpha=0.25`).
3. **Micro-USD SQLite WAL Budget Ledger:** Avoid IEEE-754 floating-point drift by tracking all token costs and tenant ceilings in integer micro-USD (`1 USD = 1,000,000 micro-USD`).

## Consequences
- **Pros:** Predictable sub-millisecond routing overhead, zero external classifier outage risk, reproducible canary bucketing via SHA-256, and strict cost-ceiling enforcement.
- **Cons:** Semantic centroid matching is lexical rather than dense-embedding based; high-value enterprise workloads can plug an external embedding scorer behind `SemanticRouter.decide()` without changing the gateway contract.
