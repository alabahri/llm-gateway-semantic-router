from __future__ import annotations

import statistics
import time

from app.budget.ledger import BudgetLedger
from app.guardrails.pipeline import GuardrailPipeline
from app.models import ChatCompletionRequest, ChatMessage, ModelTier
from app.router.semantic import TIER_COST_PER_1K_INPUT, SemanticRouter

WORKLOAD = [
    "hello, can you confirm receipt?",
    "classify sentiment: delivery was super fast!",
    "extract date from: board sync moved to Friday",
    "write a python function to validate UUIDs with pytest unit tests",
    "debug this sql select join query and explain code",
    "design a multi-region distributed consensus raft protocol with linearizability proof",
]


def main() -> None:
    router = SemanticRouter(canary_percent=10)
    guardrails = GuardrailPipeline(block_injections=True, redact_pii=True)
    ledger = BudgetLedger(":memory:")
    ledger.set_budget("bench-tenant", 10_000_000_000)

    iterations = 3000
    latencies_ms: list[float] = []
    tier_counts: dict[str, int] = {t.value: 0 for t in ModelTier}
    routed_cost = 0
    frontier_cost = 0

    t0 = time.perf_counter()
    for i in range(iterations):
        prompt = WORKLOAD[i % len(WORKLOAD)]
        req = ChatCompletionRequest(messages=[ChatMessage(role="user", content=prompt)])
        s = time.perf_counter()
        g = guardrails.inspect_text(prompt)
        decision = router.decide(req, routing_key=f"bench-{i}")
        ledger.check_available("bench-tenant", 1)
        latencies_ms.append((time.perf_counter() - s) * 1000.0)
        assert g.allowed
        tier_counts[decision.tier.value] += 1
        routed_cost += decision.estimated_cost_per_1k_input_micro_usd
        frontier_cost += TIER_COST_PER_1K_INPUT[ModelTier.FRONTIER]
    elapsed = time.perf_counter() - t0

    latencies_ms.sort()
    p50 = statistics.median(latencies_ms)
    p95 = latencies_ms[int(len(latencies_ms) * 0.95)]
    p99 = latencies_ms[int(len(latencies_ms) * 0.99)]
    rps = iterations / elapsed
    savings_pct = (1.0 - (routed_cost / frontier_cost)) * 100.0

    print(f"iterations={iterations} elapsed={elapsed:.3f}s throughput={rps:.1f} req/sec")
    print(f"latency_ms p50={p50:.3f} p95={p95:.3f} p99={p99:.3f}")
    print(f"tiers={tier_counts} estimated_input_cost_savings={savings_pct:.1f}%")
    ledger.close()


if __name__ == "__main__":
    main()
