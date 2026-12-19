from pathlib import Path

import pytest

from app.budget.ledger import BudgetExceededError, BudgetLedger
from app.models import ModelTier
from app.resilience.circuit_breaker import ProviderCircuitBreaker


def test_circuit_breaker_open_half_open_close_cycle() -> None:
    cb = ProviderCircuitBreaker(
        provider="p1",
        model="m1",
        tier=ModelTier.FAST,
        input_micro_usd_per_1k=100,
        output_micro_usd_per_1k=200,
        error_threshold=0.5,
        min_samples=2,
        open_seconds=10.0,
    )
    assert cb.allow_request(now=0.0)
    cb.record_failure(now=0.0)
    cb.record_failure(now=1.0)
    assert cb.snapshot().state == "OPEN"
    assert not cb.allow_request(now=5.0)
    # Half-open probe allowed after cooldown
    assert cb.allow_request(now=12.0)
    assert cb.snapshot().state == "HALF_OPEN"
    cb.record_success(latency_ms=42.5)
    snap = cb.snapshot()
    assert snap.state == "CLOSED"
    assert snap.ewma_latency_ms == 42.5


def test_budget_ledger_sqlite_persistence_and_enforcement(tmp_path: Path) -> None:
    db_file = tmp_path / "budgets.sqlite"
    ledger = BudgetLedger(str(db_file))
    ledger.set_budget("acme", limit_micro_usd=1_000)
    assert ledger.check_available("acme", 400) == 1_000
    rem = ledger.record_spend("acme", "groq-llama-8b", "fast-tier", 100, 50, 600)
    assert rem == 400
    ledger.close()

    reloaded = BudgetLedger(str(db_file))
    usage = reloaded.get_usage("acme")
    assert usage["spent_micro_usd"] == 600
    assert usage["remaining_micro_usd"] == 400
    with pytest.raises(BudgetExceededError):
        reloaded.check_available("acme", 500)
    reloaded.close()
