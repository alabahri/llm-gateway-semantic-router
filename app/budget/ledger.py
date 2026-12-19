from __future__ import annotations

import sqlite3
import threading
import time


class BudgetExceededError(Exception):
    """Raised when a tenant exceeds its micro-USD spend budget."""


class BudgetLedger:
    """Thread-safe SQLite WAL micro-USD spend ledger per tenant."""

    def __init__(self, db_path: str = ":memory:") -> None:
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(db_path, check_same_thread=False)
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.execute(
            """
            CREATE TABLE IF NOT EXISTS tenant_budgets (
                tenant_id TEXT PRIMARY KEY,
                limit_micro_usd INTEGER NOT NULL,
                spent_micro_usd INTEGER NOT NULL DEFAULT 0,
                total_tokens INTEGER NOT NULL DEFAULT 0,
                updated_at INTEGER NOT NULL
            )
            """
        )
        self._conn.execute(
            """
            CREATE TABLE IF NOT EXISTS spend_events (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                tenant_id TEXT NOT NULL,
                provider TEXT NOT NULL,
                tier TEXT NOT NULL,
                prompt_tokens INTEGER NOT NULL,
                completion_tokens INTEGER NOT NULL,
                cost_micro_usd INTEGER NOT NULL,
                created_at INTEGER NOT NULL
            )
            """
        )
        self._conn.commit()

    def set_budget(self, tenant_id: str, limit_micro_usd: int) -> None:
        now = int(time.time())
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO tenant_budgets (tenant_id, limit_micro_usd, spent_micro_usd, total_tokens, updated_at)
                VALUES (?, ?, 0, 0, ?)
                ON CONFLICT(tenant_id) DO UPDATE SET
                    limit_micro_usd = excluded.limit_micro_usd,
                    updated_at = excluded.updated_at
                """,
                (tenant_id, limit_micro_usd, now),
            )
            self._conn.commit()

    def check_available(self, tenant_id: str, estimated_cost_micro_usd: int) -> int | None:
        """Returns remaining micro-USD if allowed (or None if tenant has no cap)."""
        with self._lock:
            row = self._conn.execute(
                "SELECT limit_micro_usd, spent_micro_usd FROM tenant_budgets WHERE tenant_id = ?",
                (tenant_id,),
            ).fetchone()
            if row is None:
                return None
            limit_u, spent_u = row
            remaining = limit_u - spent_u
            if remaining < estimated_cost_micro_usd:
                raise BudgetExceededError(
                    f"tenant {tenant_id!r} remaining {remaining} micro-USD < estimated {estimated_cost_micro_usd}"
                )
            return remaining

    def record_spend(
        self,
        tenant_id: str,
        provider: str,
        tier: str,
        prompt_tokens: int,
        completion_tokens: int,
        cost_micro_usd: int,
    ) -> int:
        now = int(time.time())
        total_tokens = prompt_tokens + completion_tokens
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO spend_events (
                    tenant_id, provider, tier, prompt_tokens, completion_tokens, cost_micro_usd, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (tenant_id, provider, tier, prompt_tokens, completion_tokens, cost_micro_usd, now),
            )
            row = self._conn.execute(
                "SELECT limit_micro_usd, spent_micro_usd FROM tenant_budgets WHERE tenant_id = ?",
                (tenant_id,),
            ).fetchone()
            if row is not None:
                self._conn.execute(
                    """
                    UPDATE tenant_budgets
                    SET spent_micro_usd = spent_micro_usd + ?,
                        total_tokens = total_tokens + ?,
                        updated_at = ?
                    WHERE tenant_id = ?
                    """,
                    (cost_micro_usd, total_tokens, now, tenant_id),
                )
                self._conn.commit()
                return max(0, row[0] - (row[1] + cost_micro_usd))
            self._conn.commit()
            return -1

    def get_usage(self, tenant_id: str) -> dict[str, int | str | None]:
        with self._lock:
            row = self._conn.execute(
                "SELECT limit_micro_usd, spent_micro_usd, total_tokens FROM tenant_budgets WHERE tenant_id = ?",
                (tenant_id,),
            ).fetchone()
            if row is None:
                ev = self._conn.execute(
                    "SELECT COALESCE(SUM(cost_micro_usd), 0), COALESCE(SUM(prompt_tokens + completion_tokens), 0) "
                    "FROM spend_events WHERE tenant_id = ?",
                    (tenant_id,),
                ).fetchone()
                return {
                    "tenant_id": tenant_id,
                    "limit_micro_usd": None,
                    "spent_micro_usd": int(ev[0]),
                    "remaining_micro_usd": None,
                    "total_tokens": int(ev[1]),
                }
            return {
                "tenant_id": tenant_id,
                "limit_micro_usd": int(row[0]),
                "spent_micro_usd": int(row[1]),
                "remaining_micro_usd": max(0, int(row[0]) - int(row[1])),
                "total_tokens": int(row[2]),
            }

    def close(self) -> None:
        with self._lock:
            self._conn.close()
