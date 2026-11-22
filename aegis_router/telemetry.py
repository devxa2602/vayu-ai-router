"""SQLite WAL-mode telemetry logger & ROI aggregator."""

from __future__ import annotations

import sqlite3
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional


_CREATE_TABLE = """
CREATE TABLE IF NOT EXISTS routing_logs (
    id                    INTEGER PRIMARY KEY AUTOINCREMENT,
    ts                    REAL    NOT NULL,
    routed_model          TEXT    NOT NULL,
    tier                  INTEGER NOT NULL,
    tier_confidence       REAL    NOT NULL,
    escalated             INTEGER NOT NULL DEFAULT 0,
    tool_intent           TEXT    NOT NULL DEFAULT '',
    blocked               INTEGER NOT NULL DEFAULT 0,
    injection_prob        REAL    NOT NULL DEFAULT 0.0,
    aegis_latency_ms      REAL    NOT NULL DEFAULT 0.0,
    prompt_tokens         INTEGER NOT NULL DEFAULT 0,
    cached_tokens         INTEGER NOT NULL DEFAULT 0,
    completion_tokens     INTEGER NOT NULL DEFAULT 0,
    actual_cost_usd       REAL    NOT NULL DEFAULT 0.0,
    counterfactual_cost_usd REAL  NOT NULL DEFAULT 0.0,
    cost_status           TEXT    NOT NULL DEFAULT 'PRICED'
);
"""


class TelemetryLogger:
    """Append-only SQLite logger in WAL mode."""

    def __init__(self, db_path: str | Path) -> None:
        self._db_path = str(db_path)
        self._conn: Optional[sqlite3.Connection] = None
        self._ensure_db()

    def _ensure_db(self) -> None:
        self._conn = sqlite3.connect(self._db_path, check_same_thread=False)
        self._conn.execute("PRAGMA journal_mode=WAL;")
        self._conn.execute(_CREATE_TABLE)
        self._conn.commit()

    def log(
        self,
        *,
        routed_model: str,
        tier: int,
        tier_confidence: float,
        escalated: bool,
        tool_intent: str,
        blocked: bool,
        injection_prob: float,
        aegis_latency_ms: float,
        prompt_tokens: int = 0,
        cached_tokens: int = 0,
        completion_tokens: int = 0,
        actual_cost_usd: float = 0.0,
        counterfactual_cost_usd: float = 0.0,
        cost_status: str = "PRICED",
    ) -> None:
        assert self._conn is not None
        self._conn.execute(
            """
            INSERT INTO routing_logs (
                ts, routed_model, tier, tier_confidence, escalated,
                tool_intent, blocked, injection_prob, aegis_latency_ms,
                prompt_tokens, cached_tokens, completion_tokens,
                actual_cost_usd, counterfactual_cost_usd, cost_status
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                time.time(),
                routed_model,
                tier,
                tier_confidence,
                int(escalated),
                tool_intent,
                int(blocked),
                injection_prob,
                aegis_latency_ms,
                prompt_tokens,
                cached_tokens,
                completion_tokens,
                actual_cost_usd,
                counterfactual_cost_usd,
                cost_status,
            ),
        )
        self._conn.commit()

    def close(self) -> None:
        if self._conn:
            self._conn.close()
            self._conn = None


# ── ROI aggregator ───────────────────────────────────────────────────────────


@dataclass
class ROIReport:
    days: int
    total_requests: int
    blocked_injections: int
    failsafe_escalations: int
    p50_latency_ms: float
    p95_latency_ms: float
    p99_latency_ms: float
    actual_spend_usd: float
    counterfactual_spend_usd: float
    net_savings_usd: float
    net_savings_pct: float
    tier_breakdown: Dict[str, Dict[str, Any]]
    tool_breakdown: Dict[str, Dict[str, Any]]
    unpriced_requests: int

    def to_dict(self) -> Dict[str, Any]:
        return {
            "days": self.days,
            "total_requests": self.total_requests,
            "blocked_injections": self.blocked_injections,
            "failsafe_escalations": self.failsafe_escalations,
            "latency_ms": {
                "p50": round(self.p50_latency_ms, 2),
                "p95": round(self.p95_latency_ms, 2),
                "p99": round(self.p99_latency_ms, 2),
            },
            "actual_spend_usd": round(self.actual_spend_usd, 6),
            "counterfactual_spend_usd": round(self.counterfactual_spend_usd, 6),
            "net_savings_usd": round(self.net_savings_usd, 6),
            "net_savings_pct": round(self.net_savings_pct, 2),
            "tier_breakdown": self.tier_breakdown,
            "tool_breakdown": self.tool_breakdown,
            "unpriced_requests": self.unpriced_requests,
        }


_TIER_NAMES = {0: "TIER_1_SLM", 1: "TIER_2_MID", 2: "TIER_3_FRONTIER"}


def generate_roi_report(db_path: str | Path, days: int = 7) -> ROIReport:
    """Query the SQLite DB and produce an ROI report for the last *days* days."""
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    cutoff = time.time() - days * 86400

    rows = conn.execute("SELECT * FROM routing_logs WHERE ts >= ? ORDER BY ts", (cutoff,)).fetchall()
    conn.close()

    total = len(rows)
    if total == 0:
        return ROIReport(
            days=days, total_requests=0, blocked_injections=0,
            failsafe_escalations=0, p50_latency_ms=0.0, p95_latency_ms=0.0,
            p99_latency_ms=0.0, actual_spend_usd=0.0,
            counterfactual_spend_usd=0.0, net_savings_usd=0.0,
            net_savings_pct=0.0, tier_breakdown={}, tool_breakdown={},
            unpriced_requests=0,
        )

    blocked = sum(1 for r in rows if r["blocked"])
    escalated = sum(1 for r in rows if r["escalated"])
    unpriced = sum(1 for r in rows if r["cost_status"] == "UNPRICED")

    latencies = sorted(r["aegis_latency_ms"] for r in rows)

    def _percentile(data: List[float], pct: float) -> float:
        if not data:
            return 0.0
        k = (len(data) - 1) * pct / 100.0
        f = int(k)
        c = f + 1
        if c >= len(data):
            return data[f]
        return data[f] + (k - f) * (data[c] - data[f])

    p50 = _percentile(latencies, 50)
    p95 = _percentile(latencies, 95)
    p99 = _percentile(latencies, 99)

    actual = sum(r["actual_cost_usd"] for r in rows)
    counterfactual = sum(r["counterfactual_cost_usd"] for r in rows)
    savings = counterfactual - actual
    savings_pct = (savings / counterfactual * 100) if counterfactual > 0 else 0.0

    # Tier breakdown
    tier_map: Dict[str, Dict[str, Any]] = {}
    for r in rows:
        tier_name = _TIER_NAMES.get(r["tier"], f"TIER_{r['tier']}")
        if tier_name not in tier_map:
            tier_map[tier_name] = {"requests": 0, "actual_cost_usd": 0.0, "counterfactual_cost_usd": 0.0}
        tier_map[tier_name]["requests"] += 1
        tier_map[tier_name]["actual_cost_usd"] = round(tier_map[tier_name]["actual_cost_usd"] + r["actual_cost_usd"], 6)
        tier_map[tier_name]["counterfactual_cost_usd"] = round(
            tier_map[tier_name]["counterfactual_cost_usd"] + r["counterfactual_cost_usd"], 6
        )

    # Tool breakdown
    tool_map: Dict[str, Dict[str, Any]] = {}
    for r in rows:
        tool = r["tool_intent"] or "UNKNOWN"
        if tool not in tool_map:
            tool_map[tool] = {"requests": 0, "actual_cost_usd": 0.0, "counterfactual_cost_usd": 0.0}
        tool_map[tool]["requests"] += 1
        tool_map[tool]["actual_cost_usd"] = round(tool_map[tool]["actual_cost_usd"] + r["actual_cost_usd"], 6)
        tool_map[tool]["counterfactual_cost_usd"] = round(
            tool_map[tool]["counterfactual_cost_usd"] + r["counterfactual_cost_usd"], 6
        )

    return ROIReport(
        days=days,
        total_requests=total,
        blocked_injections=blocked,
        failsafe_escalations=escalated,
        p50_latency_ms=p50,
        p95_latency_ms=p95,
        p99_latency_ms=p99,
        actual_spend_usd=actual,
        counterfactual_spend_usd=counterfactual,
        net_savings_usd=savings,
        net_savings_pct=savings_pct,
        tier_breakdown=tier_map,
        tool_breakdown=tool_map,
        unpriced_requests=unpriced,
    )
