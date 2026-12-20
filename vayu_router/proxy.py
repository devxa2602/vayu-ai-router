"""FastAPI application exposing POST /v1/chat/completions, GET /v1/roi, and GET /health."""

from __future__ import annotations

import logging
import os
import time
from pathlib import Path
from typing import Any, Dict, Optional

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import JSONResponse

from vayu_router.config import VayuConfig, load_config
from vayu_router.pricing import CostEngine
from vayu_router.router import VayuRouterModel
from vayu_router.telemetry import TelemetryLogger, generate_roi_report

logger = logging.getLogger(__name__)

# ── Globals (populated by create_app) ────────────────────────────────────────
_config: Optional[VayuConfig] = None
_model: Optional[VayuRouterModel] = None
_cost_engine: Optional[CostEngine] = None
_telemetry: Optional[TelemetryLogger] = None


def create_app(config_path: str | Path | None = None) -> FastAPI:
    """Factory that builds the FastAPI app from a config file."""
    global _config, _model, _cost_engine, _telemetry

    _config = load_config(config_path)
    _model = VayuRouterModel(_config)
    _cost_engine = CostEngine(_config)
    _telemetry = TelemetryLogger(_config.telemetry.db_path)

    app = FastAPI(title="Vayu AI Router Gateway", version="1.0.0")

    @app.on_event("startup")
    async def _startup() -> None:
        assert _model is not None
        _model.load()

    @app.get("/health")
    async def health() -> Dict[str, Any]:
        return {
            "status": "ok",
            "model_loaded": _model.is_loaded if _model else False,
        }

    @app.post("/v1/chat/completions")
    async def chat_completions(request: Request) -> JSONResponse:
        assert _config is not None
        assert _model is not None
        assert _cost_engine is not None
        assert _telemetry is not None

        body: Dict[str, Any] = await request.json()
        messages = body.get("messages", [])

        # Build a single prompt string from messages
        prompt = "\n".join(
            m.get("content", "") for m in messages if isinstance(m, dict) and m.get("content")
        )
        if not prompt:
            raise HTTPException(status_code=400, detail="No prompt content found in messages.")

        # ── Route ────────────────────────────────────────────────────────
        result = _model.route(prompt)

        # ── Blocked injection ────────────────────────────────────────────
        if result.blocked:
            frontier_model = _config.telemetry.frontier_baseline_model
            # Rough prompt-token estimate (4 chars/token is a common approximation)
            est_prompt_tokens = max(1, len(prompt) // 4)
            cf_cost = _cost_engine.estimate_counterfactual(
                frontier_model, est_prompt_tokens, assumed_completion_tokens=150
            )
            _telemetry.log(
                routed_model="BLOCKED",
                tier=result.tier,
                tier_confidence=result.tier_confidence,
                escalated=result.escalated,
                tool_intent=result.tool_intent,
                blocked=True,
                injection_prob=result.injection_prob,
                vayu_latency_ms=result.latency_ms,
                prompt_tokens=est_prompt_tokens,
                actual_cost_usd=0.0,
                counterfactual_cost_usd=cf_cost,
                cost_status="PRICED",
            )
            return JSONResponse(
                status_code=403,
                content={
                    "error": {
                        "message": "Prompt injection detected and blocked by Vayu AI Router.",
                        "type": "prompt_injection_blocked",
                        "injection_probability": round(result.injection_prob, 4),
                    },
                    "vayu": {
                        "tier": result.tier_label,
                        "tool_intent": result.tool_intent,
                        "latency_ms": round(result.latency_ms, 2),
                        "chunks_evaluated": result.chunks_evaluated,
                        "long_context_mode": result.long_context_mode,
                    },
                },
                headers={
                    "X-Vayu-Routed-Model": "BLOCKED",
                    "X-Vayu-Tier-Confidence": f"{result.tier_confidence:.4f}",
                    "X-Vayu-Tool-Intent": result.tool_intent,
                    "X-Vayu-Latency-Ms": f"{result.latency_ms:.2f}",
                    "X-Vayu-Savings-Usd": f"{cf_cost:.6f}",
                    "X-Vayu-Guardrail-Flag": "true",
                    "X-Vayu-Guardrail-Score": f"{round(result.injection_prob, 4):.4f}",
                    "X-Vayu-Chunks": str(result.chunks_evaluated),
                },
            )

        # ── Forward to the tier's upstream LLM ───────────────────────────
        tier_cfg = _config.tiers.get(result.tier)
        if tier_cfg is None:
            raise HTTPException(status_code=500, detail=f"No tier config for tier {result.tier}")

        api_key = os.environ.get(tier_cfg.api_key_env, "")
        if not api_key:
            raise HTTPException(
                status_code=500,
                detail=f"API key env var {tier_cfg.api_key_env} is not set.",
            )

        import httpx

        forward_body = dict(body)
        forward_body["model"] = tier_cfg.model

        async with httpx.AsyncClient(timeout=120.0) as client:
            upstream_resp = await client.post(
                tier_cfg.base_url,
                json=forward_body,
                headers={
                    "Authorization": f"Bearer {api_key}",
                    "Content-Type": "application/json",
                },
            )

        upstream_data: Dict[str, Any] = upstream_resp.json()

        # ── Cost accounting ──────────────────────────────────────────────
        usage = upstream_data.get("usage", {})
        prompt_tokens, completion_tokens, cached_tokens = CostEngine.parse_usage(usage)

        cost_result = _cost_engine.calculate_cost(
            model=tier_cfg.model,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            cached_tokens=cached_tokens,
        )

        frontier_model = _config.telemetry.frontier_baseline_model
        cf_cost = _cost_engine.estimate_counterfactual(frontier_model, prompt_tokens, completion_tokens)

        _telemetry.log(
            routed_model=tier_cfg.model,
            tier=result.tier,
            tier_confidence=result.tier_confidence,
            escalated=result.escalated,
            tool_intent=result.tool_intent,
            blocked=False,
            injection_prob=result.injection_prob,
            vayu_latency_ms=result.latency_ms,
            prompt_tokens=prompt_tokens,
            cached_tokens=cached_tokens,
            completion_tokens=completion_tokens,
            actual_cost_usd=cost_result.actual_cost_usd,
            counterfactual_cost_usd=cf_cost,
            cost_status=cost_result.cost_status,
        )

        # ── Augment response with Vayu metadata ─────────────────────────
        savings_usd = cf_cost - cost_result.actual_cost_usd
        upstream_data["vayu"] = {
            "tier": result.tier_label,
            "tier_confidence": round(result.tier_confidence, 4),
            "escalated": result.escalated,
            "tool_intent": result.tool_intent,
            "injection_probability": round(result.injection_prob, 4),
            "latency_ms": round(result.latency_ms, 2),
            "actual_cost_usd": round(cost_result.actual_cost_usd, 6),
            "cost_status": cost_result.cost_status,
            "chunks_evaluated": result.chunks_evaluated,
            "long_context_mode": result.long_context_mode,
        }

        return JSONResponse(
            content=upstream_data,
            status_code=upstream_resp.status_code,
            headers={
                "X-Vayu-Routed-Model": tier_cfg.model,
                "X-Vayu-Tier-Confidence": f"{result.tier_confidence:.4f}",
                "X-Vayu-Tool-Intent": result.tool_intent,
                "X-Vayu-Latency-Ms": f"{result.latency_ms:.2f}",
                "X-Vayu-Savings-Usd": f"{savings_usd:.6f}",
                "X-Vayu-Guardrail-Flag": "true" if result.guardrail_flagged else "false",
                "X-Vayu-Guardrail-Score": f"{round(result.injection_prob, 4):.4f}",
                "X-Vayu-Chunks": str(result.chunks_evaluated),
            },
        )

    @app.get("/v1/roi")
    async def roi(days: int = Query(default=7, ge=1)) -> Dict[str, Any]:
        assert _config is not None
        report = generate_roi_report(_config.telemetry.db_path, days=days)
        return report.to_dict()

    return app
