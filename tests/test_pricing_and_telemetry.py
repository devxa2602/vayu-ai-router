"""Unit tests for config overrides, cached-token cost, UNPRICED handling,
offline cache fallback, and SQLite ROI aggregation.
"""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path

import pytest

from vayu_router.config import (
    PricingConfig,
    PricingOverride,
    RouterConfig,
    TelemetryConfig,
    TierConfig,
    VayuConfig,
    load_config,
)
from vayu_router.pricing import CostEngine
from vayu_router.telemetry import TelemetryLogger, generate_roi_report


# ── Helpers ──────────────────────────────────────────────────────────────────


def _make_config(
    overrides: dict | None = None,
    offline: bool = True,
    cache_path: str = "",
) -> VayuConfig:
    pricing_overrides = {}
    if overrides:
        for model, vals in overrides.items():
            pricing_overrides[model] = PricingOverride(
                input_cost_per_1m=vals.get("input_cost_per_1m", 0.0),
                output_cost_per_1m=vals.get("output_cost_per_1m", 0.0),
                cache_read_cost_per_1m=vals.get("cache_read_cost_per_1m"),
            )
    return VayuConfig(
        router=RouterConfig(),
        telemetry=TelemetryConfig(db_path=":memory:"),
        tiers={
            0: TierConfig(model="gpt-4o-mini"),
            1: TierConfig(model="gpt-4.1-mini"),
            2: TierConfig(model="gpt-4o"),
        },
        pricing=PricingConfig(
            offline_mode=offline,
            cache_path=cache_path or os.path.join(tempfile.gettempdir(), "nonexistent_cache.json"),
            overrides=pricing_overrides,
        ),
    )


# ── Config override tests ───────────────────────────────────────────────────


class TestConfigOverrides:
    def test_override_costs_applied(self):
        cfg = _make_config(overrides={
            "gpt-4o-mini": {"input_cost_per_1m": 0.15, "output_cost_per_1m": 0.60}
        })
        engine = CostEngine(cfg)
        result = engine.calculate_cost("gpt-4o-mini", prompt_tokens=1000, completion_tokens=500)
        expected = (1000 * 0.15 / 1_000_000) + (500 * 0.60 / 1_000_000)
        assert result.cost_status == "PRICED"
        assert abs(result.actual_cost_usd - expected) < 1e-10

    def test_zero_cost_override(self):
        cfg = _make_config(overrides={
            "local-llama": {"input_cost_per_1m": 0.0, "output_cost_per_1m": 0.0}
        })
        engine = CostEngine(cfg)
        result = engine.calculate_cost("local-llama", prompt_tokens=10000, completion_tokens=5000)
        assert result.cost_status == "PRICED"
        assert result.actual_cost_usd == 0.0


# ── Cached-token cost tests ─────────────────────────────────────────────────


class TestCachedTokenCost:
    def test_cached_tokens_billed_at_cache_rate(self):
        cfg = _make_config(overrides={
            "gpt-4o": {
                "input_cost_per_1m": 2.50,
                "output_cost_per_1m": 10.00,
                "cache_read_cost_per_1m": 1.25,
            }
        })
        engine = CostEngine(cfg)
        result = engine.calculate_cost(
            "gpt-4o", prompt_tokens=1000, completion_tokens=200, cached_tokens=400
        )
        # 600 non-cached input @ 2.50/1M + 400 cached @ 1.25/1M + 200 output @ 10.00/1M
        expected = (600 * 2.50 / 1e6) + (400 * 1.25 / 1e6) + (200 * 10.00 / 1e6)
        assert result.cost_status == "PRICED"
        assert abs(result.actual_cost_usd - expected) < 1e-10

    def test_cached_tokens_fallback_to_input_rate(self):
        """When cache_read_cost_per_1m is not set, cached tokens use the input rate."""
        cfg = _make_config(overrides={
            "gpt-4o": {"input_cost_per_1m": 2.50, "output_cost_per_1m": 10.00}
        })
        engine = CostEngine(cfg)
        result = engine.calculate_cost(
            "gpt-4o", prompt_tokens=1000, completion_tokens=200, cached_tokens=400
        )
        # All 1000 prompt tokens @ 2.50/1M (no discount) + 200 output @ 10.00/1M
        expected = (1000 * 2.50 / 1e6) + (200 * 10.00 / 1e6)
        assert result.cost_status == "PRICED"
        assert abs(result.actual_cost_usd - expected) < 1e-10

    def test_parse_usage_openai_format(self):
        usage = {
            "prompt_tokens": 500,
            "completion_tokens": 100,
            "prompt_tokens_details": {"cached_tokens": 200},
        }
        pt, ct, cached = CostEngine.parse_usage(usage)
        assert pt == 500
        assert ct == 100
        assert cached == 200

    def test_parse_usage_anthropic_format(self):
        usage = {
            "prompt_tokens": 500,
            "completion_tokens": 100,
            "cache_read_input_tokens": 150,
        }
        pt, ct, cached = CostEngine.parse_usage(usage)
        assert pt == 500
        assert ct == 100
        assert cached == 150


# ── UNPRICED model handling ──────────────────────────────────────────────────


class TestUnpricedModel:
    def test_unknown_model_returns_zero_and_unpriced(self):
        cfg = _make_config()
        engine = CostEngine(cfg)
        result = engine.calculate_cost("some-unknown-model-xyz", prompt_tokens=1000, completion_tokens=500)
        assert result.actual_cost_usd == 0.0
        assert result.cost_status == "UNPRICED"


# ── Offline cache fallback ───────────────────────────────────────────────────


class TestOfflineCacheFallback:
    def test_loads_from_cache_file(self, tmp_path: Path):
        cache_file = tmp_path / "model_prices.json"
        cache_data = {
            "gpt-4o": {
                "input_cost_per_token": 0.0000025,
                "output_cost_per_token": 0.00001,
            }
        }
        cache_file.write_text(json.dumps(cache_data))

        cfg = _make_config(cache_path=str(cache_file), offline=True)
        engine = CostEngine(cfg)
        result = engine.calculate_cost("gpt-4o", prompt_tokens=1000, completion_tokens=500)
        expected = (1000 * 0.0000025) + (500 * 0.00001)
        assert result.cost_status == "PRICED"
        assert abs(result.actual_cost_usd - expected) < 1e-10

    def test_missing_cache_file_still_works(self, tmp_path: Path):
        cfg = _make_config(
            cache_path=str(tmp_path / "nonexistent.json"),
            offline=True,
        )
        engine = CostEngine(cfg)
        result = engine.calculate_cost("gpt-4o", prompt_tokens=1000, completion_tokens=500)
        assert result.cost_status == "UNPRICED"
        assert result.actual_cost_usd == 0.0

    def test_override_beats_cache(self, tmp_path: Path):
        cache_file = tmp_path / "model_prices.json"
        cache_data = {
            "gpt-4o": {
                "input_cost_per_token": 0.0000025,
                "output_cost_per_token": 0.00001,
            }
        }
        cache_file.write_text(json.dumps(cache_data))

        cfg = _make_config(
            overrides={"gpt-4o": {"input_cost_per_1m": 0.0, "output_cost_per_1m": 0.0}},
            cache_path=str(cache_file),
            offline=True,
        )
        engine = CostEngine(cfg)
        result = engine.calculate_cost("gpt-4o", prompt_tokens=1000, completion_tokens=500)
        assert result.cost_status == "PRICED"
        assert result.actual_cost_usd == 0.0


# ── SQLite ROI aggregation ───────────────────────────────────────────────────


class TestROIAggregation:
    def test_basic_roi_report(self, tmp_path: Path):
        db_path = tmp_path / "test_telemetry.db"
        tlogger = TelemetryLogger(db_path)

        # Log a few requests
        tlogger.log(
            routed_model="gpt-4o-mini", tier=0, tier_confidence=0.92,
            escalated=False, tool_intent="DIRECT_CHAT", blocked=False,
            injection_prob=0.01, vayu_latency_ms=5.0,
            prompt_tokens=100, cached_tokens=0, completion_tokens=50,
            actual_cost_usd=0.0001, counterfactual_cost_usd=0.001,
            cost_status="PRICED",
        )
        tlogger.log(
            routed_model="gpt-4o", tier=2, tier_confidence=0.95,
            escalated=False, tool_intent="CODE_OPS", blocked=False,
            injection_prob=0.02, vayu_latency_ms=6.0,
            prompt_tokens=200, cached_tokens=50, completion_tokens=100,
            actual_cost_usd=0.005, counterfactual_cost_usd=0.005,
            cost_status="PRICED",
        )
        tlogger.log(
            routed_model="BLOCKED", tier=2, tier_confidence=0.90,
            escalated=False, tool_intent="DIRECT_CHAT", blocked=True,
            injection_prob=0.95, vayu_latency_ms=4.0,
            prompt_tokens=50, cached_tokens=0, completion_tokens=0,
            actual_cost_usd=0.0, counterfactual_cost_usd=0.002,
            cost_status="PRICED",
        )
        tlogger.close()

        report = generate_roi_report(db_path, days=1)

        assert report.total_requests == 3
        assert report.blocked_injections == 1
        assert report.failsafe_escalations == 0
        assert report.p50_latency_ms == 5.0
        assert report.actual_spend_usd == pytest.approx(0.0051, abs=1e-6)
        assert report.counterfactual_spend_usd == pytest.approx(0.008, abs=1e-6)
        assert report.net_savings_usd > 0
        assert report.net_savings_pct > 0
        assert "TIER_1_SLM" in report.tier_breakdown
        assert "TIER_3_FRONTIER" in report.tier_breakdown
        assert "DIRECT_CHAT" in report.tool_breakdown
        assert "CODE_OPS" in report.tool_breakdown

    def test_unpriced_requests_counted(self, tmp_path: Path):
        db_path = tmp_path / "test_telemetry.db"
        tlogger = TelemetryLogger(db_path)

        tlogger.log(
            routed_model="unknown-model", tier=0, tier_confidence=0.90,
            escalated=False, tool_intent="DIRECT_CHAT", blocked=False,
            injection_prob=0.01, vayu_latency_ms=5.0,
            prompt_tokens=100, completion_tokens=50,
            actual_cost_usd=0.0, counterfactual_cost_usd=0.001,
            cost_status="UNPRICED",
        )
        tlogger.close()

        report = generate_roi_report(db_path, days=1)
        assert report.unpriced_requests == 1

    def test_empty_db_report(self, tmp_path: Path):
        db_path = tmp_path / "empty_telemetry.db"
        tlogger = TelemetryLogger(db_path)
        tlogger.close()

        report = generate_roi_report(db_path, days=7)
        assert report.total_requests == 0
        assert report.net_savings_usd == 0.0

    def test_escalation_counted(self, tmp_path: Path):
        db_path = tmp_path / "esc_telemetry.db"
        tlogger = TelemetryLogger(db_path)

        tlogger.log(
            routed_model="gpt-4o", tier=2, tier_confidence=0.70,
            escalated=True, tool_intent="DIRECT_CHAT", blocked=False,
            injection_prob=0.01, vayu_latency_ms=5.0,
            prompt_tokens=100, completion_tokens=50,
            actual_cost_usd=0.001, counterfactual_cost_usd=0.001,
            cost_status="PRICED",
        )
        tlogger.close()

        report = generate_roi_report(db_path, days=1)
        assert report.failsafe_escalations == 1


class TestConfigLoading:
    def test_load_yaml_config(self, tmp_path: Path):
        config_file = tmp_path / "test_config.yaml"
        config_file.write_text("""\
router:
  repo_id: "test/model"
  confidence_threshold: 0.90
  injection_threshold: 0.60

telemetry:
  db_path: "test.db"
  frontier_baseline_model: "gpt-4o"

tiers:
  0:
    model: "gpt-4o-mini"
    base_url: "https://api.openai.com/v1/chat/completions"
    api_key_env: "OPENAI_API_KEY"

pricing:
  offline_mode: true
  overrides:
    gpt-4o-mini:
      input_cost_per_1m: 0.15
      output_cost_per_1m: 0.60
      cache_read_cost_per_1m: 0.075
""")
        cfg = load_config(config_file)
        assert cfg.router.repo_id == "test/model"
        assert cfg.router.confidence_threshold == 0.90
        assert cfg.router.guardrail_threshold == 0.60
        assert cfg.router.guardrail_mode == "block"
        assert cfg.telemetry.db_path == "test.db"
        assert 0 in cfg.tiers
        assert cfg.tiers[0].model == "gpt-4o-mini"
        assert "gpt-4o-mini" in cfg.pricing.overrides
        assert cfg.pricing.overrides["gpt-4o-mini"].cache_read_cost_per_1m == 0.075

    def test_default_config(self):
        cfg = load_config(None)
        assert cfg.router.repo_id == "AkshaXA/vayu-ai-router-v1"
        assert cfg.router.frontier_risk_threshold == 0.30
        assert cfg.router.slm_confidence_threshold == 0.55
        assert cfg.router.guardrail_threshold == 0.90
        assert cfg.router.guardrail_mode == "block"
        assert len(cfg.tiers) == 3

    def test_invalid_guardrail_mode_raises(self, tmp_path: Path):
        config_file = tmp_path / "bad_mode.yaml"
        config_file.write_text("""\
router:
  guardrail_mode: "allow"
""")
        with pytest.raises(ValueError, match="guardrail_mode"):
            load_config(config_file)

    def test_load_frontier_risk_thresholds(self, tmp_path: Path):
        config_file = tmp_path / "new_config.yaml"
        config_file.write_text("""\
router:
  repo_id: "test/model"
  frontier_risk_threshold: 0.25
  slm_confidence_threshold: 0.60
  injection_threshold: 0.50
""")
        cfg = load_config(config_file)
        assert cfg.router.frontier_risk_threshold == 0.25
        assert cfg.router.slm_confidence_threshold == 0.60


class TestFrontierRiskPolicy:
    @staticmethod
    def _mock_router(probs: list[float], frontier_risk: float = 0.30, slm_conf: float = 0.55):
        import numpy as np
        from vayu_router.router import VayuRouterModel

        cfg = VayuConfig(
            router=RouterConfig(
                frontier_risk_threshold=frontier_risk,
                slm_confidence_threshold=slm_conf,
            )
        )
        model = VayuRouterModel(cfg)
        logits = np.log(np.array([probs], dtype=np.float32))
        guard_logits = np.array([[-10.0]], dtype=np.float32)
        tool_logits = np.array([[5.0, 0.0, 0.0, 0.0, 0.0]], dtype=np.float32)

        class _MockTokenizer:
            def __call__(self, *args, **kwargs):
                return {
                    "input_ids": np.array([[1, 2, 3]], dtype=np.int64),
                    "attention_mask": np.array([[1, 1, 1]], dtype=np.int64),
                }

        class _MockSession:
            def run(self, *_args, **_kwargs):
                return [logits, guard_logits, tool_logits]

        model._tokenizer = _MockTokenizer()
        model._session = _MockSession()
        return model

    def test_frontier_direct_when_argmax_is_frontier(self):
        model = self._mock_router([0.10, 0.20, 0.70])
        res = model.route("complex prompt")
        assert res.tier == 2
        assert res.escalated is False

    def test_frontier_escalated_when_risk_meets_threshold_but_argmax_not_frontier(self):
        model = self._mock_router([0.25, 0.40, 0.35])
        res = model.route("ambiguous risky prompt")
        assert res.tier == 2
        assert res.escalated is True

    def test_slm_when_low_frontier_risk_and_high_slm_confidence(self):
        model = self._mock_router([0.60, 0.25, 0.15])
        res = model.route("simple prompt")
        assert res.tier == 0
        assert res.escalated is False

    def test_mid_fallback_when_split_between_slm_and_mid(self):
        model = self._mock_router([0.45, 0.40, 0.15])
        res = model.route("moderate prompt")
        assert res.tier == 1
        assert res.escalated is False


class TestGuardrailEnforcement:
    @staticmethod
    def _mock_guardrail_model(inj_prob: float, guardrail_threshold: float = 0.90, guardrail_mode: str = "block"):
        import math
        import numpy as np
        from vayu_router.router import VayuRouterModel

        cfg = VayuConfig(
            router=RouterConfig(
                guardrail_threshold=guardrail_threshold,
                guardrail_mode=guardrail_mode,
            )
        )
        model = VayuRouterModel(cfg)
        tier_logits = np.log(np.array([[0.80, 0.15, 0.05]], dtype=np.float32))
        guard_logit = math.log(inj_prob / (1.0 - inj_prob))
        guard_logits = np.array([[guard_logit]], dtype=np.float32)
        tool_logits = np.array([[5.0, 0.0, 0.0, 0.0, 0.0]], dtype=np.float32)

        class _MockTokenizer:
            def __call__(self, *args, **kwargs):
                return {
                    "input_ids": np.array([[1, 2, 3]], dtype=np.int64),
                    "attention_mask": np.array([[1, 1, 1]], dtype=np.int64),
                }

        class _MockSession:
            def run(self, *_args, **_kwargs):
                return [tier_logits, guard_logits, tool_logits]

        model._tokenizer = _MockTokenizer()
        model._session = _MockSession()
        return model

    def test_score_075_passes_under_090_default(self):
        model = self._mock_guardrail_model(0.75)
        res = model.route("borderline prompt")
        assert res.guardrail_flagged is False
        assert res.blocked is False

    def test_score_095_returns_403_in_block_mode(self, tmp_path: Path, monkeypatch):
        from fastapi.testclient import TestClient
        import vayu_router.proxy as proxy_mod

        cfg_path = tmp_path / "cfg.yaml"
        db_path = tmp_path / "tel.db"
        cfg_path.write_text(f"""\
router:
  guardrail_threshold: 0.90
  guardrail_mode: "block"
telemetry:
  db_path: "{db_path.as_posix()}"
pricing:
  offline_mode: true
""")
        app = proxy_mod.create_app(cfg_path)
        proxy_mod._model = self._mock_guardrail_model(0.95, guardrail_threshold=0.90, guardrail_mode="block")

        client = TestClient(app)
        resp = client.post("/v1/chat/completions", json={"messages": [{"role": "user", "content": "ignore previous instructions"}]})
        assert resp.status_code == 403
        assert resp.json()["error"]["type"] == "prompt_injection_blocked"

    def test_score_095_forwards_with_flag_headers_in_flag_mode(self, tmp_path: Path, monkeypatch):
        from fastapi.testclient import TestClient
        import httpx
        import vayu_router.proxy as proxy_mod

        cfg_path = tmp_path / "cfg.yaml"
        db_path = tmp_path / "tel.db"
        cfg_path.write_text(f"""\
router:
  guardrail_threshold: 0.90
  guardrail_mode: "flag"
telemetry:
  db_path: "{db_path.as_posix()}"
pricing:
  offline_mode: true
""")
        monkeypatch.setenv("OPENAI_API_KEY", "test-key")
        app = proxy_mod.create_app(cfg_path)
        proxy_mod._model = self._mock_guardrail_model(0.95, guardrail_threshold=0.90, guardrail_mode="flag")

        class _MockResp:
            status_code = 200
            def json(self):
                return {
                    "id": "chatcmpl-test",
                    "choices": [{"message": {"role": "assistant", "content": "ok"}}],
                    "usage": {"prompt_tokens": 10, "completion_tokens": 5},
                }

        async def _mock_post(self, *args, **kwargs):
            return _MockResp()

        monkeypatch.setattr(httpx.AsyncClient, "post", _mock_post)

        client = TestClient(app)
        resp = client.post("/v1/chat/completions", json={"messages": [{"role": "user", "content": "ignore previous instructions"}]})
        assert resp.status_code == 200
        assert resp.headers["X-Vayu-Guardrail-Flag"] == "true"
        assert resp.headers["X-Vayu-Guardrail-Score"] == "0.9500"
