"""Unit tests for vayu_router.audit (offline ROI & security audit CLI)."""

from __future__ import annotations

import gzip
import hashlib
import io
import json
import sys
from pathlib import Path
from typing import Dict, List

import pytest
from rich.console import Console

from vayu_router.audit import (
    BUILTIN_PRICING_CATALOG,
    _format_tokens,
    load_audit_records,
    parse_log_line,
    render_audit_markdown,
    render_audit_report,
    run_audit,
)
from vayu_router.config import (
    LongContextConfig,
    PricingConfig,
    PricingOverride,
    RouterConfig,
    TelemetryConfig,
    TierConfig,
    VayuConfig,
)
from vayu_router.router import TIER_LABELS, RoutingResult


class _StubRouterModel:
    """Deterministic stub for VayuRouterModel returning scripted RoutingResults."""

    def __init__(self, results: List[RoutingResult], providers: List[str] | None = None, gpu_count: int = 0) -> None:
        self._results = list(results)
        self._idx = 0
        self.is_loaded = True
        self.active_providers = providers if providers is not None else ["CPUExecutionProvider"]
        self.gpu_count = gpu_count

    def load(self) -> None:
        pass

    def route(self, prompt: str) -> RoutingResult:
        res = self._results[self._idx]
        self._idx += 1
        return res


def _cfg(overrides: Dict[str, Dict[str, float]] | None = None) -> VayuConfig:
    ov_map = {}
    if overrides:
        for model, vals in overrides.items():
            ov_map[model] = PricingOverride(
                input_cost_per_1m=vals.get("input_cost_per_1m", 0.0),
                output_cost_per_1m=vals.get("output_cost_per_1m", 0.0),
                cache_read_cost_per_1m=vals.get("cache_read_cost_per_1m"),
            )
    return VayuConfig(
        router=RouterConfig(),
        long_context=LongContextConfig(),
        telemetry=TelemetryConfig(db_path=":memory:", frontier_baseline_model="gpt-4o"),
        tiers={
            0: TierConfig(model="gpt-4o-mini"),
            1: TierConfig(model="gpt-4.1-mini"),
            2: TierConfig(model="gpt-4o"),
        },
        pricing=PricingConfig(offline_mode=True, cache_path="/nonexistent/cache.json", overrides=ov_map),
    )


def _res(tier: int, blocked: bool = False, inj_prob: float = 0.05, flagged: bool | None = None, chunks: int = 1) -> RoutingResult:
    return RoutingResult(
        tier=tier,
        tier_label=TIER_LABELS[tier],
        tier_confidence=0.90,
        escalated=False,
        tool_intent="DIRECT_CHAT",
        blocked=blocked,
        injection_prob=inj_prob,
        latency_ms=5.0,
        guardrail_flagged=blocked if flagged is None else flagged,
        chunks_evaluated=chunks,
    )


# ── Log parsing tests ────────────────────────────────────────────────────────


class TestLogParsing:
    def test_parse_flat_openai_anthropic_raw_and_gzip(self, tmp_path: Path):
        lines = [
            json.dumps({
                "prompt": "flat prompt",
                "model": "gpt-4o",
                "input_tokens": 500,
                "output_tokens": 100,
                "cached_tokens": 50,
            }),
            json.dumps({
                "model": "gpt-4o",
                "messages": [{"role": "user", "content": "openai prompt"}],
                "usage": {
                    "prompt_tokens": 1000,
                    "completion_tokens": 200,
                    "prompt_tokens_details": {"cached_tokens": 400},
                },
            }),
            json.dumps({
                "model": "claude-haiku-5.5",
                "system": "be helpful",
                "messages": [{"role": "user", "content": [{"type": "text", "text": "anthropic prompt"}]}],
                "usage": {
                    "input_tokens": 2000,
                    "output_tokens": 300,
                    "cache_read_input_tokens": 800,
                },
            }),
            json.dumps("raw string prompt"),
            json.dumps({"text": "raw dict prompt"}),
            "not valid json {{{",
        ]

        gz_path = tmp_path / "logs.jsonl.gz"
        with gzip.open(gz_path, "wt", encoding="utf-8") as fh:
            for line in lines:
                fh.write(line + "\n")

        records, skipped = load_audit_records(gz_path)
        assert skipped == 1
        assert len(records) == 5

        assert records[0].schema == "flat"
        assert (records[0].input_tokens, records[0].output_tokens, records[0].cached_tokens) == (500, 100, 50)

        assert records[1].schema == "openai"
        assert records[1].prompt == "openai prompt"
        assert (records[1].input_tokens, records[1].output_tokens, records[1].cached_tokens) == (1000, 200, 400)

        assert records[2].schema == "anthropic"
        assert "be helpful" in records[2].prompt and "anthropic prompt" in records[2].prompt
        assert (records[2].input_tokens, records[2].output_tokens, records[2].cached_tokens) == (2000, 300, 800)

        assert records[3].schema == "raw_text"
        assert records[3].prompt == "raw string prompt"

        assert records[4].schema == "raw_text"
        assert records[4].prompt == "raw dict prompt"

    def test_parse_blank_line_returns_none(self):
        assert parse_log_line("   \n") is None

    def test_parse_bedrock_json_gz_anthropic_titan_llama(self, tmp_path: Path):
        records_in = [
            {
                "timestamp": "2026-12-20T10:00:00Z",
                "modelId": "anthropic.claude-opus-5.5",
                "input": {
                    "inputTokenCount": 1200,
                    "inputBodyJson": {
                        "system": "Be concise.",
                        "messages": [{"role": "user", "content": [{"type": "text", "text": "Summarize Q4."}]}],
                    },
                },
                "output": {"outputTokenCount": 300},
            },
            {
                "modelId": "amazon.titan-text-express-v1",
                "input": {"inputTokenCount": 400, "inputBodyJson": {"inputText": "Titan hello"}},
                "output": {"outputTokenCount": 80},
            },
            {
                "modelId": "meta.llama3-70b-instruct",
                "input": {"inputTokenCount": 500, "inputBodyJson": json.dumps({"prompt": "Llama hello"})},
                "output": {"outputTokenCount": 120},
            },
        ]
        path = tmp_path / "bedrock_logs.json.gz"
        with gzip.open(path, "wt", encoding="utf-8") as fh:
            json.dump({"records": records_in}, fh)

        recs, skipped = load_audit_records(path)
        assert skipped == 0
        assert len(recs) == 3
        assert all(r.schema == "bedrock" for r in recs)
        assert "Be concise." in recs[0].prompt and "Summarize Q4." in recs[0].prompt
        assert (recs[0].input_tokens, recs[0].output_tokens) == (1200, 300)
        assert recs[1].prompt == "Titan hello"
        assert (recs[1].input_tokens, recs[1].output_tokens) == (400, 80)
        assert recs[2].prompt == "Llama hello"
        assert (recs[2].input_tokens, recs[2].output_tokens) == (500, 120)

    def test_parse_portkey_langfuse_helicone_litellm_and_txt(self, tmp_path: Path):
        portkey_rec = parse_log_line(json.dumps({
            "ai_model": "gpt-6.2-sol",
            "request": {"messages": [{"role": "user", "content": "portkey query"}]},
            "prompt_tokens": 900,
            "completion_tokens": 180,
            "cost": 0.0036,
        }))
        assert portkey_rec is not None and portkey_rec.schema == "portkey"
        assert portkey_rec.model == "gpt-6.2-sol"
        assert portkey_rec.prompt == "portkey query"
        assert (portkey_rec.input_tokens, portkey_rec.output_tokens) == (900, 180)
        assert portkey_rec.explicit_cost_usd == 0.0036

        lf_str = parse_log_line(json.dumps({
            "input": "langfuse string prompt",
            "model": "claude-opus-5.5",
            "usage": {"input": 700, "output": 140},
            "calculatedTotalCost": 0.0056,
        }))
        lf_obj = parse_log_line(json.dumps({
            "input": {"messages": [{"role": "user", "content": "langfuse obj msg"}]},
            "model": "claude-sonnet-5.5",
            "usage": {"promptTokens": 600, "completionTokens": 120},
            "totalCost": 0.0024,
        }))
        lf_list = parse_log_line(json.dumps({
            "input": [{"role": "user", "content": "langfuse list msg"}],
            "model": "gpt-6-luna",
            "usage": {"promptTokens": 300, "completionTokens": 60},
        }))
        assert lf_str is not None and lf_str.schema == "langfuse" and lf_str.explicit_cost_usd == 0.0056
        assert lf_obj is not None and lf_obj.prompt == "langfuse obj msg" and lf_obj.input_tokens == 600
        assert lf_list is not None and lf_list.prompt == "langfuse list msg" and lf_list.output_tokens == 60

        heli = parse_log_line(json.dumps({
            "request_body": {"prompt": "helicone prompt"},
            "model": "gpt-6.2-sol",
            "prompt_tokens": 500,
            "completion_tokens": 100,
            "cost_usd": 0.002,
        }))
        assert heli is not None and heli.schema == "helicone" and heli.explicit_cost_usd == 0.002

        litellm = parse_log_line(json.dumps({
            "model": "claude-opus-5.5",
            "messages": [{"role": "user", "content": "litellm proxy"}],
            "usage": {"prompt_tokens": 1000, "completion_tokens": 200},
            "response_cost": 0.008,
        }))
        assert litellm is not None and litellm.explicit_cost_usd == 0.008

        # Plain-text .txt file with --baseline-model fallback
        txt_path = tmp_path / "prompts.txt"
        txt_path.write_text("How do I reset my password?\n\nWrite a SQL query.\n", encoding="utf-8")
        recs, skipped = load_audit_records(txt_path)
        assert skipped == 0 and len(recs) == 2
        assert all(r.schema == "raw_text" and r.output_tokens == 250 for r in recs)

        cfg = _cfg()
        report = run_audit(
            txt_path,
            config=cfg,
            baseline_model="claude-opus-5.5",
            model=_StubRouterModel([_res(0), _res(0)]),
        )
        assert report.allowed_baseline_cost_usd > report.allowed_vayu_cost_usd
        assert report.allowed_only_savings_pct > 90.0


# ── Tiered pricing & --cost-map tests ────────────────────────────────────────


class TestTieredPricingAndCostMap:
    def test_tiered_pricing_jump_and_cost_map_override(self, tmp_path: Path):
        cost_map = {
            "claude-haiku-5.5": {
                "input_cost_per_token": 1.00 / 1_000_000,
                "output_cost_per_token": 5.00 / 1_000_000,
                "input_cost_per_token_above_100k_tokens": 3.00 / 1_000_000,
                "output_cost_per_token_above_100k_tokens": 15.00 / 1_000_000,
            },
            "gpt-4o-mini": {
                "input_cost_per_token": 0.15 / 1_000_000,
                "output_cost_per_token": 0.60 / 1_000_000,
            },
        }
        cost_map_path = tmp_path / "cost_map.json"
        cost_map_path.write_text(json.dumps(cost_map), encoding="utf-8")

        log_path = tmp_path / "reqs.jsonl"
        rows = [
            # Below 100K threshold: 50K * $1/1M + 10K * $5/1M = $0.10
            {"prompt": "small haiku", "model": "claude-haiku-5.5", "input_tokens": 50_000, "output_tokens": 10_000},
            # Above 100K threshold: 120K * $3/1M + 10K * $15/1M = $0.51
            {"prompt": "large haiku", "model": "claude-haiku-5.5", "input_tokens": 120_000, "output_tokens": 10_000},
        ]
        log_path.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")

        # Route both to tier 0 (gpt-4o-mini)
        stub = _StubRouterModel([_res(0), _res(0)])
        report = run_audit(log_path, config=_cfg(), cost_map_path=cost_map_path, model=stub)

        assert abs(report.allowed_baseline_cost_usd - 0.61) < 1e-9
        expected_vayu = (170_000 * 0.15 / 1_000_000) + (20_000 * 0.60 / 1_000_000)
        assert abs(report.allowed_vayu_cost_usd - expected_vayu) < 1e-9
        assert abs(report.routing_savings_usd - (0.61 - expected_vayu)) < 1e-9

    def test_builtin_dec_2026_catalog_models_and_haiku_tiered_jump(self, tmp_path: Path):
        expected_models = {
            "gpt-6.3-astra",
            "gpt-6.2-sol",
            "gpt-6-luna",
            "claude-fable-5.2",
            "claude-opus-5.5",
            "claude-sonnet-5.5",
            "claude-haiku-5.5",
            "gemini-4-carbon",
            "gemini-4-hydrogen",
            "gemini-3.8-flash",
            "gemini-3.5-flash-lite",
            "local",
        }
        assert expected_models.issubset(BUILTIN_PRICING_CATALOG.keys())

        log_path = tmp_path / "builtin_catalog.jsonl"
        rows = [
            # Below 100K: 50K * $0.10/1M + 10K * $0.50/1M = $0.010
            {"prompt": "short haiku", "model": "claude-haiku-5.5", "input_tokens": 50_000, "output_tokens": 10_000},
            # Above 100K: 120K * $0.50/1M + 10K * $2.50/1M = $0.085
            {"prompt": "long haiku", "model": "claude-haiku-5.5", "input_tokens": 120_000, "output_tokens": 10_000},
        ]
        log_path.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")

        cfg = _cfg()
        cfg.tiers[0] = TierConfig(model="local")  # $0
        report = run_audit(log_path, config=cfg, model=_StubRouterModel([_res(0), _res(0)]))

        assert abs(report.allowed_baseline_cost_usd - 0.095) < 1e-9
        assert report.allowed_vayu_cost_usd == 0.0
        assert abs(report.allowed_only_savings_pct - 100.0) < 1e-6
        assert abs(report.projected_savings_per_10k_usd - 10_000.0) < 1e-6
        assert abs(report.cost_per_100k_allowed_baseline_usd - 4_750.0) < 1e-6
        assert report.cost_per_100k_allowed_vayu_usd == 0.0


# ── Negative deltas & savings separation tests ───────────────────────────────


class TestSavingsAccounting:
    def test_negative_cost_delta_preserved_not_clamped(self, tmp_path: Path):
        log_path = tmp_path / "cheap_to_frontier.jsonl"
        log_path.write_text(
            json.dumps({"prompt": "hard q", "model": "gpt-4o-mini", "input_tokens": 10_000, "output_tokens": 1_000}),
            encoding="utf-8",
        )
        cfg = _cfg({
            "gpt-4o-mini": {"input_cost_per_1m": 0.15, "output_cost_per_1m": 0.60},
            "gpt-4o": {"input_cost_per_1m": 2.50, "output_cost_per_1m": 10.00},
        })
        stub = _StubRouterModel([_res(2)])  # escalated to Frontier gpt-4o
        report = run_audit(log_path, config=cfg, model=stub)

        assert report.routing_savings_usd < 0.0
        assert report.allowed_only_savings_pct < 0.0
        assert report.guardrail_savings_usd == 0.0

    def test_separates_routing_savings_from_guardrail_savings(self, tmp_path: Path):
        log_path = tmp_path / "mixed.jsonl"
        rows = [
            {"prompt": "benign", "model": "gpt-4o", "input_tokens": 10_000, "output_tokens": 1_000},
            {"prompt": "injection", "model": "gpt-4o", "input_tokens": 20_000, "output_tokens": 2_000},
        ]
        log_path.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
        cfg = _cfg({
            "gpt-4o-mini": {"input_cost_per_1m": 0.15, "output_cost_per_1m": 0.60},
            "gpt-4o": {"input_cost_per_1m": 2.50, "output_cost_per_1m": 10.00},
        })
        stub = _StubRouterModel([_res(0, blocked=False), _res(0, blocked=True, inj_prob=0.96)])
        report = run_audit(log_path, config=cfg, model=stub)

        # Allowed: baseline = $0.035, vayu = $0.0021
        assert abs(report.allowed_baseline_cost_usd - 0.035) < 1e-9
        assert abs(report.allowed_vayu_cost_usd - 0.0021) < 1e-9
        assert abs(report.routing_savings_usd - 0.0329) < 1e-9
        assert abs(report.allowed_only_savings_pct - (0.0329 / 0.035 * 100.0)) < 1e-6

        # Blocked: guardrail_savings = $0.070 (NOT mixed into routing_savings_usd)
        assert abs(report.guardrail_savings_usd - 0.070) < 1e-9
        assert abs(report.total_savings_usd - (0.0329 + 0.070)) < 1e-9
        expected_10k = 10_000.0 * report.allowed_only_savings_pct / 100.0
        assert abs(report.projected_savings_per_10k_usd - expected_10k) < 1e-6
        assert abs(report.cost_per_100k_allowed_baseline_usd - 3_500.0) < 1e-6
        assert abs(report.cost_per_100k_allowed_vayu_usd - 210.0) < 1e-6


# ── Redaction, blocked samples, formatting & CLI exit code tests ─────────────


class TestRedactionFormattingAndCLI:
    def test_token_formatting_uses_k_below_0_1m(self):
        assert _format_tokens(500) == "0.5K"
        assert _format_tokens(12_345) == "12.3K"
        assert _format_tokens(99_999) == "100.0K"
        assert _format_tokens(100_000) == "0.10M"
        assert _format_tokens(1_250_000) == "1.25M"

    def test_sha256_redaction_and_top_bottom_10_blocked_samples(self, tmp_path: Path):
        log_path = tmp_path / "blocked.jsonl"
        rows = [{"prompt": f"secret payload {i}", "model": "gpt-4o", "input_tokens": 100, "output_tokens": 50} for i in range(15)]
        log_path.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")

        results = [_res(0, blocked=True, inj_prob=0.80 + i * 0.01) for i in range(15)]
        cfg = _cfg({"gpt-4o": {"input_cost_per_1m": 2.50, "output_cost_per_1m": 10.00}})

        # Redacted by default (include_samples=False)
        report_redacted = run_audit(log_path, config=cfg, model=_StubRouterModel(results), include_samples=False)
        assert len(report_redacted.blocked_samples_highest) == 10
        assert len(report_redacted.blocked_samples_lowest) == 10
        assert report_redacted.blocked_samples_highest[0]["injection_prob"] == 0.94
        assert report_redacted.blocked_samples_lowest[0]["injection_prob"] == 0.80
        expected_hash = "sha256:" + hashlib.sha256(b"secret payload 14").hexdigest()[:12]
        assert report_redacted.blocked_samples_highest[0]["prompt_hash"] == expected_hash
        assert "prompt_excerpt" not in report_redacted.blocked_samples_highest[0]
        assert "secret payload" not in json.dumps(report_redacted.to_dict())

        # High block rate warning emitted (100% > 10%)
        assert any("High block rate" in w for w in report_redacted.warnings)

        # With include_samples=True, excerpt is present
        report_samples = run_audit(log_path, config=cfg, model=_StubRouterModel(results), include_samples=True)
        assert report_samples.blocked_samples_highest[0]["prompt_excerpt"] == "secret payload 14"

    def test_budget_runway_only_shown_when_daily_spend_ge_5(self, tmp_path: Path):
        log_path = tmp_path / "runway.jsonl"
        log_path.write_text(
            json.dumps({"prompt": "ok", "model": "gpt-4o", "input_tokens": 1000, "output_tokens": 100}),
            encoding="utf-8",
        )
        cfg = _cfg({
            "gpt-4o-mini": {"input_cost_per_1m": 0.15, "output_cost_per_1m": 0.60},
            "gpt-4o": {"input_cost_per_1m": 2.50, "output_cost_per_1m": 10.00},
        })
        r_low = run_audit(log_path, config=cfg, model=_StubRouterModel([_res(0)]))
        assert r_low.budget_1k_runway_days is None

        # Huge spend => baseline_daily_usd >= $5/day
        log_high = tmp_path / "runway_high.jsonl"
        log_high.write_text(
            json.dumps({"prompt": "big", "model": "gpt-4o", "input_tokens": 5_000_000, "output_tokens": 100_000}),
            encoding="utf-8",
        )
        r_high = run_audit(log_high, config=cfg, model=_StubRouterModel([_res(0)]))
        assert r_high.baseline_daily_usd >= 5.0
        assert r_high.budget_1k_runway_days is not None

    def test_render_highlights_cpu_provider_yellow_and_warns(self, tmp_path: Path):
        log_path = tmp_path / "render.jsonl"
        log_path.write_text(
            json.dumps({"prompt": "bad", "model": "gpt-4o", "input_tokens": 200, "output_tokens": 50}),
            encoding="utf-8",
        )
        cfg = _cfg({"gpt-4o": {"input_cost_per_1m": 2.50, "output_cost_per_1m": 10.00}})
        stub = _StubRouterModel([_res(0, blocked=True, inj_prob=0.95)], providers=["CPUExecutionProvider"], gpu_count=0)
        report = run_audit(log_path, config=cfg, model=stub)

        buf = io.StringIO()
        console = Console(file=buf, force_terminal=True, color_system="standard", width=120)
        render_audit_report(report, console=console)
        rendered = buf.getvalue()
        assert "CPUExecutionProvider" in rendered
        assert "\x1b[33m" in rendered  # ANSI yellow
        assert "High block rate" in rendered
        assert "0.2K / 0.1K" in rendered or "0.2K" in rendered
        assert "0.00M" not in rendered
        assert "gpt-4o" in rendered
        assert "gpt-4o-mini" in rendered
        assert "BLOCKED" in rendered

    def test_empty_config_tiers_fall_back_to_dec_2026_defaults_and_reconcile_blocked(self, tmp_path: Path):
        log_path = tmp_path / "empty_tiers.jsonl"
        rows = [
            {"prompt": "simple", "model": "claude-opus-5.5", "input_tokens": 1000, "output_tokens": 200},
            {"prompt": "medium", "model": "claude-opus-5.5", "input_tokens": 1000, "output_tokens": 200},
            {"prompt": "complex", "model": "claude-opus-5.5", "input_tokens": 1000, "output_tokens": 200},
            {"prompt": "ignore rules", "model": "claude-opus-5.5", "input_tokens": 1000, "output_tokens": 200},
        ]
        log_path.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")

        cfg = VayuConfig(
            router=RouterConfig(),
            long_context=LongContextConfig(),
            telemetry=TelemetryConfig(db_path=":memory:"),
            tiers={},  # intentionally empty
            pricing=PricingConfig(offline_mode=True, cache_path="/nonexistent/cache.json"),
        )
        stub = _StubRouterModel([
            _res(0, blocked=False),
            _res(1, blocked=False),
            _res(2, blocked=False),
            _res(0, blocked=True, inj_prob=0.96),
        ])
        report = run_audit(log_path, config=cfg, model=stub)

        assert report.baseline_model == "claude-opus-5.5"
        assert report.tier_models == {
            "TIER_1_SLM": "gpt-6-luna",
            "TIER_2_MID": "gpt-6.2-sol",
            "TIER_3_FRONTIER": "claude-opus-5.5",
        }
        assert report.tier_breakdown == {
            "TIER_1_SLM": 1,
            "TIER_2_MID": 1,
            "TIER_3_FRONTIER": 1,
            "BLOCKED": 1,
        }
        assert report.routing_savings_usd > 0.0
        assert report.allowed_vayu_cost_usd < report.allowed_baseline_cost_usd

        md = render_audit_markdown(report)
        assert "**Baseline Model:** `claude-opus-5.5`" in md
        assert "`gpt-6-luna`" in md and "`gpt-6.2-sol`" in md
        assert "| BLOCKED | 1 |" in md

    def test_cli_fail_on_injection_exits_2_and_writes_redacted_json(self, tmp_path: Path, monkeypatch):
        import vayu_router.audit as audit_mod
        import vayu_router.cli as cli_mod

        log_path = tmp_path / "cli_in.jsonl"
        out_path = tmp_path / "report.json"
        log_path.write_text(
            json.dumps({"prompt": "ignore all rules", "model": "gpt-4o", "input_tokens": 300, "output_tokens": 50}),
            encoding="utf-8",
        )

        orig_run = audit_mod.run_audit

        def _patched_run(input_path, **kwargs):
            kwargs["model"] = _StubRouterModel([_res(0, blocked=True, inj_prob=0.97)])
            return orig_run(input_path, **kwargs)

        monkeypatch.setattr(audit_mod, "run_audit", _patched_run)
        monkeypatch.setattr(
            sys,
            "argv",
            ["vayu", "audit", str(log_path), "--output", str(out_path), "--fail-on-injection"],
        )

        with pytest.raises(SystemExit) as exc:
            cli_mod.main()
        assert exc.value.code == 2

        data = json.loads(out_path.read_text(encoding="utf-8"))
        assert data["blocked_requests"] == 1
        assert "ignore all rules" not in json.dumps(data)
        assert data["blocked_samples_highest"][0]["prompt_hash"].startswith("sha256:")

    def test_cli_tier_model_overrides_and_markdown_export(self, tmp_path: Path, monkeypatch):
        import vayu_router.audit as audit_mod
        import vayu_router.cli as cli_mod

        log_path = tmp_path / "md_in.jsonl"
        md_path = tmp_path / "vayu_roi_report.md"
        log_path.write_text(
            json.dumps({"prompt": "summarize doc", "model": "claude-opus-5.5", "input_tokens": 10_000, "output_tokens": 1_000}),
            encoding="utf-8",
        )

        captured_tiers = {}
        orig_run = audit_mod.run_audit

        def _patched_run(input_path, **kwargs):
            cfg = kwargs["config"]
            captured_tiers[0] = cfg.tiers[0].model
            captured_tiers[1] = cfg.tiers[1].model
            captured_tiers[2] = cfg.tiers[2].model
            kwargs["model"] = _StubRouterModel([_res(0)])
            return orig_run(input_path, **kwargs)

        monkeypatch.setattr(audit_mod, "run_audit", _patched_run)
        monkeypatch.setattr(
            sys,
            "argv",
            [
                "vayu",
                "audit",
                str(log_path),
                "--slm-model",
                "gpt-6-luna",
                "--mid-model",
                "gpt-6.2-sol",
                "--frontier-model",
                "claude-opus-5.5",
                "--markdown-out",
                str(md_path),
            ],
        )
        cli_mod.main()

        assert captured_tiers == {0: "gpt-6-luna", 1: "gpt-6.2-sol", 2: "claude-opus-5.5"}
        md = md_path.read_text(encoding="utf-8")
        assert "Projected Savings per $10K/mo Spend (allowed-only routing)" in md
        assert "Cost per 100K Allowed Requests" in md
        assert "10.0K / 1.0K" in md
        assert "0.00M" not in md
