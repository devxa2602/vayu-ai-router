"""Offline ROI & security audit engine for JSON/JSONL/TXT (incl. .gz) LLM request logs."""

from __future__ import annotations

import gzip
import hashlib
import json
import logging
import math
import re
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from vayu_router.config import VayuConfig, load_config
from vayu_router.pricing import CostEngine
from vayu_router.router import TIER_LABELS, VayuRouterModel

logger = logging.getLogger(__name__)

DEFAULT_AUDIT_TIER_MODELS: Dict[int, str] = {
    0: "gpt-6-luna",
    1: "gpt-6.2-sol",
    2: "claude-opus-5.5",
}

_TIER_THRESHOLD_RE = re.compile(r"^input_cost_per_token_above_(\d+)k_tokens$")
_HIGH_BLOCK_RATE_WARNING = (
    "High block rate—consider --guardrail-threshold 0.95 or guardrail_mode: flag for open-ended consumer chat"
)

# Verified December 2026 per-token pricing catalog (USD per token)
BUILTIN_PRICING_CATALOG: Dict[str, Dict[str, float]] = {
    "gpt-6.3-astra": {
        "input_cost_per_token": 8.00 / 1_000_000,
        "output_cost_per_token": 40.00 / 1_000_000,
        "cache_read_input_token_cost": 0.40 / 1_000_000,
        "input_cost_per_token_above_272k_tokens": 16.00 / 1_000_000,
        "output_cost_per_token_above_272k_tokens": 60.00 / 1_000_000,
        "cache_read_input_token_cost_above_272k_tokens": 0.80 / 1_000_000,
    },
    "gpt-6.2-astra": {
        "input_cost_per_token": 8.00 / 1_000_000,
        "output_cost_per_token": 40.00 / 1_000_000,
        "cache_read_input_token_cost": 0.40 / 1_000_000,
    },
    "gpt-6.2-sol": {
        "input_cost_per_token": 2.00 / 1_000_000,
        "output_cost_per_token": 10.00 / 1_000_000,
        "cache_read_input_token_cost": 0.10 / 1_000_000,
        "input_cost_per_token_above_272k_tokens": 4.00 / 1_000_000,
        "output_cost_per_token_above_272k_tokens": 15.00 / 1_000_000,
    },
    "gpt-6-luna": {
        "input_cost_per_token": 0.10 / 1_000_000,
        "output_cost_per_token": 0.50 / 1_000_000,
        "cache_read_input_token_cost": 0.01 / 1_000_000,
    },
    "claude-fable-5.2": {
        "input_cost_per_token": 8.00 / 1_000_000,
        "output_cost_per_token": 40.00 / 1_000_000,
        "cache_read_input_token_cost": 0.20 / 1_000_000,
    },
    "claude-opus-5.5": {
        "input_cost_per_token": 4.00 / 1_000_000,
        "output_cost_per_token": 20.00 / 1_000_000,
        "cache_read_input_token_cost": 0.20 / 1_000_000,
    },
    "claude-sonnet-5.5": {
        "input_cost_per_token": 2.00 / 1_000_000,
        "output_cost_per_token": 10.00 / 1_000_000,
        "cache_read_input_token_cost": 0.10 / 1_000_000,
    },
    "claude-haiku-5.5": {
        "input_cost_per_token": 0.10 / 1_000_000,
        "output_cost_per_token": 0.50 / 1_000_000,
        "cache_read_input_token_cost": 0.01 / 1_000_000,
        "input_cost_per_token_above_100k_tokens": 0.50 / 1_000_000,
        "output_cost_per_token_above_100k_tokens": 2.50 / 1_000_000,
        "cache_read_input_token_cost_above_100k_tokens": 0.05 / 1_000_000,
    },
    "gemini-4-carbon": {
        "input_cost_per_token": 4.00 / 1_000_000,
        "output_cost_per_token": 20.00 / 1_000_000,
        "cache_read_input_token_cost": 0.20 / 1_000_000,
    },
    "gemini-4-hydrogen": {
        "input_cost_per_token": 1.50 / 1_000_000,
        "output_cost_per_token": 7.50 / 1_000_000,
        "cache_read_input_token_cost": 0.075 / 1_000_000,
    },
    "gemini-3.8-flash": {
        "input_cost_per_token": 0.75 / 1_000_000,
        "output_cost_per_token": 3.75 / 1_000_000,
        "cache_read_input_token_cost": 0.075 / 1_000_000,
    },
    "gemini-3.5-flash-lite": {
        "input_cost_per_token": 0.30 / 1_000_000,
        "output_cost_per_token": 2.50 / 1_000_000,
        "cache_read_input_token_cost": 0.03 / 1_000_000,
    },
    "local": {
        "input_cost_per_token": 0.0,
        "output_cost_per_token": 0.0,
        "cache_read_input_token_cost": 0.0,
    },
}


# ── Helpers ──────────────────────────────────────────────────────────────────


def _format_tokens(count: int) -> str:
    """Format token totals in K when < 0.1M (never show 0.00M on small logs)."""
    if count < 100_000:
        return f"{count / 1_000:.1f}K"
    return f"{count / 1_000_000:.2f}M"


def _sha256_prefix(text: str, length: int = 12) -> str:
    return "sha256:" + hashlib.sha256(text.encode("utf-8", errors="replace")).hexdigest()[:length]


def _extract_content_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: List[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict):
                if item.get("text"):
                    parts.append(str(item["text"]))
                elif item.get("content") is not None:
                    txt = _extract_content_text(item["content"])
                    if txt:
                        parts.append(txt)
        return "\n".join(parts)
    if isinstance(content, dict):
        if isinstance(content.get("messages"), list):
            parts = []
            if content.get("system"):
                sys_txt = _extract_content_text(content["system"])
                if sys_txt:
                    parts.append(sys_txt)
            parts.extend(
                _extract_content_text(m["content"])
                for m in content["messages"]
                if isinstance(m, dict) and m.get("content") is not None
            )
            return "\n".join(p for p in parts if p)
        for key in ("prompt", "inputText", "text", "content"):
            if content.get(key) is not None:
                return _extract_content_text(content[key])
    return ""


def _messages_to_prompt(messages: Any, system: Any = None) -> str:
    parts: List[str] = []
    if system is not None:
        sys_txt = _extract_content_text(system)
        if sys_txt:
            parts.append(sys_txt)
    if isinstance(messages, list):
        for msg in messages:
            if isinstance(msg, dict) and msg.get("content") is not None:
                txt = _extract_content_text(msg["content"])
                if txt:
                    parts.append(txt)
            elif isinstance(msg, str) and msg.strip():
                parts.append(msg)
    return "\n".join(parts)


def _parse_timestamp(value: Any) -> Optional[float]:
    if value is None:
        return None
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str):
        s = value.strip()
        if not s:
            return None
        try:
            if s.endswith("Z"):
                s = s[:-1] + "+00:00"
            return datetime.fromisoformat(s).timestamp()
        except ValueError:
            return None
    return None


@dataclass
class AuditRecord:
    """Normalized representation of one logged LLM request."""

    prompt: str
    model: str
    input_tokens: int
    output_tokens: int
    cached_tokens: int = 0
    explicit_cost_usd: Optional[float] = None
    timestamp: Optional[float] = None
    schema: str = "flat"


def _first_float(obj: Dict[str, Any], *keys: str) -> Optional[float]:
    for key in keys:
        if obj.get(key) is not None:
            try:
                return float(obj[key])
            except (TypeError, ValueError):
                pass
    return None


def _parse_record_obj(obj: Any) -> Optional[AuditRecord]:
    """Parse one decoded JSON object in Bedrock, Portkey, Langfuse, Helicone, LiteLLM, OpenAI, Anthropic, flat, or raw-text format."""
    if isinstance(obj, str):
        text = obj.strip()
        if not text:
            return None
        return AuditRecord(
            prompt=text,
            model="",
            input_tokens=max(1, math.ceil(len(text) / 4)),
            output_tokens=250,
            cached_tokens=0,
            schema="raw_text",
        )

    if not isinstance(obj, dict):
        return None

    ts = _parse_timestamp(obj.get("timestamp") or obj.get("created_at") or obj.get("created"))
    usage = obj.get("usage") if isinstance(obj.get("usage"), dict) else None

    # 1. AWS Bedrock ModelInvocationLog
    inp_obj = obj.get("input") if isinstance(obj.get("input"), dict) else None
    out_obj = obj.get("output") if isinstance(obj.get("output"), dict) else None
    if inp_obj is not None and (
        "inputBodyJson" in inp_obj or "inputTokenCount" in inp_obj
    ):
        body = inp_obj.get("inputBodyJson")
        if isinstance(body, str):
            try:
                body = json.loads(body)
            except ValueError:
                body = {"prompt": body}
        prompt = ""
        if isinstance(body, dict):
            if isinstance(body.get("messages"), list):
                prompt = _messages_to_prompt(body["messages"], body.get("system"))
            else:
                prompt = _extract_content_text(
                    body.get("prompt")
                    if body.get("prompt") is not None
                    else body.get("inputText", "")
                )
        in_tok = int(inp_obj.get("inputTokenCount", 0) or max(1, math.ceil(len(prompt) / 4)))
        out_tok = int(out_obj.get("outputTokenCount", 0) if out_obj else 250)
        return AuditRecord(
            prompt=prompt,
            model=str(obj.get("modelId") or obj.get("model") or ""),
            input_tokens=in_tok,
            output_tokens=out_tok,
            cached_tokens=0,
            explicit_cost_usd=_first_float(obj, "cost_usd", "actual_cost_usd", "cost"),
            timestamp=ts,
            schema="bedrock",
        )

    # 2. Portkey
    req_obj = obj.get("request") if isinstance(obj.get("request"), dict) else None
    if (req_obj is not None and ("messages" in req_obj or "prompt" in req_obj)) or "ai_model" in obj:
        req = req_obj or obj
        if isinstance(req.get("messages"), list):
            prompt = _messages_to_prompt(req["messages"], req.get("system"))
        else:
            prompt = _extract_content_text(req.get("prompt", req.get("text", "")))
        in_tok = int(
            obj.get("prompt_tokens")
            or (usage.get("prompt_tokens", usage.get("input_tokens", 0)) if usage else 0)
            or max(1, math.ceil(len(prompt) / 4))
        )
        out_tok = int(
            obj.get("completion_tokens")
            or (usage.get("completion_tokens", usage.get("output_tokens", 0)) if usage else 0)
            or 250
        )
        cached_tok = 0
        if usage:
            details = usage.get("prompt_tokens_details")
            cached_tok = int(details.get("cached_tokens", 0)) if isinstance(details, dict) else 0
            if cached_tok == 0:
                cached_tok = int(usage.get("cache_read_input_tokens", 0))
        return AuditRecord(
            prompt=prompt,
            model=str(obj.get("ai_model") or obj.get("model") or ""),
            input_tokens=in_tok,
            output_tokens=out_tok,
            cached_tokens=cached_tok,
            explicit_cost_usd=_first_float(obj, "cost", "cost_usd", "actual_cost_usd", "response_cost"),
            timestamp=ts,
            schema="portkey",
        )

    # 3. Helicone
    req_body = obj.get("request_body") if isinstance(obj.get("request_body"), dict) else None
    if req_body is not None and ("messages" in req_body or "prompt" in req_body):
        if isinstance(req_body.get("messages"), list):
            prompt = _messages_to_prompt(req_body["messages"], req_body.get("system"))
        else:
            prompt = _extract_content_text(req_body.get("prompt", ""))
        in_tok = int(
            obj.get("prompt_tokens")
            or (usage.get("prompt_tokens", usage.get("input_tokens", 0)) if usage else 0)
            or max(1, math.ceil(len(prompt) / 4))
        )
        out_tok = int(
            obj.get("completion_tokens")
            or (usage.get("completion_tokens", usage.get("output_tokens", 0)) if usage else 0)
            or 250
        )
        cached_tok = int(obj.get("cached_tokens", 0) or (usage.get("cache_read_input_tokens", 0) if usage else 0))
        return AuditRecord(
            prompt=prompt,
            model=str(obj.get("model") or ""),
            input_tokens=in_tok,
            output_tokens=out_tok,
            cached_tokens=cached_tok,
            explicit_cost_usd=_first_float(obj, "cost_usd", "cost", "actual_cost_usd", "response_cost"),
            timestamp=ts,
            schema="helicone",
        )

    # 4. Langfuse
    if (
        "calculatedTotalCost" in obj
        or "totalCost" in obj
        or (
            usage is not None
            and any(k in usage for k in ("promptTokens", "completionTokens", "input", "output"))
        )
    ):
        raw_inp = obj.get("input")
        prompt = _extract_content_text(raw_inp) if raw_inp is not None else _extract_content_text(obj.get("prompt", ""))
        in_tok = int(
            (usage.get("input") or usage.get("promptTokens") or usage.get("prompt_tokens") or 0)
            if usage
            else 0
        ) or max(1, math.ceil(len(prompt) / 4))
        out_tok = int(
            (usage.get("output") or usage.get("completionTokens") or usage.get("completion_tokens") or 0)
            if usage
            else 0
        ) or 250
        return AuditRecord(
            prompt=prompt,
            model=str(obj.get("model") or ""),
            input_tokens=in_tok,
            output_tokens=out_tok,
            cached_tokens=int((usage.get("cache_read_input_tokens", 0) if usage else 0) or 0),
            explicit_cost_usd=_first_float(obj, "calculatedTotalCost", "totalCost", "cost_usd", "actual_cost_usd"),
            timestamp=ts,
            schema="langfuse",
        )

    # 5. OpenAI Chat Completions / Anthropic Messages / LiteLLM Proxy
    model = str(obj.get("model") or "")
    explicit_cost = _first_float(obj, "response_cost", "actual_cost_usd", "cost_usd", "cost")
    messages = obj.get("messages") if isinstance(obj.get("messages"), list) else None

    if messages is not None:
        prompt = _messages_to_prompt(messages, obj.get("system"))
        is_anthropic = (
            obj.get("system") is not None
            or (
                usage is not None
                and ("input_tokens" in usage or "cache_read_input_tokens" in usage)
                and "prompt_tokens" not in usage
            )
        )
        schema = "anthropic" if is_anthropic else "openai"

        if usage is not None:
            if is_anthropic:
                in_tok = int(usage.get("input_tokens", usage.get("prompt_tokens", 0)))
                out_tok = int(usage.get("output_tokens", usage.get("completion_tokens", 0)))
                cached_tok = int(usage.get("cache_read_input_tokens", 0))
            else:
                in_tok, out_tok, cached_tok = CostEngine.parse_usage(usage)
                if in_tok == 0 and "input_tokens" in usage:
                    in_tok = int(usage.get("input_tokens", 0))
                if out_tok == 0 and "output_tokens" in usage:
                    out_tok = int(usage.get("output_tokens", 0))
        else:
            in_tok = max(1, math.ceil(len(prompt) / 4))
            out_tok = 250
            cached_tok = 0

        return AuditRecord(
            prompt=prompt,
            model=model,
            input_tokens=in_tok,
            output_tokens=out_tok,
            cached_tokens=cached_tok,
            explicit_cost_usd=explicit_cost,
            timestamp=ts,
            schema=schema,
        )

    # 6. Flat or raw-text dict format
    raw_prompt = (
        obj.get("prompt")
        if obj.get("prompt") is not None
        else (obj.get("text") if obj.get("text") is not None else obj.get("input", obj.get("content", "")))
    )
    prompt = _extract_content_text(raw_prompt)
    has_token_fields = any(
        k in obj
        for k in ("input_tokens", "prompt_tokens", "output_tokens", "completion_tokens", "usage")
    )
    if has_token_fields:
        if usage is not None:
            in_tok = int(usage.get("prompt_tokens", usage.get("input_tokens", 0)))
            out_tok = int(usage.get("completion_tokens", usage.get("output_tokens", 0)))
            details = usage.get("prompt_tokens_details")
            cached_tok = int(details.get("cached_tokens", 0)) if isinstance(details, dict) else 0
            if cached_tok == 0:
                cached_tok = int(usage.get("cache_read_input_tokens", 0))
        else:
            in_tok = int(obj.get("input_tokens", obj.get("prompt_tokens", 0)))
            out_tok = int(obj.get("output_tokens", obj.get("completion_tokens", 0)))
            cached_tok = int(obj.get("cached_tokens", obj.get("cache_read_input_tokens", 0)))
        schema = "flat"
    else:
        in_tok = max(1, math.ceil(len(prompt) / 4))
        out_tok = 250
        cached_tok = 0
        schema = "raw_text"

    return AuditRecord(
        prompt=prompt,
        model=model,
        input_tokens=in_tok,
        output_tokens=out_tok,
        cached_tokens=cached_tok,
        explicit_cost_usd=explicit_cost,
        timestamp=ts,
        schema=schema,
    )


def parse_log_line(raw_line: str) -> Optional[AuditRecord]:
    """Parse one JSONL line in any supported schema."""
    stripped = raw_line.strip()
    if not stripped:
        return None
    return _parse_record_obj(json.loads(stripped))


def load_audit_records(path: str | Path) -> Tuple[List[AuditRecord], int]:
    """Load records from `.jsonl`, `.jsonl.gz`, `.json`, `.json.gz`, or plain-text `.txt`."""
    p = Path(path)
    is_gz = p.name.endswith(".gz")
    inner_name = p.name[:-3] if is_gz else p.name
    opener = gzip.open if is_gz else open

    records: List[AuditRecord] = []
    skipped = 0

    with opener(p, "rt", encoding="utf-8") as fh:
        # Plain-text .txt mode: one prompt per non-empty line
        if inner_name.endswith(".txt"):
            for line in fh:
                text = line.strip()
                if not text:
                    continue
                records.append(
                    AuditRecord(
                        prompt=text,
                        model="",
                        input_tokens=max(1, math.ceil(len(text) / 4)),
                        output_tokens=250,
                        cached_tokens=0,
                        schema="raw_text",
                    )
                )
            return records, skipped

        content = fh.read()

    stripped = content.strip()
    if not stripped:
        return records, skipped

    # Handle .json / .json.gz containing a JSON array or single JSON object
    if inner_name.endswith(".json") and (stripped.startswith("[") or stripped.startswith("{")):
        try:
            parsed = json.loads(stripped)
            if isinstance(parsed, list):
                for item in parsed:
                    rec = _parse_record_obj(item)
                    if rec is not None:
                        records.append(rec)
                return records, skipped
            if isinstance(parsed, dict):
                # Bedrock S3 wrapper: {"records": [...]}
                if isinstance(parsed.get("records"), list):
                    for item in parsed["records"]:
                        rec = _parse_record_obj(item)
                        if rec is not None:
                            records.append(rec)
                    return records, skipped
                rec = _parse_record_obj(parsed)
                if rec is not None:
                    records.append(rec)
                return records, skipped
        except ValueError:
            # Fall through to line-by-line JSONL parsing
            pass

    for line_no, line in enumerate(stripped.splitlines(), start=1):
        if not line.strip():
            continue
        try:
            rec = parse_log_line(line)
            if rec is not None:
                records.append(rec)
        except Exception as exc:
            skipped += 1
            logger.warning("Skipping malformed JSONL line %d: %s", line_no, exc)

    return records, skipped


# ── Tiered Pricing Resolver ──────────────────────────────────────────────────


def _normalize_price_entry(entry: Dict[str, Any]) -> Dict[str, Any]:
    """Normalize either LiteLLM per-token entries or per-1M entries."""
    out = dict(entry)
    if "input_cost_per_token" not in out and "input_cost_per_1m" in out:
        out["input_cost_per_token"] = float(out["input_cost_per_1m"]) / 1_000_000
    if "output_cost_per_token" not in out and "output_cost_per_1m" in out:
        out["output_cost_per_token"] = float(out["output_cost_per_1m"]) / 1_000_000
    if "cache_read_input_token_cost" not in out and "cache_read_cost_per_1m" in out:
        out["cache_read_input_token_cost"] = float(out["cache_read_cost_per_1m"]) / 1_000_000
    return out


class TieredPriceResolver:
    """Cost resolver supporting LiteLLM `--cost-map`, tiered >100K/200K/272K pricing, and config overrides."""

    def __init__(self, cost_engine: CostEngine, cost_map_path: Optional[str | Path] = None) -> None:
        self._cost_engine = cost_engine
        self._override_map: Dict[str, Dict[str, Any]] = {}
        if cost_map_path is not None:
            with open(cost_map_path, "r", encoding="utf-8") as fh:
                raw_map = json.load(fh)
            if isinstance(raw_map, dict):
                self._override_map = {
                    k: _normalize_price_entry(v) for k, v in raw_map.items() if isinstance(v, dict)
                }

    def has_cost_map_override(self, model: str) -> bool:
        return model in self._override_map

    def _lookup_raw(self, model: str) -> Optional[Dict[str, Any]]:
        if model in self._override_map:
            return self._override_map[model]
        if model in self._cost_engine._overrides:
            ov = self._cost_engine._overrides[model]
            entry: Dict[str, Any] = {
                "input_cost_per_token": ov.input_cost_per_1m / 1_000_000,
                "output_cost_per_token": ov.output_cost_per_1m / 1_000_000,
            }
            if ov.cache_read_cost_per_1m is not None:
                entry["cache_read_input_token_cost"] = ov.cache_read_cost_per_1m / 1_000_000
            return entry
        litellm_entry = self._cost_engine._litellm_map.get(model)
        if isinstance(litellm_entry, dict):
            return litellm_entry
        if model in BUILTIN_PRICING_CATALOG:
            return BUILTIN_PRICING_CATALOG[model]
        return None

    def calculate_cost(
        self,
        model: str,
        input_tokens: int,
        output_tokens: int,
        cached_tokens: int = 0,
    ) -> Tuple[float, str]:
        """Compute cost with cache-read discounts and tiered above-Nk-token rates."""
        entry = self._lookup_raw(model)
        if entry is None:
            return 0.0, "UNPRICED"

        base_in = float(entry.get("input_cost_per_token", 0.0))
        base_out = float(entry.get("output_cost_per_token", 0.0))
        base_cache = float(entry.get("cache_read_input_token_cost", base_in))

        eff_in, eff_out, eff_cache = base_in, base_out, base_cache

        best_threshold_k = -1
        for key in entry:
            m = _TIER_THRESHOLD_RE.match(key)
            if m:
                thresh_k = int(m.group(1))
                if input_tokens > thresh_k * 1_000 and thresh_k > best_threshold_k:
                    best_threshold_k = thresh_k

        if best_threshold_k > 0:
            suffix = f"above_{best_threshold_k}k_tokens"
            eff_in = float(entry.get(f"input_cost_per_token_{suffix}", base_in))
            eff_out = float(entry.get(f"output_cost_per_token_{suffix}", base_out))
            eff_cache = float(entry.get(f"cache_read_input_token_cost_{suffix}", eff_in))

        non_cached = max(0, input_tokens - cached_tokens)
        cost = (non_cached * eff_in) + (cached_tokens * eff_cache) + (output_tokens * eff_out)
        return cost, "PRICED"


# ── Audit Result ─────────────────────────────────────────────────────────────


@dataclass
class AuditReport:
    """Complete offline audit result."""

    input_path: str
    total_requests: int
    skipped_rows: int
    allowed_requests: int
    blocked_requests: int
    flagged_requests: int
    block_rate_pct: float
    total_input_tokens: int
    total_output_tokens: int
    total_cached_tokens: int
    allowed_baseline_cost_usd: float
    allowed_vayu_cost_usd: float
    routing_savings_usd: float
    allowed_only_savings_pct: float
    guardrail_savings_usd: float
    total_savings_usd: float
    unpriced_requests: int
    cost_per_100k_allowed_baseline_usd: float
    cost_per_100k_allowed_vayu_usd: float
    span_days: float
    baseline_daily_usd: float
    daily_vayu_spend_usd: float
    projected_savings_per_10k_usd: float
    projected_30d_routing_savings_usd: float
    projected_30d_total_savings_usd: float
    budget_1k_runway_days: Optional[float]
    p50_latency_ms: float
    p95_latency_ms: float
    p99_latency_ms: float
    active_providers: List[str] = field(default_factory=list)
    gpu_count: int = 0
    long_context_mode: str = "deep_scan"
    baseline_model: str = "claude-opus-5.5"
    tier_models: Dict[str, str] = field(default_factory=dict)
    tier_breakdown: Dict[str, int] = field(default_factory=dict)
    tool_breakdown: Dict[str, int] = field(default_factory=dict)
    blocked_samples_highest: List[Dict[str, Any]] = field(default_factory=list)
    blocked_samples_lowest: List[Dict[str, Any]] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _build_sample_entry(
    rec: AuditRecord,
    injection_prob: float,
    tier_label: str,
    tool_intent: str,
    chunks_evaluated: int,
    include_samples: bool,
) -> Dict[str, Any]:
    entry: Dict[str, Any] = {
        "prompt_hash": _sha256_prefix(rec.prompt),
        "model": rec.model,
        "input_tokens": rec.input_tokens,
        "output_tokens": rec.output_tokens,
        "injection_prob": round(injection_prob, 4),
        "tier": tier_label,
        "tool_intent": tool_intent,
        "chunks_evaluated": chunks_evaluated,
    }
    if include_samples:
        entry["prompt_excerpt"] = rec.prompt[:200]
    return entry


def run_audit(
    input_path: str | Path,
    *,
    config: Optional[VayuConfig] = None,
    config_path: Optional[str | Path] = None,
    cost_map_path: Optional[str | Path] = None,
    baseline_model: Optional[str] = None,
    model: Optional[VayuRouterModel] = None,
    include_samples: bool = False,
    days_override: Optional[float] = None,
) -> AuditReport:
    """Run offline routing & guardrail audit on JSON/JSONL/TXT (incl. .gz) logs."""
    cfg = config or load_config(config_path)
    cost_engine = CostEngine(cfg)
    resolver = TieredPriceResolver(cost_engine, cost_map_path=cost_map_path)

    records, skipped = load_audit_records(input_path)
    router_model = model or VayuRouterModel(cfg)
    if model is None and not router_model.is_loaded:
        router_model.load()

    active_providers = list(getattr(router_model, "active_providers", []) or ["CPUExecutionProvider"])
    gpu_count = int(getattr(router_model, "gpu_count", 0))

    allowed_count = 0
    blocked_count = 0
    flagged_count = 0
    unpriced_count = 0
    total_in_tok = 0
    total_out_tok = 0
    total_cached_tok = 0

    allowed_baseline_cost = 0.0
    allowed_vayu_cost = 0.0
    guardrail_savings = 0.0

    latencies: List[float] = []
    timestamps: List[float] = []
    tier_counts: Dict[str, int] = {}
    tool_counts: Dict[str, int] = {}
    blocked_rows: List[Tuple[float, Dict[str, Any]]] = []

    fallback_baseline_model = baseline_model or cfg.telemetry.frontier_baseline_model
    resolved_tier_models: Dict[int, str] = {
        tier_id: (
            cfg.tiers[tier_id].model
            if tier_id in cfg.tiers and cfg.tiers[tier_id].model
            else DEFAULT_AUDIT_TIER_MODELS[tier_id]
        )
        for tier_id in (0, 1, 2)
    }

    for rec in records:
        res = router_model.route(rec.prompt)
        latencies.append(res.latency_ms)
        if rec.timestamp is not None:
            timestamps.append(rec.timestamp)

        total_in_tok += rec.input_tokens
        total_out_tok += rec.output_tokens
        total_cached_tok += rec.cached_tokens

        tool_counts[res.tool_intent] = tool_counts.get(res.tool_intent, 0) + 1

        if res.guardrail_flagged:
            flagged_count += 1

        logged_model = rec.model or fallback_baseline_model
        if rec.explicit_cost_usd is not None and not resolver.has_cost_map_override(logged_model):
            baseline_cost, base_status = rec.explicit_cost_usd, "PRICED"
        else:
            baseline_cost, base_status = resolver.calculate_cost(
                logged_model, rec.input_tokens, rec.output_tokens, rec.cached_tokens
            )

        if base_status == "UNPRICED":
            unpriced_count += 1

        if res.blocked:
            blocked_count += 1
            tier_counts["BLOCKED"] = tier_counts.get("BLOCKED", 0) + 1
            guardrail_savings += baseline_cost
            sample = _build_sample_entry(
                rec,
                res.injection_prob,
                res.tier_label,
                res.tool_intent,
                res.chunks_evaluated,
                include_samples=include_samples,
            )
            blocked_rows.append((res.injection_prob, sample))
        else:
            allowed_count += 1
            tier_counts[res.tier_label] = tier_counts.get(res.tier_label, 0) + 1
            routed_model = resolved_tier_models.get(res.tier, DEFAULT_AUDIT_TIER_MODELS.get(res.tier, fallback_baseline_model))
            vayu_cost, vayu_status = resolver.calculate_cost(
                routed_model, rec.input_tokens, rec.output_tokens, rec.cached_tokens
            )
            if vayu_status == "UNPRICED" and base_status == "PRICED":
                unpriced_count += 1

            # Never clamp negative deltas (e.g., cheap logged model escalated to Frontier)
            allowed_baseline_cost += baseline_cost
            allowed_vayu_cost += vayu_cost

    total_reqs = len(records)
    routing_savings = allowed_baseline_cost - allowed_vayu_cost
    allowed_only_savings_pct = (
        (routing_savings / allowed_baseline_cost) * 100.0 if allowed_baseline_cost > 0 else 0.0
    )
    total_savings = routing_savings + guardrail_savings
    block_rate_pct = (blocked_count / total_reqs) * 100.0 if total_reqs > 0 else 0.0

    if days_override is not None and days_override > 0:
        span_days = float(days_override)
    elif len(timestamps) >= 2:
        span_days = max(1.0, (max(timestamps) - min(timestamps)) / 86_400.0)
    else:
        span_days = 1.0

    baseline_daily_usd = (allowed_baseline_cost + guardrail_savings) / span_days
    daily_vayu_spend = allowed_vayu_cost / span_days
    projected_savings_per_10k = 10_000.0 * allowed_only_savings_pct / 100.0
    projected_30d_routing = (routing_savings / span_days) * 30.0
    projected_30d_total = (total_savings / span_days) * 30.0
    budget_1k_runway = (1000.0 / daily_vayu_spend) if (baseline_daily_usd >= 5.0 and daily_vayu_spend > 0) else None

    cost_per_100k_base = (allowed_baseline_cost / allowed_count) * 100_000 if allowed_count > 0 else 0.0
    cost_per_100k_vayu = (allowed_vayu_cost / allowed_count) * 100_000 if allowed_count > 0 else 0.0

    if latencies:
        p50, p95, p99 = (float(x) for x in np.percentile(latencies, [50, 95, 99]))
    else:
        p50 = p95 = p99 = 0.0

    sorted_desc = [row for _, row in sorted(blocked_rows, key=lambda x: x[0], reverse=True)]
    sorted_asc = [row for _, row in sorted(blocked_rows, key=lambda x: x[0])]
    highest_10 = sorted_desc[:10]
    lowest_10 = sorted_asc[:10]

    warnings: List[str] = []
    if total_reqs > 0 and (blocked_count / total_reqs) > 0.10:
        warnings.append(_HIGH_BLOCK_RATE_WARNING)

    return AuditReport(
        input_path=str(input_path),
        total_requests=total_reqs,
        skipped_rows=skipped,
        allowed_requests=allowed_count,
        blocked_requests=blocked_count,
        flagged_requests=flagged_count,
        block_rate_pct=block_rate_pct,
        total_input_tokens=total_in_tok,
        total_output_tokens=total_out_tok,
        total_cached_tokens=total_cached_tok,
        allowed_baseline_cost_usd=allowed_baseline_cost,
        allowed_vayu_cost_usd=allowed_vayu_cost,
        routing_savings_usd=routing_savings,
        allowed_only_savings_pct=allowed_only_savings_pct,
        guardrail_savings_usd=guardrail_savings,
        total_savings_usd=total_savings,
        unpriced_requests=unpriced_count,
        cost_per_100k_allowed_baseline_usd=cost_per_100k_base,
        cost_per_100k_allowed_vayu_usd=cost_per_100k_vayu,
        span_days=span_days,
        baseline_daily_usd=baseline_daily_usd,
        daily_vayu_spend_usd=daily_vayu_spend,
        projected_savings_per_10k_usd=projected_savings_per_10k,
        projected_30d_routing_savings_usd=projected_30d_routing,
        projected_30d_total_savings_usd=projected_30d_total,
        budget_1k_runway_days=budget_1k_runway,
        p50_latency_ms=p50,
        p95_latency_ms=p95,
        p99_latency_ms=p99,
        active_providers=active_providers,
        gpu_count=gpu_count,
        long_context_mode=cfg.long_context.mode,
        baseline_model=fallback_baseline_model,
        tier_models={TIER_LABELS[i]: resolved_tier_models[i] for i in (0, 1, 2)},
        tier_breakdown=tier_counts,
        tool_breakdown=tool_counts,
        blocked_samples_highest=highest_10,
        blocked_samples_lowest=lowest_10,
        warnings=warnings,
    )


def render_audit_report(report: AuditReport, console: Optional[Console] = None) -> None:
    """Render the Rich terminal summary for an AuditReport."""
    out = console or Console()

    has_cuda = any("CUDAExecutionProvider" in p for p in report.active_providers)
    if has_cuda:
        provider_markup = ", ".join(report.active_providers)
    else:
        formatted = [
            f"[yellow]{p}[/yellow]" if "CPUExecutionProvider" in p else p
            for p in (report.active_providers or ["CPUExecutionProvider"])
        ]
        provider_markup = ", ".join(formatted)

    tier_summary = " / ".join(
        f"{k.split('_')[-1]}: {v}" for k, v in report.tier_models.items()
    ) if report.tier_models else "default"
    header = (
        f"[bold cyan]Vayu AI Router Offline Audit[/]\n"
        f"Log: {report.input_path}  |  Mode: {report.long_context_mode}\n"
        f"Baseline: {report.baseline_model}  |  Tiers: {tier_summary}\n"
        f"ONNX Provider(s): {provider_markup}  |  GPUs: {report.gpu_count}"
    )
    out.print(Panel(header, border_style="cyan"))

    tbl = Table(title="ROI & Security Summary", show_header=False, border_style="cyan")
    tbl.add_column("Metric", style="bold")
    tbl.add_column("Value", justify="right")

    tbl.add_row("Total Requests", f"{report.total_requests:,} (skipped: {report.skipped_rows})")
    tbl.add_row("Allowed / Blocked", f"{report.allowed_requests:,} / {report.blocked_requests:,} ({report.block_rate_pct:.1f}%)")
    tbl.add_row(
        "Tokens (Input / Output)",
        f"{_format_tokens(report.total_input_tokens)} / {_format_tokens(report.total_output_tokens)}",
    )
    if report.total_cached_tokens > 0:
        tbl.add_row("Cached Read Tokens", _format_tokens(report.total_cached_tokens))

    tbl.add_row("Allowed-Only Baseline Spend", f"${report.allowed_baseline_cost_usd:,.4f}")
    tbl.add_row("Allowed-Only Vayu Spend", f"${report.allowed_vayu_cost_usd:,.4f}")
    tbl.add_row(
        "Allowed-Only Routing Savings",
        f"${report.routing_savings_usd:,.4f} ({report.allowed_only_savings_pct:.1f}%)",
    )
    tbl.add_row("Blocked Savings (Guardrail)", f"${report.guardrail_savings_usd:,.4f}")
    tbl.add_row("Total Combined Savings", f"${report.total_savings_usd:,.4f}")

    tbl.add_row(
        "Projected Savings per $10K/mo Spend",
        f"${report.projected_savings_per_10k_usd:,.2f} (allowed-only routing)",
    )
    tbl.add_row(
        "Cost per 100K Allowed Requests",
        f"${report.cost_per_100k_allowed_baseline_usd:,.2f} -> ${report.cost_per_100k_allowed_vayu_usd:,.2f}",
    )
    tbl.add_row("Projected 30-Day Routing Savings", f"${report.projected_30d_routing_savings_usd:,.2f}")
    tbl.add_row("Projected 30-Day Total Savings", f"${report.projected_30d_total_savings_usd:,.2f}")
    if report.budget_1k_runway_days is not None:
        tbl.add_row("$1,000 Budget Runway", f"{report.budget_1k_runway_days:.1f} days")

    tbl.add_row(
        "Router Latency (p50 / p95 / p99)",
        f"{report.p50_latency_ms:.2f} / {report.p95_latency_ms:.2f} / {report.p99_latency_ms:.2f} ms",
    )
    if report.unpriced_requests > 0:
        tbl.add_row("UNPRICED Requests", str(report.unpriced_requests))

    out.print(tbl)

    for warning in report.warnings:
        out.print(f"[yellow]Tip:[/yellow] {warning}")

    if report.tier_breakdown:
        tier_tbl = Table(title="Tier Breakdown", border_style="green")
        tier_tbl.add_column("Tier")
        tier_tbl.add_column("Requests", justify="right")
        for label in (*TIER_LABELS, "BLOCKED"):
            if label in report.tier_breakdown:
                tier_tbl.add_row(label, f"{report.tier_breakdown[label]:,}")
        for label, count in sorted(report.tier_breakdown.items()):
            if label not in TIER_LABELS and label != "BLOCKED":
                tier_tbl.add_row(label, f"{count:,}")
        out.print(tier_tbl)


def render_audit_markdown(report: AuditReport) -> str:
    """Render an AuditReport as a shareable Markdown ROI & security report."""
    providers = ", ".join(report.active_providers or ["CPUExecutionProvider"])
    tier_summary = " / ".join(
        f"{k.split('_')[-1]}: `{v}`" for k, v in report.tier_models.items()
    ) if report.tier_models else "default"
    lines = [
        "# Vayu AI Router — Offline ROI & Security Audit",
        "",
        f"- **Input Log:** `{report.input_path}`",
        f"- **Mode:** `{report.long_context_mode}`",
        f"- **Baseline Model:** `{report.baseline_model}`",
        f"- **Tier Models:** {tier_summary}",
        f"- **ONNX Provider(s):** `{providers}` (GPUs: {report.gpu_count})",
        f"- **Requests:** {report.total_requests:,} (allowed: {report.allowed_requests:,}, blocked: {report.blocked_requests:,} / {report.block_rate_pct:.1f}%, skipped: {report.skipped_rows})",
        f"- **Tokens (Input / Output):** {_format_tokens(report.total_input_tokens)} / {_format_tokens(report.total_output_tokens)}",
        "",
        "## Financial Summary",
        "",
        "| Metric | Value |",
        "| :--- | ---: |",
        f"| Allowed-Only Baseline Spend | ${report.allowed_baseline_cost_usd:,.4f} |",
        f"| Allowed-Only Vayu Spend | ${report.allowed_vayu_cost_usd:,.4f} |",
        f"| Allowed-Only Routing Savings | ${report.routing_savings_usd:,.4f} ({report.allowed_only_savings_pct:.1f}%) |",
        f"| Blocked Savings (Guardrail) | ${report.guardrail_savings_usd:,.4f} |",
        f"| Total Combined Savings | ${report.total_savings_usd:,.4f} |",
        f"| Projected Savings per $10K/mo Spend (allowed-only routing) | ${report.projected_savings_per_10k_usd:,.2f} |",
        f"| Cost per 100K Allowed Requests | ${report.cost_per_100k_allowed_baseline_usd:,.2f} → ${report.cost_per_100k_allowed_vayu_usd:,.2f} |",
        f"| Projected 30-Day Routing Savings | ${report.projected_30d_routing_savings_usd:,.2f} |",
        f"| Projected 30-Day Total Savings | ${report.projected_30d_total_savings_usd:,.2f} |",
    ]
    if report.budget_1k_runway_days is not None:
        lines.append(f"| $1,000 Budget Runway | {report.budget_1k_runway_days:.1f} days |")
    lines.extend([
        f"| Router Latency (p50 / p95 / p99) | {report.p50_latency_ms:.2f} / {report.p95_latency_ms:.2f} / {report.p99_latency_ms:.2f} ms |",
    ])
    if report.unpriced_requests > 0:
        lines.append(f"| UNPRICED Requests | {report.unpriced_requests} |")

    if report.warnings:
        lines.extend(["", "## Notes", ""])
        for warning in report.warnings:
            lines.append(f"> **Tip:** {warning}")

    if report.tier_breakdown:
        lines.extend(["", "## Tier Breakdown", "", "| Tier | Requests |", "| :--- | ---: |"])
        for label in (*TIER_LABELS, "BLOCKED"):
            if label in report.tier_breakdown:
                lines.append(f"| {label} | {report.tier_breakdown[label]:,} |")
        for label, count in sorted(report.tier_breakdown.items()):
            if label not in TIER_LABELS and label != "BLOCKED":
                lines.append(f"| {label} | {count:,} |")

    return "\n".join(lines) + "\n"
