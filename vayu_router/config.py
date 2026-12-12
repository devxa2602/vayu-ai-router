"""Load and validate vayu_config.yaml with env-var expansion and sensible defaults."""

from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Optional

import yaml


# ── Env-var expansion ────────────────────────────────────────────────────────

_ENV_RE = re.compile(r"\$\{([^}]+)\}")


def _expand_env(value: str) -> str:
    """Replace ``${VAR}`` placeholders with the corresponding env-var value."""

    def _replace(m: re.Match) -> str:
        name = m.group(1)
        val = os.environ.get(name)
        if val is None:
            raise ValueError(f"Environment variable ${{{name}}} is not set")
        return val

    return _ENV_RE.sub(_replace, value)


def _expand_recursive(obj: Any) -> Any:
    if isinstance(obj, str):
        return _expand_env(obj)
    if isinstance(obj, dict):
        return {k: _expand_recursive(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_expand_recursive(v) for v in obj]
    return obj


# ── Dataclasses ──────────────────────────────────────────────────────────────


@dataclass
class RouterConfig:
    repo_id: str = "AkshaXA/vayu-ai-router-v1"
    frontier_risk_threshold: float = 0.30
    slm_confidence_threshold: float = 0.55
    confidence_threshold: float = 0.85  # deprecated, kept for backward compatibility
    guardrail_threshold: float = 0.90
    guardrail_mode: str = "block"
    injection_threshold: Optional[float] = None  # deprecated alias for guardrail_threshold

    def __post_init__(self) -> None:
        if self.injection_threshold is not None and self.guardrail_threshold == 0.90:
            self.guardrail_threshold = float(self.injection_threshold)
        if self.guardrail_mode not in ("block", "flag"):
            raise ValueError(f"Invalid guardrail_mode: {self.guardrail_mode!r}. Must be 'block' or 'flag'.")


@dataclass
class TelemetryConfig:
    db_path: str = "vayu_telemetry.db"
    frontier_baseline_model: str = "gpt-4o"


@dataclass
class TierConfig:
    model: str = ""
    base_url: str = "https://api.openai.com/v1/chat/completions"
    api_key_env: str = "OPENAI_API_KEY"


@dataclass
class PricingOverride:
    input_cost_per_1m: float = 0.0
    output_cost_per_1m: float = 0.0
    cache_read_cost_per_1m: Optional[float] = None


@dataclass
class PricingConfig:
    sync_url: str = "https://raw.githubusercontent.com/BerriAI/litellm/main/model_prices_and_context_window.json"
    cache_path: str = "~/.cache/vayu_router/model_prices.json"
    offline_mode: bool = False
    overrides: Dict[str, PricingOverride] = field(default_factory=dict)


@dataclass
class VayuConfig:
    router: RouterConfig = field(default_factory=RouterConfig)
    telemetry: TelemetryConfig = field(default_factory=TelemetryConfig)
    tiers: Dict[int, TierConfig] = field(default_factory=dict)
    pricing: PricingConfig = field(default_factory=PricingConfig)


# ── Defaults ─────────────────────────────────────────────────────────────────

_DEFAULT_TIERS: Dict[int, TierConfig] = {
    0: TierConfig(model="gpt-4o-mini", base_url="https://api.openai.com/v1/chat/completions", api_key_env="OPENAI_API_KEY"),
    1: TierConfig(model="gpt-4.1-mini", base_url="https://api.openai.com/v1/chat/completions", api_key_env="OPENAI_API_KEY"),
    2: TierConfig(model="gpt-4o", base_url="https://api.openai.com/v1/chat/completions", api_key_env="OPENAI_API_KEY"),
}


# ── Loader ───────────────────────────────────────────────────────────────────


def load_config(path: str | Path | None = None) -> VayuConfig:
    """Load config from *path* (YAML).  Returns sensible defaults when *path* is ``None``."""

    if path is None:
        cfg = VayuConfig(
            telemetry=TelemetryConfig(
                db_path=os.environ.get("VAYU_DB_PATH", TelemetryConfig.db_path),
                frontier_baseline_model=os.environ.get(
                    "VAYU_FRONTIER_MODEL", TelemetryConfig.frontier_baseline_model
                ),
            ),
            tiers=dict(_DEFAULT_TIERS),
        )
        return cfg

    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {path}")

    with open(path, "r", encoding="utf-8") as fh:
        raw: dict = yaml.safe_load(fh) or {}

    # Don't expand env vars in the raw YAML – only expand api_key_env at
    # resolve time (the proxy reads the env var when making requests).  Other
    # string fields are expanded eagerly below.
    raw = _expand_recursive(raw)

    # ── router ──
    r = raw.get("router", {})
    raw_guardrail_thresh = r.get("guardrail_threshold", r.get("injection_threshold", RouterConfig.guardrail_threshold))
    guardrail_mode = r.get("guardrail_mode", RouterConfig.guardrail_mode)
    router = RouterConfig(
        repo_id=r.get("repo_id", RouterConfig.repo_id),
        frontier_risk_threshold=float(r.get("frontier_risk_threshold", RouterConfig.frontier_risk_threshold)),
        slm_confidence_threshold=float(r.get("slm_confidence_threshold", RouterConfig.slm_confidence_threshold)),
        confidence_threshold=float(r.get("confidence_threshold", RouterConfig.confidence_threshold)),
        guardrail_threshold=float(raw_guardrail_thresh),
        guardrail_mode=str(guardrail_mode),
    )

    # ── telemetry ──
    t = raw.get("telemetry", {})
    telemetry = TelemetryConfig(
        db_path=os.environ.get("VAYU_DB_PATH") or t.get("db_path", TelemetryConfig.db_path),
        frontier_baseline_model=os.environ.get("VAYU_FRONTIER_MODEL")
        or t.get("frontier_baseline_model", TelemetryConfig.frontier_baseline_model),
    )

    # ── tiers ──
    tiers_raw = raw.get("tiers", {})
    tiers: Dict[int, TierConfig] = {}
    for tier_key, tier_val in tiers_raw.items():
        tier_id = int(tier_key)
        tiers[tier_id] = TierConfig(
            model=tier_val.get("model", ""),
            base_url=tier_val.get("base_url", TierConfig.base_url),
            api_key_env=tier_val.get("api_key_env", TierConfig.api_key_env),
        )
    if not tiers:
        tiers = dict(_DEFAULT_TIERS)

    # ── pricing ──
    p = raw.get("pricing", {})
    overrides: Dict[str, PricingOverride] = {}
    for model_name, ov in (p.get("overrides") or {}).items():
        overrides[model_name] = PricingOverride(
            input_cost_per_1m=float(ov.get("input_cost_per_1m", 0.0)),
            output_cost_per_1m=float(ov.get("output_cost_per_1m", 0.0)),
            cache_read_cost_per_1m=ov.get("cache_read_cost_per_1m"),
        )
    pricing = PricingConfig(
        sync_url=p.get("sync_url", PricingConfig.sync_url),
        cache_path=p.get("cache_path", PricingConfig.cache_path),
        offline_mode=bool(p.get("offline_mode", False)),
        overrides=overrides,
    )

    return VayuConfig(router=router, telemetry=telemetry, tiers=tiers, pricing=pricing)
