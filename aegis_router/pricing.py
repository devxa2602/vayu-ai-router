"""Dynamic & cache-aware cost engine with LiteLLM pricing auto-sync."""

from __future__ import annotations

import json
import logging
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

from aegis_router.config import AegisConfig, PricingOverride

logger = logging.getLogger(__name__)


@dataclass
class CostResult:
    """Result of a cost calculation."""

    actual_cost_usd: float
    cost_status: str  # "PRICED" | "UNPRICED"


class CostEngine:
    """Hierarchical cost lookup: config overrides → LiteLLM cache → UNPRICED."""

    def __init__(self, config: AegisConfig) -> None:
        self._overrides: Dict[str, PricingOverride] = config.pricing.overrides
        self._litellm_map: Dict[str, Dict[str, Any]] = {}
        self._config = config
        self._load_litellm_prices()

    # ── LiteLLM price loading ────────────────────────────────────────────

    def _resolve_cache_path(self) -> Path:
        return Path(os.path.expanduser(self._config.pricing.cache_path))

    def _load_litellm_prices(self) -> None:
        """Load from remote (with timeout) → save to cache; fall back to cache."""
        cache_path = self._resolve_cache_path()

        if not self._config.pricing.offline_mode:
            try:
                self._fetch_and_cache(cache_path)
                return
            except Exception as exc:
                logger.warning("Failed to fetch LiteLLM pricing (%s); falling back to cache.", exc)

        # Offline or fetch failed – try cache
        if cache_path.exists():
            try:
                with open(cache_path, "r", encoding="utf-8") as fh:
                    self._litellm_map = json.load(fh)
                logger.info("Loaded cached LiteLLM pricing from %s (%d models).", cache_path, len(self._litellm_map))
            except Exception as exc:
                logger.warning("Failed to load LiteLLM cache (%s).", exc)
        else:
            logger.info("No cached LiteLLM pricing available. Models not in overrides will be UNPRICED.")

    def _fetch_and_cache(self, cache_path: Path) -> None:
        import httpx

        resp = httpx.get(self._config.pricing.sync_url, timeout=10.0, follow_redirects=True)
        resp.raise_for_status()
        data = resp.json()
        self._litellm_map = data

        cache_path.parent.mkdir(parents=True, exist_ok=True)
        with open(cache_path, "w", encoding="utf-8") as fh:
            json.dump(data, fh)
        logger.info("Fetched & cached LiteLLM pricing (%d models).", len(data))

    def sync_prices(self) -> None:
        """Force a re-sync of LiteLLM pricing (useful for long-running servers)."""
        self._load_litellm_prices()

    # ── Cost lookup ──────────────────────────────────────────────────────

    def _lookup(self, model: str) -> Optional[Dict[str, float]]:
        """Return per-token costs for *model*, or ``None`` if unavailable."""

        # 1. Config overrides
        if model in self._overrides:
            ov = self._overrides[model]
            result: Dict[str, float] = {
                "input_cost_per_token": ov.input_cost_per_1m / 1_000_000,
                "output_cost_per_token": ov.output_cost_per_1m / 1_000_000,
            }
            if ov.cache_read_cost_per_1m is not None:
                result["cache_read_input_token_cost"] = ov.cache_read_cost_per_1m / 1_000_000
            return result

        # 2. LiteLLM map
        entry = self._litellm_map.get(model)
        if entry and ("input_cost_per_token" in entry or "output_cost_per_token" in entry):
            return {
                "input_cost_per_token": float(entry.get("input_cost_per_token", 0.0)),
                "output_cost_per_token": float(entry.get("output_cost_per_token", 0.0)),
                "cache_read_input_token_cost": float(entry.get("cache_read_input_token_cost", entry.get("input_cost_per_token", 0.0))),
            }

        return None

    def calculate_cost(
        self,
        model: str,
        prompt_tokens: int,
        completion_tokens: int,
        cached_tokens: int = 0,
    ) -> CostResult:
        """Compute the cost in USD for a completed request."""

        prices = self._lookup(model)
        if prices is None:
            return CostResult(actual_cost_usd=0.0, cost_status="UNPRICED")

        input_price = prices["input_cost_per_token"]
        output_price = prices["output_cost_per_token"]
        cache_price = prices.get("cache_read_input_token_cost", input_price)

        non_cached_input = max(0, prompt_tokens - cached_tokens)
        cost = (non_cached_input * input_price) + (cached_tokens * cache_price) + (completion_tokens * output_price)

        return CostResult(actual_cost_usd=cost, cost_status="PRICED")

    def estimate_counterfactual(
        self,
        frontier_model: str,
        prompt_tokens: int,
        assumed_completion_tokens: int = 150,
    ) -> float:
        """Estimate what the request *would have* cost on the frontier model."""
        prices = self._lookup(frontier_model)
        if prices is None:
            return 0.0
        return (prompt_tokens * prices["input_cost_per_token"]) + (assumed_completion_tokens * prices["output_cost_per_token"])

    @staticmethod
    def parse_usage(usage: Dict[str, Any]) -> Tuple[int, int, int]:
        """Extract (prompt_tokens, completion_tokens, cached_tokens) from an upstream usage dict.

        Handles both OpenAI and Anthropic formats.
        """
        prompt_tokens = int(usage.get("prompt_tokens", 0))
        completion_tokens = int(usage.get("completion_tokens", 0))

        # Cached tokens: OpenAI format
        cached_tokens = 0
        details = usage.get("prompt_tokens_details")
        if isinstance(details, dict):
            cached_tokens = int(details.get("cached_tokens", 0))

        # Cached tokens: Anthropic format
        if cached_tokens == 0:
            cached_tokens = int(usage.get("cache_read_input_tokens", 0))

        return prompt_tokens, completion_tokens, cached_tokens
