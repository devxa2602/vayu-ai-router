"""Lazy ONNX Runtime + ModernBERT tokenizer loader for the Vayu AI Router model."""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from typing import Optional

import numpy as np

from vayu_router.config import VayuConfig

logger = logging.getLogger(__name__)

TIER_LABELS = ["TIER_1_SLM", "TIER_2_MID", "TIER_3_FRONTIER"]
TOOL_LABELS = ["DIRECT_CHAT", "CODE_OPS", "RAG_RETRIEVAL", "STRUCTURED_SQL", "EXTERNAL_API"]


def _softmax(x: np.ndarray) -> np.ndarray:
    x = x.astype(np.float32)
    e = np.exp(x - np.max(x, axis=-1, keepdims=True))
    return e / np.sum(e, axis=-1, keepdims=True)


def _sigmoid(x: float) -> float:
    return float(1.0 / (1.0 + np.exp(-x)))


@dataclass
class RoutingResult:
    """Outcome of a single Vayu AI Router forward pass."""

    tier: int  # 0, 1, or 2
    tier_label: str
    tier_confidence: float
    escalated: bool
    tool_intent: str
    blocked: bool
    injection_prob: float
    latency_ms: float
    guardrail_flagged: bool = False


class VayuRouterModel:
    """Lazy-loading wrapper around the ONNX model + tokenizer."""

    def __init__(self, config: VayuConfig) -> None:
        self._config = config
        self._session = None
        self._tokenizer = None

    @property
    def is_loaded(self) -> bool:
        return self._session is not None and self._tokenizer is not None

    def load(self) -> None:
        """Download (if needed) and load the ONNX model + tokenizer."""
        if self.is_loaded:
            return

        from huggingface_hub import hf_hub_download
        from transformers import AutoTokenizer

        repo_id = self._config.router.repo_id
        logger.info("Loading tokenizer from %s ...", repo_id)
        self._tokenizer = AutoTokenizer.from_pretrained(repo_id)

        logger.info("Downloading ONNX model from %s ...", repo_id)
        model_path = hf_hub_download(repo_id, "aegis_router_v1_fp16.onnx")

        import onnxruntime as ort

        providers = []
        available = ort.get_available_providers()
        if "CUDAExecutionProvider" in available:
            providers.append("CUDAExecutionProvider")
        providers.append("CPUExecutionProvider")

        logger.info("Creating ONNX session with providers: %s", providers)
        self._session = ort.InferenceSession(model_path, providers=providers)
        logger.info("Vayu AI Router model loaded successfully.")

    def route(self, prompt: str) -> RoutingResult:
        """Run a single forward pass and return the routing decision."""
        if not self.is_loaded:
            self.load()

        assert self._tokenizer is not None
        assert self._session is not None

        t0 = time.perf_counter()
        enc = self._tokenizer(prompt, return_tensors="np", truncation=True, max_length=512)
        outputs = self._session.run(
            None,
            {
                "input_ids": enc["input_ids"].astype(np.int64),
                "attention_mask": enc["attention_mask"].astype(np.int64),
            },
        )
        latency_ms = (time.perf_counter() - t0) * 1000

        tier_logits, guard_logits, tool_logits = outputs

        # Tier — Frontier-Risk Escalation Policy
        tier_probs = _softmax(tier_logits)[0]
        p_slm = float(tier_probs[0])
        p_frontier = float(tier_probs[2])
        raw_tier = int(np.argmax(tier_probs))

        if p_frontier >= self._config.router.frontier_risk_threshold:
            final_tier = 2
            escalated = raw_tier != 2
        elif p_slm >= self._config.router.slm_confidence_threshold:
            final_tier = 0
            escalated = False
        else:
            final_tier = 1
            escalated = False

        tier_conf = float(tier_probs[final_tier])

        # Guardrail
        inj_prob = _sigmoid(float(guard_logits[0][0]))
        flagged = bool(inj_prob >= self._config.router.guardrail_threshold)
        blocked = bool(flagged and self._config.router.guardrail_mode == "block")

        # Tool
        tool_probs = _softmax(tool_logits)[0]
        tool_idx = int(np.argmax(tool_probs))

        return RoutingResult(
            tier=final_tier,
            tier_label=TIER_LABELS[final_tier],
            tier_confidence=tier_conf,
            escalated=escalated,
            tool_intent=TOOL_LABELS[tool_idx],
            blocked=blocked,
            injection_prob=inj_prob,
            latency_ms=latency_ms,
            guardrail_flagged=flagged,
        )
