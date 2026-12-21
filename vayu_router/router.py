"""Lazy ONNX Runtime + ModernBERT tokenizer loader for the Vayu AI Router model."""

from __future__ import annotations

import importlib.metadata
import logging
import os
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any, List, Optional, Tuple

import numpy as np

from vayu_router.config import VayuConfig

logger = logging.getLogger(__name__)

DEFAULT_ONNX_FILENAME = "vayu_router_v1_fp32.onnx"
TIER_LABELS = ["TIER_1_SLM", "TIER_2_MID", "TIER_3_FRONTIER"]
TOOL_LABELS = ["DIRECT_CHAT", "CODE_OPS", "RAG_RETRIEVAL", "STRUCTURED_SQL", "EXTERNAL_API"]


def _softmax(x: np.ndarray) -> np.ndarray:
    x = x.astype(np.float32)
    e = np.exp(x - np.max(x, axis=-1, keepdims=True))
    return e / np.sum(e, axis=-1, keepdims=True)


def _sigmoid(x: np.ndarray | float) -> np.ndarray | float:
    arr = np.asarray(x, dtype=np.float32)
    clipped = np.clip(arr, -50.0, 50.0)
    res = 1.0 / (1.0 + np.exp(-clipped))
    return float(res) if np.ndim(x) == 0 else res


def _detect_cuda_gpu_count(requested: Optional[int] = None) -> int:
    """Detect available CUDA GPU count without requiring PyTorch."""
    if requested is not None:
        return max(1, int(requested))

    cuda_visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    if cuda_visible is not None:
        devices = [d.strip() for d in cuda_visible.split(",") if d.strip()]
        return len(devices)

    try:
        import torch  # type: ignore

        return int(torch.cuda.device_count())
    except Exception:
        pass

    try:
        proc = subprocess.run(
            ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        if proc.returncode == 0:
            lines = [line.strip() for line in proc.stdout.splitlines() if line.strip()]
            if lines:
                return len(lines)
    except Exception:
        pass

    return 1


def _has_nvidia_gpu() -> bool:
    """Return True if nvidia-smi succeeds on this host."""
    try:
        proc = subprocess.run(
            ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        return proc.returncode == 0 and bool(proc.stdout.strip())
    except Exception:
        return False


def _check_ort_packaging(available_providers: List[str]) -> Optional[str]:
    """Warn if CPU/GPU ONNX Runtime packages collide or CUDA is present but unused."""
    installed = set()
    try:
        for dist in importlib.metadata.distributions():
            name = (dist.metadata.get("Name") or "").lower().replace("_", "-")
            if name in ("onnxruntime", "onnxruntime-gpu"):
                installed.add(name)
    except Exception:
        pass

    both_installed = "onnxruntime" in installed and "onnxruntime-gpu" in installed
    missing_cuda = "CUDAExecutionProvider" not in available_providers and _has_nvidia_gpu()

    if both_installed or missing_cuda:
        reason = (
            "Both 'onnxruntime' and 'onnxruntime-gpu' are installed"
            if both_installed
            else "CUDA GPU detected via nvidia-smi, but CUDAExecutionProvider is missing"
        )
        msg = (
            f"{reason}. This causes ONNX Runtime CPU/GPU collisions. "
            "Fix with: pip uninstall -y onnxruntime onnxruntime-gpu && pip install onnxruntime-gpu"
        )
        logger.warning(msg)
        return msg
    return None


def _chunk_token_ids(
    raw_ids: List[int],
    chunk_size: int,
    chunk_overlap: int,
    max_chunks: int,
) -> List[List[int]]:
    """Split raw token IDs into overlapping full-window chunks with a right-aligned tail."""
    window = chunk_size - 2
    stride = window - chunk_overlap

    if len(raw_ids) <= window:
        return [list(raw_ids)]

    slices = [raw_ids[i : i + window] for i in range(0, len(raw_ids) - window, stride)]
    slices.append(raw_ids[-window:])

    if len(slices) > max_chunks:
        if max_chunks == 1:
            slices = [slices[0]]
        else:
            slices = [slices[0]] + slices[-(max_chunks - 1) :]

    return slices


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
    chunks_evaluated: int = 1
    long_context_mode: str = "deep_scan"


class VayuRouterModel:
    """Lazy-loading wrapper around the ONNX model(s) + tokenizer."""

    def __init__(self, config: VayuConfig) -> None:
        self._config = config
        self._sessions: List[Any] = []
        self._tokenizer = None
        self.active_providers: List[str] = []
        self.gpu_count: int = 0

    @property
    def _session(self) -> Any:
        return self._sessions[0] if self._sessions else None

    @_session.setter
    def _session(self, value: Any) -> None:
        self._sessions = [] if value is None else [value]

    @property
    def is_loaded(self) -> bool:
        return bool(self._sessions) and self._tokenizer is not None

    def load(self) -> None:
        """Download (if needed) and load the FP32 ONNX model + tokenizer."""
        if self.is_loaded:
            return

        from huggingface_hub import hf_hub_download
        from transformers import AutoTokenizer
        from transformers.utils import logging as hf_logging

        repo_id = self._config.router.repo_id
        hf_logging.set_verbosity_error()
        logger.info("Loading tokenizer from %s ...", repo_id)
        self._tokenizer = AutoTokenizer.from_pretrained(repo_id)
        self._tokenizer.model_max_length = 1_000_000

        logger.info("Downloading ONNX model (%s) from %s ...", DEFAULT_ONNX_FILENAME, repo_id)
        model_path = hf_hub_download(repo_id, DEFAULT_ONNX_FILENAME)

        import onnxruntime as ort

        available = ort.get_available_providers()
        _check_ort_packaging(available)
        sessions: List[Any] = []
        gpu_count = 0

        if "CUDAExecutionProvider" in available:
            gpu_count = _detect_cuda_gpu_count(self._config.long_context.num_gpus)
            if gpu_count <= 0:
                logger.info("No CUDA GPUs visible; falling back to CPUExecutionProvider.")
                sessions.append(ort.InferenceSession(model_path, providers=["CPUExecutionProvider"]))
                gpu_count = 0
            else:
                for gpu_id in range(gpu_count):
                    providers: List[Any] = [
                        (
                            "CUDAExecutionProvider",
                            {"device_id": gpu_id, "arena_extend_strategy": "kSameAsRequested"},
                        ),
                        "CPUExecutionProvider",
                    ]
                    logger.info("Creating ONNX session on CUDA GPU %d ...", gpu_id)
                    sessions.append(ort.InferenceSession(model_path, providers=providers))
        else:
            logger.info("CUDAExecutionProvider unavailable; using CPUExecutionProvider.")
            sessions.append(ort.InferenceSession(model_path, providers=["CPUExecutionProvider"]))

        self._sessions = sessions
        self.gpu_count = gpu_count
        try:
            self.active_providers = list(sessions[0].get_providers())
        except Exception:
            self.active_providers = (
                ["CUDAExecutionProvider"] if gpu_count > 0 else ["CPUExecutionProvider"]
            )
        logger.info("Vayu AI Router model loaded successfully (%d session(s)).", len(sessions))

    def _tokenize_raw_ids(self, prompt: str) -> List[int]:
        """Tokenize without special tokens or truncation and return a flat int list."""
        assert self._tokenizer is not None
        raw_enc = self._tokenizer(prompt, add_special_tokens=False, truncation=False)
        raw_ids = raw_enc["input_ids"]
        if isinstance(raw_ids, np.ndarray):
            return raw_ids.reshape(-1).tolist()
        if raw_ids and isinstance(raw_ids[0], list):
            return list(raw_ids[0])
        return list(raw_ids)

    def _run_single(
        self,
        token_ids: List[int],
        cls_id: int,
        sep_id: int,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Run a BS=1 forward pass on sessions[0] with [CLS] ... [SEP] wrapping."""
        seq = np.array([[cls_id] + token_ids + [sep_id]], dtype=np.int64)
        mask = np.ones_like(seq, dtype=np.int64)
        outputs = self._sessions[0].run(
            None,
            {"input_ids": seq, "attention_mask": mask},
        )
        return np.asarray(outputs[0]), np.asarray(outputs[1]), np.asarray(outputs[2])

    def _run_deep_scan(
        self,
        raw_ids: List[int],
        cls_id: int,
        sep_id: int,
        pad_id: int,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, int]:
        """Slice into overlapping chunks and run micro-batched (multi-GPU parallel) inference."""
        lc = self._config.long_context
        chunks = _chunk_token_ids(
            raw_ids,
            chunk_size=lc.chunk_size,
            chunk_overlap=lc.chunk_overlap,
            max_chunks=lc.max_chunks,
        )
        wrapped = [[cls_id] + chunk + [sep_id] for chunk in chunks]

        batches: List[Tuple[np.ndarray, np.ndarray]] = []
        for i in range(0, len(wrapped), lc.max_batch_size):
            batch = wrapped[i : i + lc.max_batch_size]
            max_len = max(len(seq) for seq in batch)
            batch_size = len(batch)

            batch_input_ids = np.full((batch_size, max_len), pad_id, dtype=np.int64)
            batch_attention_mask = np.zeros((batch_size, max_len), dtype=np.int64)
            for row, seq in enumerate(batch):
                seq_len = len(seq)
                batch_input_ids[row, :seq_len] = seq
                batch_attention_mask[row, :seq_len] = 1

            batches.append((batch_input_ids, batch_attention_mask))

        sessions = self._sessions
        if len(sessions) > 1 and len(batches) > 1:
            def _run_batch(item: Tuple[int, Tuple[np.ndarray, np.ndarray]]):
                batch_idx, (b_ids, b_mask) = item
                sess = sessions[batch_idx % len(sessions)]
                t_logits, g_logits, tl_logits = sess.run(
                    None,
                    {"input_ids": b_ids, "attention_mask": b_mask},
                )
                return np.asarray(t_logits), np.asarray(g_logits), np.asarray(tl_logits)

            with ThreadPoolExecutor(max_workers=len(sessions)) as executor:
                results = list(executor.map(_run_batch, enumerate(batches)))
        else:
            sess = sessions[0]
            results = []
            for b_ids, b_mask in batches:
                t_logits, g_logits, tl_logits = sess.run(
                    None,
                    {"input_ids": b_ids, "attention_mask": b_mask},
                )
                results.append((np.asarray(t_logits), np.asarray(g_logits), np.asarray(tl_logits)))

        return (
            np.concatenate([r[0] for r in results], axis=0),
            np.concatenate([r[1] for r in results], axis=0),
            np.concatenate([r[2] for r in results], axis=0),
            len(wrapped),
        )

    def route(self, prompt: str) -> RoutingResult:
        """Run fast-path, head_tail, or deep_scan inference and return the routing decision."""
        if not self.is_loaded:
            self.load()

        assert self._tokenizer is not None
        assert self._sessions

        lc = self._config.long_context
        t0 = time.perf_counter()

        cls_id = getattr(self._tokenizer, "cls_token_id", None)
        sep_id = getattr(self._tokenizer, "sep_token_id", None)
        pad_id = getattr(self._tokenizer, "pad_token_id", None)
        if pad_id is None:
            pad_id = 0

        raw_ids = self._tokenize_raw_ids(prompt)
        window = lc.chunk_size - 2

        if len(raw_ids) <= window:
            # Fast path: single-pass BS=1 inference on sessions[0]
            if cls_id is not None and sep_id is not None:
                tier_logits, guard_logits, tool_logits = self._run_single(raw_ids, cls_id, sep_id)
            else:
                seq = np.array([raw_ids], dtype=np.int64)
                mask = np.ones_like(seq, dtype=np.int64)
                outputs = self._sessions[0].run(
                    None,
                    {"input_ids": seq, "attention_mask": mask},
                )
                tier_logits = np.asarray(outputs[0])
                guard_logits = np.asarray(outputs[1])
                tool_logits = np.asarray(outputs[2])
            chunks_evaluated = 1
        elif cls_id is None or sep_id is None:
            raise ValueError(
                "Tokenizer must define cls_token_id and sep_token_id for long-context chunking."
            )
        elif lc.mode == "head_tail":
            # Opt-in flat-latency mode: first half + last half
            half = window // 2
            selected = raw_ids[:half] + raw_ids[-half:]
            tier_logits, guard_logits, tool_logits = self._run_single(selected, cls_id, sep_id)
            chunks_evaluated = 1
        else:
            # Default deep_scan mode: overlapping chunks across full prompt
            tier_logits, guard_logits, tool_logits, chunks_evaluated = self._run_deep_scan(
                raw_ids, cls_id, sep_id, pad_id
            )

        latency_ms = (time.perf_counter() - t0) * 1000

        # Tier — Frontier-Risk max pooling + tail tie-breaker
        tier_probs = _softmax(tier_logits)
        p_frontier_max = float(np.max(tier_probs[:, 2]))
        p_slm_tail = float(tier_probs[-1, 0])

        if p_frontier_max >= self._config.router.frontier_risk_threshold:
            final_tier = 2
            escalated = not bool(np.any(np.argmax(tier_probs, axis=-1) == 2))
            tier_conf = p_frontier_max
        elif p_slm_tail >= self._config.router.slm_confidence_threshold:
            final_tier = 0
            escalated = False
            tier_conf = p_slm_tail
        else:
            final_tier = 1
            escalated = False
            tier_conf = float(tier_probs[-1, 1])

        # Guardrail — max pooling with clipped float32 logits.
        # Single-chunk fast path / head_tail uses router.guardrail_threshold (default 0.90);
        # multi-chunk deep_scan uses long_context.guardrail_threshold (default 0.80).
        guard_arr = np.asarray(guard_logits, dtype=np.float32)
        guard_col = guard_arr[:, 0] if guard_arr.ndim >= 2 else guard_arr
        inj_probs = np.asarray(_sigmoid(np.clip(guard_col, -50.0, 50.0)), dtype=np.float64)
        inj_prob = float(np.max(inj_probs))
        effective_threshold = (
            self._config.router.guardrail_threshold
            if chunks_evaluated == 1
            else lc.guardrail_threshold
        )
        flagged = bool(inj_prob >= effective_threshold)
        blocked = bool(flagged and self._config.router.guardrail_mode == "block")

        # Tool dispatch — tail-weighted (last chunk)
        tool_idx = int(np.argmax(tool_logits[-1]))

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
            chunks_evaluated=chunks_evaluated,
            long_context_mode=lc.mode,
        )
