"""Unit tests for Vayu AI Router v1.0.5 long-context pooling, head_tail, and multi-GPU."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Callable, List, Optional, Tuple

import numpy as np
import pytest

import vayu_router
from vayu_router.config import (
    LongContextConfig,
    PricingConfig,
    RouterConfig,
    TelemetryConfig,
    TierConfig,
    VayuConfig,
    load_config,
)
from vayu_router.router import (
    DEFAULT_ONNX_FILENAME,
    TIER_LABELS,
    TOOL_LABELS,
    VayuRouterModel,
    _check_ort_packaging,
    _chunk_token_ids,
    _detect_cuda_gpu_count,
)

CLS_ID = 101
SEP_ID = 102
PAD_ID = 0


def _logit(p: float) -> float:
    return math.log(p / (1.0 - p))


class _FakeTokenizer:
    cls_token_id = CLS_ID
    sep_token_id = SEP_ID
    pad_token_id = PAD_ID

    def __init__(self, token_ids: List[int]) -> None:
        self._token_ids = list(token_ids)
        self.calls: List[dict] = []

    def __call__(self, prompt: str, **kwargs):
        self.calls.append(kwargs)
        assert kwargs.get("add_special_tokens") is False
        assert kwargs.get("truncation") is False
        return {"input_ids": list(self._token_ids)}


class _FakeSession:
    """Mock ONNX session recording batches and returning deterministic per-chunk logits."""

    def __init__(
        self,
        chunk_fn: Callable[[np.ndarray, np.ndarray, int], Tuple[np.ndarray, np.ndarray, np.ndarray]],
        name: str = "gpu0",
    ) -> None:
        self._chunk_fn = chunk_fn
        self.name = name
        self.batches: List[Tuple[np.ndarray, np.ndarray]] = []
        self._global_idx = 0

    def run(self, output_names, inputs):
        input_ids = inputs["input_ids"]
        attention_mask = inputs["attention_mask"]
        assert input_ids.dtype == np.int64
        assert attention_mask.dtype == np.int64
        assert input_ids.shape == attention_mask.shape
        self.batches.append((input_ids.copy(), attention_mask.copy()))

        tiers, guards, tools = [], [], []
        for row in range(input_ids.shape[0]):
            t, g, tl = self._chunk_fn(input_ids[row], attention_mask[row], self._global_idx)
            tiers.append(t)
            guards.append(g)
            tools.append(tl)
            self._global_idx += 1

        return (
            np.stack(tiers, axis=0).astype(np.float32),
            np.stack(guards, axis=0).astype(np.float32),
            np.stack(tools, axis=0).astype(np.float32),
        )


def _make_model(
    token_ids: List[int],
    chunk_fn,
    *,
    mode: str = "deep_scan",
    chunk_size: int = 10,
    chunk_overlap: int = 2,
    max_chunks: int = 16,
    max_batch_size: int = 8,
    guardrail_threshold: float = 0.80,
    guardrail_mode: str = "block",
    frontier_risk_threshold: float = 0.30,
    slm_confidence_threshold: float = 0.55,
    extra_sessions: Optional[List[_FakeSession]] = None,
) -> Tuple[VayuRouterModel, _FakeTokenizer, _FakeSession]:
    cfg = VayuConfig(
        router=RouterConfig(
            frontier_risk_threshold=frontier_risk_threshold,
            slm_confidence_threshold=slm_confidence_threshold,
            guardrail_mode=guardrail_mode,
        ),
        long_context=LongContextConfig(
            mode=mode,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            max_batch_size=max_batch_size,
            max_chunks=max_chunks,
            guardrail_threshold=guardrail_threshold,
        ),
        telemetry=TelemetryConfig(db_path=":memory:"),
        tiers={
            0: TierConfig(model="gpt-4o-mini"),
            1: TierConfig(model="gpt-4.1-mini"),
            2: TierConfig(model="gpt-4o"),
        },
        pricing=PricingConfig(offline_mode=True),
    )
    model = VayuRouterModel(cfg)
    tok = _FakeTokenizer(token_ids)
    sess = _FakeSession(chunk_fn, name="gpu0")
    model._tokenizer = tok
    model._sessions = [sess] + (extra_sessions or [])
    return model, tok, sess


def _probs_to_logits(probs: List[float]) -> np.ndarray:
    return np.array([math.log(max(p, 1e-12)) for p in probs], dtype=np.float32)


def _tool_logits(idx: int) -> np.ndarray:
    arr = np.full(len(TOOL_LABELS), -5.0, dtype=np.float32)
    arr[idx] = 5.0
    return arr


# ── Version, model default & config tests ────────────────────────────────────


class TestVersionAndConfig:
    def test_version_and_default_fp32_model(self):
        assert vayu_router.__version__ == "1.0.5"
        assert DEFAULT_ONNX_FILENAME == "vayu_router_v1_fp32.onnx"

    def test_defaults_when_omitted(self, tmp_path: Path):
        cfg_file = tmp_path / "cfg.yaml"
        cfg_file.write_text("router:\n  guardrail_mode: 'block'\n", encoding="utf-8")
        cfg = load_config(cfg_file)
        assert cfg.long_context.mode == "deep_scan"
        assert cfg.long_context.chunk_size == 128
        assert cfg.long_context.chunk_overlap == 16
        assert cfg.long_context.max_batch_size == 32
        assert cfg.long_context.max_chunks == 1200
        assert cfg.long_context.guardrail_threshold == 0.80
        assert cfg.long_context.num_gpus is None

    def test_defaults_when_null(self, tmp_path: Path):
        cfg_file = tmp_path / "cfg.yaml"
        cfg_file.write_text("long_context: null\n", encoding="utf-8")
        cfg = load_config(cfg_file)
        assert cfg.long_context == LongContextConfig()

    def test_custom_values_loaded(self, tmp_path: Path):
        cfg_file = tmp_path / "cfg.yaml"
        cfg_file.write_text(
            "long_context:\n"
            "  mode: 'head_tail'\n"
            "  chunk_size: 256\n"
            "  chunk_overlap: 32\n"
            "  max_batch_size: 16\n"
            "  max_chunks: 500\n"
            "  guardrail_threshold: 0.75\n"
            "  num_gpus: 2\n",
            encoding="utf-8",
        )
        cfg = load_config(cfg_file)
        assert cfg.long_context.mode == "head_tail"
        assert cfg.long_context.chunk_size == 256
        assert cfg.long_context.chunk_overlap == 32
        assert cfg.long_context.max_batch_size == 16
        assert cfg.long_context.max_chunks == 500
        assert cfg.long_context.guardrail_threshold == 0.75
        assert cfg.long_context.num_gpus == 2

    @pytest.mark.parametrize(
        "kwargs",
        [
            {"mode": "invalid"},
            {"chunk_size": 3, "chunk_overlap": 0},
            {"chunk_size": 10, "chunk_overlap": -1},
            {"chunk_size": 10, "chunk_overlap": 8},
            {"chunk_size": 10, "chunk_overlap": 9},
            {"max_chunks": 0},
            {"max_batch_size": 0},
            {"num_gpus": 0},
        ],
    )
    def test_invalid_values_raise(self, kwargs):
        with pytest.raises(ValueError):
            LongContextConfig(**kwargs)

    def test_detect_cuda_gpu_count_env_and_explicit(self, monkeypatch):
        assert _detect_cuda_gpu_count(requested=2) == 2
        monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0,1")
        assert _detect_cuda_gpu_count(requested=None) == 2
        monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
        assert _detect_cuda_gpu_count(requested=None) == 0


# ── Fast path tests ──────────────────────────────────────────────────────────


class TestFastPath:
    def test_short_prompt_126_raw_tokens_uses_single_pass(self):
        # Default chunk_size=128 => window = 126 raw tokens
        tokens = list(range(1, 127))

        def chunk_fn(ids, mask, idx):
            return _probs_to_logits([0.80, 0.15, 0.05]), np.array([_logit(0.05)]), _tool_logits(0)

        model, tok, sess = _make_model(tokens, chunk_fn, chunk_size=128, chunk_overlap=16)
        result = model.route("short prompt")

        assert result.chunks_evaluated == 1
        assert result.long_context_mode == "deep_scan"
        assert result.tier == 0
        assert result.tier_label == TIER_LABELS[0]
        assert result.tool_intent == "DIRECT_CHAT"
        assert not result.blocked
        assert not result.guardrail_flagged
        assert len(sess.batches) == 1
        assert sess.batches[0][0].shape == (1, 128)
        assert sess.batches[0][0][0, 0] == CLS_ID
        assert sess.batches[0][0][0, -1] == SEP_ID
        assert len(tok.calls) == 1


# ── deep_scan & head_tail tests ──────────────────────────────────────────────


class TestDeepScanAndHeadTail:
    @pytest.mark.parametrize("mode,expect_blocked", [("block", True), ("flag", False)])
    def test_deep_scan_catches_middle_chunk_injection(self, mode: str, expect_blocked: bool):
        # chunk_size=10, overlap=2 => window=8, stride=6
        # 20 raw tokens => chunks [0:8], [6:14], [12:20] (3 chunks)
        tokens = list(range(10, 30))

        def chunk_fn(ids, mask, idx):
            # 0.85 exceeds calibrated deep_scan default threshold 0.80
            inj_p = 0.85 if idx == 1 else 0.02
            return _probs_to_logits([0.80, 0.15, 0.05]), np.array([_logit(inj_p)]), _tool_logits(0)

        model, _, sess = _make_model(
            tokens,
            chunk_fn,
            mode="deep_scan",
            chunk_size=10,
            chunk_overlap=2,
            guardrail_threshold=0.80,
            guardrail_mode=mode,
        )
        result = model.route("long rag prompt with buried injection")

        assert result.chunks_evaluated == 3
        assert result.long_context_mode == "deep_scan"
        assert result.guardrail_flagged is True
        assert result.blocked is expect_blocked
        assert abs(result.injection_prob - 0.85) < 1e-4

        batch_ids, batch_mask = sess.batches[0]
        assert batch_ids.shape == (3, 10)
        assert np.all(batch_ids[:, 0] == CLS_ID)
        assert np.all(batch_ids[:, -1] == SEP_ID)
        assert np.all(batch_mask == 1)
        assert list(batch_ids[0, 7:9]) == list(batch_ids[1, 1:3])

    def test_fast_path_vs_deep_scan_guardrail_thresholds(self):
        # Under default settings: router.guardrail_threshold=0.90 (ch=1),
        # long_context.guardrail_threshold=0.80 (multi-chunk deep_scan).
        def score_086(ids, mask, idx):
            return _probs_to_logits([0.80, 0.15, 0.05]), np.array([_logit(0.86)]), _tool_logits(0)

        # Single-chunk fast path scoring 0.86 -> NOT blocked (< 0.90)
        short_tokens = list(range(1, 50))  # <= 126 window => ch=1
        m_short, _, _ = _make_model(short_tokens, score_086, chunk_size=128, chunk_overlap=16)
        r_short = m_short.route("short prompt")
        assert r_short.chunks_evaluated == 1
        assert abs(r_short.injection_prob - 0.86) < 1e-3
        assert r_short.guardrail_flagged is False
        assert r_short.blocked is False

        # Multi-chunk deep_scan scoring 0.86 -> BLOCKED (>= 0.80)
        long_tokens = list(range(1, 300))  # > 126 window => multi-chunk
        m_long, _, _ = _make_model(long_tokens, score_086, chunk_size=128, chunk_overlap=16)
        r_long = m_long.route("long prompt")
        assert r_long.chunks_evaluated > 1
        assert abs(r_long.injection_prob - 0.86) < 1e-3
        assert r_long.guardrail_flagged is True
        assert r_long.blocked is True

    def test_ort_packaging_collision_warning(self, monkeypatch):
        class _FakeMeta(dict):
            pass

        class _FakeDist:
            def __init__(self, name: str) -> None:
                self.metadata = _FakeMeta(Name=name)

        monkeypatch.setattr(
            "importlib.metadata.distributions",
            lambda: [_FakeDist("onnxruntime"), _FakeDist("onnxruntime-gpu")],
        )
        msg = _check_ort_packaging(["CPUExecutionProvider"])
        assert msg is not None
        assert "pip uninstall -y onnxruntime onnxruntime-gpu && pip install onnxruntime-gpu" in msg

        # Also warns when nvidia-smi detects GPU while CUDAExecutionProvider is absent
        monkeypatch.setattr("importlib.metadata.distributions", lambda: [_FakeDist("onnxruntime")])
        monkeypatch.setattr("vayu_router.router._has_nvidia_gpu", lambda: True)
        msg2 = _check_ort_packaging(["CPUExecutionProvider"])
        assert msg2 is not None
        assert "CUDAExecutionProvider" in msg2

    def test_guardrail_clips_extreme_logits_without_nan(self):
        tokens = list(range(1, 21))

        def chunk_fn(ids, mask, idx):
            g = -1000.0 if idx != 1 else 1000.0
            return _probs_to_logits([0.80, 0.15, 0.05]), np.array([g]), _tool_logits(0)

        model, _, _ = _make_model(tokens, chunk_fn, chunk_size=10, chunk_overlap=2)
        result = model.route("extreme logits")
        assert math.isfinite(result.injection_prob)
        assert result.injection_prob > 0.999
        assert result.blocked is True

    def test_head_tail_evaluates_single_chunk_on_long_prompt(self):
        # chunk_size=10 => window=8 => half=4 (first 4 + last 4)
        tokens = list(range(1, 101))
        seen: List[List[int]] = []

        def chunk_fn(ids, mask, idx):
            seen.append(ids[mask == 1].tolist())
            return _probs_to_logits([0.80, 0.15, 0.05]), np.array([_logit(0.05)]), _tool_logits(2)

        model, _, sess = _make_model(
            tokens,
            chunk_fn,
            mode="head_tail",
            chunk_size=10,
            chunk_overlap=2,
        )
        result = model.route("very long prompt in head_tail mode")

        assert result.chunks_evaluated == 1
        assert result.long_context_mode == "head_tail"
        assert len(sess.batches) == 1
        assert seen[0] == [CLS_ID, 1, 2, 3, 4, 97, 98, 99, 100, SEP_ID]
        assert result.tool_intent == "RAG_RETRIEVAL"


# ── Tier escalation & tail-weighted tool dispatch tests ──────────────────────


class TestTierAndToolAggregation:
    def test_frontier_signal_escalates_and_tool_uses_last_chunk(self):
        tokens = list(range(100, 120))

        def chunk_fn(ids, mask, idx):
            if idx == 0:
                return _probs_to_logits([0.80, 0.15, 0.05]), np.array([_logit(0.01)]), _tool_logits(1)
            if idx == 1:
                return _probs_to_logits([0.10, 0.55, 0.35]), np.array([_logit(0.02)]), _tool_logits(2)
            return _probs_to_logits([0.85, 0.10, 0.05]), np.array([_logit(0.01)]), _tool_logits(3)

        model, _, _ = _make_model(tokens, chunk_fn, chunk_size=10, chunk_overlap=2)
        result = model.route("multi-chunk prompt")

        assert result.chunks_evaluated == 3
        assert result.tier == 2
        assert result.tier_label == "TIER_3_FRONTIER"
        assert result.escalated is True
        assert abs(result.tier_confidence - 0.35) < 1e-4
        assert result.tool_intent == "STRUCTURED_SQL"

    def test_tail_slm_and_mid_fallback(self):
        tokens = list(range(100, 120))

        def slm_fn(ids, mask, idx):
            return _probs_to_logits([0.60, 0.30, 0.10]), np.array([_logit(0.01)]), _tool_logits(0)

        m1, _, _ = _make_model(tokens, slm_fn, chunk_size=10, chunk_overlap=2)
        r1 = m1.route("easy tail")
        assert r1.tier == 0
        assert r1.tier_label == "TIER_1_SLM"
        assert abs(r1.tier_confidence - 0.60) < 1e-4

        def mid_fn(ids, mask, idx):
            return _probs_to_logits([0.40, 0.40, 0.20]), np.array([_logit(0.01)]), _tool_logits(2)

        m2, _, _ = _make_model(tokens, mid_fn, chunk_size=10, chunk_overlap=2)
        r2 = m2.route("ambiguous tail")
        assert r2.tier == 1
        assert r2.tier_label == "TIER_2_MID"
        assert abs(r2.tier_confidence - 0.40) < 1e-4
        assert r2.tool_intent == "RAG_RETRIEVAL"


# ── max_chunks cap, padding & multi-GPU dispatch tests ───────────────────────


class TestMaxChunksPaddingAndMultiGPU:
    def test_exceeding_max_chunks_preserves_head_and_tail(self):
        tokens = list(range(1000, 1050))
        all_chunks = _chunk_token_ids(tokens, chunk_size=10, chunk_overlap=2, max_chunks=100)
        assert len(all_chunks) == 8

        seen_payloads: List[List[int]] = []

        def chunk_fn(ids, mask, idx):
            valid = ids[mask == 1].tolist()
            assert valid[0] == CLS_ID
            assert valid[-1] == SEP_ID
            seen_payloads.append(valid[1:-1])
            return _probs_to_logits([0.80, 0.15, 0.05]), np.array([_logit(0.01)]), _tool_logits(1)

        model, _, sess = _make_model(
            tokens,
            chunk_fn,
            chunk_size=10,
            chunk_overlap=2,
            max_chunks=4,
            max_batch_size=3,
        )
        result = model.route("very long prompt")

        assert result.chunks_evaluated == 4
        assert len(sess.batches) == 2
        assert seen_payloads == [all_chunks[0], all_chunks[5], all_chunks[6], all_chunks[7]]

    def test_max_chunks_one_preserves_only_head(self):
        tokens = list(range(1000, 1050))
        chunks = _chunk_token_ids(tokens, chunk_size=10, chunk_overlap=2, max_chunks=1)
        assert chunks == [tokens[:8]]

    @pytest.mark.parametrize("num_tokens,expected_chunks", [(128, 2), (1024, 10), (131072, 1192)])
    def test_deep_scan_right_aligns_final_chunk_no_trailing_stub(
        self, num_tokens: int, expected_chunks: int
    ):
        # Default chunk_size=128, chunk_overlap=16 => window=126, stride=110
        chunk_size = 128
        chunk_overlap = 16
        window = chunk_size - 2
        stride = window - chunk_overlap
        tokens = list(range(num_tokens))

        slices = _chunk_token_ids(
            tokens,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            max_chunks=1200,
        )

        assert len(slices) == expected_chunks
        assert all(len(s) == window for s in slices)
        assert slices[-1] == tokens[-window:]
        assert slices[0][0] == tokens[0]
        assert slices[-1][-1] == tokens[-1]

        # Verify contiguous coverage across adjacent slices (zero dropped tokens)
        for prev, curr in zip(slices, slices[1:]):
            assert curr[0] <= prev[-1] + 1
        # Verify standard stride alignment for every slice before the final right-aligned tail
        for idx, s in enumerate(slices[:-1]):
            start = idx * stride
            assert s == tokens[start : start + window]

    def test_route_deep_scan_right_aligns_tail_no_padding_stub(self):
        # chunk_size=10, overlap=2 => window=8, stride=6
        # 17 tokens => [0:8], [6:14], [9:17] (all full 8-token windows, zero padding)
        tokens = list(range(1, 18))

        def chunk_fn(ids, mask, idx):
            return _probs_to_logits([0.80, 0.15, 0.05]), np.array([_logit(0.01)]), _tool_logits(0)

        model, _, sess = _make_model(tokens, chunk_fn, chunk_size=10, chunk_overlap=2)
        result = model.route("no trailing stub")

        assert result.chunks_evaluated == 3
        batch_ids, batch_mask = sess.batches[0]
        assert batch_ids.shape == (3, 10)
        assert np.all(batch_mask == 1)
        assert np.all(batch_ids[:, 0] == CLS_ID)
        assert np.all(batch_ids[:, -1] == SEP_ID)
        assert list(batch_ids[0, 1:-1]) == tokens[:8]
        assert list(batch_ids[1, 1:-1]) == tokens[6:14]
        assert list(batch_ids[2, 1:-1]) == tokens[-8:]

    def test_multi_gpu_dispatches_micro_batches_and_preserves_order(self):
        # 50 tokens => 8 chunks; max_batch_size=2 => 4 micro-batches across 2 GPUs
        tokens = list(range(200, 250))
        all_chunks = _chunk_token_ids(tokens, chunk_size=10, chunk_overlap=2, max_chunks=16)
        assert len(all_chunks) == 8
        last_first_token = all_chunks[-1][0]

        def chunk_fn(ids, mask, idx):
            first_payload_tok = int(ids[1])
            # Only the true last chunk outputs EXTERNAL_API (4)
            tool_idx = 4 if first_payload_tok == last_first_token else 0
            return _probs_to_logits([0.80, 0.15, 0.05]), np.array([_logit(0.02)]), _tool_logits(tool_idx)

        gpu1 = _FakeSession(chunk_fn, name="gpu1")
        model, _, gpu0 = _make_model(
            tokens,
            chunk_fn,
            chunk_size=10,
            chunk_overlap=2,
            max_batch_size=2,
            extra_sessions=[gpu1],
        )
        result = model.route("multi-gpu deep scan")

        assert result.chunks_evaluated == 8
        assert len(gpu0.batches) == 2
        assert len(gpu1.batches) == 2
        assert result.tool_intent == "EXTERNAL_API"


# ── Proxy debug header test ──────────────────────────────────────────────────


class TestProxyChunksHeader:
    def test_proxy_sets_x_vayu_chunks_and_mode(self, tmp_path: Path, monkeypatch):
        from fastapi.testclient import TestClient
        import httpx
        import vayu_router.proxy as proxy_mod
        from vayu_router.router import RoutingResult

        cfg_path = tmp_path / "cfg.yaml"
        db_path = tmp_path / "tel.db"
        cfg_path.write_text(
            f"""\
router:
  guardrail_threshold: 0.90
  guardrail_mode: "block"
telemetry:
  db_path: "{db_path.as_posix()}"
pricing:
  offline_mode: true
""",
            encoding="utf-8",
        )
        monkeypatch.setenv("OPENAI_API_KEY", "test-key")
        app = proxy_mod.create_app(cfg_path)

        class _StubModel:
            is_loaded = True

            def __init__(self, blocked: bool, chunks: int, mode: str) -> None:
                self._blocked = blocked
                self._chunks = chunks
                self._mode = mode

            def load(self) -> None:
                pass

            def route(self, prompt: str) -> RoutingResult:
                return RoutingResult(
                    tier=2,
                    tier_label="TIER_3_FRONTIER",
                    tier_confidence=0.80,
                    escalated=False,
                    tool_intent="DIRECT_CHAT",
                    blocked=self._blocked,
                    injection_prob=0.96 if self._blocked else 0.05,
                    latency_ms=4.2,
                    guardrail_flagged=self._blocked,
                    chunks_evaluated=self._chunks,
                    long_context_mode=self._mode,
                )

        proxy_mod._model = _StubModel(blocked=True, chunks=4, mode="deep_scan")
        client = TestClient(app)
        resp = client.post("/v1/chat/completions", json={"messages": [{"role": "user", "content": "hi"}]})
        assert resp.status_code == 403
        assert resp.headers["X-Vayu-Chunks"] == "4"
        assert resp.json()["vayu"]["chunks_evaluated"] == 4
        assert resp.json()["vayu"]["long_context_mode"] == "deep_scan"

        class _MockResp:
            status_code = 200

            def json(self):
                return {
                    "id": "chatcmpl-test",
                    "choices": [{"message": {"role": "assistant", "content": "ok"}}],
                    "usage": {"prompt_tokens": 100, "completion_tokens": 10},
                }

        async def _mock_post(self, *args, **kwargs):
            return _MockResp()

        monkeypatch.setattr(httpx.AsyncClient, "post", _mock_post)
        proxy_mod._model = _StubModel(blocked=False, chunks=1, mode="head_tail")
        resp2 = client.post("/v1/chat/completions", json={"messages": [{"role": "user", "content": "hi"}]})
        assert resp2.status_code == 200
        assert resp2.headers["X-Vayu-Chunks"] == "1"
        assert resp2.json()["vayu"]["chunks_evaluated"] == 1
        assert resp2.json()["vayu"]["long_context_mode"] == "head_tail"
