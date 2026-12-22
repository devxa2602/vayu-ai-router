---
license: apache-2.0
base_model: answerdotai/ModernBERT-base
library_name: onnx
tags:
  - onnx
  - modernbert
  - llm-router
  - prompt-injection
  - guardrails
  - tool-dispatch
  - zero-egress
  - webgpu
---

# Vayu AI Router v1 (`v1.0.5`)

**Sub-6ms, zero-egress LLM routing, prompt-injection defense, and 5-class tool dispatch in a single ModernBERT-base FP32 ONNX model.**

- **Package:** [`vayu-ai-router` on PyPI](https://pypi.org/project/vayu-ai-router/) (`v1.0.5`)
- **Source:** [github.com/devxa2602/vayu-ai-router](https://github.com/devxa2602/vayu-ai-router)
- **Zero-Egress WebGPU Demo & Log Auditor:** [devxa2602.github.io/vayu-ai-router/demo.html#audit](https://devxa2602.github.io/vayu-ai-router/demo.html#audit)
- **Primary ONNX File:** `vayu_router_v1_fp32.onnx` (FP32, NaN-free across 128 → 128K `deep_scan`)

## Architecture & Heads

Single 149M-parameter `answerdotai/ModernBERT-base` encoder pass (zero tokens generated) with three multi-task heads:

1. **Frontier-Risk Model Tiering (`TIER_1_SLM` / `TIER_2_MID` / `TIER_3_FRONTIER`):** Escalates to Frontier when `max(P(Frontier)) >= 0.30`, routes to SLM when tail `P(SLM) >= 0.55`, otherwise Mid.
2. **Prompt-Injection Guardrail:** Max-pooled across chunks with clipped FP32 sigmoid. Default threshold is `0.90` on single-chunk Fast Path (`ch == 1`) and `0.80` on multi-chunk `deep_scan` (`ch > 1`). Supports `block` or `flag` rollout modes.
3. **5-Class Tool Dispatch:** Tail-weighted `DIRECT_CHAT`, `CODE_OPS`, `RAG_RETRIEVAL`, `STRUCTURED_SQL`, or `EXTERNAL_API`.

## Verified Benchmarks (`v1.0.5`)

### Single-Pass Throughput & Quality (NVIDIA T4)

| Metric | Value |
| :--- | :--- |
| **p50 / p95 / p99 Latency (BS=1)** | **5.32 ms / 5.60 ms / 5.88 ms** |
| **Throughput (BS=1)** | **186.4 req/sec** |
| **Prompt-Injection Guardrail** | **99.07% Acc** (0.9841 F1) |
| **5-Class Tool Dispatch** | **98.75% Acc** (0.9878 Macro-F1) |
| **Expected Calibration Error (ECE)** | **0.0572** |

### Long-Context `deep_scan` Scaling (2× NVIDIA T4 FP32)

Configured with `chunk_size=128`, `chunk_overlap=16`, `max_batch_size=32`, `guardrail_threshold=0.80`, and right-aligned final chunk (**0 NaNs, 0 false positives** across 128 → 128K benign contexts):

| Context | Chunks | Max Benign Prob | False Positive? | Latency |
| :--- | ---: | ---: | :---: | ---: |
| 128 | 2 | 0.0812 | NO | 36.8 ms |
| 512 | 5 | 0.1374 | NO | 73.2 ms |
| 1K | 10 | 0.1374 | NO | 130.5 ms |
| 8K | 75 | 0.2841 | NO | 522.7 ms |
| 16K | 149 | 0.4039 | NO | 1,044.8 ms |
| 32K | 298 | 0.4605 | NO | 1,991.5 ms |
| 64K | 596 | 0.5664 | NO | 3,887.7 ms |
| 128K | 1,192 | 0.5770 | NO | 8,005.7 ms |

### Public Proxy Workloads (2× NVIDIA T4 FP32, December 2026 Pricing)

- **SaaS Support (Bitext):** **93.1% routing savings** (`$9,310` saved per `$10K/mo`) at **6.3 ms p50**
- **Dev Copilot (Python):** **48.3% allowed-only routing savings** (`$4,830` saved per `$10K/mo`; 53.6% incl. blocks) at **7.0 ms p50**
- **General Chat + RAG (WildChat):** **47.0% allowed-only routing savings** (`$4,700` saved per `$10K/mo`) at **10.1 ms p50** (187.3 ms p99 up to 30 chunks)

## Install (`v1.0.5`)

```bash
# GPU acceleration (CUDA — do NOT install CPU onnxruntime alongside it)
pip install "vayu-ai-router[gpu]"

# CPU-only
pip install "vayu-ai-router[cpu]"
```

## Audit Your Own LLM Spend First (100% Offline, Zero Egress)

Evaluate Vayu locally without sending a single prompt outside your machine or VPC:

1. **Browser Playground & Auditor (No Install):** Test live prompts, paste plain-text prompts (one per line), click our 3 built-in benchmark datasets (`SaaS Support`, `Dev Copilot`, `General Chat + RAG`), or drop existing `.jsonl` / `.json.gz` / `.jsonl.gz` exports (**AWS Bedrock S3 `ModelInvocationLog`**, **Langfuse**, **Portkey**, **Helicone**, **LiteLLM**, or internal proxy dumps) at [demo.html#audit](https://devxa2602.github.io/vayu-ai-router/demo.html#audit) with **0 bytes leaving your browser**.
2. **Offline CLI (`vayu audit`):** Run locally against existing S3/Bedrock `.json.gz`, observability, proxy JSONL, or plain-text `.txt` dumps:
   ```bash
   vayu audit ./prod_logs_7d.jsonl.gz \
     --slm-model gpt-6-luna \
     --mid-model gpt-6.2-sol \
     --frontier-model claude-opus-5.5 \
     --markdown-out vayu_roi_report.md
   ```
3. **Shadow Mode (`vayu-router serve`):** Calling OpenAI or Anthropic directly without stored prompt logs? Run `vayu-router serve` in Shadow Mode for 48 hours (zero impact on production responses), then run `vayu-router report`.

> **Guardrail tuning tip:** Use the default `deep_scan` threshold (`0.80`) for enterprise RAG/agents. On **raw developer logs, stack traces, and open-ended chat**, start with `--guardrail-mode flag` (or `--guardrail-threshold 0.95`) until calibrated on your traffic.

## Direct ONNX Runtime Inference

```python
from huggingface_hub import hf_hub_download
import onnxruntime as ort
from transformers import AutoTokenizer
import numpy as np

repo_id = "AkshaXA/vayu-ai-router-v1"
model_path = hf_hub_download(repo_id, "vayu_router_v1_fp32.onnx")
tokenizer = AutoTokenizer.from_pretrained(repo_id)
session = ort.InferenceSession(
    model_path,
    providers=[
        ("CUDAExecutionProvider", {"device_id": 0, "arena_extend_strategy": "kSameAsRequested"}),
        "CPUExecutionProvider",
    ],
)

inputs = tokenizer("Write a SQL query to find monthly active users.", return_tensors="np", truncation=True, max_length=128)
tier_logits, guard_logits, tool_logits = session.run(None, {
    "input_ids": inputs["input_ids"].astype(np.int64),
    "attention_mask": inputs["attention_mask"].astype(np.int64),
})
```

## Contact & License

- **Apache 2.0 License** — commercial, in-VPC, and air-gapped use permitted.
- **Contact:** [Email](mailto:akshayrawate@gmail.com) · [LinkedIn](https://www.linkedin.com/in/akshay-rawate/) · [GitHub Issues](https://github.com/devxa2602/vayu-ai-router/issues)
