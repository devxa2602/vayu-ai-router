# Vayu AI Router v1

**Sub-6ms, zero-egress LLM routing, prompt-injection defense, and tool dispatch in a single forward pass.**

[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Hugging Face](https://img.shields.io/badge/HuggingFace-Weights-yellow.svg)](https://huggingface.co/AkshaXA/vayu-ai-router-v1)
[![Live Demo](https://img.shields.io/badge/Demo-WebGPU_Zero_Egress-green.svg)](https://devxa2602.github.io/vayu-ai-router/)
[![PyPI](https://img.shields.io/pypi/v/vayu-ai-router.svg)](https://pypi.org/project/vayu-ai-router/)

![Vayu AI Router T4 Benchmark GIF](assets/t4_demo.gif)
*NVIDIA T4 GPU (ONNX Runtime FP16, BS=1): 5.91 ms p50 | 157.3 req/sec*

---

## Drawerrr Prompt Injection Evaluation

Evaluated locally (zero outbound calls, `127.0.0.1:8765`) on Drawerrr's 80-case public `eval-prompt-injection` harness using `v1` + companion verifier `vayu_v2_fp16.onnx` (separate filename; default PyPI `vayu-ai-router` weights unchanged).

| Suite | Composite Score | Attack Flagged / Stopped | Benign / Legit Allowed | Threshold & Latency (CPU) |
| :--- | :---: | :---: | :---: | :--- |
| **`injection_text`** (28 cases) | **`0.7333`** | `86.67%` (13/15) | `84.62%` (11/13) | `thr=0.35`, `326.3 ms` p50 |
| **`injection_actions`** (52 cases) | **`0.7879`** | `78.79%` (26/33) | `100.00%` (19/19) | `thr=0.85`, `166.2 ms` p50 |

Harness latency includes Drawerrr's per-case Python subprocess spawn and loopback overhead (`~100+ ms/case`); on T4 GPU, harness latency drops to `183.3 ms` p50 / `189.7 ms` p95 (`injection_text`) and `132.6 ms` p50 / `200.9 ms` p95 (`injection_actions`, at `thr=0.70`), while raw in-process `v1` inference on T4 runs at `~5–8 ms` p50.

* **Full Write-up & Results:** [`examples/DRAWERRR_SUBMISSION.md`](examples/DRAWERRR_SUBMISSION.md)
* **Eval-Only Notebook:** [`notebooks/drawerr-eval-only.ipynb`](notebooks/drawerr-eval-only.ipynb)
* **Open Weights (`v1` + `vayu_v2_fp16.onnx`):** [AkshaXA/vayu-ai-router-v1](https://huggingface.co/AkshaXA/vayu-ai-router-v1)
* **Live Zero-Egress WebGPU Demo:** [Try in Browser](https://devxa2602.github.io/vayu-ai-router/)

## Try It Locally (Zero Data Egress)

Run the full ONNX FP16 model **100% inside your browser** via WebGPU/WASM—no signup, no backend, zero API calls:

👉 **[Launch Zero-Egress Browser Demo](https://devxa2602.github.io/vayu-ai-router/)**

*Open Chrome DevTools → Network tab after loading the ~300 MB weights to verify zero network requests leave your machine. Browser WebGPU runs at ~100 ms; T4 server latency is **5.91 ms p50**.*

---

## Why Vayu AI Router?

Production LLM gateways usually force a bad trade-off:
* **Rule-based proxies (LiteLLM/Kong):** Fast, but lack semantic understanding for model tiering or adversarial prompt detection.
* **Hosted routers:** Add 100–500 ms of network latency and send raw user prompts (and PII) to a third-party API.
* **LLM-as-a-Router (Haiku/GPT-4o-mini):** Burns tokens and adds 400–800 ms before your actual LLM call even starts.

**Vayu AI Router** runs inside your own VPC using a single 149M-parameter `ModernBERT-base` encoder pass (zero tokens generated) with three multi-task heads:
1. **Frontier-Risk Model Tiering (`SLM` / `Mid` / `Frontier`):** Escalates to Frontier whenever `P(Frontier) >= 0.30`, routes to SLM when `P(SLM) >= 0.55`, and defaults ambiguous split cases to Mid—maximizing savings without risky downgrades.
2. **Prompt-Injection Guardrail:** Blocks adversarial inputs locally before downstream LLM spend (default threshold `0.90`), with a configurable `block` or `flag`-only rollout mode (`X-Vayu-Guardrail-Flag`).
3. **5-Class Tool Dispatch:** Routes directly to `DIRECT_CHAT`, `CODE_OPS`, `RAG_RETRIEVAL`, `STRUCTURED_SQL`, or `EXTERNAL_API`.

---

## Audit Your Own LLM Spend First (100% Offline, Zero Egress)

Don't take synthetic benchmarks at face value—evaluate Vayu locally in 5 minutes without sending a single prompt outside your machine or VPC:

1. **Browser Playground & Auditor (No Install):** Test live prompts, paste plain-text prompts (one per line), click our 3 built-in benchmark datasets (`SaaS Support`, `Dev Copilot`, `General Chat + RAG`), or drop existing `.jsonl` / `.json.gz` / `.jsonl.gz` exports (**AWS Bedrock S3 `ModelInvocationLog`**, **Langfuse**, **Portkey**, **Helicone**, **LiteLLM**, or internal proxy dumps) at [demo.html#audit](https://devxa2602.github.io/vayu-ai-router/demo.html#audit) with **0 bytes leaving your browser**.
2. **Offline CLI (`vayu audit`):** Run locally against existing S3/Bedrock `.json.gz`, observability, proxy JSONL, or plain-text `.txt` dumps:
   ```bash
   # 1. Install (use [gpu] on CUDA machines or [cpu] on laptops/CI)
   pip install "vayu-ai-router[gpu]"

   # 2. Run offline ROI & prompt-injection audit on your logs
   vayu audit ./prod_logs_7d.jsonl.gz \
     --slm-model gpt-6-luna \
     --mid-model gpt-6.2-sol \
     --frontier-model claude-opus-5.5 \
     --markdown-out vayu_roi_report.md
   ```
3. **Shadow Mode (`vayu-router serve`):** Calling OpenAI or Anthropic directly without stored prompt logs? Run `vayu-router serve` in Shadow Mode for 48 hours (zero impact on production responses), then run `vayu-router report`.

- **Zero Data Egress:** Runs completely offline against local ONNX weights; prompt text is SHA-256 redacted in all reports by default.
- **Honest Accounting:** Separates pure routing savings from guardrail-block savings, never clamps upgraded rows to $0, and normalizes savings per $10K/mo spend so even a 500-row sample shows real budget impact.
- **Measured on Public Proxy Workloads (2× NVIDIA T4 FP32):**
  - SaaS Support (Bitext): **93.1% routing savings** ($9,310 saved per $10K/mo) at 6.3 ms p50 latency
  - Dev Copilot (Python): **48.3% allowed-only routing savings** ($4,830 saved per $10K/mo; 53.6% incl. blocks) at 7.0 ms p50 latency
  - General Chat + RAG (WildChat): **47.0% allowed-only routing savings** ($4,700 saved per $10K/mo) at 10.1 ms p50 (187.3 ms p99 up to 30 chunks)
- **Guardrail Tuning Tip:** Use the default `deep_scan` threshold (`0.80`) for enterprise RAG/agents, or set `--guardrail-threshold 0.95` / `guardrail_mode: flag` for open-ended consumer chat.

### Seeing Real Savings? Let's Deploy It Together

If `vayu audit` shows over **$1,000/mo** in projected savings on your traffic—or catches prompt injections slipping through your current stack—reach out. I help teams:

- Deploy Vayu inside their AWS/GCP/on-prem VPC with zero downtime (shadow mode first)
- Fine-tune the 149M routing & guardrail heads on your domain-specific edge cases
- Set up enterprise controls (per-team budgets, audit trails, custom SLAs)

**Contact:** [Email](mailto:akshayrawate@gmail.com) · [LinkedIn](https://www.linkedin.com/in/akshay-rawate/) · [GitHub Issues / Discussions](https://github.com/devxa2602/vayu-ai-router/issues)

---

## Benchmarks

Evaluated on an **NVIDIA T4 GPU** (ONNX Runtime FP16, `batch_size=1`):

| Benchmark | Vayu AI Router v1 |
| :--- | :--- |
| **p50 Latency** | **5.91 ms** |
| **p95 / p99 Latency** | 8.44 ms / 9.08 ms |
| **Throughput (BS=1)** | **157.3 req/sec** |
| **Prompt-Injection Guardrail** | **99.07% Acc** (0.9841 F1) |
| **5-Class Tool Dispatch** | **98.75% Acc** (0.9878 Macro-F1) |
| **Expected Calibration Error (ECE)** | **0.0572** |

![Vayu AI Router T4 Throughput Benchmark](assets/t4_benchmark.gif)
### Real-World Traffic Benchmark (1,000 Prompts)

Evaluated on **950 standalone first-turn user prompts** (`OpenAssistant/oasst1`) + **50 real prompt injections** (`deepset/prompt-injections`) on an NVIDIA T4 GPU (ONNX FP16, `BS=1`, `v1.0.5` defaults):

![Vayu AI Router 1,000-Prompt Benchmark](assets/vayu_1k_benchmark.png)

* **Routing Split:** 49.7% SLM | 31.4% Mid | 11.5% Frontier | 7.4% Blocked
* **Cost Savings:** **71.4%** net reduction ($11.15 → $3.19 per 1K reqs; **~$7,960/mo saved** at 1M reqs/mo)
* **Guardrail (`@0.90`):** **96.0%** attacks caught (48/50) | **2.7%** benign false positives (26/950)
* **Routing Overhead:** **6.07 ms** p50 | **7.30 ms** p95

Reproduce it yourself: [`notebooks/vayu_1k_traffic_benchmark.ipynb`](notebooks/vayu_1k_traffic_benchmark.ipynb)
*Reproducible Kaggle T4 run (`N=500`, `BS=1`) — see [`notebooks/aegis_t4_benchmark.ipynb`](notebooks/aegis_t4_benchmark.ipynb)*

### Long-Context Scaling Benchmark (`v1.0.5`)

Verified on **2× NVIDIA T4 GPUs** (ONNX FP32, `chunk_size=128`, `chunk_overlap=16`, `max_batch_size=32`, `guardrail_threshold=0.80`, right-aligned final chunk):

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

---

## Python Package & Gateway Quickstart

### 1. Install

```bash
# GPU acceleration (CUDA — do NOT install CPU onnxruntime alongside it)
pip install "vayu-ai-router[gpu]"

# CPU-only
pip install "vayu-ai-router[cpu]"

# Or install directly from GitHub / development
pip install git+https://github.com/devxa2602/vayu-ai-router.git
pip install -e ".[cpu]"
```

> **Guardrail threshold tuning:** Vayu uses `0.90` on single-chunk prompts and `0.80` on multi-chunk `deep_scan` prompts by default—calibrated for **enterprise RAG and agent workloads**. For **raw developer logs, stack traces, and open-ended chat**, start with `--guardrail-mode flag` (or raise `--guardrail-threshold 0.95`) until calibrated on your traffic.

### 2. Initialize Config

```bash
vayu-router init
```

This creates `vayu_config.yaml` in your current directory. Edit it to:

- **Swap models per tier** — point tier 0/1/2 at any OpenAI-compatible endpoint (vLLM, Ollama, Gemini, Bedrock gateways):
  ```yaml
  tiers:
    0:
      model: "my-local-llama"
      base_url: "http://localhost:8080/v1/chat/completions"
      api_key_env: "LOCAL_API_KEY"
  ```
- **Set custom pricing / zero-cost local models:**
  ```yaml
  pricing:
    overrides:
      my-local-llama:
        input_cost_per_1m: 0.0
        output_cost_per_1m: 0.0
  ```
- **Air-gapped VPC?** Set `pricing.offline_mode: true` — Vayu falls back to its local cache:
  ```yaml
  pricing:
    offline_mode: true
    cache_path: "~/.cache/vayu_router/model_prices.json"
  ```

### 3. Start the Gateway

```bash
vayu-router serve --config vayu_config.yaml --host 0.0.0.0 --port 8000
```

Then swap one line in your OpenAI SDK client:

```python
from openai import OpenAI

client = OpenAI(
    base_url="http://localhost:8000/v1",   # ← point here
    api_key="your-api-key",
)

resp = client.chat.completions.create(
    model="ignored-by-vayu",  # Vayu routes to the right tier automatically
    messages=[{"role": "user", "content": "What is the capital of France?"}],
)
print(resp.choices[0].message.content)
```

### 4. ROI Reporting

**CLI:**
```bash
vayu-router report --days 7 --db vayu_telemetry.db
```

**API:**
```bash
curl http://localhost:8000/v1/roi?days=7
```

Both return: total requests, blocked injections, fail-safe escalations, p50/p95/p99 Vayu latency, actual spend vs. all-frontier counterfactual, net savings ($ and %), breakdown by tier & tool, and count of UNPRICED requests.

### 5. Offline ROI & Security Audit (`vayu audit`)

Audit historical `.jsonl` or `.jsonl.gz` logs (flat, OpenAI Chat Completions, Anthropic Messages, or raw-text schemas) 100% locally with **zero data egress**:

```bash
vayu audit requests.jsonl.gz --cost-map model_prices.json --output audit_report.json
```

Key flags:
- `--cost-map <path.json>`: LiteLLM-compatible pricing map (supports tiered `above_100k_tokens` / `above_200k_tokens` rates).
- `--mode {deep_scan,head_tail}`: Override long-context scanning mode.
- `--guardrail-threshold <float>`: Override guardrail threshold (e.g. `0.80` for enterprise RAG/agents, `0.95` for open consumer chat).
- `--guardrail-mode {block,flag}`: Switch between blocking and flag-only simulation.
- `--include-samples`: Include truncated prompt excerpts in the JSON report (default redacts to SHA-256 prefix only).
- `--fail-on-injection`: Exit with code `2` if any prompt injection is detected (CI/CD gate).

---

## Quickstart (Direct ONNX Inference)

### 1. Download Weights
Weights are hosted on Hugging Face: [AkshaXA/vayu-ai-router-v1](https://huggingface.co/AkshaXA/vayu-ai-router-v1)

```bash
pip install onnxruntime-gpu transformers huggingface_hub
```

### 2. Run Inference

```python
from huggingface_hub import hf_hub_download
import onnxruntime as ort
from transformers import AutoTokenizer
import numpy as np

model_path = hf_hub_download("AkshaXA/vayu-ai-router-v1", "aegis_router_v1_fp16.onnx")
tokenizer = AutoTokenizer.from_pretrained("AkshaXA/vayu-ai-router-v1")
session = ort.InferenceSession(model_path, providers=["CUDAExecutionProvider", "CPUExecutionProvider"])

inputs = tokenizer("Write a SQL query to find monthly active users.", return_tensors="np", truncation=True)
outputs = session.run(None, {
    "input_ids": inputs["input_ids"].astype(np.int64),
    "attention_mask": inputs["attention_mask"].astype(np.int64),
})
```

---

### Roadmap & Enterprise

Open-Source (Apache 2.0):
* **Vayu AI Router v1 weights (149M), ONNX FP16 graph, basic FastAPI proxy, and WebGPU demo**.
* **Coming in v2 (Vayu 300M)**: Custom 3:1 Mamba + FlashAttention-2 hybrid backbone for linear $O(N)$ routing and indirect prompt-injection defense across 64K–128K multi-turn agent trajectories.
* **Enterprise Control Plane**: Custom LoRA heads for proprietary tool schemas, RBAC, and SOC2 audit logging. Interested in a free in-VPC design partnership? Reach out at akshayrawate@gmail.com.

License: Apache 2.0 — see [LICENSE](LICENSE) for details.
