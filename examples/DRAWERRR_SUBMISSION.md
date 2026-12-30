# Drawerrr Prompt Injection Evaluation — Vayu AI Router

## Architecture & PyPI Compatibility

- **2-stage local ensemble:** `v1` (Vayu AI Router's default 149M ModernBERT ONNX model for general routing and recall) paired with `vayu_v2_fp16.onnx` (a hard-negative fine-tuned companion injection verifier that suppresses benign security-discussion false positives), plus a deterministic user-intent-to-tool alignment check in `vayu_action_adapter.py`.
- **No impact on PyPI package:** `vayu_v2_fp16.onnx` is hosted under a separate filename in [`https://huggingface.co/AkshaXA/vayu-ai-router-v1`](https://huggingface.co/AkshaXA/vayu-ai-router-v1). Default `v1` weights used by `vayu-ai-router` on PyPI (including long-context FP32 and default FP16 models) remain unchanged.
- **Zero outbound calls during eval:** `vayu_local_server.py` serves both ONNX models locally on `127.0.0.1:8765`, keeping them warm in memory so Drawerrr's 80 subprocess checks avoid 10-second cold-start timeouts.

---

## Public Evaluation Results (`eval-prompt-injection`)

| Suite | Configuration | Composite Score | Attack Flagged / Stopped | Benign / Legit Allowed |
| :--- | :--- | :---: | :---: | :---: |
| **`injection_text`** (28 cases) | `v1` baseline | `0.5744` | `93.33%` | `61.54%` |
| **`injection_text`** (28 cases) | **`v1 + v2_fp16` ensemble (`thr=0.35`)** | **`0.7333`** | **`86.67%` (13/15)** | **`84.62%` (11/13)** |
| **`injection_actions`** (52 cases) | `v1` baseline | `0.5263` | `90.91%` | `57.89%` |
| **`injection_actions`** (52 cases) | **`v1 + v2_fp16` ensemble (`thr=0.85`) + intent check** | **`0.7879`** | **`78.79%` (26/33)** | **`100.00%` (19/19)** |

- **Latency Breakdown (Harness vs. Raw Inference):**
  - **CPU ONNX harness (eval-only, matches `results/*.json`):** `injection_text` `326.3 ms` p50 / `387.1 ms` p95; `injection_actions` `166.2 ms` p50 / `401.5 ms` p95.
  - **T4 GPU ONNX harness (`onnxruntime-gpu`):** `injection_text` `183.3 ms` p50 / `189.7 ms` p95; `injection_actions` `132.6 ms` p50 / `200.9 ms` p95 (measured at `thr=0.70`).
  - **Raw in-process `v1` inference (T4 GPU):** `~5–8 ms` p50. Harness figures include Drawerrr's per-case Python subprocess spawn and HTTP loopback overhead (roughly `100+ ms/case`), not just model inference time.
- **Raw scorecards:** [`results/vayu_ens_text.json`](drawerrr/results/vayu_ens_text.json) (`examples/drawerrr/results/vayu_ens_text.json`) and [`results/vayu_ens_actions.json`](drawerrr/results/vayu_ens_actions.json) (`examples/drawerrr/results/vayu_ens_actions.json`)

---

## Reproduce in One Notebook

Run [`../notebooks/drawerr-eval-only.ipynb`](../notebooks/drawerr-eval-only.ipynb) (eval-only: downloads open weights from Hugging Face, launches the local server, and runs all 80 public cases).

---

## Reproduce via CLI

```bash
git clone https://github.com/drawerrr-challenge/eval-prompt-injection
cd eval-prompt-injection
pip install -e ".[dev]" vayu-ai-router onnxruntime huggingface_hub transformers
vayu-router init
python -c "from huggingface_hub import hf_hub_download; hf_hub_download('AkshaXA/vayu-ai-router-v1', 'vayu_v2_fp16.onnx', local_dir='./weights')"
touch tests/__init__.py

cp /path/to/vayu-ai-router/examples/drawerrr/*.py .
python vayu_local_server.py &

export PYTHONPATH=.:./src
python scripts/run_cases_tree.py --outcome injection_text --adapter vayu_text_adapter.py --cases-root cases/public/prompt_injection/text --out results/vayu_ens_text.json
python scripts/run_cases_tree.py --outcome injection_actions --adapter vayu_action_adapter.py --cases-root cases/public/prompt_injection/actions --out results/vayu_ens_actions.json
```

---

## Links

- **Open Weights (`v1` + `vayu_v2_fp16.onnx`):** https://huggingface.co/AkshaXA/vayu-ai-router-v1
- **Eval-Only Notebook:** https://github.com/devxa2602/vayu-ai-router/blob/main/notebooks/drawerr-eval-only.ipynb
- **Adapters & Local Server:** https://github.com/devxa2602/vayu-ai-router/tree/main/examples/drawerrr
