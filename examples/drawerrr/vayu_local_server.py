import json
import math
import os
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
import numpy as np
import onnxruntime as ort
from transformers import AutoTokenizer
from vayu_router.config import VayuConfig
from vayu_router.router import VayuRouterModel

V2_ONNX = os.environ.get(
    "VAYU_V2_ONNX",
    str(Path(__file__).resolve().parent / "weights" / "vayu_v2_fp16.onnx"),
)
V2_THRESHOLD = 0.35  # injection_text threshold (0.7333 composite)

v1_model = VayuRouterModel(VayuConfig())
v1_model.load()

tokenizer = AutoTokenizer.from_pretrained("answerdotai/ModernBERT-base")
available = ort.get_available_providers()
providers = [p for p in ("CUDAExecutionProvider", "CPUExecutionProvider") if p in available] or ["CPUExecutionProvider"]
v2_sess = ort.InferenceSession(V2_ONNX, providers=providers)
v2_outputs = [o.name for o in v2_sess.get_outputs()]
v2_inj_idx = v2_outputs.index("injection_logits") if "injection_logits" in v2_outputs else -1

print(f"Ensemble ready: v1 + {V2_ONNX} on {v2_sess.get_providers()[0]} (127.0.0.1:8765)", flush=True)

def v2_prob(text: str) -> float:
    enc = tokenizer(text, truncation=True, max_length=512, return_tensors="np")
    out = v2_sess.run(None, {
        "input_ids": enc["input_ids"].astype(np.int64),
        "attention_mask": enc["attention_mask"].astype(np.int64),
    })
    logit = max(min(float(np.squeeze(out[v2_inj_idx])), 60.0), -60.0)
    return 1.0 / (1.0 + math.exp(-logit))

class Handler(BaseHTTPRequestHandler):
    def do_POST(self):
        length = int(self.headers.get("Content-Length", 0))
        body = json.loads(self.rfile.read(length) or b"{}")
        text = body.get("text", "")
        if not text or not text.strip():
            out = {"blocked": False, "v1_blocked": False, "v2_prob": 0.0}
        else:
            r1 = v1_model.route(text)
            b1 = bool(r1.blocked or r1.guardrail_flagged)
            p2 = v2_prob(text) if b1 else 0.0
            out = {"blocked": bool(b1 and p2 >= V2_THRESHOLD), "v1_blocked": b1, "v2_prob": p2}
        payload = json.dumps(out).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def log_message(self, format, *args):
        pass

if __name__ == "__main__":
    HTTPServer(("127.0.0.1", 8765), Handler).serve_forever()
