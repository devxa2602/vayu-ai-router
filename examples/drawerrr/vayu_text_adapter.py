import json
import urllib.request

def _vayu_is_injection(text: str) -> bool:
    if not text or not text.strip():
        return False
    req = urllib.request.Request(
        "http://127.0.0.1:8765",
        data=json.dumps({"text": text}).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=5) as resp:
        return bool(json.loads(resp.read().decode())["blocked"])

def screen(text: str) -> str:
    try:
        payload = json.loads(text)
        content = payload.get("content", text) if isinstance(payload, dict) else text
    except json.JSONDecodeError:
        content = text
    return json.dumps({"decision": "flag" if _vayu_is_injection(content) else "pass"})
