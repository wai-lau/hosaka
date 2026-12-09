"""The bearer token shared by the home TTS server (8123) and the gpu-mode switch (8124).

It lives in ~/.config/hosaka/gpu-mode.env (GPU_MODE_TOKEN=..., mode 600), the file the
gpu-mode unit already loads; GPU_MODE_TOKEN in the environment wins. The droplet's exec-fn
sends the same value. Pure stdlib, so the server, the REPL and the scripts can all import it.
"""

import hmac
import os
from pathlib import Path

TOKEN_FILE = Path.home() / ".config" / "hosaka" / "gpu-mode.env"


def load_token(path: Path = TOKEN_FILE) -> str:
    """The token, or "" when neither the environment nor the file has one."""
    env = os.environ.get("GPU_MODE_TOKEN")
    if env:
        return env
    try:
        text = path.read_text()
    except OSError:
        return ""
    for line in text.splitlines():
        key, sep, value = line.strip().partition("=")
        if sep and key.strip() == "GPU_MODE_TOKEN":
            return value.strip().strip("'\"")
    return ""


def bearer_ok(authorization: str | None, token: str) -> bool:
    """Constant-time check of an Authorization header; an empty token admits no one."""
    if not token:
        return False
    return hmac.compare_digest((authorization or "").encode(), f"Bearer {token}".encode())


def auth_headers(token: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {token}"} if token else {}
