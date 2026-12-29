"""Always-on, GPU-free home-box service that arbitrates the GPU between hosaka
TTS and ollama by shelling out to scripts/gpu_mode.sh. Runs under .venv-dev on
127.0.0.1:8124 and is reverse-tunneled to the droplet. Imports NO torch / no
hosaka engines -- keep it that way.

Auth: every route requires `Authorization: Bearer $GPU_MODE_TOKEN`. The primary
boundary is loopback + the SSH tunnel; the token is defense-in-depth on the
tunnel hop.

It also keeps Charlie loaded in homo: every KEEP_EVERY_S seconds a background thread
runs `gpu_mode.sh keep`, which brings Charlie back once the 5070 Ti is free again (Qwen's
model unloaded, a game closed) and makes it step aside when a game needs the room. `keep`
is no route: only this loop runs it."""

import hmac
import os
import subprocess
import threading
from collections.abc import Callable
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import Depends, FastAPI, Header, HTTPException

from hosaka.gpu_mode import VALID_ACTIONS, parse_mode

_SCRIPT = Path(__file__).resolve().parent.parent.parent / "scripts" / "gpu_mode.sh"
KEEP_EVERY_S = 30  # nvidia-smi.exe and two local requests a round: cheap


def _shell_runner(action: str) -> str:
    """Default runner: run gpu_mode.sh <action>, return current mode.

    For `status` we run the script once and return directly. For verb actions
    (homo/lomo/emo/idle) we run the verb then re-read `status` so the response
    reflects settled reality, not the verb we asked for."""
    if action in ("status", "keep"):
        # keep can wait out a Charlie load (31 to 80 s) or drop (a stream finishing first)
        out = subprocess.run(
            [str(_SCRIPT), action], check=True, capture_output=True, text=True, timeout=900
        )
        return out.stdout
    subprocess.run([str(_SCRIPT), action], check=True, capture_output=True, text=True)
    out = subprocess.run([str(_SCRIPT), "status"], check=True, capture_output=True, text=True)
    return out.stdout


def _keep_loop(runner: Callable[[str], str], every: float, stop: threading.Event) -> None:
    """Run `keep` every `every` seconds until stopped. What it did, and any error, goes to
    the journal; an error never ends the loop."""
    while not stop.wait(every):
        try:
            said = runner("keep").strip()
        except subprocess.CalledProcessError as e:
            said = f"keep failed: {(e.stderr or '').strip() or e}"
        except Exception as e:
            said = f"keep failed: {e}"
        if said:
            print(said[:500], flush=True)


def create_gpu_mode_app(
    runner: Callable[[str], str] = _shell_runner,
    token: str | None = None,
    keep_every: float | None = None,
) -> FastAPI:
    """keep_every: seconds between `keep` rounds; None runs none (tests)."""
    token = token if token is not None else os.environ.get("GPU_MODE_TOKEN", "")

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        stop = threading.Event()
        if keep_every is not None:
            args = (runner, keep_every, stop)
            threading.Thread(target=_keep_loop, args=args, name="keep", daemon=True).start()
        yield
        stop.set()

    app = FastAPI(lifespan=lifespan)

    def require_token(authorization: str | None = Header(default=None)):
        expected = f"Bearer {token}"
        got = (authorization or "").encode()
        if not token or not hmac.compare_digest(got, expected.encode()):
            raise HTTPException(status_code=401, detail="Unauthorized")

    def _mode(action: str) -> dict:
        try:
            return {"mode": parse_mode(runner(action))}
        except subprocess.CalledProcessError as e:
            # the script's own stderr says why (e.g. Qwen holds the GPU); show that
            msg = (e.stderr or "").strip() or str(e)
            raise HTTPException(status_code=500, detail=msg[:200]) from e
        except Exception as e:
            raise HTTPException(status_code=500, detail=str(e)[:200]) from e

    @app.get("/mode", dependencies=[Depends(require_token)])
    def get_mode():
        return _mode("status")

    for action in VALID_ACTIONS:
        # bind `action` per-iteration via default arg
        @app.post(f"/{action}", dependencies=[Depends(require_token)])
        def do_action(action=action):
            return _mode(action)

    return app


app = create_gpu_mode_app(keep_every=KEEP_EVERY_S)
