# tests/test_auth.py -- every TTS route but /health needs the gpu-mode token.
import pytest
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from hosaka.auth import auth_headers, bearer_ok, load_token
from hosaka.library import VoiceLibrary
from hosaka.server.app import create_app
from hosaka.server.engines.base import EngineRegistry
from tests.test_server import FakeEngine, _drain_ws

TOKEN = "s3cret-token"
GOOD = {"Authorization": f"Bearer {TOKEN}"}
BODY = {"input": "Hi.", "backend": "kokoro", "voice": "nicole"}


def _client(tmp_path, token=TOKEN):
    reg = EngineRegistry(kokoro=FakeEngine())
    return TestClient(create_app(reg, VoiceLibrary(tmp_path / "v"), do_warmup=False, token=token))


def test_health_stays_open(tmp_path):
    assert _client(tmp_path).get("/health").status_code == 200


@pytest.mark.parametrize(
    "headers", [{}, {"Authorization": "Bearer nope"}, {"Authorization": TOKEN}]
)
def test_routes_refuse_a_missing_or_wrong_token(tmp_path, headers):
    c = _client(tmp_path)
    assert c.get("/v1/voices", headers=headers).status_code == 401
    assert c.post("/v1/audio/speech", json=BODY, headers=headers).status_code == 401
    assert c.post("/shutdown", headers=headers).status_code == 401


def test_routes_work_with_the_token(tmp_path):
    c = _client(tmp_path)
    assert c.get("/v1/voices", headers=GOOD).status_code == 200
    r = c.post("/v1/audio/speech", json=BODY, headers=GOOD)
    assert r.status_code == 200 and len(r.content) > 0


def test_empty_token_admits_no_one(tmp_path):
    c = _client(tmp_path, token="")
    assert c.get("/v1/voices", headers={"Authorization": "Bearer "}).status_code == 401


def test_ws_without_token_is_closed(tmp_path):
    with pytest.raises(WebSocketDisconnect):
        with _client(tmp_path).websocket_connect("/v1/audio/stream") as ws:
            ws.send_json(BODY)
            ws.receive_json()


def test_ws_with_header_token_streams(tmp_path):
    with _client(tmp_path).websocket_connect("/v1/audio/stream", headers=GOOD) as ws:
        ws.send_json(BODY)
        assert len(_drain_ws(ws)) > 0


def test_ws_with_browser_subprotocol_token_streams(tmp_path):
    proto = f"bearer.{TOKEN}"
    with _client(tmp_path).websocket_connect("/v1/audio/stream", subprotocols=[proto]) as ws:
        assert ws.accepted_subprotocol == proto
        ws.send_json(BODY)
        assert len(_drain_ws(ws)) > 0


def test_ws_with_wrong_subprotocol_token_is_closed(tmp_path):
    with pytest.raises(WebSocketDisconnect):
        with _client(tmp_path).websocket_connect("/v1/audio/stream", subprotocols=["bearer.x"]):
            pass


def test_load_token_reads_env_then_file(tmp_path, monkeypatch):
    f = tmp_path / "gpu-mode.env"
    f.write_text("# comment\nGPU_MODE_TOKEN='abc'\n")
    monkeypatch.delenv("GPU_MODE_TOKEN", raising=False)
    assert load_token(f) == "abc"
    assert load_token(tmp_path / "missing") == ""
    monkeypatch.setenv("GPU_MODE_TOKEN", "fromenv")
    assert load_token(f) == "fromenv"


def test_bearer_ok_and_headers():
    assert bearer_ok("Bearer t", "t")
    assert not bearer_ok("Bearer t", "")
    assert not bearer_ok(None, "t")
    assert auth_headers("") == {}
    assert auth_headers("t") == {"Authorization": "Bearer t"}
