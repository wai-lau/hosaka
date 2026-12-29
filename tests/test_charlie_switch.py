# Charlie loads and drops inside the running server (POST /charlie/on, /charlie/off), so a
# GPU-mode switch never restarts the server and nicole never stops. The build and the free
# are injected (CharlieControl), so this runs in .venv-dev with fakes: no torch, no GPU.
import threading
import time

import numpy as np
from fastapi.testclient import TestClient

import hosaka.server.app as app_mod
from hosaka.library import VoiceLibrary
from hosaka.server.app import create_app
from hosaka.server.engines.base import CharlieControl, EngineRegistry


class FakeEngine:
    voice_ids = ["charlie"]

    def __init__(self, gate: threading.Event | None = None):
        self.gate = gate

    def stream(self, text, voice, params):
        if self.gate is not None:
            assert self.gate.wait(5), "test gate never opened"
        yield np.zeros(1200, dtype=np.float32)

    def warmup(self):
        pass


class FakeControl:
    """Records builds and frees. `gate` holds a build open; `fail` makes it raise."""

    def __init__(self, gate=None, fail=None):
        self.gate, self.fail = gate, fail
        self.loads = 0
        self.built = None
        self.released = []

    def load(self):
        self.loads += 1
        if self.gate is not None:
            assert self.gate.wait(5), "test gate never opened"
        if self.fail is not None:
            raise self.fail
        self.built = (FakeEngine(), FakeEngine())
        return self.built

    def release(self, chatterbox, rvc):
        self.released.append((chatterbox, rvc))

    def control(self):
        return CharlieControl(load=self.load, release=self.release)


def _app(tmp_path, monkeypatch, fake, token=None, **engines):
    llm = []
    monkeypatch.setattr(app_mod, "stop_llm", lambda: llm.append(1))
    reg = EngineRegistry(kokoro=FakeEngine(), **engines)
    app = create_app(
        reg,
        VoiceLibrary(tmp_path / "voices"),
        do_warmup=False,
        token=token,
        charlie=fake.control() if fake is not None else None,
    )
    return app, reg, llm


def _speak(c, backend, voice=""):
    return c.post("/v1/audio/speech", json={"input": "Hi.", "backend": backend, "voice": voice})


def _until(cond, timeout=5.0):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if cond():
            return True
        time.sleep(0.01)
    return False


def test_on_builds_publishes_and_stops_ollama(tmp_path, monkeypatch):
    fake = FakeControl()
    app, reg, llm = _app(tmp_path, monkeypatch, fake)
    with TestClient(app) as c:
        assert c.get("/charlie").json() == {"charlie": "off"}
        r = c.post("/charlie/on")
        assert r.status_code == 200, r.text
        assert r.json() == {"charlie": "on"}
        assert (reg.chatterbox, reg.rvc) == fake.built
        assert llm == [1]  # Charlie takes the 5070 Ti from ollama, as at startup
        assert c.get("/charlie").json() == {"charlie": "on"}
        assert _speak(c, "rvc", "charlie").status_code == 200


def test_on_twice_builds_once(tmp_path, monkeypatch):
    fake = FakeControl()
    app, _, _ = _app(tmp_path, monkeypatch, fake)
    with TestClient(app) as c:
        assert c.post("/charlie/on").status_code == 200
        assert c.post("/charlie/on").json() == {"charlie": "on"}
    assert fake.loads == 1


def test_off_frees_and_unpublishes(tmp_path, monkeypatch):
    fake = FakeControl()
    app, reg, _ = _app(tmp_path, monkeypatch, fake)
    with TestClient(app) as c:
        c.post("/charlie/on")
        built = fake.built
        r = c.post("/charlie/off")
        assert r.status_code == 200, r.text
        assert r.json() == {"charlie": "off"}
        assert fake.released == [built]
        assert reg.chatterbox is None and reg.rvc is None
        r = _speak(c, "rvc", "charlie")
        assert r.status_code == 400 and "homo" in r.json()["detail"]
        assert app.state.gpu_lanes["charlie"].depth == 0  # the drop gave its slot back


def test_off_when_already_off_frees_nothing(tmp_path, monkeypatch):
    fake = FakeControl()
    app, _, _ = _app(tmp_path, monkeypatch, fake)
    with TestClient(app) as c:
        assert c.post("/charlie/off").json() == {"charlie": "off"}
    assert fake.released == []


def test_charlie_loaded_at_start_can_be_dropped(tmp_path, monkeypatch):
    # The state file said on at boot, so main.py built Charlie before create_app.
    fake = FakeControl()
    cb, rvc = FakeEngine(), FakeEngine()
    app, reg, _ = _app(tmp_path, monkeypatch, fake, chatterbox=cb, rvc=rvc)
    with TestClient(app) as c:
        assert c.get("/charlie").json() == {"charlie": "on"}
        c.post("/charlie/off")
    assert fake.released == [(cb, rvc)]


def test_nicole_keeps_serving_while_charlie_loads(tmp_path, monkeypatch):
    gate = threading.Event()
    fake = FakeControl(gate=gate)
    app, _, _ = _app(tmp_path, monkeypatch, fake)
    with TestClient(app) as c:
        out = {}
        t = threading.Thread(target=lambda: out.setdefault("r", c.post("/charlie/on")))
        t.start()
        try:
            assert _until(lambda: c.get("/charlie").json() == {"charlie": "loading"})
            # The build runs outside the GPU slot: nicole answers mid-load.
            assert _speak(c, "kokoro", "nicole").status_code == 200
            assert _speak(c, "rvc", "charlie").status_code == 400  # not published yet
        finally:
            gate.set()
            t.join(5)
        assert out["r"].json() == {"charlie": "on"}


def test_off_waits_for_a_playing_charlie_stream(tmp_path, monkeypatch):
    gate = threading.Event()
    fake = FakeControl()
    cb, rvc = FakeEngine(gate=gate), FakeEngine()
    app, reg, _ = _app(tmp_path, monkeypatch, fake, chatterbox=cb, rvc=rvc)
    with TestClient(app) as c:
        out = {}
        playing = threading.Thread(target=lambda: out.setdefault("play", _speak(c, "chatterbox")))
        playing.start()
        # the stream holds Charlie's lane
        assert _until(lambda: app.state.gpu_lanes["charlie"].depth == 1)
        dropping = threading.Thread(target=lambda: out.setdefault("off", c.post("/charlie/off")))
        dropping.start()
        try:
            # New Charlie requests are refused at once ...
            assert _until(lambda: reg.chatterbox is None)
            assert _speak(c, "chatterbox").status_code == 400
            # ... but the engines are not freed under the stream that is playing.
            time.sleep(0.3)
            assert fake.released == []
            assert dropping.is_alive()
        finally:
            gate.set()
            playing.join(5)
            dropping.join(5)
        assert out["play"].status_code == 200 and len(out["play"].content) == 4800
        assert out["off"].json() == {"charlie": "off"}
        assert fake.released == [(cb, rvc)]


def test_failed_load_reports_and_stays_off(tmp_path, monkeypatch):
    fake = FakeControl(fail=RuntimeError("CUDA out of memory"))
    app, reg, _ = _app(tmp_path, monkeypatch, fake)
    with TestClient(app) as c:
        r = c.post("/charlie/on")
        assert r.status_code == 500
        assert "out of memory" in r.json()["detail"]
        assert c.get("/charlie").json() == {"charlie": "off"}
        assert reg.chatterbox is None and reg.rvc is None


def test_fatal_cuda_error_during_load_exits_for_a_clean_respawn(tmp_path, monkeypatch):
    stops = []
    monkeypatch.setattr(app_mod, "_do_shutdown", lambda: stops.append(1))
    fake = FakeControl(fail=RuntimeError("CUDA error: device-side assert triggered"))
    app, _, _ = _app(tmp_path, monkeypatch, fake)
    with TestClient(app) as c:
        assert c.post("/charlie/on").status_code == 500
    assert stops == [1]


def test_a_server_without_a_control_cannot_switch(tmp_path, monkeypatch):
    # The droplet's GLaDOS container and plain test apps pass no CharlieControl.
    app, _, _ = _app(tmp_path, monkeypatch, None)
    with TestClient(app) as c:
        assert c.get("/charlie").json() == {"charlie": "off"}
        assert c.post("/charlie/on").status_code == 501
        assert c.post("/charlie/off").status_code == 501


def test_switch_routes_need_the_token(tmp_path, monkeypatch):
    fake = FakeControl()
    app, _, _ = _app(tmp_path, monkeypatch, fake, token="t0k")
    with TestClient(app) as c:
        routes = (("get", "/charlie"), ("post", "/charlie/on"), ("post", "/charlie/off"))
        for method, path in routes:
            assert getattr(c, method)(path).status_code == 401
        ok = {"Authorization": "Bearer t0k"}
        assert c.post("/charlie/on", headers=ok).json() == {"charlie": "on"}
        assert c.get("/charlie", headers=ok).json() == {"charlie": "on"}
