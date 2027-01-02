import asyncio
import json
import threading

import httpx
import numpy as np
import pytest
from fastapi.testclient import TestClient
from starlette.requests import ClientDisconnect

from hosaka.library import VoiceLibrary
from hosaka.server.app import create_app
from hosaka.server.engines.base import EngineRegistry


class FakeEngine:
    def stream(self, text, voice, params):
        yield np.zeros(1200, dtype=np.float32)

    def warmup(self):
        pass


def _client(tmp_path):
    reg = EngineRegistry(kokoro=FakeEngine(), chatterbox=FakeEngine())
    lib = VoiceLibrary(tmp_path / "voices")
    return TestClient(create_app(reg, lib, do_warmup=False)), lib


class PiperFakeEngine(FakeEngine):
    # Two voices to prove multi-voice listing/routing; the second is a test-only
    # id (prod config currently ships just "glados").
    voice_ids = ["glados", "glados2"]


def _client_with_piper(tmp_path):
    reg = EngineRegistry(kokoro=FakeEngine(), chatterbox=FakeEngine(), piper=PiperFakeEngine())
    lib = VoiceLibrary(tmp_path / "voices")
    return TestClient(create_app(reg, lib, do_warmup=False)), lib


def test_health_ok(tmp_path):
    client, _ = _client(tmp_path)
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"


def test_voices_lists_presets_and_library(tmp_path):
    client, lib = _client(tmp_path)
    seed = tmp_path / "s.wav"
    seed.write_bytes(b"RIFFfake")
    lib.add("myclone", seed, source="recording")
    ids = {v["id"] for v in client.get("/v1/voices").json()}
    assert "nicole" in ids  # a preset
    assert "myclone" in ids  # a library clip


def test_voices_include_descriptions(tmp_path):
    client, lib = _client(tmp_path)
    seed = tmp_path / "s.wav"
    seed.write_bytes(b"RIFFfake")
    lib.add("baked", seed, source="bake", params={"description": "a gruff narrator"})
    voices = {v["id"]: v for v in client.get("/v1/voices").json()}
    assert voices["nicole"]["description"]  # presets get a hardcoded blurb
    assert voices["emma"]["description"]
    assert voices["baked"]["description"] == "a gruff narrator"  # from bake params


def test_voices_cb_flag(tmp_path):
    # cb = generation runs through Chatterbox (the cb knobs apply). Kokoro presets
    # are non-cb; library/chatterbox clips are cb.
    client, lib = _client(tmp_path)
    seed = tmp_path / "s.wav"
    seed.write_bytes(b"RIFFfake")
    lib.add("clip", seed, source="recording")
    voices = {v["id"]: v for v in client.get("/v1/voices").json()}
    assert voices["nicole"]["cb"] is False
    assert voices["clip"]["cb"] is True


def test_voices_rvc_cb_from_source_backend(tmp_path):
    # An rvc voice is cb iff its source engine is chatterbox (per RVC_VOICES).
    client, _ = _client_with_rvc(tmp_path)
    voices = {v["id"]: v for v in client.get("/v1/voices").json()}
    assert voices["charlie"]["cb"] is True  # RVC_VOICES["charlie"] sources from chatterbox
    assert voices["charlie2"]["cb"] is False  # not in RVC_VOICES -> default


def test_speech_streams_pcm_bytes(tmp_path):
    client, _ = _client(tmp_path)
    r = client.post(
        "/v1/audio/speech",
        json={"input": "Hello. World.", "backend": "kokoro", "voice": "nicole"},
    )
    assert r.status_code == 200
    assert len(r.content) > 0
    assert len(r.content) % 4 == 0  # float32 == 4 bytes/sample


def test_speech_speaks_emma(tmp_path):
    client, _ = _client(tmp_path)
    r = client.post(
        "/v1/audio/speech",
        json={"input": "Good evening.", "backend": "kokoro", "voice": "emma"},
    )
    assert r.status_code == 200
    assert len(r.content) > 0


def test_speech_unknown_backend_is_400(tmp_path):
    client, _ = _client(tmp_path)
    r = client.post("/v1/audio/speech", json={"input": "hi", "backend": "bogus"})
    assert r.status_code == 400


def test_speech_unknown_kokoro_voice_is_400(tmp_path):
    # An unoffered voice is rejected before the stream opens.
    client, _ = _client(tmp_path)
    r = client.post(
        "/v1/audio/speech",
        json={"input": "hi", "backend": "kokoro", "voice": "bogus_voice"},
    )
    assert r.status_code == 400
    assert "bogus_voice" in r.json()["detail"]


def test_speech_unknown_chatterbox_voice_is_400(tmp_path):
    client, _ = _client(tmp_path)
    r = client.post(
        "/v1/audio/speech",
        json={"input": "hi", "backend": "chatterbox", "voice": "ghost"},
    )
    assert r.status_code == 400


def test_speech_chatterbox_empty_voice_ok(tmp_path):
    # "" is the model's own default voice and must stream, not 400.
    client, _ = _client(tmp_path)
    r = client.post(
        "/v1/audio/speech",
        json={"input": "hi", "backend": "chatterbox", "voice": ""},
    )
    assert r.status_code == 200


def test_voices_list_piper_when_available(tmp_path):
    from hosaka.config import PIPER_VOICES

    client, _ = _client_with_piper(tmp_path)
    voices = {v["id"]: v for v in client.get("/v1/voices").json()}
    # Engine advertises every voice it serves (multi-voice), each tagged piper.
    assert voices["glados"]["backend"] == "piper"
    assert voices["glados2"]["backend"] == "piper"
    assert voices["glados"]["description"] == PIPER_VOICES["glados"]["description"]


def test_voices_carry_a_name_to_show(tmp_path):
    # A voice list shows people a name ("Clank (full sound)") where one is set, else the id:
    # piper and rvc voices take it from the config, library voices from their entry.
    from hosaka.config import PIPER_VOICES, RVC_VOICES

    reg = EngineRegistry(
        kokoro=FakeEngine(), chatterbox=FakeEngine(), piper=PiperFakeEngine(), rvc=RvcFakeEngine()
    )
    lib = VoiceLibrary(tmp_path / "voices")
    clip = tmp_path / "clip.wav"
    clip.write_bytes(b"RIFF")
    lib.add("robot_cb", clip, source="recording", params={"name": "Robot (full sound)"})
    lib.add("plain_cb", clip, source="recording")
    client = TestClient(create_app(reg, lib, do_warmup=False))
    voices = {v["id"]: v for v in client.get("/v1/voices").json()}
    assert voices["robot_cb"]["name"] == "Robot (full sound)"
    assert voices["plain_cb"]["name"] is None
    assert voices["nicole"]["name"] is None
    assert voices["charlie"]["name"] == RVC_VOICES["charlie"]["name"] == "Charlie (full sound)"
    PIPER_VOICES["glados2"] = {"model": tmp_path / "m.onnx", "name": "GLaDOS (two)"}
    try:
        voices = {v["id"]: v for v in client.get("/v1/voices").json()}
    finally:
        del PIPER_VOICES["glados2"]
    assert voices["glados2"]["name"] == "GLaDOS (two)"
    assert voices["glados"]["name"] is None  # glados has none set


def test_voices_omit_piper_when_unavailable(tmp_path):
    client, _ = _client(tmp_path)  # registry has no piper engine
    backends = {v["backend"] for v in client.get("/v1/voices").json()}
    assert "piper" not in backends


def test_speech_piper_voice_streams(tmp_path):
    client, _ = _client_with_piper(tmp_path)
    r = client.post(
        "/v1/audio/speech",
        json={"input": "hi", "backend": "piper", "voice": "glados"},
    )
    assert r.status_code == 200
    assert len(r.content) > 0
    assert len(r.content) % 4 == 0


def test_speech_unknown_piper_voice_is_400(tmp_path):
    client, _ = _client_with_piper(tmp_path)
    r = client.post(
        "/v1/audio/speech",
        json={"input": "hi", "backend": "piper", "voice": "bogus"},
    )
    assert r.status_code == 400
    assert "bogus" in r.json()["detail"]


def test_speech_piper_unavailable_is_400(tmp_path):
    # No piper engine in the registry -> the backend is rejected up front.
    client, _ = _client(tmp_path)
    r = client.post(
        "/v1/audio/speech",
        json={"input": "hi", "backend": "piper", "voice": "glados"},
    )
    assert r.status_code == 400


class BoomEngine:
    def stream(self, text, voice, params):
        yield np.zeros(100, dtype=np.float32)
        raise RuntimeError("engine boom")

    def warmup(self):
        pass


def test_speech_engine_error_is_not_silent(tmp_path):
    # A mid-stream engine failure must surface, not return a clean truncated 200.
    reg = EngineRegistry(kokoro=BoomEngine(), chatterbox=BoomEngine())
    lib = VoiceLibrary(tmp_path / "voices")
    client = TestClient(create_app(reg, lib, do_warmup=False))
    with pytest.raises(RuntimeError, match="engine boom"):
        client.post(
            "/v1/audio/speech",
            json={"input": "hi", "backend": "kokoro", "voice": "nicole"},
        )


class CudaBoomEngine:
    def stream(self, text, voice, params):
        yield np.zeros(100, dtype=np.float32)
        raise RuntimeError("CUDA error: device-side assert triggered")

    def warmup(self):
        pass


def test_fatal_cuda_error_triggers_shutdown(tmp_path, monkeypatch):
    # A device-side assert poisons the GPU context; the server must exit so the
    # next launch respawns clean instead of failing every later request.
    import hosaka.server.app as appmod

    hits = {}
    monkeypatch.setattr(appmod, "_do_shutdown", lambda: hits.setdefault("hit", True))
    reg = EngineRegistry(kokoro=CudaBoomEngine(), chatterbox=CudaBoomEngine())
    lib = VoiceLibrary(tmp_path / "voices")
    client = TestClient(create_app(reg, lib, do_warmup=False))
    with pytest.raises(RuntimeError, match="device-side assert"):
        client.post(
            "/v1/audio/speech",
            json={"input": "hi", "backend": "kokoro", "voice": "nicole"},
        )
    assert hits.get("hit")


class HangEngine:
    """Engine whose stream() blocks without ever yielding -- simulates a wedged
    GPU call that can't be cancelled, so the watchdog must fire."""

    def __init__(self):
        self.release = threading.Event()

    def stream(self, text, voice, params):
        self.release.wait(5)  # never released within the test -> past the watchdog
        yield np.zeros(10, dtype=np.float32)

    def warmup(self):
        pass


def test_wedged_generation_triggers_shutdown(tmp_path, monkeypatch):
    # A generation that makes no progress for GEN_TIMEOUT_S holds the GPU slot
    # forever; the watchdog must exit (systemd respawns) instead of hanging every
    # later request behind the dead slot.
    import hosaka.server.app as appmod

    monkeypatch.setattr(appmod, "GEN_TIMEOUT_S", 0.2)
    hits = {}
    monkeypatch.setattr(appmod, "_do_shutdown", lambda: hits.setdefault("hit", True))
    eng = HangEngine()
    reg = EngineRegistry(kokoro=eng, chatterbox=eng)
    client = TestClient(create_app(reg, VoiceLibrary(tmp_path / "v"), do_warmup=False))
    try:
        r = client.post("/v1/audio/speech", json=KOKORO_REQ)
        # The stream ends (truncated) rather than hanging forever, and shutdown fired.
        assert r.status_code == 200
        assert hits.get("hit")
    finally:
        eng.release.set()  # let the orphaned worker thread exit promptly


def test_ordinary_engine_error_does_not_shutdown(tmp_path, monkeypatch):
    # A non-CUDA failure must surface but leave the server running.
    import hosaka.server.app as appmod

    hits = {}
    monkeypatch.setattr(appmod, "_do_shutdown", lambda: hits.setdefault("hit", True))
    reg = EngineRegistry(kokoro=BoomEngine(), chatterbox=BoomEngine())
    lib = VoiceLibrary(tmp_path / "voices")
    client = TestClient(create_app(reg, lib, do_warmup=False))
    with pytest.raises(RuntimeError, match="engine boom"):
        client.post(
            "/v1/audio/speech",
            json={"input": "hi", "backend": "kokoro", "voice": "nicole"},
        )
    assert not hits.get("hit")


def test_lock_released_after_request(tmp_path):
    # After a normal request completes, the GPU slot must be free for the next.
    client, _ = _client(tmp_path)
    for _ in range(3):
        r = client.post(
            "/v1/audio/speech",
            json={"input": "Hello.", "backend": "kokoro", "voice": "nicole"},
        )
        assert r.status_code == 200


def test_shutdown_route_exists(tmp_path):
    client, _ = _client(tmp_path)
    import hosaka.server.app as appmod

    called = {}
    appmod._do_shutdown = lambda: called.setdefault("hit", True)
    r = client.post("/shutdown")
    assert r.status_code == 200
    assert called.get("hit")


class GatedEngine:
    """Engine whose stream() blocks until released, so a test can pin the GPU
    slot and observe how a concurrent request behaves (queued vs rejected).

    stream() runs in the server's worker thread, so the gate is a threading
    primitive; ``entered`` is set the moment a stream starts running."""

    def __init__(self):
        self.entered = threading.Event()
        self.gate = threading.Event()

    def stream(self, text, voice, params):
        self.entered.set()
        self.gate.wait(5)
        yield np.zeros(1200, dtype=np.float32)

    def warmup(self):
        pass


KOKORO_REQ = {"input": "hi", "backend": "kokoro", "voice": "nicole"}


async def _wait(flag: threading.Event):
    # Bridge a threading.Event into the event loop without blocking it.
    while not flag.is_set():
        await asyncio.sleep(0.01)


def _async_client(app):
    # Drive the ASGI app in-process over one event loop, so concurrent requests
    # share the app's asyncio.Semaphore correctly (a single sync TestClient
    # across threads deadlocks once a request actually awaits the slot).
    return httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://t")


def test_concurrent_request_queues_instead_of_503(tmp_path):
    # While one request holds the GPU slot, a second must WAIT in line and then
    # succeed -- not get rejected with 503 (the old single-slot behavior).
    eng = GatedEngine()
    reg = EngineRegistry(kokoro=eng, chatterbox=eng)
    app = create_app(reg, VoiceLibrary(tmp_path / "v"), do_warmup=False)

    async def scenario():
        async with _async_client(app) as ac:
            a = asyncio.create_task(ac.post("/v1/audio/speech", json=KOKORO_REQ))
            await _wait(eng.entered)  # A is inside the engine, holding the slot
            b = asyncio.create_task(ac.post("/v1/audio/speech", json=KOKORO_REQ))
            await asyncio.sleep(0.2)
            assert not b.done()  # B is queued (waiting), not already rejected

            eng.gate.set()
            ra, rb = await asyncio.gather(a, b)
            assert ra.status_code == 200
            assert rb.status_code == 200

    asyncio.run(scenario())


def test_queue_cap_returns_503_when_full(tmp_path):
    # The queue is bounded: once admitted (waiting + running) hits the cap, the
    # next request is rejected with 503 instead of growing the backlog forever.
    eng = GatedEngine()
    reg = EngineRegistry(kokoro=eng, chatterbox=eng)
    app = create_app(reg, VoiceLibrary(tmp_path / "v"), do_warmup=False, max_queue=2)

    async def scenario():
        async with _async_client(app) as ac:
            a = asyncio.create_task(ac.post("/v1/audio/speech", json=KOKORO_REQ))  # runs
            await _wait(eng.entered)
            b = asyncio.create_task(ac.post("/v1/audio/speech", json=KOKORO_REQ))  # queued
            await asyncio.sleep(0.2)  # let B reach the slot (depth 2 == cap)
            rc = await ac.post("/v1/audio/speech", json=KOKORO_REQ)  # over cap -> 503
            assert rc.status_code == 503

            eng.gate.set()
            ra, rb = await asyncio.gather(a, b)
            assert ra.status_code == 200
            assert rb.status_code == 200

    asyncio.run(scenario())


def _asgi_receive(messages):
    """ASGI receive() over a fixed script; once drained, keeps reporting the
    client as gone (what uvicorn does after the peer closed)."""
    q = list(messages)

    async def receive():
        if q:
            return q.pop(0)
        return {"type": "websocket.disconnect", "code": 1006}

    return receive


def test_ws_client_gone_while_queued_releases_slot(tmp_path):
    # A WS client sends an utterance, waits in the queue behind a long
    # generation, then closes the tab. When the slot frees, the "start" marker
    # send fails (uvicorn raises ClientDisconnected, an OSError, which Starlette
    # turns into WebSocketDisconnect) BEFORE the PCM generator is ever iterated,
    # so its finally-release never runs. The slot must still be given back:
    # a later request has to run, not hang behind a phantom (the 2026-09-01
    # silent wedge: nothing generating, watchdog blind, 503 busy once the queue
    # filled).
    eng = GatedEngine()
    reg = EngineRegistry(kokoro=eng, chatterbox=eng)
    app = create_app(reg, VoiceLibrary(tmp_path / "v"), do_warmup=False)
    gone = asyncio.Event()
    sent = []

    async def send(msg):
        sent.append(msg)
        if msg["type"] == "websocket.send" and gone.is_set():
            raise OSError("client disconnected")

    scope = {
        "type": "websocket",
        "asgi": {"version": "3.0", "spec_version": "2.4"},
        "http_version": "1.1",
        "scheme": "ws",
        "path": "/v1/audio/stream",
        "raw_path": b"/v1/audio/stream",
        "root_path": "",
        "query_string": b"",
        "headers": [],
        "client": ("127.0.0.1", 1),
        "server": ("127.0.0.1", 8123),
        "subprotocols": [],
    }
    receive = _asgi_receive(
        [
            {"type": "websocket.connect"},
            {"type": "websocket.receive", "text": json.dumps(KOKORO_REQ)},
        ]
    )

    async def scenario():
        async with _async_client(app) as ac:
            a = asyncio.create_task(ac.post("/v1/audio/speech", json=KOKORO_REQ))
            await _wait(eng.entered)  # A holds the slot
            b = asyncio.create_task(app(scope, receive, send))
            await asyncio.sleep(0.2)  # B is admitted and waiting on the slot
            gone.set()  # ...and its client leaves
            eng.gate.set()
            assert (await a).status_code == 200
            await b  # B: start send fails, handler exits quietly
            assert not any(m["type"] == "websocket.send" and m.get("bytes") for m in sent)

            assert app.state.gpu_lanes["reader"].depth == 0
            c = await asyncio.wait_for(ac.post("/v1/audio/speech", json=KOKORO_REQ), 3)
            assert c.status_code == 200

    asyncio.run(scenario())


def test_http_client_gone_while_queued_releases_slot(tmp_path):
    # Same leak shape on the HTTP route: the client disconnects while queued,
    # and once the slot frees the very first send (response start) fails with
    # OSError, which Starlette (ASGI spec >= 2.4 branch) turns into
    # ClientDisconnect -- before the PCM generator's first step, so its
    # finally-release never runs. The slot must still come back.
    eng = GatedEngine()
    reg = EngineRegistry(kokoro=eng, chatterbox=eng)
    app = create_app(reg, VoiceLibrary(tmp_path / "v"), do_warmup=False)
    body = json.dumps(KOKORO_REQ).encode()
    scope = {
        "type": "http",
        "asgi": {"version": "3.0", "spec_version": "2.4"},
        "http_version": "1.1",
        "method": "POST",
        "scheme": "http",
        "path": "/v1/audio/speech",
        "raw_path": b"/v1/audio/speech",
        "root_path": "",
        "query_string": b"",
        "headers": [
            (b"content-type", b"application/json"),
            (b"content-length", str(len(body)).encode()),
        ],
        "client": ("127.0.0.1", 1),
        "server": ("127.0.0.1", 8123),
    }
    q = [{"type": "http.request", "body": body, "more_body": False}]

    async def receive():
        if q:
            return q.pop(0)
        return {"type": "http.disconnect"}

    async def send(msg):
        raise OSError("client disconnected")  # peer already closed

    async def scenario():
        async with _async_client(app) as ac:
            a = asyncio.create_task(ac.post("/v1/audio/speech", json=KOKORO_REQ))
            await _wait(eng.entered)
            b = asyncio.create_task(app(scope, receive, send))
            await asyncio.sleep(0.2)  # B queued; its client is already gone
            eng.gate.set()
            assert (await a).status_code == 200
            with pytest.raises(ClientDisconnect):  # surfaces out of the app
                await b

            assert app.state.gpu_lanes["reader"].depth == 0
            c = await asyncio.wait_for(ac.post("/v1/audio/speech", json=KOKORO_REQ), 3)
            assert c.status_code == 200

    asyncio.run(scenario())


def _drain_ws(ws):
    """Read one utterance off the socket: a start marker, PCM binary frames,
    then an end marker. Return the concatenated PCM bytes."""
    assert ws.receive_json()["type"] == "start"
    chunks = []
    while True:
        msg = ws.receive()
        if msg.get("bytes") is not None:
            chunks.append(msg["bytes"])
        else:
            assert json.loads(msg["text"])["type"] == "end"
            return b"".join(chunks)


def test_ws_streams_pcm_frames(tmp_path):
    client, _ = _client(tmp_path)
    with client.websocket_connect("/v1/audio/stream") as ws:
        ws.send_json({"input": "Hello.", "backend": "kokoro", "voice": "nicole"})
        pcm = _drain_ws(ws)
    assert len(pcm) > 0
    assert len(pcm) % 4 == 0  # float32 == 4 bytes/sample


def test_ws_unknown_voice_sends_error_and_stays_open(tmp_path):
    client, _ = _client(tmp_path)
    with client.websocket_connect("/v1/audio/stream") as ws:
        ws.send_json({"input": "hi", "backend": "kokoro", "voice": "bogus_voice"})
        err = ws.receive_json()
        assert err["type"] == "error"
        assert "bogus_voice" in err["detail"]
        # connection survives a bad request: a good one still streams.
        ws.send_json({"input": "hi", "backend": "kokoro", "voice": "nicole"})
        assert len(_drain_ws(ws)) > 0


def test_ws_bad_json_or_binary_frame_sends_error_and_stays_open(tmp_path):
    client, _ = _client(tmp_path)
    with client.websocket_connect("/v1/audio/stream") as ws:
        ws.send_text("{not json")
        assert ws.receive_json()["type"] == "error"
        ws.send_bytes(b"\x00\x01")
        assert ws.receive_json()["type"] == "error"
        ws.send_json({"input": "hi", "backend": "kokoro", "voice": "nicole"})
        assert len(_drain_ws(ws)) > 0


class ParamsSpy(FakeEngine):
    def __init__(self):
        self.seen = []

    def stream(self, text, voice, params):
        self.seen.append(params)
        yield from super().stream(text, voice, params)


def test_unsent_knobs_do_not_reach_the_engine(tmp_path):
    # Unsent knobs stay out, so an engine falls back to the voice's tuned defaults.
    spy = ParamsSpy()
    client = TestClient(
        create_app(EngineRegistry(kokoro=spy), VoiceLibrary(tmp_path / "v"), do_warmup=False)
    )
    body = {"input": "Hi.", "backend": "kokoro", "voice": "nicole"}
    assert client.post("/v1/audio/speech", json=body).status_code == 200
    with client.websocket_connect("/v1/audio/stream") as ws:
        ws.send_json({**body, "params": {"speed": 1.2}})
        _drain_ws(ws)
    assert spy.seen == [{}, {"speed": 1.2}]


def test_a_library_voice_s_saved_knobs_are_its_defaults(tmp_path):
    # A Chatterbox library voice can save its own knobs and speed (Clank's were set by
    # ear): a request that leaves one unsent gets the saved one, a sent one still wins,
    # and the listing offers the knobs as cb_params and the speed as speed.
    spy = ParamsSpy()
    lib = VoiceLibrary(tmp_path / "v")
    clip = tmp_path / "clip.wav"
    clip.write_bytes(b"RIFF")
    knobs = {"exaggeration": 0.85, "cfg_weight": 0.75, "temperature": 0.15}
    saved = {**knobs, "speed": 1.2}
    lib.add("robot_cb", clip, source="recording", params={**saved, "description": "x"})
    lib.add("plain_cb", clip, source="recording")
    client = TestClient(create_app(EngineRegistry(chatterbox=spy), lib, do_warmup=False))
    body = {"input": "Hello there, friend.", "backend": "chatterbox", "voice": "robot_cb"}
    assert client.post("/v1/audio/speech", json=body).status_code == 200
    with client.websocket_connect("/v1/audio/stream") as ws:
        ws.send_json({**body, "params": {"temperature": 0.5, "speed": 1.0}})
        _drain_ws(ws)
        ws.send_json({**body, "voice": "plain_cb"})
        _drain_ws(ws)
    assert spy.seen == [saved, {**knobs, "temperature": 0.5, "speed": 1.0}, {}]
    voices = {v["id"]: v for v in client.get("/v1/voices").json()}
    assert voices["robot_cb"]["cb_params"] == knobs
    assert voices["robot_cb"]["speed"] == 1.2
    assert voices["plain_cb"]["cb_params"] is None
    assert voices["plain_cb"]["speed"] is None


def test_ws_multiple_utterances_one_connection(tmp_path):
    client, _ = _client(tmp_path)
    with client.websocket_connect("/v1/audio/stream") as ws:
        for _ in range(3):
            ws.send_json({"input": "hi", "backend": "kokoro", "voice": "nicole"})
            assert len(_drain_ws(ws)) > 0


def test_app_static_page_served(tmp_path):
    # The bundled browser demo client is served at /app/.
    client, _ = _client(tmp_path)
    r = client.get("/app/")
    assert r.status_code == 200
    assert "hosaka" in r.text.lower()
    assert client.get("/app/pcm-player.js").status_code == 200


class RvcFakeEngine(FakeEngine):
    voice_ids = ["charlie", "charlie2"]


def _client_with_rvc(tmp_path):
    reg = EngineRegistry(kokoro=FakeEngine(), chatterbox=FakeEngine(), rvc=RvcFakeEngine())
    lib = VoiceLibrary(tmp_path / "voices")
    return TestClient(create_app(reg, lib, do_warmup=False)), lib


class TextSpy(RvcFakeEngine):
    def __init__(self):
        self.texts = []

    def stream(self, text, voice, params):
        self.texts.append((voice, text))
        yield from super().stream(text, voice, params)


def test_charlie_gets_chatterbox_fragments(tmp_path):
    # Charlie's source is Chatterbox, which garbles a fragment of a word or two: her
    # short first sentence rides with the next one, on both routes. An RVC voice that
    # is not in RVC_VOICES (no Chatterbox source) keeps the plain sentence split.
    spy = TextSpy()
    reg = EngineRegistry(kokoro=FakeEngine(), chatterbox=FakeEngine(), rvc=spy)
    client = TestClient(create_app(reg, VoiceLibrary(tmp_path / "v"), do_warmup=False))
    text = "Okay. Okay, okay, okay."
    body = {"input": text, "backend": "rvc", "voice": "charlie"}
    assert client.post("/v1/audio/speech", json=body).status_code == 200
    with client.websocket_connect("/v1/audio/stream") as ws:
        ws.send_json(body)
        _drain_ws(ws)
        ws.send_json({**body, "voice": "charlie2"})
        _drain_ws(ws)
    assert spy.texts == [
        ("charlie", text),
        ("charlie", text),
        ("charlie2", "Okay."),
        ("charlie2", " Okay, okay, okay."),
    ]


def test_voices_list_rvc_when_available(tmp_path):
    from hosaka.config import RVC_VOICES

    client, _ = _client_with_rvc(tmp_path)
    voices = {v["id"]: v for v in client.get("/v1/voices").json()}
    assert voices["charlie"]["backend"] == "rvc"
    assert voices["charlie2"]["backend"] == "rvc"
    assert voices["charlie"]["description"] == RVC_VOICES["charlie"]["description"]


def test_voices_rvc_cb_params(tmp_path):
    # A cb (chatterbox-sourced) rvc voice carries its tuned cb-knob defaults so a
    # client can preload them on :voice; voices not in RVC_VOICES carry None.
    from hosaka.config import RVC_VOICES

    client, _ = _client_with_rvc(tmp_path)
    voices = {v["id"]: v for v in client.get("/v1/voices").json()}
    assert voices["charlie"]["cb_params"] == RVC_VOICES["charlie"]["source_params"]
    assert voices["charlie2"]["cb_params"] is None


def test_voices_rvc_speed_default(tmp_path):
    # A cb rvc voice ships its configured output speed so a client can preload it
    # on :voice (:speed then tunes it live); voices not in RVC_VOICES default 1.0.
    from hosaka.config import RVC_VOICES

    client, _ = _client_with_rvc(tmp_path)
    voices = {v["id"]: v for v in client.get("/v1/voices").json()}
    assert voices["charlie"]["speed"] == RVC_VOICES["charlie"]["speed"]
    assert voices["charlie2"]["speed"] == 1.0


def test_voices_omit_rvc_when_unavailable(tmp_path):
    client, _ = _client(tmp_path)
    backends = {v["backend"] for v in client.get("/v1/voices").json()}
    assert "rvc" not in backends


def test_speech_rvc_voice_streams(tmp_path):
    client, _ = _client_with_rvc(tmp_path)
    r = client.post(
        "/v1/audio/speech",
        json={"input": "hi", "backend": "rvc", "voice": "charlie"},
    )
    assert r.status_code == 200
    assert len(r.content) > 0 and len(r.content) % 4 == 0


def test_speech_unknown_rvc_voice_is_400(tmp_path):
    client, _ = _client_with_rvc(tmp_path)
    r = client.post(
        "/v1/audio/speech",
        json={"input": "hi", "backend": "rvc", "voice": "bogus"},
    )
    assert r.status_code == 400
    assert "bogus" in r.json()["detail"]


def test_speech_rvc_unavailable_is_400(tmp_path):
    client, _ = _client(tmp_path)
    r = client.post(
        "/v1/audio/speech",
        json={"input": "hi", "backend": "rvc", "voice": "charlie"},
    )
    assert r.status_code == 400


def _client_piper_only(tmp_path):
    reg = EngineRegistry(kokoro=None, chatterbox=None, piper=PiperFakeEngine())
    lib = VoiceLibrary(tmp_path / "voices")
    return TestClient(create_app(reg, lib, do_warmup=False)), lib


def test_piper_only_voices_lists_only_piper(tmp_path):
    client, lib = _client_piper_only(tmp_path)
    # A library clip must NOT be advertised as chatterbox when chatterbox is None.
    seed = tmp_path / "s.wav"
    seed.write_bytes(b"RIFFfake")
    lib.add("myclone", seed, source="recording")
    voices = client.get("/v1/voices").json()
    backends = {v["backend"] for v in voices}
    assert backends == {"piper"}
    ids = {v["id"] for v in voices}
    assert "glados" in ids
    assert "nicole" not in ids  # kokoro preset suppressed
    assert "myclone" not in ids  # chatterbox clip suppressed


def test_piper_only_kokoro_request_errors_cleanly(tmp_path):
    client, _ = _client_piper_only(tmp_path)
    with client.websocket_connect("/v1/audio/stream") as ws:
        ws.send_json({"input": "hi", "backend": "kokoro", "voice": "nicole"})
        msg = ws.receive_json()
        assert msg["type"] == "error"
        assert "unavailable" in msg["detail"]


# --- one GPU lane per card: nicole and Charlie no longer wait for each other -------------

CB_REQ = {"input": "hi", "backend": "chatterbox", "voice": ""}


class LaneRvc(GatedEngine):
    """A gated RVC engine whose voices source from the given backends."""

    def __init__(self, sources):
        super().__init__()
        self._sources = sources
        self.voice_ids = list(sources)

    def source_backend(self, voice):
        return self._sources[voice]


def _lanes_app(tmp_path, **engines):
    reg = EngineRegistry(**engines)
    return create_app(reg, VoiceLibrary(tmp_path / "v"), do_warmup=False)


def test_nicole_speaks_while_charlie_holds_the_5070ti(tmp_path):
    charlie = GatedEngine()
    app = _lanes_app(tmp_path, kokoro=FakeEngine(), chatterbox=charlie)

    async def scenario():
        async with _async_client(app) as ac:
            a = asyncio.create_task(ac.post("/v1/audio/speech", json=CB_REQ))
            await _wait(charlie.entered)  # Charlie is mid-line
            nicole = await asyncio.wait_for(ac.post("/v1/audio/speech", json=KOKORO_REQ), 3)
            assert nicole.status_code == 200
            assert not a.done()
            charlie.gate.set()
            assert (await a).status_code == 200
        assert app.state.gpu_lanes["charlie"].depth == 0
        assert app.state.gpu_lanes["reader"].depth == 0

    asyncio.run(scenario())


def test_two_charlie_requests_still_take_turns(tmp_path):
    charlie = GatedEngine()
    app = _lanes_app(tmp_path, kokoro=FakeEngine(), chatterbox=charlie)

    async def scenario():
        async with _async_client(app) as ac:
            a = asyncio.create_task(ac.post("/v1/audio/speech", json=CB_REQ))
            await _wait(charlie.entered)
            b = asyncio.create_task(ac.post("/v1/audio/speech", json=CB_REQ))
            await asyncio.sleep(0.2)
            assert not b.done()  # one request per card at a time
            assert app.state.gpu_lanes["charlie"].depth == 2
            charlie.gate.set()
            ra, rb = await asyncio.gather(a, b)
            assert ra.status_code == rb.status_code == 200

    asyncio.run(scenario())


def test_glados_rides_with_nicole(tmp_path):
    reader = GatedEngine()
    piper = PiperFakeEngine()
    app = _lanes_app(tmp_path, kokoro=reader, chatterbox=FakeEngine(), piper=piper)
    glados = {"input": "hi", "backend": "piper", "voice": "glados"}

    async def scenario():
        async with _async_client(app) as ac:
            a = asyncio.create_task(ac.post("/v1/audio/speech", json=KOKORO_REQ))
            await _wait(reader.entered)
            b = asyncio.create_task(ac.post("/v1/audio/speech", json=glados))
            await asyncio.sleep(0.2)
            assert not b.done()
            reader.gate.set()
            ra, rb = await asyncio.gather(a, b)
            assert ra.status_code == rb.status_code == 200

    asyncio.run(scenario())


def test_an_rvc_voice_sourced_from_kokoro_holds_both_lanes(tmp_path):
    # Its source runs on nicole's engine: nicole must wait, or two threads share Kokoro.
    rvc = LaneRvc({"charlie": "chatterbox", "kokoro_char": "kokoro"})
    app = _lanes_app(tmp_path, kokoro=FakeEngine(), chatterbox=FakeEngine(), rvc=rvc)
    req = {"input": "hi", "backend": "rvc", "voice": "kokoro_char"}

    async def scenario():
        async with _async_client(app) as ac:
            a = asyncio.create_task(ac.post("/v1/audio/speech", json=req))
            await _wait(rvc.entered)
            b = asyncio.create_task(ac.post("/v1/audio/speech", json=KOKORO_REQ))
            await asyncio.sleep(0.2)
            assert not b.done()
            rvc.gate.set()
            ra, rb = await asyncio.gather(a, b)
            assert ra.status_code == rb.status_code == 200
        assert all(lane.depth == 0 for lane in app.state.gpu_lanes.values())

    asyncio.run(scenario())


def test_a_chatterbox_sourced_rvc_voice_leaves_nicole_free(tmp_path):
    rvc = LaneRvc({"charlie": "chatterbox"})
    app = _lanes_app(tmp_path, kokoro=FakeEngine(), chatterbox=FakeEngine(), rvc=rvc)
    req = {"input": "hi", "backend": "rvc", "voice": "charlie"}

    async def scenario():
        async with _async_client(app) as ac:
            a = asyncio.create_task(ac.post("/v1/audio/speech", json=req))
            await _wait(rvc.entered)
            nicole = await asyncio.wait_for(ac.post("/v1/audio/speech", json=KOKORO_REQ), 3)
            assert nicole.status_code == 200
            rvc.gate.set()
            assert (await a).status_code == 200

    asyncio.run(scenario())


def test_a_full_charlie_lane_turns_away_charlie_only(tmp_path):
    charlie = GatedEngine()
    reg = EngineRegistry(kokoro=FakeEngine(), chatterbox=charlie)
    app = create_app(reg, VoiceLibrary(tmp_path / "v"), do_warmup=False, max_queue=1)

    async def scenario():
        async with _async_client(app) as ac:
            a = asyncio.create_task(ac.post("/v1/audio/speech", json=CB_REQ))
            await _wait(charlie.entered)
            assert (await ac.post("/v1/audio/speech", json=CB_REQ)).status_code == 503
            assert (await ac.post("/v1/audio/speech", json=KOKORO_REQ)).status_code == 200
            charlie.gate.set()
            assert (await a).status_code == 200

    asyncio.run(scenario())


def test_cancelled_while_waiting_for_the_second_lane_gives_the_first_back(tmp_path):
    # A two-lane request that holds Charlie's lane and is cancelled while it waits for
    # nicole's must give Charlie's lane back, or Charlie wedges.
    from hosaka.server.app import _GpuQueue, _Slots

    async def scenario():
        charlie, reader = _GpuQueue(4), _GpuQueue(4)
        await reader.acquire()  # nicole is speaking
        both = _Slots((charlie, reader))
        assert both.try_admit()
        task = asyncio.create_task(both.acquire())
        await asyncio.sleep(0.05)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        both.undo_admit()
        assert charlie.depth == 0
        await asyncio.wait_for(charlie.acquire(), 1)  # free again

    asyncio.run(scenario())


def test_admission_is_all_or_nothing(tmp_path):
    from hosaka.server.app import _GpuQueue, _Slots

    charlie, reader = _GpuQueue(1), _GpuQueue(1)
    assert reader.try_admit()  # nicole's lane is full
    assert not _Slots((charlie, reader)).try_admit()
    assert charlie.depth == 0  # the first lane's spot was given back
