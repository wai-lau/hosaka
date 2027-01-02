import asyncio
import json
import os
import signal
import subprocess
from contextlib import aclosing, asynccontextmanager
from pathlib import Path

from fastapi import Depends, FastAPI, Header, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.responses import StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import ValidationError

from hosaka.auth import bearer_ok
from hosaka.chunking import pause_ms, sound_name, split_fragments
from hosaka.config import (
    CHATTERBOX_MAX_CHARS,
    FIRST_FRAGMENT_MAX_CHARS,
    FRAGMENT_GROWTH,
    GEN_TIMEOUT_S,
    LEXICON_PATH,
    LLM_MODEL,
    MAX_QUEUE,
    PIPER_VOICES,
    RVC_VOICES,
    SAMPLE_RATE,
)
from hosaka.lexicon import Lexicon
from hosaka.library import VoiceLibrary
from hosaka.normalize import normalize_times
from hosaka.schemas import SpeechRequest, VoiceInfo, request_params
from hosaka.server.charlie_switch import add_charlie_routes
from hosaka.server.engines.base import CharlieControl, EngineRegistry
from hosaka.server.sounds import sound_pcm

WEB_DIR = Path(__file__).resolve().parent.parent / "web"  # bundled browser client

# Curated presets -- the other ~26 Kokoro voices are not offered. The display names
# map to embeddings through KOKORO_ALIASES (nicole = af_nicole, emma = bf_emma). emma
# was picked on 2027-01-01 for The Envoy's answers read aloud on the Pi.
KOKORO_PRESETS = ["nicole", "emma"]

KOKORO_DESC = {
    "nicole": "American female, soft and intimate",
    "emma": "British female, clear and even",
}


def stop_llm() -> None:
    try:
        subprocess.run(["ollama", "stop", LLM_MODEL], capture_output=True, timeout=30, check=False)
    except Exception:
        pass  # best-effort


def _do_shutdown():
    os.kill(os.getpid(), signal.SIGTERM)


def _is_fatal_cuda(exc: BaseException) -> bool:
    """A device-side assert / CUDA error corrupts the context process-wide.

    Once it fires, no further GPU work can succeed until the process restarts,
    so the only safe response is to exit and let the next launch respawn clean.
    """
    s = str(exc)
    return "CUDA error" in s or "device-side assert" in s


_BACKENDS = ("kokoro", "chatterbox", "piper", "rvc")
# Chatterbox + RVC are Charlie's engines: the server builds them only in GPU mode
# homo (hosaka/charlie_state.py), so their absence has a fix the user can reach.
_CHARLIE_BACKENDS = ("chatterbox", "rvc")


def _resolve(registry: EngineRegistry, library: VoiceLibrary, backend: str, voice: str):
    """Resolve the engine for (backend, voice), or return (None, error string).

    Validate the voice *before* any stream starts: a bad voice that only fails
    inside engine.stream() surfaces as a mid-stream close the client can't tell
    apart from a crash. Reject it cleanly up front instead. Shared by the HTTP
    and WebSocket routes.
    """
    if backend not in _BACKENDS:
        return None, f"unknown backend: {backend}"
    try:
        engine = registry.get(backend)
    except KeyError:
        engine = None
    if engine is None:
        if backend in _CHARLIE_BACKENDS:
            return None, f"backend unavailable: {backend} (Charlie loads only in GPU mode homo)"
        return None, f"backend unavailable: {backend}"
    if backend == "kokoro":
        if voice not in KOKORO_PRESETS:
            return None, f"unknown kokoro voice: {voice}"
    elif backend == "piper":
        if voice not in engine.voice_ids:
            return None, f"unknown piper voice: {voice}"
    elif backend == "rvc":
        if voice not in engine.voice_ids:
            return None, f"unknown rvc voice: {voice}"
    elif voice and library.path_for(voice) is None:
        # chatterbox: "" is the model's own default voice; anything else must
        # resolve to a reference clip in the library.
        return None, f"unknown chatterbox voice: {voice}"
    return engine, None


# One GPU slot per card (2026-12-29): nicole (Kokoro, GTX 1660) and Charlie (Chatterbox +
# the RVC sidecar, 5070 Ti) no longer wait for each other. Measured in one process the same
# day: nicole's first chunk took 0.53 s alone and 0.53 s while Charlie spoke, and Charlie's
# real-time factor was 1.37 either way, while through the single slot nicole had waited
# 10.6 s behind a Charlie line. GLaDOS (Piper, CPU) rides with nicole. A request holds every
# lane its engines touch, taken in LANES order so two requests can never deadlock.
LANES = ("charlie", "reader")


def _lanes_for(backend: str, engine, voice: str) -> tuple[str, ...]:
    """The lanes a request on (backend, voice) holds while it streams."""
    if backend == "chatterbox":
        return ("charlie",)
    if backend == "rvc":
        # The RVC sidecar is Charlie's; a voice sourced from Kokoro needs nicole's lane too.
        source = getattr(engine, "source_backend", None)
        return ("charlie",) if source and source(voice) == "chatterbox" else LANES
    return ("reader",)  # kokoro, piper


CB_KNOBS = ("exaggeration", "cfg_weight", "temperature")


def _library_knobs(library, backend: str, voice: str) -> dict:
    """A Chatterbox library voice's own defaults (the cb knobs and speed saved in its
    library entry, such as Clank's), for knobs a request leaves unsent. Empty for other
    voices."""
    if backend != "chatterbox":
        return {}
    entry = library.get(voice)
    saved = entry.params if entry else {}
    return {k: float(saved[k]) for k in (*CB_KNOBS, "speed") if k in saved}


def _speaks_through_chatterbox(backend: str, voice: str) -> bool:
    """True for a Chatterbox voice and for an RVC voice whose source Chatterbox makes
    (Charlie): each fragment of theirs is one Chatterbox call."""
    if backend == "rvc":
        return RVC_VOICES.get(voice, {}).get("source_backend") == "chatterbox"
    return backend == "chatterbox"


def _fragments_for(backend: str, text: str, voice: str = "") -> list[str]:
    """Split text into synth fragments. The Chatterbox quality path delivers
    each fragment whole, so it uses the ramping cap -- a small first fragment for
    fast first-audio, growing to stay gapless -- and joins a sentence of a word or
    two to its neighbour, which Chatterbox alone garbles (see
    chunking.split_fragments). An RVC voice with a Chatterbox source is split the
    same way: Charlie lost the first "Okay." of "Okay. Okay, okay, okay." in 3 of 3
    takes while it was a fragment of its own (2027-01-02). The realtime Kokoro path
    streams sub-fragment audio itself, so it keeps the plain sentence-based split."""
    if _speaks_through_chatterbox(backend, voice):
        return split_fragments(
            text,
            first_max_chars=FIRST_FRAGMENT_MAX_CHARS,
            max_chars=CHATTERBOX_MAX_CHARS,
            growth=FRAGMENT_GROWTH,
        )
    return split_fragments(text)


class _SlotLease:
    """Ownership handoff of the admitted GPU slot from a route to _pcm_frames.

    The route admits + acquires the slot; _pcm_frames releases it in its
    finally. But an async generator's finally only exists once its body has
    started, and a client that disconnected while waiting in the queue kills
    the stream *before* that first step: the WS "start" marker send raises
    WebSocketDisconnect (uvicorn's ClientDisconnected -> Starlette), or the
    HTTP response start fails / is cancelled. Nothing then releases the slot:
    it stays held with nothing generating, the watchdog (which only times a
    running generation) never fires, every later request queues behind the
    phantom, and once the queue fills everyone gets 503 busy. That was the
    silent wedge of 2026-09-01.

    The generator marks the lease ``taken`` as its very first statement; the
    route calls ``release_if_untaken`` on every exit path and gives the slot
    back itself when the generator never ran. Both run on the event loop, so
    there is no race and no double release.
    """

    __slots__ = ("_gpu_queue", "taken")

    def __init__(self, gpu_queue):
        self._gpu_queue = gpu_queue
        self.taken = False

    def take(self) -> None:
        self.taken = True

    def release_if_untaken(self) -> None:
        if not self.taken:
            self.taken = True
            self._gpu_queue.release()


class _LeasedStreamingResponse(StreamingResponse):
    """StreamingResponse that gives the GPU slot back if the body never ran.

    Starlette drives the body iterator after the route has returned, so a
    disconnect that lands before the first chunk (see _SlotLease) is only
    visible here, once the response's own __call__ has finished."""

    def __init__(self, *args, lease: _SlotLease, **kwargs):
        super().__init__(*args, **kwargs)
        self._lease = lease

    async def __call__(self, scope, receive, send) -> None:
        try:
            await super().__call__(scope, receive, send)
        finally:
            self._lease.release_if_untaken()


async def _pcm_frames(engine, voice, params, fragments, gpu_queue, lease: _SlotLease):
    """Stream PCM byte chunks for the fragments, holding the request's GPU slot for
    the whole stream and releasing it (in finally) once the worker thread is
    done -- even on cancellation / client disconnect. The caller must have
    already admitted + acquired the slot; taking the lease first thing tells
    the caller this generator now owns the release (a body that never starts
    has no finally -- see _SlotLease). Exits the process on a fatal CUDA
    error. Shared by the HTTP and WebSocket routes.
    """
    lease.take()
    loop = asyncio.get_running_loop()
    try:
        for frag in fragments:
            ms = pause_ms(frag)
            if ms is not None:
                # A dash pause: emit real silence (float32 zeros) instead of
                # synthesizing. The engine never sees the sentinel, so RVC can't
                # hallucinate phonemes into it.
                yield b"\x00\x00\x00\x00" * (SAMPLE_RATE * ms // 1000)
                continue
            sound = sound_name(frag)
            if sound is not None:
                # A sound tag: the voice's own recording, or nothing for a voice
                # without one. Read off the event loop (the first read runs ffmpeg).
                pcm = await loop.run_in_executor(None, sound_pcm, voice, sound)
                if pcm:
                    yield pcm
                continue
            queue: asyncio.Queue = asyncio.Queue()

            def produce(fragment=frag, queue=queue):
                try:
                    for chunk in engine.stream(fragment, voice, params):
                        loop.call_soon_threadsafe(queue.put_nowait, chunk.tobytes())
                except BaseException as exc:  # surface engine failures
                    loop.call_soon_threadsafe(queue.put_nowait, exc)
                finally:
                    loop.call_soon_threadsafe(queue.put_nowait, None)

            fut = loop.run_in_executor(None, produce)
            wedged = False
            try:
                while True:
                    try:
                        item = await asyncio.wait_for(queue.get(), GEN_TIMEOUT_S)
                    except TimeoutError:
                        # No PCM for GEN_TIMEOUT_S: the worker thread is stuck on a
                        # GPU call that can't be cancelled, so it holds its
                        # GPU slot forever and every later request would hang
                        # behind it. A Python thread can't be killed; the only
                        # clean recovery is to exit and let systemd respawn. Break
                        # out (don't await the hung fut below) and shut down.
                        wedged = True
                        break
                    if item is None:
                        break
                    if isinstance(item, BaseException):
                        if _is_fatal_cuda(item):
                            # GPU context is dead for the whole process; exit so
                            # the next launch starts clean.
                            _do_shutdown()
                        raise item
                    yield item
            finally:
                if wedged:
                    _do_shutdown()
                else:
                    # Hold the GPU slot until the worker thread has actually
                    # finished -- even on client disconnect -- so the one-per-card
                    # serialization invariant holds and no thread is orphaned.
                    await asyncio.shield(fut)
            if wedged:
                return
    finally:
        gpu_queue.release()


class _GpuQueue:
    """Bounded FIFO admission in front of one card's GPU slot (a lane, see LANES).

    Replaces the old "503 the moment the slot is busy" with a wait queue:
    concurrent callers line up on the semaphore (asyncio wakes waiters in FIFO
    order) instead of being rejected outright. The queue is *bounded* so a
    backlog cannot grow unbounded memory / unbounded wait -- past the cap we
    still return 503.

    ``try_admit`` is deliberately synchronous: the cap check and the counter
    bump are one atomic step (no ``await`` between them), so two concurrent
    requests cannot both slip past a nearly-full cap. Only *after* admission do
    we ``await`` the actual GPU slot. The slot itself is still a Semaphore(1),
    so exactly one request touches that card at a time.
    """

    def __init__(self, max_depth: int):
        self._max = max_depth
        self._slot = asyncio.Semaphore(1)
        self._depth = 0  # admitted = waiting + the one currently running

    def try_admit(self) -> bool:
        if self._depth >= self._max:
            return False
        self._depth += 1
        return True

    def force_admit(self) -> None:
        # Admission past the cap, for server work that must run however long the line
        # is (dropping Charlie in place, charlie_switch.py); it still waits its turn.
        self._depth += 1

    def undo_admit(self) -> None:
        # Give back a reserved spot when we never reach release() (e.g. the
        # caller is cancelled while still waiting for the slot).
        self._depth -= 1

    async def acquire(self) -> None:
        await self._slot.acquire()

    def unacquire(self) -> None:
        # Give the slot back but keep the admission (_Slots undoes admissions itself).
        self._slot.release()

    def release(self) -> None:
        self._slot.release()
        self._depth -= 1

    @property
    def depth(self) -> int:
        return self._depth


class _Slots:
    """The lanes one request holds (see LANES), with _GpuQueue's interface, so the route,
    _SlotLease and _pcm_frames treat them as one slot. Admission is all or nothing and stays
    synchronous; the lanes are taken in order and given back together."""

    def __init__(self, lanes: tuple[_GpuQueue, ...]):
        self._lanes = lanes

    def try_admit(self) -> bool:
        for i, lane in enumerate(self._lanes):
            if not lane.try_admit():
                for admitted in self._lanes[:i]:
                    admitted.undo_admit()
                return False
        return True

    def undo_admit(self) -> None:
        for lane in self._lanes:
            lane.undo_admit()

    async def acquire(self) -> None:
        held = []
        try:
            for lane in self._lanes:
                await lane.acquire()
                held.append(lane)
        except BaseException:
            for lane in held:  # cancelled while waiting for a later lane
                lane.unacquire()
            raise

    def release(self) -> None:
        for lane in reversed(self._lanes):
            lane.release()


def create_app(
    registry: EngineRegistry,
    library: VoiceLibrary,
    do_warmup: bool = True,
    max_queue: int = MAX_QUEUE,
    token: str | None = None,
    charlie: CharlieControl | None = None,
) -> FastAPI:
    """token: the bearer token every route but /health and /app/ requires ("" admits no one).
    None turns auth off: tests, and the droplet's GLaDOS container (docker network only).
    charlie: how to build and free Charlie in place (charlie_switch.py); None makes the
    switch routes 501."""

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if do_warmup:
            # Only Charlie contends with ollama for the 5070 Ti; nicole-only
            # (emo/idle) must leave a running LLM alone.
            if registry.chatterbox is not None or registry.rvc is not None:
                stop_llm()
            registry.warmup_all()
        yield

    app = FastAPI(lifespan=lifespan)
    app.state.registry = registry
    app.state.library = library

    lanes = {name: _GpuQueue(max_queue) for name in LANES}
    app.state.gpu_lanes = lanes  # observable for tests / diagnostics

    def slots_for(backend: str, engine, voice: str) -> _Slots:
        return _Slots(tuple(lanes[name] for name in _lanes_for(backend, engine, voice)))

    lexicon = Lexicon(LEXICON_PATH)

    def require_token(authorization: str | None = Header(default=None)):
        if token is not None and not bearer_ok(authorization, token):
            raise HTTPException(status_code=401, detail="Unauthorized")

    def ws_subprotocol(ws: WebSocket) -> str | None:
        """Check a socket's token before accept: the Authorization header, or (a browser
        cannot set headers) a "bearer.<token>" subprotocol, which accept must echo.
        Returns the subprotocol to echo; raises PermissionError when not allowed."""
        if token is None or bearer_ok(ws.headers.get("authorization"), token):
            return None
        for proto in ws.scope.get("subprotocols") or []:
            if proto.startswith("bearer.") and bearer_ok(f"Bearer {proto[7:]}", token):
                return proto
        raise PermissionError

    auth = [Depends(require_token)]

    @app.get("/health")
    def health():
        return {"status": "ok"}

    @app.get("/v1/voices", dependencies=auth)
    def voices():
        out = []
        if registry.kokoro is not None:
            out += [
                VoiceInfo(
                    id=p, backend="kokoro", source="preset", description=KOKORO_DESC.get(p, "")
                ).model_dump()
                for p in KOKORO_PRESETS
            ]
        # Library clips used only as an RVC source (e.g. Charlie's Chatterbox
        # clone) are not standalone voices -- hide them from the listing.
        rvc_sources = {
            s["source"] for s in RVC_VOICES.values() if s.get("source_backend") == "chatterbox"
        }
        if registry.chatterbox is not None:
            out += [
                VoiceInfo(
                    id=e.id,
                    backend="chatterbox",
                    source=e.source,
                    description=e.params.get("description", ""),
                    name=e.params.get("name"),
                    cb=True,
                    cb_params={k: v for k, v in saved.items() if k in CB_KNOBS} or None,
                    speed=saved.get("speed"),
                ).model_dump()
                for e in library.list()
                if e.id not in rvc_sources
                for saved in [_library_knobs(library, "chatterbox", e.id)]
            ]
        if registry.piper is not None:
            out += [
                VoiceInfo(
                    id=vid,
                    backend="piper",
                    source="piper",
                    description=PIPER_VOICES.get(vid, {}).get("description", ""),
                    name=PIPER_VOICES.get(vid, {}).get("name"),
                ).model_dump()
                for vid in registry.piper.voice_ids
            ]
        if registry.rvc is not None:
            out += [
                VoiceInfo(
                    id=vid,
                    backend="rvc",
                    source="rvc",
                    description=RVC_VOICES.get(vid, {}).get("description", ""),
                    name=RVC_VOICES.get(vid, {}).get("name"),
                    cb=RVC_VOICES.get(vid, {}).get("source_backend") == "chatterbox",
                    cb_params=(
                        RVC_VOICES.get(vid, {}).get("source_params")
                        if RVC_VOICES.get(vid, {}).get("source_backend") == "chatterbox"
                        else None
                    ),
                    speed=RVC_VOICES.get(vid, {}).get("speed", 1.0),
                ).model_dump()
                for vid in registry.rvc.voice_ids
            ]
        return out

    async def _admit_or(gpu_queue, busy):
        # Reserve a queue spot (atomic cap-check), then wait our turn for the
        # request's GPU slot. Returns True once the slot is held; on a full queue
        # calls busy() and returns False. If cancelled while still waiting,
        # undoes the admission. The caller owns releasing the slot via the
        # _pcm_frames finally once it starts streaming.
        if not gpu_queue.try_admit():
            await busy()
            return False
        try:
            await gpu_queue.acquire()
        except BaseException:
            gpu_queue.undo_admit()
            raise
        return True

    @app.post("/v1/audio/speech", dependencies=auth)
    async def speech(req: SpeechRequest):
        engine, err = _resolve(registry, library, req.backend, req.voice)
        if err:
            raise HTTPException(status_code=400, detail=err)

        async def busy():
            raise HTTPException(status_code=503, detail="busy")

        gpu_queue = slots_for(req.backend, engine, req.voice)
        await _admit_or(gpu_queue, busy)
        lease = _SlotLease(gpu_queue)
        try:
            params = {
                **_library_knobs(library, req.backend, req.voice),
                **request_params(req.params),
            }
            text = lexicon.apply(normalize_times(req.input))
            fragments = _fragments_for(req.backend, text, req.voice)
            body = _pcm_frames(engine, req.voice, params, fragments, gpu_queue, lease)
        except BaseException:
            lease.release_if_untaken()
            raise
        return _LeasedStreamingResponse(
            body,
            lease=lease,
            media_type="application/octet-stream",
            headers={"X-Accel-Buffering": "no", "Cache-Control": "no-cache"},
        )

    @app.websocket("/v1/audio/stream")
    async def stream(ws: WebSocket):
        # Persistent session: each JSON message is one utterance. Reply with a
        # {"type":"start"} marker, then raw PCM binary frames, then
        # {"type":"end"}. A malformed/unknown/over-cap request gets a
        # {"type":"error"} and leaves the socket open for the next utterance.
        # Admission, queueing and GPU serialization are shared with HTTP.
        try:
            subprotocol = ws_subprotocol(ws)
        except PermissionError:
            await ws.close(code=1008)  # before accept: the handshake gets a 403
            return
        await ws.accept(subprotocol=subprotocol)
        try:
            while True:
                try:
                    msg = json.loads(await ws.receive_text())
                except (KeyError, TypeError, ValueError):  # a binary frame, or not JSON
                    await ws.send_json({"type": "error", "detail": "expected a JSON text frame"})
                    continue
                if not isinstance(msg, dict):
                    await ws.send_json({"type": "error", "detail": "expected a JSON object"})
                    continue
                try:
                    req = SpeechRequest(**msg)
                except ValidationError as exc:
                    await ws.send_json({"type": "error", "detail": str(exc)})
                    continue
                engine, err = _resolve(registry, library, req.backend, req.voice)
                if err:
                    await ws.send_json({"type": "error", "detail": err})
                    continue

                async def busy():
                    await ws.send_json({"type": "error", "detail": "busy"})

                gpu_queue = slots_for(req.backend, engine, req.voice)
                if not await _admit_or(gpu_queue, busy):
                    continue
                lease = _SlotLease(gpu_queue)
                try:
                    params = {
                        **_library_knobs(library, req.backend, req.voice),
                        **request_params(req.params),
                    }
                    fragments = _fragments_for(
                        req.backend, lexicon.apply(normalize_times(req.input)), req.voice
                    )
                    # A client that left while queued fails right here (the
                    # send raises WebSocketDisconnect), before the generator
                    # ever runs -- the lease's finally below gives the slot back.
                    await ws.send_json({"type": "start"})
                    # aclosing: close the generator deterministically on a
                    # mid-stream disconnect instead of leaving it to GC.
                    async with aclosing(
                        _pcm_frames(engine, req.voice, params, fragments, gpu_queue, lease)
                    ) as frames:
                        async for chunk in frames:
                            await ws.send_bytes(chunk)
                    await ws.send_json({"type": "end"})
                finally:
                    lease.release_if_untaken()
        except WebSocketDisconnect:
            pass

    def _load_error(exc: BaseException) -> None:
        if _is_fatal_cuda(exc):
            _do_shutdown()  # the CUDA context is dead process-wide: respawn clean

    # Looked up at call time, so tests can stub stop_llm and _do_shutdown.
    add_charlie_routes(
        app,
        registry,
        lanes["charlie"],  # every request that uses Charlie's engines holds this lane
        charlie,
        auth,
        stop_llm=lambda: stop_llm(),
        on_load_error=_load_error,
    )

    @app.post("/shutdown", dependencies=auth)
    def shutdown():
        _do_shutdown()
        return {"status": "stopping"}

    # Serve the bundled demo client at /app/ (html=True -> /app/ -> index.html).
    # Guarded so a stripped deploy without the web dir still boots.
    if WEB_DIR.is_dir():
        app.mount("/app", StaticFiles(directory=WEB_DIR, html=True), name="web")

    return app
