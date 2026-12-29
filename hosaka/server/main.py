import os

from hosaka import charlie_state
from hosaka.auth import TOKEN_FILE, load_token
from hosaka.cache import SourceCache
from hosaka.config import (
    ENGINE_GPU,
    PIPER_PYTHON,
    PIPER_SIDECAR,
    PIPER_VOICES,
    RVC_HUBERT,
    RVC_KNOBS,
    RVC_PYTHON,
    RVC_RMVPE,
    RVC_SIDECAR,
    RVC_VOICES,
    SOURCE_CACHE_DIR,
    SOURCE_CACHE_DISK_BYTES,
    SOURCE_CACHE_RAM_BYTES,
    SOURCE_CACHE_VERSION,
    VOICE_DIR,
    resolve_source,
)
from hosaka.gpu import cuda_device, present_uuid
from hosaka.library import VoiceLibrary
from hosaka.server.app import create_app
from hosaka.server.engines.base import CharlieControl, EngineRegistry
from hosaka.server.engines.chatterbox_engine import ChatterboxEngine
from hosaka.server.engines.kokoro_engine import KokoroEngine
from hosaka.server.engines.piper_engine import PiperEngine
from hosaka.server.engines.rvc_engine import RvcEngine


def _make_piper():
    """Build the Piper sidecar engine, or None if it isn't set up. Missing the
    .venv-piper interpreter or every model file degrades gracefully: the server
    still serves Kokoro + Chatterbox. Only voices whose model exists are loaded
    and advertised."""
    available = {vid: spec for vid, spec in PIPER_VOICES.items() if spec["model"].exists()}
    if not PIPER_PYTHON.exists() or not available:
        return None
    cmd = [str(PIPER_PYTHON), str(PIPER_SIDECAR)]
    for vid, spec in available.items():
        cmd += ["--voice", f"{vid}={spec['model']}"]
    return PiperEngine(cmd, voices=list(available))


def _make_rvc(sources):
    """Build the RVC sidecar engine, or None if it isn't set up. Missing the
    .venv-rvc interpreter, the HuBERT/rmvpe assets, or every voice's model+index
    degrades gracefully: the server runs the other engines. `sources` maps a
    backend name to the engine that generates a voice's source audio (Kokoro for
    realtime presets, Chatterbox for an expressive cloned character source)."""
    available = {
        vid: spec
        for vid, spec in RVC_VOICES.items()
        if spec["model"].exists() and spec["index"].exists()
    }
    if (
        not RVC_PYTHON.exists()
        or not RVC_HUBERT.exists()
        or not RVC_RMVPE.exists()
        or not available
    ):
        return None
    cmd = [str(RVC_PYTHON), str(RVC_SIDECAR)]
    voices = {}
    for vid, spec in available.items():
        cmd += ["--voice", f"{vid}={spec['model']}:{spec['index']}"]
        voices[vid] = {
            "source_backend": spec.get("source_backend", "kokoro"),
            "source": resolve_source(spec),
            "source_params": spec.get("source_params"),
            "transpose": spec["transpose"],
            "passes": spec.get("passes", 1),
            "gate": spec.get("gate", False),
            "speed": spec.get("speed", 1.0),
        }
    cache = SourceCache(
        SOURCE_CACHE_DIR,
        SOURCE_CACHE_RAM_BYTES,
        SOURCE_CACHE_DISK_BYTES,
        SOURCE_CACHE_VERSION,
    )
    return RvcEngine(
        sources,
        cmd,
        voices=voices,
        knobs=dict(RVC_KNOBS),
        source_cache=cache,
        gpu=present_uuid(ENGINE_GPU.get("rvc")),
    )


def _release_charlie(chatterbox, rvc):
    """Free Charlie's 5070 Ti memory: the sidecar first (it sources from Chatterbox)."""
    if rvc is not None:
        rvc.retire()
    if chatterbox is not None:
        chatterbox.release()


def _build_charlie():
    """Chatterbox, then the RVC sidecar engine that sources from it (not yet warm)."""
    chatterbox = rvc = None
    try:
        chatterbox = ChatterboxEngine(_library, device=cuda_device(ENGINE_GPU.get("chatterbox")))
        rvc = _make_rvc({"kokoro": _kokoro, "chatterbox": chatterbox})
    except BaseException:
        _release_charlie(chatterbox, rvc)
        raise
    return chatterbox, rvc


def _load_charlie():
    """Build and warm Charlie in a running server (POST /charlie/on, GPU mode homo)."""
    chatterbox, rvc = _build_charlie()
    try:
        chatterbox.warmup()
        if rvc is not None:
            rvc.warmup()
    except BaseException:
        _release_charlie(chatterbox, rvc)
        raise
    return chatterbox, rvc


_library = VoiceLibrary(VOICE_DIR)
_kokoro = KokoroEngine(device=cuda_device(ENGINE_GPU.get("kokoro")))
# nicole + GLaDOS load in every GPU mode; Charlie (Chatterbox + RVC, the whole
# 5070 Ti) only in homo. The state file picks it at start (hosaka/charlie_state.py,
# so a restart keeps the mode; start_server.sh leaves it out while Qwen holds the card
# or the card has too little room); gpu_mode.sh then loads and drops it in place
# (hosaka/server/charlie_switch.py), `keep` included. The lifespan warms what starts here.
_chatterbox, _rvc = _build_charlie() if charlie_state.wanted() else (None, None)
_registry = EngineRegistry(
    kokoro=_kokoro,
    chatterbox=_chatterbox,
    # HOSAKA_GLADOS=0 skips GLaDOS: start_server.sh sets it while Qwen holds the
    # GPUs (the droplet serves GLaDOS, so home nicole is all that is needed then).
    piper=_make_piper() if os.environ.get("HOSAKA_GLADOS", "1") == "1" else None,
    rvc=_rvc,
)
# Every route but /health needs the gpu-mode token (owner rule, 2026-12-09); no token found
# means every call gets 401, never an open server.
_token = load_token()
if not _token:
    print(f"hosaka: no GPU_MODE_TOKEN in the environment or {TOKEN_FILE}: every call gets 401")
app = create_app(
    _registry,
    _library,
    do_warmup=True,
    token=_token,
    charlie=CharlieControl(load=_load_charlie, release=_release_charlie),
)
