import atexit
import os
import subprocess

import numpy as np

from hosaka.cache import PcmCache
from hosaka.server.engines.rvc_proto import (
    RvcProtocolError,
    RvcSidecarError,
    encode_request,
    read_response,
)


class RvcEngine:
    """Client for the out-of-process RVC sidecar (.venv-rvc).

    RVC converts timbre, so it needs source audio. This wraps the Kokoro engine
    as the source: it generates a neutral base for the configured preset,
    accumulates the WHOLE fragment (F0 needs the full phrase), ships it to the
    sidecar, and yields back the converted float32 24 kHz PCM -- matching the
    Engine protocol. The server venv never imports rvc-python; that lives only
    in the sidecar this drives over the rvc_proto pipe.

    voices: {vid: {"source": kokoro_preset, "transpose": semitones}}.
    knobs:  {"index_rate", "f0_method", "protect", "rms_mix_rate"} (fixed).
    sidecar_cmd is injected (prod points .venv-rvc python at rvc_sidecar.py +
    models; tests point at a fake), so the wire path is exercised without GPU.
    """

    def __init__(
        self,
        sources,
        sidecar_cmd,
        *,
        voices,
        knobs,
        cwd=None,
        stderr=None,
        source_cache=None,
        gpu=None,
    ):
        # sources: {backend -> Engine} (e.g. {"kokoro": ..., "chatterbox": ...}).
        # Each RVC voice picks which engine generates its source audio.
        self._sources = dict(sources)
        self._cmd = list(sidecar_cmd)
        self._voices = dict(voices)
        self._knobs = dict(knobs)
        self.voice_ids = list(voices)
        self._cwd = cwd
        self._stderr = stderr
        self._proc = None
        self._retired = False  # set by retire(): Charlie was dropped, never respawn
        # gpu: an NVIDIA UUID to pin the sidecar to (via CUDA_VISIBLE_DEVICES, so
        # its hardcoded cuda:0 is that card). None inherits the server's env.
        self._env = None
        if gpu:
            self._env = {**os.environ, "CUDA_VISIBLE_DEVICES": str(gpu)}
        # Cache the expensive source-gen (the 89% stage) so live :speed / RVC-knob
        # re-tunes -- which don't change the source -- skip it. Injected by the
        # server (a disk-backed SourceCache); None disables caching (PcmCache(0)).
        self._src_cache = source_cache if source_cache is not None else PcmCache(0)
        atexit.register(self.close)

    def source_backend(self, voice: str) -> str:
        """The backend that makes this voice's source audio ("kokoro", "chatterbox"): the
        server holds that engine's GPU lane too while the voice streams."""
        return self._voices[voice].get("source_backend", "kokoro")

    def _ensure_proc(self) -> subprocess.Popen:
        if self._proc is None or self._proc.poll() is not None:
            self._proc = subprocess.Popen(
                self._cmd,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=self._stderr,
                cwd=self._cwd,
                env=self._env,
                bufsize=0,
            )
        return self._proc

    # cb knobs the request may override on a Chatterbox-clone source (speed is
    # NOT one -- for RVC it is an output tempo stretch, applied in the sidecar).
    _CB_KNOBS = ("exaggeration", "cfg_weight", "temperature")

    def _source_pcm(self, text, voice, params) -> bytes:
        cfg = self._voices[voice]
        backend = cfg.get("source_backend", "kokoro")
        engine = self._sources[backend]
        if backend == "chatterbox":
            # Start from the voice's tuned defaults, then let the request's live
            # cb knobs override them. The REPL preloads these defaults on :voice,
            # so they round-trip the character unless the user actually tunes one.
            src_params = dict(cfg.get("source_params") or {})
            for k in self._CB_KNOBS:
                if k in params:
                    src_params[k] = float(params[k])
        else:
            # Kokoro source: a pinned source_params wins, else pass the request speed.
            src_params = cfg.get("source_params") or {"speed": float(params.get("speed", 1.0))}
        # Key only on what changes the source PCM: the source preset + its params.
        # Speed / RVC knobs are applied downstream, so a re-tune hits this cache.
        key = (cfg["source"], text, backend, tuple(sorted(src_params.items())))
        cached = self._src_cache.get(key)
        if cached is not None:
            return cached
        chunks = list(engine.stream(text, cfg["source"], src_params))
        if not chunks:
            return b""
        arr = np.concatenate([np.asarray(c, dtype=np.float32).reshape(-1) for c in chunks])
        out = np.ascontiguousarray(arr, dtype="<f4").tobytes()
        self._src_cache.put(key, out)
        return out

    def stream(self, text, voice, params):
        if self._retired:
            raise RuntimeError("Charlie was unloaded: it loads only in GPU mode homo")
        cfg = self._voices[voice]
        pcm = self._source_pcm(text, voice, params)
        req = encode_request(
            pcm,
            voice=voice,
            transpose=int(cfg["transpose"]),
            index_rate=float(self._knobs["index_rate"]),
            f0_method=str(self._knobs["f0_method"]),
            protect=float(self._knobs["protect"]),
            rms_mix_rate=float(self._knobs["rms_mix_rate"]),
            passes=int(cfg.get("passes", 1)),
            gate=bool(cfg.get("gate", False)),
            # The request's speed overrides the voice's configured default (the
            # REPL preloads that default on :voice, so :speed tunes it live). For
            # RVC, speed is the output tempo stretch -- it never reaches the source.
            speed=float(params.get("speed", cfg.get("speed", 1.0))),
        )
        proc = self._ensure_proc()
        try:
            proc.stdin.write(req)
            proc.stdin.flush()
            for out_pcm in read_response(proc.stdout):
                yield np.frombuffer(out_pcm, dtype="<f4")
        except RvcSidecarError:
            raise  # per-utterance failure; the sidecar is still healthy
        except (RvcProtocolError, OSError):
            self.close()  # broken pipe / dead sidecar: respawn clean next call
            raise

    def warmup(self) -> None:
        for v in self.voice_ids:
            for _ in self.stream("Warm up.", v, {"speed": 1.0}):
                pass

    def retire(self) -> None:
        """Stop the sidecar for good and let go of the source engines, so Charlie's
        5070 Ti memory frees when GPU mode leaves homo (hosaka/server/charlie_switch.py).
        A retired engine refuses to stream instead of respawning the sidecar. The atexit
        hook goes too: it would otherwise keep this engine, and through _sources the
        Chatterbox model, alive."""
        self._retired = True
        self.close()
        self._sources = {}
        atexit.unregister(self.close)

    def close(self) -> None:
        proc, self._proc = self._proc, None
        if proc is None or proc.poll() is not None:
            return
        try:
            proc.stdin.close()
        except Exception:
            pass
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except Exception:
            proc.kill()
