"""A voice's own sounds, such as Clank's laugh, played where its text has a sound tag.

Each file is read once, cut to the sound and set to SOUND_LEVEL. Pure: numpy and an
ffmpeg subprocess (it reads any format), so it runs in .venv-dev."""

import functools
import subprocess
import sys
from pathlib import Path

import numpy as np

from hosaka.config import SAMPLE_RATE, SOUND_LEVEL, SOUNDS_DIR, VOICE_SOUNDS


def sound_pcm(voice: str, name: str) -> bytes:
    """The sound's float32 PCM for this voice, or b"" when the voice has none."""
    folder = VOICE_SOUNDS.get(voice)
    path = Path(SOUNDS_DIR) / folder / f"{name}.wav" if folder else None
    if path is None or not path.is_file():
        return b""
    return _load(path, path.stat().st_mtime_ns)


@functools.lru_cache(maxsize=16)
def _load(path: Path, mtime_ns: int) -> bytes:
    """Decoded, trimmed and levelled once per file version (mtime_ns is the key)."""
    proc = subprocess.run(
        ["ffmpeg", "-hide_banner", "-loglevel", "error", "-i", str(path)]
        + ["-f", "f32le", "-ac", "1", "-ar", str(SAMPLE_RATE), "pipe:1"],
        capture_output=True,
    )
    if proc.returncode != 0:
        err = proc.stderr.decode()[-200:]
        print(f"hosaka: could not read sound {path}: {err}", file=sys.stderr)
        return b""
    pcm = _level(_trim(np.frombuffer(proc.stdout, dtype="<f4")), SOUND_LEVEL)
    return np.ascontiguousarray(pcm, dtype="<f4").tobytes()


def _trim(pcm: np.ndarray, keep: float = 0.04) -> np.ndarray:
    """Cut silence off both ends (10 ms frames under 0.6% of the loudest frame), keeping
    `keep` seconds of each edge. The speech around it brings its own silence."""
    f = SAMPLE_RATE // 100
    n = len(pcm) // f
    if n == 0:
        return pcm
    e = np.abs(pcm[: n * f]).reshape(n, f).max(axis=1)
    on = np.nonzero(e > 0.006 * max(e.max(), 1e-9) + 0.002)[0]
    if len(on) == 0:
        return pcm[:0]
    k = int(keep * SAMPLE_RATE)
    return pcm[max(0, on[0] * f - k) : min(len(pcm), (on[-1] + 1) * f + k)]


def _level(pcm: np.ndarray, target: float) -> np.ndarray:
    """Scale so the voiced part (10 ms frames over a tenth of the loudest) has rms target."""
    f = SAMPLE_RATE // 100
    n = len(pcm) // f
    if n == 0:
        return pcm
    e = np.sqrt((pcm[: n * f].reshape(n, f) ** 2).mean(axis=1))
    voiced = e[e > 0.1 * e.max()]
    rms = float(np.sqrt((voiced**2).mean())) if len(voiced) else 0.0
    return pcm * (target / rms) if rms > 1e-6 else pcm
