"""Tempo change that keeps pitch, shared by the RVC sidecar and the Chatterbox engine.

Pure: numpy and an ffmpeg subprocess only, so it runs in every venv."""

import subprocess

import numpy as np

from hosaka.config import SAMPLE_RATE


def time_stretch(wav, speed):
    """Tempo change only (keeps pitch -- Chatterbox has no speed knob). Uses
    ffmpeg's atempo (WSOLA), which is far cleaner on voice than a phase vocoder
    (librosa.effects.time_stretch smeared/colored the sound -- chosen by A/B).
    atempo spans 0.5-2.0 in a single pass, covering the speed knob's range.
    Pipes raw float32 LE in and out; ffmpeg is already on the box, so no venv
    needs a python time-stretch dependency."""
    raw = np.ascontiguousarray(wav, dtype="<f4").tobytes()
    proc = subprocess.run(
        [
            "ffmpeg",
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "f32le",
            "-ar",
            str(SAMPLE_RATE),
            "-ac",
            "1",
            "-i",
            "pipe:0",
            "-af",
            f"atempo={speed:.6f}",
            "-f",
            "f32le",
            "pipe:1",
        ],
        input=raw,
        stdout=subprocess.PIPE,
        check=True,
    )
    return np.frombuffer(proc.stdout, dtype="<f4").astype(np.float32)
