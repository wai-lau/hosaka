"""The shared tempo stretch (hosaka/tempo.py): the RVC sidecar's and Chatterbox's speed."""

import shutil

import numpy as np
import pytest

from hosaka.config import SAMPLE_RATE
from hosaka.tempo import time_stretch

pytestmark = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="needs ffmpeg")


def _pitch(x):
    spec = np.abs(np.fft.rfft(x * np.hanning(len(x))))
    return np.argmax(spec) * SAMPLE_RATE / len(x)


def test_a_faster_speed_is_shorter_at_the_same_pitch():
    t = np.arange(2 * SAMPLE_RATE) / SAMPLE_RATE
    tone = (0.3 * np.sin(2 * np.pi * 220 * t)).astype(np.float32)
    out = time_stretch(tone, 1.2)
    assert out.dtype == np.float32
    assert abs(len(out) - len(tone) / 1.2) < 0.02 * SAMPLE_RATE
    assert abs(_pitch(out) - 220) < 3
