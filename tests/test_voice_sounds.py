"""Sound tags ([laugh]) play the voice's own recording (hosaka/server/sounds.py)."""

import shutil
import wave

import numpy as np
import pytest
from fastapi.testclient import TestClient

from hosaka.library import VoiceLibrary
from hosaka.server import sounds
from hosaka.server.app import create_app
from hosaka.server.engines.base import EngineRegistry

pytestmark = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="needs ffmpeg")


class TextSpy:
    def __init__(self):
        self.said = []

    def stream(self, text, voice, params):
        self.said.append(text)
        yield np.full(1200, 0.5, dtype=np.float32)

    def warmup(self):
        pass


def _laugh(path):
    # Like the real one: 48 kHz 16-bit, silence around a tone.
    t = np.arange(48000) / 48000
    tone = np.where((t > 0.3) & (t < 0.7), 0.5 * np.sin(2 * np.pi * 300 * t), 0.0)
    path.parent.mkdir(parents=True)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(48000)
        w.writeframes((tone * 32767).astype("<i2").tobytes())


@pytest.fixture
def app(tmp_path, monkeypatch):
    monkeypatch.setattr(sounds, "SOUNDS_DIR", tmp_path / "sounds")
    monkeypatch.setattr(sounds, "VOICE_SOUNDS", {"robot_cb": "robot", "ghost_cb": "ghost"})
    sounds._load.cache_clear()
    _laugh(tmp_path / "sounds" / "robot" / "laugh.wav")
    lib = VoiceLibrary(tmp_path / "v")
    clip = tmp_path / "clip.wav"
    clip.write_bytes(b"RIFF")
    for vid in ("robot_cb", "plain_cb", "ghost_cb"):
        lib.add(vid, clip, source="recording")
    cb, kokoro = TextSpy(), TextSpy()
    reg = EngineRegistry(chatterbox=cb, kokoro=kokoro)
    client = TestClient(create_app(reg, lib, do_warmup=False))
    return client, cb, kokoro


def _speak(client, voice, text, backend="chatterbox"):
    body = {"input": text, "backend": backend, "voice": voice}
    r = client.post("/v1/audio/speech", json=body)
    assert r.status_code == 200
    return np.frombuffer(r.content, dtype="<f4")


def test_a_voice_with_the_sound_plays_it_in_place_of_the_tag(app):
    client, cb, _ = app
    out = _speak(client, "robot_cb", "Ha! [laugh] Right then, where were we?")
    assert cb.said == ["Ha!", "Right then, where were we?"]
    laugh = out[1200:-1200]
    assert 0.4 * 24000 < len(laugh) < 0.5 * 24000  # cut to the sound, at 24 kHz
    voiced = laugh[np.abs(laugh) > 0.01]
    assert abs(np.sqrt((voiced**2).mean()) - sounds.SOUND_LEVEL) < 0.02
    assert np.all(out[:1200] == 0.5) and np.all(out[-1200:] == 0.5)


def test_a_voice_without_it_leaves_the_tag_out_silently(app):
    client, cb, kokoro = app
    for voice in ("plain_cb", "ghost_cb"):  # no folder; a folder with no file
        cb.said.clear()
        out = _speak(client, voice, "Ha! [evil laugh] Right then, where were we?")
        assert cb.said == ["Ha!", "Right then, where were we?"]
        assert len(out) == 2400
    out = _speak(client, "nicole", "[laugh] Good morning.", backend="kokoro")
    assert kokoro.said == ["Good morning."] and len(out) == 1200
