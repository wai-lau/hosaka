import numpy as np
from kokoro import KPipeline

from hosaka.config import KOKORO_ALIASES, KOKORO_WARMUP_VOICE


class KokoroEngine:
    """Kokoro-82M. Presets + speed. 24 kHz mono output."""

    def __init__(self, lang_code: str = "a", device: str = "cuda"):  # 'a' = American
        self._lang = lang_code
        self._pipes = {lang_code: KPipeline(lang_code=lang_code, device=device)}
        # Each offered language gets its own pronunciation (G2P) over the one model
        # already on the card, so a British voice costs no extra GPU memory.
        model = self._pipes[lang_code].model
        for lang in sorted({real[0] for real in KOKORO_ALIASES.values()} - {lang_code}):
            self._pipes[lang] = KPipeline(lang_code=lang, model=model)

    def warmup(self) -> None:
        voices = {KOKORO_WARMUP_VOICE, *KOKORO_ALIASES}  # every language's first call
        for voice in sorted(voices):
            for _ in self.stream("warm up.", voice, {"speed": 1.0}):
                pass

    def stream(self, text, voice, params):
        speed = float(params.get("speed", 1.0))
        voice = KOKORO_ALIASES.get(voice, voice)  # display id -> real embedding
        pipe = self._pipes.get(voice[0], self._pipes[self._lang])
        for _gs, _ps, audio in pipe(text, voice=voice, speed=speed):
            arr = audio.detach().cpu().numpy().astype(np.float32)
            yield np.ascontiguousarray(arr.reshape(-1))
