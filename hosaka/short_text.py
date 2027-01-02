"""A whole text of a word or two, for Chatterbox: say it a few times, keep the first.

Chatterbox garbles a text that short on its own ("Good evening." came out as "Put it in
a thing" in 3 of 3 takes for Clank), and says it clearly inside a longer one. So such a
text is repeated to a safe length, and the audio is cut at the pause that ends the first
saying. When no pause sits where that saying should end, the caller falls back to the
plain take. Pure numpy, for the engine and for the tests.
"""

import math
import re

import numpy as np

FRAME_S = 0.02  # loudness frames of 20 ms
QUIET_DB = -24.0  # a pause: this far under the loudest frame (Charlie's room tone sits near -30)
MIN_PAUSE_S = 0.1
KEEP_PAUSE_S = 0.1  # of the pause, kept after the first saying
# A sentence end inside the text: "Okay. Okay, okay, okay." and "Ouch! Poor toe." are said
# well enough alone, and cut worse (the cut can land on their own pause).
_INNER_END = re.compile(r"[.!?]+\s+\S")


def repeated(text: str, min_chars: int) -> tuple[str, int]:
    """The text said often enough to reach min_chars, and how many times (1: as is).
    Only a single short sentence is repeated."""
    t = text.strip()
    if not t or len(t) >= min_chars or _INNER_END.search(t):
        return text, 1
    n = max(2, math.ceil(min_chars / (len(t) + 1)))
    return " ".join([t] * n), n


def first_saying(pcm: np.ndarray, times: int, sr: int) -> np.ndarray | None:
    """The audio up to the pause after the first of `times` sayings, or None when no
    pause starts within 40% of where one saying should end. Of those, the longest wins:
    the pause between two sayings is a full stop, longer than one inside a saying."""
    hop = int(sr * FRAME_S)
    n = len(pcm) // hop
    if times < 2 or n < 4:
        return None
    rms = np.sqrt(np.mean(pcm[: n * hop].reshape(n, hop).astype(np.float64) ** 2, axis=1))
    db = 20 * np.log10(np.maximum(rms, 1e-9) / max(rms.max(), 1e-9))
    quiet = db < QUIET_DB
    pauses, start = [], None
    for i in range(n + 1):
        q = i < n and quiet[i]
        if q and start is None:
            start = i
        elif not q and start is not None:
            if (i - start) * FRAME_S >= MIN_PAUSE_S and start > 0:
                pauses.append((start, i))
            start = None
    one = n / times
    inner = [p for p in pauses if 0.6 * one <= p[0] <= 1.4 * one and p[1] < n]
    if not inner:
        return None
    s, e = max(inner, key=lambda p: (p[1] - p[0], -abs(p[0] - one)))
    keep = min(e, s + round(KEEP_PAUSE_S / FRAME_S))
    return pcm[: keep * hop]
