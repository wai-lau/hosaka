import numpy as np

from hosaka.short_text import first_saying, repeated

SR = 24000


def test_a_single_short_sentence_is_repeated_to_length():
    assert repeated("Good evening.", 24) == ("Good evening. Good evening.", 2)
    said, times = repeated("Okay.", 24)
    assert times == 4 and said == "Okay. Okay. Okay. Okay." and len(said) >= 23


def test_long_texts_and_texts_with_a_sentence_break_stay_as_they_are():
    for text in ("Okay. Okay, okay, okay.", "Ouch! Poor toe.", "This sentence is long enough."):
        assert repeated(text, 24) == (text, 1)
    assert repeated("   ", 24) == ("   ", 1)


def _sayings(parts):
    """Tone bursts and silences: [('tone', s), ('quiet', s), ...] at 24 kHz."""
    out = []
    for kind, secs in parts:
        n = int(SR * secs)
        t = np.arange(n) / SR
        out.append(0.5 * np.sin(2 * np.pi * 220 * t) if kind == "tone" else np.zeros(n))
    return np.concatenate(out).astype(np.float32)


def test_the_cut_falls_in_the_pause_after_the_first_saying():
    pcm = _sayings([("tone", 0.8), ("quiet", 0.3), ("tone", 0.8), ("quiet", 0.1)])
    cut = first_saying(pcm, 2, SR)
    assert cut is not None
    assert 0.8 <= len(cut) / SR <= 0.9 + 0.01  # the saying and at most 0.1 s of the pause


def test_the_longest_pause_wins_over_a_short_one_inside_a_saying():
    # The short pause lies nearer the middle, the full stop between sayings is longer.
    pcm = _sayings([("tone", 0.8), ("quiet", 0.35), ("tone", 0.3), ("quiet", 0.12), ("tone", 0.9)])
    cut = first_saying(pcm, 2, SR)
    assert cut is not None and 0.8 <= len(cut) / SR <= 0.91


def test_no_pause_where_the_first_saying_ends_means_no_cut():
    assert first_saying(_sayings([("tone", 1.6)]), 2, SR) is None
    late = _sayings([("tone", 1.5), ("quiet", 0.3), ("tone", 0.1)])  # pause far past half
    assert first_saying(late, 2, SR) is None
    assert first_saying(_sayings([("tone", 1.0)]), 1, SR) is None
