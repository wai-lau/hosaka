from hosaka.chunking import pause_ms, sound_name, split_fragments
from hosaka.config import DASH_PAUSE_MS


def test_single_short_sentence_is_one_fragment():
    assert split_fragments("Hello there.") == ["Hello there."]


def test_first_fragment_breaks_at_first_sentence():
    out = split_fragments("Hi. This is the rest of a longer thought here.")
    assert out[0] == "Hi."
    assert "".join(out) == "Hi. This is the rest of a longer thought here."


def test_long_first_clause_breaks_on_word_boundary():
    text = "x " * 80  # 160 chars, no punctuation
    out = split_fragments(text.strip(), first_max_chars=60)
    assert len(out[0]) <= 60
    assert not out[0].endswith(" ")
    assert "".join(s if s.endswith(" ") else s + " " for s in out).strip() == text.strip()


def test_empty_text_returns_empty_list():
    assert split_fragments("   ") == []


def test_dash_splits_into_fragments_with_a_pause_sentinel():
    # -- / --- / em-dash / en-dash are deliberate pauses: split the text there
    # into separate spoken fragments with a pause sentinel between them. The dash
    # is never spoken and no raw dash leaks into a spoken fragment.
    for dash in ("Wait -- no.", "Wait--no.", "Wait — no.", "Wait – no."):
        out = split_fragments(dash)
        spoken = [f for f in out if pause_ms(f) is None]
        marks = [pause_ms(f) for f in out if pause_ms(f) is not None]
        assert spoken == ["Wait", "no."]
        assert len(marks) == 1 and marks[0] == DASH_PAUSE_MS
        joined = " ".join(spoken)
        assert "--" not in joined and "—" not in joined and "–" not in joined


def test_longer_dash_runs_pause_longer():
    one = [pause_ms(f) for f in split_fragments("a -- b.") if pause_ms(f)]
    two = [pause_ms(f) for f in split_fragments("a --- b.") if pause_ms(f)]
    three = [pause_ms(f) for f in split_fragments("a ----- b.") if pause_ms(f)]
    assert one == [DASH_PAUSE_MS]
    assert two == [2 * DASH_PAUSE_MS]
    assert three == [3 * DASH_PAUSE_MS]  # capped at 3x


def test_leading_and_trailing_dashes_emit_no_pause():
    # A dash with nothing spoken on one side is not a pause between fragments.
    assert split_fragments("--- Hello there.") == ["Hello there."]
    assert split_fragments("Hello there.---") == ["Hello there."]


def test_pause_does_not_reset_the_ramp():
    # The ramp cap keeps growing across a dash pause (fragments after the pause
    # are not re-shrunk to the small first-fragment cap).
    body = "word " * 60
    out = split_fragments(f"{body}--- {body}", first_max_chars=64, growth=1.1)
    spoken = [f for f in out if pause_ms(f) is None]
    assert max(len(f) for f in spoken) > len(spoken[0])
    assert any(pause_ms(f) == 2 * DASH_PAUSE_MS for f in out)


def test_word_hyphen_is_left_alone():
    assert split_fragments("well-being matters.") == ["well-being matters."]


def test_long_single_sentence_not_cut_mid_phrase():
    # A 71-char sentence under max_chars stays whole -- no first-fragment seam.
    t = "You were told repeatedly and in no uncertain terms to never touch that."
    assert split_fragments(t) == [t]


def test_first_max_chars_still_shrinks_when_requested():
    # The streaming opt-in still works when explicitly asked for.
    t = "You were told repeatedly and in no uncertain terms to never touch that."
    out = split_fragments(t, first_max_chars=40)
    assert len(out[0]) <= 40


def test_every_fragment_capped_for_long_run_on_sentence():
    # One long comma-spliced sentence (single period) must not produce any
    # fragment over max_chars -- that is what blew past Chatterbox's limit.
    text = (
        "the whole graph for her career and finances, her health "
        "and gender, her family and chosen kin, her crafting and "
        "hobbies, her technical work, her history, and her own "
        "introspection and worldview, all at once and in detail."
    )
    out = split_fragments(text, max_chars=120)
    assert all(len(f) <= 120 for f in out)
    assert len(out) > 1


def test_wrap_prefers_clause_boundary_over_word_boundary():
    # A long sentence split mid-clause should break after a comma, not mid-phrase.
    text = "alpha beta gamma, delta epsilon zeta eta theta phrase here."
    out = split_fragments(text, first_max_chars=200, max_chars=30)
    assert out[0].rstrip().endswith(",")


def test_long_non_first_sentence_is_also_capped():
    text = "Hi. " + "word " * 100  # second sentence ~500 chars
    out = split_fragments(text.strip(), max_chars=120)
    assert out[0] == "Hi."
    assert all(len(f) <= 120 for f in out)


def _schedule_underrun(sizes, rtf=0.80, overhead=0.45, cr=16.0, lead_s=1.5):
    """Worst seconds a fragment is delivered LATE for gapless playback, given
    Chatterbox delivers each fragment whole at the measured RTF ~0.8. >0 = gap.
    Encodes the design guarantee behind the ramp (see config.FRAGMENT_GROWTH)."""
    durs = [max(c / cr, 0.2) for c in sizes]
    gens = [rtf * d + overhead for d in durs]
    deliver, t = [], 0.0
    for g in gens:
        t += g
        deliver.append(t)
    cum, t_start = 0.0, deliver[-1]
    for k, d in enumerate(durs):
        cum += d
        if cum >= lead_s:  # playback starts when the lead buffer fills
            t_start = deliver[k]
            break
    worst, need = -1e9, t_start
    for k in range(len(durs)):
        worst = max(worst, deliver[k] - need)
        need += durs[k]
    return worst


def test_ramp_first_fragment_is_small_for_fast_first_audio():
    out = split_fragments("word " * 120, first_max_chars=64, growth=1.1)
    assert len(out[0]) <= 64
    assert len(out) > 3  # a long input ramps into several fragments


def test_ramp_keeps_every_fragment_within_max():
    out = split_fragments("word " * 200, first_max_chars=64, max_chars=280, growth=1.1)
    assert all(len(f) <= 280 for f in out)


def test_ramp_caps_grow_after_the_first():
    out = split_fragments("word " * 200, first_max_chars=64, growth=1.1)
    assert max(len(f) for f in out) > len(out[0])


def test_ramp_preserves_all_words():
    t = "Alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu nu."
    out = split_fragments(t, first_max_chars=32, growth=1.1)
    # Fragments are spoken separately; no word may be dropped or split mid-word.
    assert [w for frag in out for w in frag.split()] == t.split()


def test_ramp_short_input_stays_single_fragment():
    # Inputs under first_max_chars are untouched -- no needless seams.
    out = split_fragments("This is a short prompt.", first_max_chars=64, growth=1.1)
    assert out == ["This is a short prompt."]


def test_ramp_schedule_gapless_where_legacy_gaps():
    # A long run-on sentence: legacy leaves a big mid-utterance fragment that
    # arrives far too late; the ramp keeps every fragment inside the budget.
    t = ("word " * 120).strip()  # ~600 chars, one sentence
    ramp = [len(f) for f in split_fragments(t, first_max_chars=64, max_chars=280, growth=1.1)]
    legacy = [len(f) for f in split_fragments(t, first_max_chars=64)]
    assert _schedule_underrun(ramp) < 1.0  # effectively gapless
    assert _schedule_underrun(legacy) > 3.0  # legacy underruns hard


def test_ramp_joins_a_short_first_sentence_to_the_next():
    # Chatterbox garbles a fragment of a word or two ("Good evening." alone came out as
    # "Queenie"), so the quality path never sends one alone.
    text = "Good evening. Two things are done, and one is waiting for you."
    out = split_fragments(text, first_max_chars=64, growth=1.1)
    assert out == [text]


def test_ramp_short_sentences_never_stand_alone_before_a_long_one():
    text = "Hi. Okay. " + "This sentence is long enough to be spoken alone, " * 3 + "truly."
    out = split_fragments(text, first_max_chars=64, growth=1.1)
    assert out[0].startswith("Hi. Okay. This sentence")
    assert all(len(f.strip()) >= 24 for f in out)
    assert " ".join(f.strip() for f in out) == text


def test_ramp_keeps_sentences_long_enough_apart():
    text = "The downloads are finished, all of them. Two fixes are waiting for a review."
    out = split_fragments(text, first_max_chars=64, growth=1.1)
    assert [f.strip() for f in out] == [
        "The downloads are finished, all of them.",
        "Two fixes are waiting for a review.",
    ]


def test_ramp_joins_a_short_last_sentence_to_the_one_before():
    text = "Lunch was set for noon, and it is now a quarter past two. Explain?"
    out = split_fragments(text, first_max_chars=64, growth=1.1)
    assert all(len(f.strip()) >= 24 for f in out), out
    assert " ".join(f.strip() for f in out) == text


def test_ramp_keeps_a_text_that_is_short_as_a_whole():
    assert split_fragments("Ouch! Poor toe.", first_max_chars=64, growth=1.1) == ["Ouch! Poor toe."]


def test_plain_split_still_breaks_at_a_short_first_sentence():
    # Kokoro's realtime path streams itself and keeps the plain sentence split.
    assert split_fragments("Hi. This is the rest of a longer thought here.")[0] == "Hi."


def test_ramp_never_leaves_a_word_or_two_at_the_end_of_a_long_sentence():
    # A ramp cut once left "thought." alone at the end of a long sentence, and
    # Chatterbox garbled it. The tail rides with the piece before it instead.
    text = (
        "We talked about moving the planning meeting to next week so the team has "
        "time to prepare, but the room booking still needs a final and clear answer."
    )
    out = split_fragments(text, first_max_chars=64, growth=1.1)
    assert all(len(f.strip()) >= 24 for f in out), out
    assert " ".join(f.strip() for f in out) == text


def test_ramp_tail_rule_holds_for_every_length():
    # Whatever the sentence length, no fragment of a long sentence is a short tail,
    # and every fragment stays within the hard cap.
    for n in range(10, 120):
        text = " ".join(["word"] * n) + "."
        out = split_fragments(text, first_max_chars=64, max_chars=280, growth=1.1)
        assert all(len(f.strip()) >= 24 for f in out), (n, out)
        assert all(len(f) <= 280 for f in out), n
        assert " ".join(f.strip() for f in out) == text


def test_a_sound_tag_leaves_a_sound_sentinel_where_it_stood():
    # [laugh] and [evil laugh] (any case or spacing) become the "laugh" sound; the tag
    # is never spoken, and a laugh at the start or end stays.
    out = split_fragments("Ha! [laugh] That was close. [ Evil   Laugh ]")
    assert [sound_name(f) for f in out] == [None, "laugh", None, "laugh"]
    assert [f for f in out if sound_name(f) is None] == ["Ha!", "That was close."]
    assert [sound_name(f) for f in split_fragments("[LAUGH] Right.")] == ["laugh", None]


def test_other_brackets_are_read_as_text():
    assert split_fragments("He wrote [sic] twice, and [laughs] once.") == [
        "He wrote [sic] twice, and [laughs] once."
    ]


def test_a_pause_after_a_sound_is_kept_and_the_ramp_counts_only_speech():
    out = split_fragments("[laugh] -- Well.")
    assert sound_name(out[0]) == "laugh" and pause_ms(out[1]) == DASH_PAUSE_MS
    text = "One two three four five six. Seven eight nine ten eleven twelve."
    plain = split_fragments(text, first_max_chars=30, growth=1.5)
    tagged = split_fragments("[laugh] " + text, first_max_chars=30, growth=1.5)
    assert tagged[1:] == plain
