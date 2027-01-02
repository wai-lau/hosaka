from pathlib import Path

import numpy as np
import pytest

from hosaka.server.engines.base import EngineRegistry


class FakeEngine:
    def __init__(self, tag):
        self.tag = tag
        self.warmed = False

    def stream(self, text, voice, params):
        yield np.zeros(8, dtype=np.float32)

    def warmup(self):
        self.warmed = True


def test_registry_routes_by_backend():
    reg = EngineRegistry(kokoro=FakeEngine("k"), chatterbox=FakeEngine("c"))
    assert reg.get("kokoro").tag == "k"
    assert reg.get("chatterbox").tag == "c"


def test_registry_unknown_backend_raises():
    reg = EngineRegistry(kokoro=FakeEngine("k"), chatterbox=FakeEngine("c"))
    with pytest.raises(KeyError):
        reg.get("bogus")


def test_warmup_all_warms_both():
    k, c = FakeEngine("k"), FakeEngine("c")
    EngineRegistry(kokoro=k, chatterbox=c).warmup_all()
    assert k.warmed and c.warmed


@pytest.mark.gpu
def test_kokoro_streams_audio():
    from hosaka.server.engines.kokoro_engine import KokoroEngine

    eng = KokoroEngine()
    eng.warmup()
    chunks = list(eng.stream("Hello there.", "af_heart", {"speed": 1.0}))
    assert chunks, "no audio produced"
    assert chunks[0].dtype == np.float32
    assert chunks[0].ndim == 1


@pytest.mark.gpu
def test_kokoro_speaks_british_emma():
    from hosaka.server.engines.kokoro_engine import KokoroEngine

    eng = KokoroEngine()
    chunks = list(eng.stream("Good evening. The kettle is on.", "emma", {"speed": 1.5}))
    assert chunks and chunks[0].dtype == np.float32
    assert eng._pipes["b"].model is eng._pipes["a"].model  # one model for both languages


@pytest.mark.gpu
@pytest.mark.parametrize("slim", [True, False])
def test_chatterbox_clones_from_seed(tmp_path, slim):
    import soundfile as sf

    from hosaka.config import SAMPLE_RATE
    from hosaka.library import VoiceLibrary
    from hosaka.server.engines.chatterbox_engine import ChatterboxEngine
    from hosaka.server.engines.kokoro_engine import KokoroEngine

    seed = np.concatenate(
        list(
            KokoroEngine().stream(
                "This is a seed clip for cloning, spoken clearly.", "af_heart", {"speed": 1.0}
            )
        )
    )
    seed_path = tmp_path / "seed.wav"
    sf.write(seed_path, seed, SAMPLE_RATE)

    lib = VoiceLibrary(tmp_path / "voices")
    lib.add("seed1", seed_path, source="kokoro")

    eng = ChatterboxEngine(lib, slim=slim)
    knobs = {"exaggeration": 0.5, "cfg_weight": 0.4, "temperature": 0.8}
    chunks = list(eng.stream("Now cloned.", "seed1", knobs))
    assert chunks and chunks[0].dtype == np.float32
    if slim:
        import torch

        m = eng.model
        assert next(m.t3.parameters()).dtype == torch.float16
        assert next(m.t3.parameters()).is_cuda and next(m.s3gen.flow.parameters()).is_cuda
        assert next(m.s3gen.flow.parameters()).dtype == torch.float16
        # the parts that only read the clip never reach the card
        assert not next(m.s3gen.tokenizer.parameters()).is_cuda
        assert not next(m.ve.parameters()).is_cuda
        list(eng.stream("Once more.", "seed1", {**knobs, "exaggeration": 0.85}))
        assert len(eng._conds) == 1, "the clip was read again"


@pytest.mark.gpu
def test_chatterbox_adds_no_hook_per_line(tmp_path):
    # chatterbox-streaming hooked T3's layer 9 once more on every line and never let go,
    # so each line made the next slower until a restart; the spy is skipped
    # (CHATTERBOX_SKIP_ALIGNMENT_SPY).
    from hosaka.library import VoiceLibrary
    from hosaka.server.engines.chatterbox_engine import ChatterboxEngine

    eng = ChatterboxEngine(VoiceLibrary(tmp_path / "voices"), slim=True)
    attn = eng.model.t3.tfmr.layers[9].self_attn
    for text in ("One line.", "Two lines.", "Three lines."):
        assert list(eng.stream(text, "", {}))
    assert not attn._forward_hooks
    assert "forward" not in vars(attn), "the layer's forward was wrapped"


@pytest.mark.gpu
def test_the_spy_stays_when_the_package_reads_it():
    # A chatterbox that calls the analyzer's check needs the spy: the skip keeps it then.
    from hosaka.server.engines.chatterbox_engine import _CHECK_CALLED

    assert _CHECK_CALLED.search("        logits = self.alignment_stream_analyzer.step(logits)")
    assert not _CHECK_CALLED.search("        # logits = self.alignment_stream_analyzer.step(x)")


@pytest.mark.gpu
def test_s3gen_never_sees_a_token_past_its_vocabulary(tmp_path):
    # T3 can sample an id past S3Gen's 6561 speech tokens; S3Gen's embedding then made a
    # device-side assert that killed the CUDA context. Such ids are dropped first.
    import torch

    from hosaka.library import VoiceLibrary
    from hosaka.server.engines.chatterbox_engine import ChatterboxEngine

    eng = ChatterboxEngine(VoiceLibrary(tmp_path / "voices"), slim=True)
    m = eng.model
    conds = eng._conds_for("")
    tokens = torch.tensor([100, 200, 7000, 300, 8000, 400] * 10, device=m.device)
    wav, _ = m.s3gen.inference(speech_tokens=tokens, ref_dict=conds.gen)
    torch.cuda.synchronize()
    assert wav.numel() > 0
    with pytest.raises(RuntimeError, match="no speech tokens"):
        m.s3gen.inference(speech_tokens=tokens[tokens >= 6561], ref_dict=conds.gen)


@pytest.mark.gpu
def test_repeat_penalty_mask_matches_hf():
    # The graph loop keeps the ids seen so far as a mask; HF's processor gathers and
    # scatters over the ids themselves (with repeats). Both must give the same logits.
    import torch
    from transformers.generation.logits_process import RepetitionPenaltyLogitsProcessor

    from hosaka.server.engines.t3_graph import penalize_repeats

    torch.manual_seed(0)
    logits = torch.randn(1, 8194)
    ids = torch.randint(0, 8194, (1, 300))
    seen = torch.zeros(1, 8194, dtype=torch.bool).scatter_(1, ids, True)
    want = RepetitionPenaltyLogitsProcessor(penalty=2.0)(ids, logits.clone())
    assert torch.equal(penalize_repeats(logits, seen, 2.0), want)


@pytest.mark.gpu
def test_t3_graph_speaks_and_falls_back(tmp_path):
    # T3 runs as a replayed CUDA graph (CHATTERBOX_T3_GRAPH); a prompt too long for its
    # static cache goes to the package's own loop instead.
    from hosaka.library import VoiceLibrary
    from hosaka.server.engines.chatterbox_engine import ChatterboxEngine

    eng = ChatterboxEngine(VoiceLibrary(tmp_path / "voices"), slim=True)
    g = eng._t3_graph
    assert g is not None and eng.model.t3.inference == g.inference
    audio = np.concatenate(list(eng.stream("The graph speaks this line.", "", {})))
    assert g.graph is not None and len(audio) > 24000 * 0.8
    calls = []
    original = g.original
    g.original = lambda **kw: calls.append(kw) or original(**kw)
    assert list(eng.stream("Still fine.", "", {}))
    assert not calls
    g.max_len = 64  # no prompt fits now
    assert list(eng.stream("Too long for the cache now.", "", {}))
    assert len(calls) == 1


@pytest.mark.gpu
def test_a_single_short_sentence_is_said_twice_and_cut(tmp_path, monkeypatch):
    # Alone, "Good evening." comes out garbled; the engine says it twice and keeps the
    # first saying, or says it alone when no pause marks the cut.
    from hosaka.library import VoiceLibrary
    from hosaka.server.engines import chatterbox_engine
    from hosaka.server.engines.chatterbox_engine import ChatterboxEngine

    eng = ChatterboxEngine(VoiceLibrary(tmp_path / "voices"), slim=True)
    said = []
    generate = eng.model.generate
    eng.model.generate = lambda text, **kw: said.append(text) or generate(text, **kw)
    both = np.concatenate(list(eng.stream("Good evening.", "", {})))
    assert said[0] == "Good evening. Good evening."
    monkeypatch.setattr(chatterbox_engine, "first_saying", lambda *a: None)
    said.clear()
    assert list(eng.stream("Good evening.", "", {}))
    assert said == ["Good evening. Good evening.", "Good evening."]
    said.clear()
    assert list(eng.stream("Ouch! Poor toe.", "", {})) and said == ["Ouch! Poor toe."]
    assert len(both) > 0


@pytest.mark.gpu
def test_s3gen_graph_matches_the_plain_estimator(tmp_path):
    # S3Gen's estimator runs as a CUDA graph per length bucket, its input padded with
    # masked zeros: the real frames come out as the plain forward gives them (to fp16
    # rounding), and two lengths in one bucket share one graph.
    import torch

    from hosaka.library import VoiceLibrary
    from hosaka.server.engines.chatterbox_engine import ChatterboxEngine

    eng = ChatterboxEngine(VoiceLibrary(tmp_path / "voices"), slim=True)
    g = eng._s3gen_graph
    est = eng.model.s3gen.flow.decoder.estimator
    assert g is not None and est.forward is g
    dt, dev = next(est.parameters()).dtype, eng.model.device
    torch.manual_seed(0)
    for n in (310, 300):  # one bucket of 128 frames: 384; the longer first leaves stale frames
        x, mu, cond = (torch.randn(2, 80, n, dtype=dt, device=dev) for _ in range(3))
        mask = torch.ones(2, 1, n, dtype=dt, device=dev)
        t = torch.rand(2, dtype=dt, device=dev)
        spks = torch.randn(2, 80, dtype=dt, device=dev)
        with torch.inference_mode():
            want = g.forward(x, mask, mu, t, spks, cond)
            got = g(x, mask, mu, t, spks, cond)
        assert got.shape == want.shape
        assert (got - want).abs().mean() < 0.01 * want.abs().mean()
    assert list(g.graphs) == [384]
    assert list(eng.stream("The flow runs as a graph now.", "", {}))


@pytest.mark.gpu
def test_a_speed_stretches_each_fragment(tmp_path):
    # Chatterbox has no speed knob: a sent or saved speed (Clank's 1.2) stretches the
    # fragment after it is made. No speed leaves it as made (Charlie's source).
    from hosaka.config import SAMPLE_RATE
    from hosaka.library import VoiceLibrary
    from hosaka.server.engines.chatterbox_engine import ChatterboxEngine

    eng = ChatterboxEngine(VoiceLibrary(tmp_path / "voices"), slim=True)
    t = np.arange(SAMPLE_RATE) / SAMPLE_RATE
    eng._generate = lambda text, kw: (0.3 * np.sin(2 * np.pi * 220 * t)).astype(np.float32)
    plain = np.concatenate(list(eng.stream("Hello there, my friend.", "", {})))
    fast = np.concatenate(list(eng.stream("Hello there, my friend.", "", {"speed": 1.2})))
    assert len(plain) == SAMPLE_RATE
    assert abs(len(fast) - SAMPLE_RATE / 1.2) < 0.02 * SAMPLE_RATE


@pytest.mark.gpu
def test_release_hands_the_memory_back(tmp_path):
    # Dropping Charlie freed his tensors, but glibc kept most of the pages: the server
    # stayed 0.8 GB bigger than it needed to while Qwen or a game had the card.
    from hosaka.library import VoiceLibrary
    from hosaka.server.engines.chatterbox_engine import ChatterboxEngine

    def rss_mib():
        for line in open("/proc/self/status"):
            if line.startswith("VmRSS"):
                return int(line.split()[1]) // 1024

    eng = ChatterboxEngine(VoiceLibrary(tmp_path / "voices"), slim=True)
    assert list(eng.stream("Hello there, my friend.", "", {}))
    before = rss_mib()
    eng.release()
    print(f"released {before - rss_mib()} MiB")
    assert before - rss_mib() > 460  # 567 with the trim, 346 without (2027-01-02)


@pytest.mark.gpu
def test_warmup_leaves_nothing_for_the_first_request(tmp_path):
    # The first request after a load once paid ~2 s: its voice's conditionals and the
    # S3Gen graph for its length. Warm-up now makes both, for every library voice and
    # every bucket up to WARM_FRAMES.
    from hosaka.library import VoiceLibrary
    from hosaka.server.engines import s3gen_graph
    from hosaka.server.engines.chatterbox_engine import ChatterboxEngine

    seed = Path(__file__).resolve().parents[1] / "hosaka" / "sample_voices" / "sample_us.wav"
    lib = VoiceLibrary(tmp_path / "voices")
    lib.add("seed1", seed, source="recording")
    eng = ChatterboxEngine(lib, slim=True)
    eng.warmup()
    assert [k[0] for k in eng._conds if k[0]] == ["seed1"]
    want = range(s3gen_graph.BUCKET, s3gen_graph.WARM_FRAMES + 1, s3gen_graph.BUCKET)
    assert set(want) <= set(eng._s3gen_graph.graphs)
