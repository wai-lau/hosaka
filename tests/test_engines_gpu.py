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
