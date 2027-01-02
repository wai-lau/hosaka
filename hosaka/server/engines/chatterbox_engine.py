import ctypes
import gc
import inspect
import re
import sys

import numpy as np
import torch
from chatterbox.models.s3tokenizer import SPEECH_VOCAB_SIZE
from chatterbox.tts import ChatterboxTTS
from scipy.signal import resample_poly

from hosaka.config import (
    CHATTERBOX_MIN_SENTENCE_CHARS,
    CHATTERBOX_S3GEN_GRAPH,
    CHATTERBOX_SHORT_TEXT_REPEAT,
    CHATTERBOX_SKIP_ALIGNMENT_SPY,
    CHATTERBOX_SLIM,
    CHATTERBOX_T3_GRAPH,
    SAMPLE_RATE,
)
from hosaka.library import VoiceLibrary
from hosaka.short_text import first_saying, repeated
from hosaka.tempo import time_stretch


def _half(v):
    return v.half() if torch.is_tensor(v) and v.is_floating_point() else v


class _NoAlignmentSpy:
    """Stands in for chatterbox's AlignmentStreamAnalyzer: takes its arguments, hooks
    nothing."""

    def __init__(self, *args, **kwargs):
        pass


# A call of the analyzer's check outside a comment: a package that reads the spy.
_CHECK_CALLED = re.compile(r"^[^#\n]*analyzer\.step\(", re.M)


def skip_alignment_spy() -> bool:
    """Stop T3's attention spy (CHATTERBOX_SKIP_ALIGNMENT_SPY in hosaka/config.py). The
    package builds an AlignmentStreamAnalyzer in every T3.inference call, whose hook on
    layer 9 is never removed, and asks every layer for its attention, which keeps them off
    the fast attention kernels. This swaps in an analyzer that hooks nothing and drops the
    request. It changes nothing, and says so, when the installed package calls the
    analyzer's check, since the spy then matters. Applies to the whole process, once."""
    import chatterbox.models.t3.t3 as t3mod
    from chatterbox.models.t3.inference import t3_hf_backend

    backend = t3_hf_backend.T3HuggingfaceBackend
    if getattr(backend.forward, "_no_attentions", False):
        return True
    if any(_CHECK_CALLED.search(inspect.getsource(m)) for m in (t3mod, t3_hf_backend)):
        print("hosaka: this chatterbox reads its alignment spy; keeping it", file=sys.stderr)
        return False
    t3mod.AlignmentStreamAnalyzer = _NoAlignmentSpy
    forward = backend.forward

    def without_attentions(self, *args, **kwargs):
        kwargs["output_attentions"] = False  # nothing reads them
        return forward(self, *args, **kwargs)

    without_attentions._no_attentions = True
    backend.forward = without_attentions
    return True


def _keep_speech_tokens_in_vocab(model) -> None:
    """Hand S3Gen only the speech tokens its embedding has. T3 samples from 8194 ids, and
    chatterbox's drop_invalid_tokens cuts only at the start and stop tokens, so any other
    id past the 6561 speech tokens reached S3Gen's embedding, whose out-of-range gather is
    a device-side assert that kills the process's CUDA context (seen 2027-01-02 on
    "Good evening." at temperature 0.8; the server then respawns and drops every stream).
    An empty result fails that one fragment instead."""
    inference = model.s3gen.inference

    def in_vocab(*args, speech_tokens, **kw):
        speech_tokens = speech_tokens[speech_tokens < SPEECH_VOCAB_SIZE]
        if speech_tokens.numel() == 0:
            raise RuntimeError("Chatterbox made no speech tokens for this fragment")
        return inference(*args, speech_tokens=speech_tokens, **kw)

    model.s3gen.inference = in_vocab


def _give_back_heap() -> None:
    """Hand freed heap pages back to the system. glibc keeps them after a release: of the
    1.1 GB a release frees, 0.78 GB stayed with the server (measured 2027-01-02), memory
    that Qwen or a game on Windows then lacks."""
    try:
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except (OSError, AttributeError):
        pass  # not glibc: nothing to hand back this way


class ChatterboxEngine:
    """Original Chatterbox cloning + tuning, run as a NON-realtime QUALITY mode.

    On the RTX 5070 Ti this model runs at RTF ~1.0, so per-chunk streaming
    underruns and stutters. Instead we generate each fragment in full, then
    hand the whole waveform to the caller in one piece. The server's
    fragment loop overlaps a fragment's generation with the previous
    fragment's playback, so audio stays smooth at the cost of ~1-2s before
    the first fragment is heard. Keeps the full knob set
    (exaggeration / cfg_weight / temperature).

    slim (CHATTERBOX_SLIM): the model loads on the CPU, each reference clip's
    conditionals are made there once per voice and kept, and only what speaking needs
    goes to the card: T3 and S3Gen's flow in fp16, the vocoder in fp32 (its STFT needs
    fp32), and the torch cache is emptied after each fragment. Measured 2026-12-29 with
    RVC: 3.1 GB of the 5070 Ti against 5.4 GB, voice-encoder likeness 0.99 for both; the
    fp16 flow moved the sound by 0.06 dB of log-mel on the same tokens. Not slim: the
    whole model in fp32 on the card, and the clip re-read on every request.
    """

    def __init__(self, library: VoiceLibrary, device: str = "cuda", slim: bool = CHATTERBOX_SLIM):
        self.library = library
        self.device = device
        self.slim = slim
        self._conds = {}  # slim: (voice, clip path, mtime) -> Conditionals on the card
        spy_skipped = CHATTERBOX_SKIP_ALIGNMENT_SPY and skip_alignment_spy()
        if slim:
            self.model = ChatterboxTTS.from_pretrained(device="cpu")
            self._move_to_card(torch.device(device))
        else:
            self.model = ChatterboxTTS.from_pretrained(device=device)
        _keep_speech_tokens_in_vocab(self.model)
        # The graph loop replaces the package's T3 loop whole, spy included, so it goes in
        # only where the spy is known to be unread (see skip_alignment_spy).
        self._t3_graph = None
        if CHATTERBOX_T3_GRAPH and spy_skipped:
            from hosaka.server.engines import t3_graph

            self._t3_graph = t3_graph.install(self.model.t3)
        self._s3gen_graph = None
        if CHATTERBOX_S3GEN_GRAPH:
            from hosaka.server.engines import s3gen_graph

            self._s3gen_graph = s3gen_graph.install(self.model.s3gen)
        self.sr = int(self.model.sr)

    def _move_to_card(self, dev) -> None:
        m = self.model
        self._builtin = m.conds  # the model's own voice (conds.pt), still on the CPU
        # S3Gen finds its device through the speech tokenizer, which stays on the CPU, so
        # this one instance answers with the card instead.
        cls = type(m.s3gen)
        m.s3gen.__class__ = type(cls.__name__, (cls,), {"device": property(lambda _s: dev)})
        m.t3.to(device=dev, dtype=torch.float16)
        m.s3gen.flow.to(device=dev, dtype=torch.float16)
        m.s3gen.mel2wav.to(dev)
        flow_inference = m.s3gen.flow.inference

        def inference(*args, **kw):
            # the reference's mel and x-vector come in fp32; the vocoder wants fp32 back
            kw = {k: _half(v) for k, v in kw.items()}
            mels, rest = flow_inference(*args, **kw)
            return mels.float(), rest

        m.s3gen.flow.inference = inference
        m.s3gen.trim_fade = m.s3gen.trim_fade.to(dev)
        m.device = dev
        to_t3 = m.t3.prepare_conditioning

        def prepare_conditioning(t3_cond):
            # generate() rebuilds the conditionals in fp32 whenever the intensity differs
            t3_cond.to(device=dev, dtype=torch.float16)
            return to_t3(t3_cond)

        m.t3.prepare_conditioning = prepare_conditioning

    def _conds_for(self, voice):
        """The voice's conditionals on the card, made from its clip once (on the CPU)."""
        ref = self.library.path_for(voice) if voice else None
        key = (voice, str(ref), ref.stat().st_mtime_ns if ref is not None else 0)
        cached = self._conds.get(key)
        if cached is not None:
            return cached
        m, dev = self.model, self.model.device
        if ref is None:
            conds = self._builtin
        else:
            m.device = torch.device("cpu")  # prepare_conditionals places its tensors here
            try:
                m.prepare_conditionals(str(ref))
            finally:
                m.device = dev
            conds = m.conds
        conds.t3.to(device=dev, dtype=torch.float16)
        conds.gen = {k: v.to(dev) if torch.is_tensor(v) else v for k, v in conds.gen.items()}
        self._conds[key] = conds
        return conds

    def release(self) -> None:
        """Free the model's GPU memory: GPU mode leaving homo drops Charlie in the
        running server (hosaka/server/charlie_switch.py). Measured live 2026-12-26: the
        whole drop takes about 1 s and the 5070 Ti gets all but about 0.4 GB back, the
        server's CUDA context there, which stays until the server restarts."""
        self.model = None
        self._t3_graph = None  # its static cache and graph pool go with the model
        self._s3gen_graph = None
        self._conds = {}
        self._builtin = None
        gc.collect()
        with torch.cuda.device(self.device):
            torch.cuda.empty_cache()
        _give_back_heap()

    def warmup(self) -> None:
        """Everything a first request would otherwise pay for: the graphs and each library
        voice's conditionals (about 1 s of CPU work a voice)."""
        for _ in self.stream("warm up.", "", {}):
            pass
        for entry in self.library.list():
            try:
                self._conds_for(entry.id)
            except Exception as exc:  # a bad clip fails its own requests, not the load
                print(f"hosaka: could not prepare voice {entry.id}: {exc}", file=sys.stderr)
        if self._s3gen_graph is not None:
            est = self.model.s3gen.flow.decoder.estimator
            self._s3gen_graph.warm(next(est.parameters()))

    def stream(self, text, voice, params):
        if self.model is None:
            raise RuntimeError("Charlie was unloaded: it loads only in GPU mode homo")
        kw = dict(
            exaggeration=float(params.get("exaggeration", 0.5)),
            cfg_weight=float(params.get("cfg_weight", 0.4)),
            temperature=float(params.get("temperature", 0.8)),
        )
        if self.slim:
            self.model.conds = self._conds_for(voice)  # no clip: the model's own voice
        else:
            ref = self.library.path_for(voice)
            if ref is not None:
                kw["audio_prompt_path"] = str(ref)
        said, times = (
            repeated(text, CHATTERBOX_MIN_SENTENCE_CHARS)
            if CHATTERBOX_SHORT_TEXT_REPEAT
            else (text, 1)
        )
        arr = self._generate(said, kw)
        if times > 1:
            # A single short sentence, said `times` over: keep the first saying, or say it
            # alone when no pause shows where that saying ends.
            first = first_saying(arr, times, SAMPLE_RATE)
            arr = first if first is not None else self._generate(text, kw)
        speed = float(params.get("speed", 1.0))
        if abs(speed - 1.0) > 1e-3:
            # Chatterbox has no speed knob: the fragment is stretched after, as the RVC
            # sidecar does for Charlie (whose source never gets a speed, so no double).
            arr = time_stretch(arr, speed)
        yield np.ascontiguousarray(arr)

    def _generate(self, text, kw) -> np.ndarray:
        with torch.inference_mode():
            wav = self.model.generate(text, **kw)
        arr = wav.detach().float().cpu().numpy().astype(np.float32).reshape(-1)
        if self.slim:
            # Hand the fragment's working memory back between lines (about 0.5 GB): the
            # card is shared with other work while Charlie is idle.
            del wav
            with torch.cuda.device(self.device):
                torch.cuda.empty_cache()
        if self.sr != SAMPLE_RATE:
            arr = resample_poly(arr, SAMPLE_RATE, self.sr).astype(np.float32)
        return arr
