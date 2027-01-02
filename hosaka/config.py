from pathlib import Path

SAMPLE_RATE = 24000  # Hz, mono, float32 LE everywhere
SERVER_HOST = "127.0.0.1"
SERVER_PORT = 8123
SERVER_URL = f"http://{SERVER_HOST}:{SERVER_PORT}"
# systemd --user unit that owns the server (and port) when installed. The REPL
# defers to it instead of spawning a competing process on the same port.
SERVER_UNIT = "hosaka-server.service"

DEFAULT_BACKEND = "piper"
DEFAULT_VOICE = "glados"

# Voice Kokoro warms up on -- a real Kokoro preset, independent of the REPL's
# DEFAULT_VOICE (which may point at another backend, e.g. piper/glados).
KOKORO_WARMUP_VOICE = "nicole"  # display id; resolved via KOKORO_ALIASES

# User-facing Kokoro voice name -> real embedding id (KPipeline needs the real id;
# the offered name is the alias). The id's first letter is its language: a = American,
# b = British; KokoroEngine gives each language its own pronunciation over one model.
KOKORO_ALIASES = {"nicole": "af_nicole", "emma": "bf_emma"}

# Max requests admitted at once (the one running on the GPU + those waiting in
# line). The GPU still serves strictly one at a time; this only bounds how deep
# the wait queue can grow before new requests are turned away with 503, so a
# backlog can't pile up unbounded memory / unbounded wait. Kokoro drains fast
# (RTF ~0.04) so a modest depth feels concurrent; Chatterbox (RTF ~1.0) does
# not, so a deep queue there just means long waits.
MAX_QUEUE = 16

# Per-generation watchdog. If a single generation makes no progress (yields no
# PCM chunk) for this many seconds, its GPU worker thread is presumed wedged --
# a hung GPU call cannot be cancelled, so the stuck thread holds the single GPU
# slot forever and every later request hangs behind it (the wedge seen under
# sustained A/B load). A Python thread can't be killed, so the only clean
# recovery is to exit and let systemd respawn. Set this generously above the
# slowest real fragment synth; a true wedge is unbounded so the exact value only
# bounds how long the silent hang lasts before recovery.
GEN_TIMEOUT_S = 120.0

# Playback gain applied client-side before pacat, clipped to [-1, 1].
# Default 1.0 (off): WSLg's RDP audio bridge distorts HOT signals (adds static)
# because amplifying here happens BEFORE the lossy RDP hop. For more loudness on
# WSLg, raise volume on the Windows side (post-decode) instead. :vol still tunes
# this for non-RDP / native-Linux audio where pre-gain is clean.
OUTPUT_GAIN = 1.0

# pacat buffer depth (native-Linux path only; WSLg uses the Windows player).
PLAYBACK_LATENCY_MSEC = 800

# Silence prepended to each Windows-played clip so the output device finishing
# its wake-from-idle clips silence instead of the first phonemes.
PLAYBACK_LEAD_SILENCE_MS = 200

# Lead buffer for the streaming (ffplay) player: bytes are withheld until this
# much audio is buffered, then released, giving the player a cushion to ride
# over per-fragment synth jitter at Chatterbox's RTF ~1.
PIPELINE_LEAD_MS = 1500

# Chatterbox fragment ramp (quality path only). The model delivers each
# fragment whole and runs at measured RTF ~0.8 (faster than realtime), so to
# get fast first-audio without a mid-utterance gap the fragment cap RAMPS:
# fragment k is capped at min(CHATTERBOX_MAX_CHARS, ceil(FIRST * GROWTH**k)).
# A small first fragment -> ~3-4s to first sound (vs the full ~10s gen of one
# long fragment); GROWTH 1.1 keeps each later fragment inside the gapless
# budget at RTF ~0.8 (see chunking.split_fragments / ARCHITECTURE.md). Raise
# FIRST for fewer seams + slower start, lower GROWTH for more gap safety under
# GPU jitter. Set FRAGMENT_GROWTH = None to disable the ramp.
FIRST_FRAGMENT_MAX_CHARS = 64
FRAGMENT_GROWTH = 1.1
CHATTERBOX_MAX_CHARS = 280  # hard per-fragment cap (token-limit safety)
# No Chatterbox fragment is shorter than this: a short sentence rides with its neighbour,
# and a long sentence's short tail stays with the piece before it. Alone, a fragment of a
# word or two comes out garbled: "Good evening." as its own fragment was mangled in 4 of 4
# takes (speech recognition heard "Queenie", "What meaning"), and so was a one-word tail
# the ramp cut off a long sentence, while the same words inside a longer fragment were
# clear (2027-01-02).
CHATTERBOX_MIN_SENTENCE_CHARS = 24
# A whole text that is one sentence shorter than that is said a few times over and cut
# after the first saying (hosaka/short_text.py): alone, Clank garbled "Good evening." and
# "Okay." in 3 of 3 takes each; so cut, the recognizer heard 13 of 15 takes of five such
# texts right against 5 of 15, and Charlie's 15 of 15 against 13 (2027-01-02). False: said
# as is.
CHATTERBOX_SHORT_TEXT_REPEAT = True

# Charlie's Chatterbox, made smaller (owner choice, 2026-12-29, after an A/B by ear): T3 in
# fp16, and each reference clip read once on the CPU, so the speech tokenizer and the
# speaker and voice encoders never reach the card. Same sound and knobs, 5.4 GB of the
# 5070 Ti down to about 3.1 GB (with RVC). False loads the whole fp32 model on the card as
# before; it stays one setting away until the small one has run well for some days.
CHATTERBOX_SLIM = True

# chatterbox-streaming builds an attention spy in every T3 call: a hook on layer 9 that
# copies its attention to the CPU at each step, and a request for every layer's attention,
# which forces slow attention in all 30 layers. Nothing reads what it gathers (its check is
# commented out in that package), and the hooks are never removed, so each line spoken made
# the next one slower until a restart. Skipped, T3 makes about 28 speech tokens a second
# instead of 21 and a line takes 0.8 of its old time (measured 2027-01-02, same seeds:
# voice likeness 0.998 to the old build's takes, closer than the old build to itself with
# other seeds). False keeps the spy, as before.
CHATTERBOX_SKIP_ALIGNMENT_SPY = True

# T3 makes Chatterbox's speech tokens one at a time, each step a Python pass over HF Llama
# that launches hundreds of small kernels: the processor, not the card, set the pace (21 to
# 28 tokens a second; speech needs 25 per second of audio). With the step captured once as
# a CUDA graph and replayed (hosaka/server/engines/t3_graph.py), T3 makes about 160 a
# second and a line takes a quarter of its old time: Clank's Chatterbox RTF 1.38 to 0.32,
# Charlie's source 1.20 to 0.28 (measured 2027-01-02, same seeds: voice likeness 0.996 and
# 0.993 to the old build's takes, pitch and the recognizer's words within take-to-take
# spread). About 0.4 GB more of the 5070 Ti. False runs the package's own loop again.
CHATTERBOX_T3_GRAPH = True

# S3Gen's flow runs its estimator ten times a fragment, as launch-bound as T3 was: 0.56 s a
# fragment whatever its length. As CUDA graphs per length bucket
# (hosaka/server/engines/s3gen_graph.py) the ten steps take about 0.2 s: Chatterbox RTF
# 0.35 to 0.22 for Clank, 0.27 to 0.20 for Charlie's source (measured 2027-01-02, same
# seeds: likeness 0.998 and 0.992, the same tokens, the recognizer's words the same). About
# 0.1 GB more of the 5070 Ti. False runs the estimator plain.
CHATTERBOX_S3GEN_GRAPH = True

# A dash (-- , --- , em/en dash) is a deliberate pause, not a word hyphen. The
# chunker splits the text there into separate spoken fragments and the server
# injects this much real silence between them (scaled up for longer dash runs:
# --- is 2x, ----+ is 3x). Tune the beat here.
DASH_PAUSE_MS = 300

# REPL knobs are entered on a uniform 0-100 scale. 50 is the DEFAULT (neutral)
# value for each knob, 0 and 100 the extremes -- so the map is piecewise linear,
# anchored at the default rather than the range midpoint. (min, default, max);
# keep ranges in sync with schemas.clamp_params.
KNOB_RANGES = {
    "exaggeration": (0.0, 0.5, 2.0),
    "cfg_weight": (0.0, 0.4, 1.0),
    "temperature": (0.1, 0.8, 2.0),
    "speed": (0.5, 1.0, 2.0),
    "gain": (0.0, 1.0, 5.0),
}


def pct_to_native(name: str, pct: float) -> float:
    """Map a 0-100 knob value onto its native range; 50 -> the default."""
    lo, mid, hi = KNOB_RANGES[name]
    pct = max(0.0, min(100.0, pct))
    if pct <= 50.0:
        return lo + (pct / 50.0) * (mid - lo)
    return mid + ((pct - 50.0) / 50.0) * (hi - mid)


def native_to_pct(name: str, value: float) -> float:
    """Inverse of pct_to_native, for showing values on the 0-100 scale."""
    lo, mid, hi = KNOB_RANGES[name]
    if value <= mid:
        return 0.0 if mid == lo else (value - lo) / (mid - lo) * 50.0
    return 100.0 if hi == mid else 50.0 + (value - mid) / (hi - mid) * 50.0


LLM_MODEL = "gpt-oss:20b"  # stopped on server start to free VRAM

DATA_DIR = Path.home() / ".local" / "share" / "hosaka"  # untracked personal data
VOICE_DIR = DATA_DIR / "voices"
MANIFEST_PATH = VOICE_DIR / "manifest.json"

# A voice's own sounds, played where its text has a sound tag ("Ha! [laugh]"). They are
# personal recordings, untracked: SOUNDS_DIR/<folder>/<sound>.wav, any format ffmpeg
# reads. A voice with no folder here, or no file for the sound, leaves the tag out.
SOUNDS_DIR = DATA_DIR / "sounds"
VOICE_SOUNDS = {"clank_cb": "clank"}
# The tags and the sound each plays. Only these brackets are tags (any case or spacing);
# any other bracket is read as text.
SOUND_TAGS = {"laugh": "laugh", "evil laugh": "laugh"}
# A sound's voiced loudness (rms): the balance the Montreal episode used, 0.8 of Clank's
# speech, whose voiced rms was 0.09 to 0.13 over five lines (2027-01-02).
SOUND_LEVEL = 0.09

# Source-PCM cache (RvcEngine): the Chatterbox source-gen is ~89% of a Charlie
# request, so caching it by (source, fragment text, backend, cb knobs) makes live
# :speed / RVC-knob re-tunes -- which don't change the source -- instant instead
# of a full re-gen, and editing one sentence replays the unchanged fragments.
# Two-tier (hosaka/cache.py SourceCache): a small in-RAM LRU hot tier backed by
# durable on-disk blobs under SOURCE_CACHE_DIR, so it survives restarts. ~384 KB
# per audio-second, so 3 GB on disk is ~2 hours of cached source; the RAM tier
# stays small so the process doesn't balloon. Bump SOURCE_CACHE_VERSION when
# source-gen logic or the Chatterbox/voice weights change, to invalidate cleanly.
SOURCE_CACHE_DIR = DATA_DIR / "cache" / "source"  # untracked
SOURCE_CACHE_RAM_BYTES = 512 * 1024 * 1024  # hot tier, in process memory
SOURCE_CACHE_DISK_BYTES = 3 * 1024 * 1024 * 1024  # 3 GB durable on disk
# The slim and fp32 Chatterbox builds keep apart caches, so neither serves the other's
# audio and switching back finds its own entries again.
SOURCE_CACHE_VERSION = "1-slim" if CHATTERBOX_SLIM else "1"
# Custom-pronunciation map ({word: respelling}); applied to input before
# chunking on every path into the engines. See hosaka/lexicon.py.
LEXICON_PATH = DATA_DIR / "lexicon.json"

# Piper neural character voices (e.g. GLaDOS). Run CPU-only in an isolated venv
# (.venv-piper) as an out-of-process sidecar; the server venv never imports
# piper. Model weights live untracked under the data dir -- fetch them with
# scripts/fetch_glados_model.sh. Adding a character = drop a model + one entry
# here (id -> onnx path + blurb), no code change.
_REPO_ROOT = Path(__file__).resolve().parents[1]
PIPER_PYTHON = _REPO_ROOT / ".venv-piper" / "bin" / "python"
PIPER_SIDECAR = _REPO_ROOT / "hosaka" / "server" / "engines" / "piper_sidecar.py"
PIPER_DIR = DATA_DIR / "piper"
PIPER_VOICES = {
    "glados": {
        "model": PIPER_DIR / "glados" / "glados_piper_medium.onnx",
        "description": "GLaDOS (Portal), DavesArmoury",
    },
}

# RVC character voices (e.g. Charlie Morningstar). Run GPU in an isolated venv
# (.venv-rvc) as an out-of-process sidecar; the server venv never imports
# rvc-python. RVC converts timbre, so each voice declares the character's
# gender + accent -- the neutral Kokoro SOURCE preset must match (see
# resolve_source). Model weights live untracked under the data dir -- fetch
# them with scripts/fetch_rvc_model.sh. Adding a character = drop a model + one
# RVC_VOICES entry, no code change.
RVC_PYTHON = _REPO_ROOT / ".venv-rvc" / "bin" / "python"
RVC_SIDECAR = _REPO_ROOT / "hosaka" / "server" / "engines" / "rvc_sidecar.py"
RVC_DIR = DATA_DIR / "rvc"
RVC_HUBERT = RVC_DIR / "hubert_base.pt"  # ContentVec/HuBERT feature encoder
RVC_RMVPE = RVC_DIR / "rmvpe.pt"  # F0 (pitch) estimator

# Per-engine GPU placement on the two-card home box. Values are NVIDIA UUIDs
# ("GPU-..."), never indexes: torch numbers cards fastest-first while nvidia-smi
# uses PCI order, so the same index means different cards. List them with
# `nvidia-smi -L`. None = torch's default "cuda" card. A UUID the box doesn't
# have falls back to the default card with a warning (see hosaka/gpu.py).
# Chatterbox (89% of Charlie's time, autoregressive) stays on the fast card;
# Kokoro (82M) fits the small one (~0.9 GB freed). RVC stays with Chatterbox:
# Charlie is kept whole on the fast card (owner call, 2026-11-09).
GPU_5070TI = "GPU-3772ace9-158c-1130-cc88-f09cacf35b27"  # sm_120, 16 GB
GPU_1660 = "GPU-58cfdb6c-f7da-5d61-c081-73c6f81984cd"  # sm_75, 6 GB
ENGINE_GPU = {"chatterbox": GPU_5070TI, "kokoro": GPU_1660, "rvc": GPU_5070TI}

# Charlie stays loaded in homo but never pushes another program (a game) off the 5070 Ti
# (hosaka/gpu_room.py): it loads only with CHARLIE_ROOM_MIB free there and steps aside when
# less than CHARLIE_YIELD_MIB is left beside it. Measured 2026-12-29 on the slim build:
# Charlie holds about 2.5 GB idle and 2.8 GB at its peak while speaking, so loading at
# 4096 MiB free still leaves the other program about 1.3 GB to grow. The Windows driver
# never shows the card full: once a program asks for more than is free it moves memory out
# to the system RAM (that is the push) and the reading stays at 290 to 810 MiB (measured
# 2026-12-29, filling the card with a test program). So Charlie steps aside under 1024,
# above that floor. That frees about 2.5 GB and leaves about 3.5 GB free: under 4096, so
# Charlie does not bounce straight back.
CHARLIE_ROOM_MIB = 4096
CHARLIE_YIELD_MIB = 1024

# Kokoro voice ids encode (accent, gender) by prefix: a/b = American/British,
# f/m = female/male. A character's source must be the right gender + accent, but
# WHICH voice -- its energy/timbre -- is the character's match (see
# resolve_source). Kokoro English is American or British only; a tuple absent
# here has no matching base (hard stop, not a "download more presets" case).
_SOURCE_PREFIX = {
    ("female", "american"): "af_",
    ("male", "american"): "am_",
    ("female", "british"): "bf_",
    ("male", "british"): "bm_",
}

# Conversion knobs. index_rate low + protect high cut the phonemes RVC
# hallucinates in the source's silent gaps; the rest is muted by the silence
# gate (see rvc_sidecar).
RVC_KNOBS = {
    "index_rate": 0.3,
    "f0_method": "rmvpe",
    "protect": 0.5,
    "rms_mix_rate": 0.25,
}

RVC_VOICES = {
    "charlie": {
        "model": RVC_DIR / "charlie" / "charlie.pth",
        "index": RVC_DIR / "charlie" / "charlie.index",
        "model_sr": 32000,  # native (Erika Henningsen v2); sidecar resamples 32k -> 24k
        "gender": "female",
        "accent": "american",
        # The source is a Chatterbox CLONE of a real Charlie clip -- it carries
        # the emotion Kokoro can't -- then RVC locks the timbre and the silence
        # gate mutes RVC's gap-hallucinations using the source's silence.
        "source_backend": "chatterbox",
        "source": "charlie_cb",  # a library clone of the reference clip
        "source_params": {"exaggeration": 0.4, "cfg_weight": 0.5, "temperature": 0.3},
        "transpose": 0,  # the clone is already at Charlie's pitch
        "passes": 1,  # single pass -- a 2nd flattens the emotion
        "gate": True,  # mute the output where the source is silent
        # Output tempo stretch (ffmpeg atempo/WSOLA); request :speed overrides.
        # 1.1 keeps fast energy and stays ~gapless (RTF ~1.18, thin +0.2s buffer
        # margin); 1.3 underran (RTF ~1.3, audio too short to outpace gen). See
        # docs/rtf-dead-ends.md.
        "speed": 1.1,
        "description": "Charlie Morningstar (Hazbin Hotel) -- Chatterbox clone + RVC erika",
        "name": "Charlie (full sound)",
    },
}


def resolve_source(voice_cfg: dict) -> str:
    """The source voice id for an RVC voice's source engine.

    For a Kokoro source (the default backend), match-the-character: validate only
    that the source is the right gender + accent (the Kokoro id prefix) -- RVC
    keeps the source's prosody/delivery, swapping only timbre, so a flat neutral
    base yields a flat character. A wrong-gender/accent source is a loud
    ValueError, KeyError if Kokoro has no base for the tuple.

    For a non-Kokoro source (e.g. a Chatterbox clone of a real reference clip)
    the prefix rule does not apply -- the source is a library voice id returned
    as-is."""
    if voice_cfg.get("source_backend", "kokoro") != "kokoro":
        return voice_cfg["source"]
    prefix = _SOURCE_PREFIX[(voice_cfg["gender"], voice_cfg["accent"])]
    src = voice_cfg["source"]
    if not src.startswith(prefix):
        raise ValueError(
            f"RVC source {src!r} is not {voice_cfg['gender']}/{voice_cfg['accent']} "
            f"(expected a {prefix}* Kokoro voice)"
        )
    return src


# Default sentence the bake CLI speaks to produce a clone seed clip.
BAKE_SEED_TEXT = (
    "The quick brown fox jumps over the lazy dog. "
    "She sells seashells by the seashore, and the "
    "voice you hear now is the one you will keep."
)
