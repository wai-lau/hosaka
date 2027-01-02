# hosaka Architecture

A local, near-real-time text-to-speech tool for a single user on a Blackwell
RTX 5070 Ti under WSL2. Type a line, hear it. Choose and tune the voice;
clone voices; design new voices from a text description.

## Shape

Read top to bottom: voice data is authored, an engine renders PCM, the
server fans it to clients, clients play it. Solid arrows are that forward
audio flow; dotted arrows are the speech requests that travel back upstream.

```mermaid
%%{init: {"htmlLabels": false, "flowchart": {"htmlLabels": false},
  "themeCSS": ".edgeLabel rect {opacity: 1}"}}%%
flowchart TD
    bake["bake CLI<br/>(hosaka.cli.bake, isolated venv)"]
    library[("voice library<br/>~/.local/share/hosaka/voices")]
    pmodels[("piper models<br/>~/.local/share/hosaka/piper")]
    rmodels[("rvc models<br/>~/.local/share/hosaka/rvc")]
    kokoro["KokoroEngine<br/>(presets, realtime)"]
    chatter["ChatterboxEngine<br/>(cloning, quality)"]
    piper["PiperEngine<br/>(character voices)"]
    rvc["RvcEngine<br/>(converted character voices)"]
    sidecar["piper_sidecar<br/>(.venv-piper, CPU)"]
    rvc_sidecar["rvc_sidecar<br/>(.venv-rvc, GPU)"]
    server["FastAPI server<br/>(hosaka.server, 127.0.0.1:8123)"]
    repl["REPL client<br/>(hosaka.cli.repl)"]
    proxy["exec-fn proxy<br/>(wai-lau.net/hosaka,<br/>SSH tunnel + cookie auth)"]
    web["web client<br/>(hosaka/web, /app/)"]
    win(["Windows speakers"])
    linux(["native-Linux speakers"])
    browser(["browser audio<br/>(AudioWorklet)"])

    %% forward: audio production pipeline, all top-down
    bake -->|"Parler → seed.wav"| library
    library -->|"reference WAV"| chatter
    kokoro -->|"PCM"| server
    kokoro -->|"source PCM"| rvc
    chatter -->|"PCM"| server
    pmodels -->|"onnx voice"| sidecar
    sidecar -->|"framed PCM (pipe)"| piper
    piper -->|"PCM"| server
    rmodels -->|"model + index"| rvc_sidecar
    rvc_sidecar -->|"framed PCM (pipe)"| rvc
    rvc -->|"PCM"| server
    server -->|"HTTP /v1/audio/speech<br/>raw PCM 24kHz mono f32 LE"| repl
    server -->|"WS over SSH tunnel"| proxy
    proxy -->|"WS /v1/audio/stream"| web
    repl -->|"ffplay.exe (WSLg)"| win
    repl -.->|"pacat (native-Linux path)"| linux
    web -->|"AudioWorklet PCM"| browser

    %% backward: speech requests (control)
    repl -.->|"speech request"| server
    web -.->|"speech request"| proxy
```

Three deployable units, each with one clear responsibility:

1. **Server** (`hosaka/server/`) — holds the two GPU models resident in VRAM,
   exposes an OpenAI-shaped HTTP API, streams raw PCM. It also spawns and talks
   to a CPU-only **Piper sidecar** (`.venv-piper`) for neural character voices
   and a GPU **RVC sidecar** (`.venv-rvc`) for voice-converted character voices;
   the server venv itself never imports piper or rvc-python.
2. **REPL client** (`hosaka/cli/repl.py`) — connects to the server (deferring to
   the systemd unit, spawning its own only as a fallback), reads lines, pipes
   streamed PCM into `pacat`.
3. **Bake CLI** (`hosaka/cli/bake.py`) — offline, isolated venv; turns a text
   voice description into a clone-able seed WAV.

## Five engines, one decision

No single open model does presets + cloning + tuning + style-prompt + character
voices AND hits <1s on this card. So the work is split:

| Engine | Role | Why | Latency on this box |
|--------|------|-----|---------------------|
| **Kokoro-82M** | the realtime path | tiny, fast (~28 English voices in the model; 2 offered: `nicole`, British `emma`) | ~60ms to first audio |
| **Chatterbox** (original, `davidbrowne17/chatterbox-streaming`) | cloning + tuning | best open zero-shot clone, keeps `exaggeration`/`cfg_weight`/`temperature` | RTF ~0.8; ~4s to first audio (see below) |
| **Piper** (VITS, CPU) | fixed character voices (GLaDOS) | pretrained single-speaker `.onnx` voices, non-autoregressive — runs off-GPU and beats realtime | RTF 0.04-0.2; ~40-80ms to first audio |
| **RVC v2** (GPU sidecar) | converted character voices (Charlie) | retrieval-based voice conversion; per-voice source engine -- Charlie sources from a Chatterbox clone (emotion) then RVC locks the timbre; GPU but tiny (~0.5-1 GB VRAM) | quality path, ~4-5s to first audio |
| **Parler-TTS Mini** (offline) | style-prompt voice authoring | only model that designs a voice from words | irrelevant (offline) |

Kokoro and Chatterbox stay pinned in VRAM; Piper runs CPU-only (models in RAM) in an
isolated sidecar, so it never competes for VRAM and could run concurrently with the GPU
engines. The RVC sidecar holds an additional ~0.9 GB of VRAM in its own process when
active. Chatterbox runs slim (`CHATTERBOX_SLIM`, owner choice 2026-12-29 after an A/B by
ear): it loads on the CPU, reads each reference clip there once per voice (the speech
tokenizer, the speaker and voice encoders never reach the card), and puts T3 and S3Gen's
flow on the card in fp16, the vocoder in fp32. Charlie with RVC then takes about 3.1 GB of
the 5070 Ti against 5.4 GB for the whole fp32 model, at the same voice-encoder likeness
(0.99); the fp16 flow moves the sound by 0.06 dB of log-mel on the same tokens. Both
processes empty the torch cache after each request, so the working memory goes back
between lines. `CHATTERBOX_SLIM = False` brings the fp32 build back.

### The bake-once idea

Text style-prompt models generate autoregressively — multi-second per utterance,
every time. So they cannot serve the live path. Instead the slow step runs
**once, offline**: `bake` synthesizes a seed WAV matching a description, which
joins the voice library and is then cloned live by Chatterbox. Per-utterance,
the path is always a fast engine.

### Realtime vs quality (the hard constraint)

Benchmarked on the 5070 Ti + WSL2:

- **Kokoro = realtime.** RTF ~0.04, ~60ms first chunk. The live path.
- **Chatterbox = quality mode.** Measured RTF **~0.8** (0.74-0.92 across 0.8-13s
  fragments, T3 token LLM ~89% of it, small ~0.4s per-call overhead) — i.e.
  *faster than realtime*, just not sub-second. The model delivers each fragment
  **whole** (`ChatterboxEngine.stream()` generates in full, then hands back the
  waveform); per-chunk streaming *within* a fragment underruns and is avoided on
  purpose. The latency that remains is the first fragment's full generation, so
  the chunker **ramps** the fragment cap (see Request path step 3): a short first
  fragment reaches first audio in about 1 s (Charlie about 1.4 s, measured live
  2027-01-02), and because RTF < 1 every later fragment
  finishes generating before the previous one finishes playing, so playback stays
  gapless. Full knob set retained. (An earlier RTF ~1.0 / "~2s overhead" reading
  was read as the GPU degrading toward a CUDA crash. Two causes of slowing and of
  that crash turned out to be Chatterbox's own, both fixed 2027-01-02: an attention
  hook added on every call, and speech-token ids past S3Gen's vocabulary, which made
  its embedding assert on the card.)

Fast realtime cloning is a deferred follow-up: **Chatterbox-Turbo** (now on HF,
distilled 1-step vocoder, 350M, ~RTF 0.5) or XTTS-v2 — a model swap with quality
re-validation, not a kernel tweak (bf16 does not help here: T3 is overhead-bound,
not flop-bound, and a full bf16 cast crashes the s3tokenizer FFT). Turbo also ignores
`exaggeration` and `cfg_weight`. The slim build's fp16 is for memory, not speed, and
keeps the s3tokenizer on the CPU in fp32.

### Character voices (Piper)

GLaDOS and other fixed characters are not clones — they are pretrained
single-speaker Piper/VITS `.onnx` voices (e.g. `DavesArmoury/GLaDOS_TTS`,
fine-tuned on Portal 1/2 lines). Piper is non-autoregressive (one parallel
forward pass), CPU-only and
small, so it reaches first audio in ~40-80ms warm and runs ~5-25x realtime —
faster than either GPU engine, and entirely off the GPU.

Because piper's deps (onnxruntime, its own numpy) must stay out of the server
venv, the model runs in an out-of-process **sidecar** under `.venv-piper`
(`hosaka/server/engines/piper_sidecar.py`). The in-process `PiperEngine` is a
thin client: it spawns the sidecar once (model stays resident → warm latency),
writes one JSON request per fragment over the pipe, and reads back tagged,
length-prefixed float32 frames (`piper_proto.py`); the sidecar resamples each
sentence 22.05k→24k. One sidecar serves multiple voices (the request carries the
voice id), so adding a character = drop a model + one `PIPER_VOICES` entry in
`config.py`. If `.venv-piper` or the model files are absent the engine is simply
not built and the server runs Kokoro + Chatterbox as before. Piper is CPU-bound
and shares nicole's admission lane (one slot per card, see "Request path"), so it
never waits for Charlie.

### Character voices 2: RVC

Charlie Morningstar and future RVC voices are handled by a second character-voice
path: RVC v2 (Retrieval-based Voice Conversion). The data flow per fragment, inside
ONE held GPU slot:

1. `RvcEngine` asks a **per-voice source engine** to synthesize the **source**
   PCM. RVC preserves the source's pitch contour, prosody and delivery and swaps
   only timbre, so emotion has to come from the source. Kokoro is flat
   (realtime), so an expressive character instead sources from **Chatterbox
   cloning a real reference clip**: Charlie = a Chatterbox clone of `charlie_cb`
   (exaggeration 0.4, cfg_weight 0.5, temperature 0.3 -- the cb knobs), which
   carries the emotion. Those cb knobs are the voice's *defaults*: a request can
   override any of them live (`_source_pcm` merges the request's cb knobs over
   the voice's `source_params`), and `/v1/voices` ships each cb voice's defaults
   as `cb_params` so the REPL preloads them on `:voice` (they round-trip the
   character until the user tunes one). A Kokoro-source voice still
   follows the match-the-character preset rule (`resolve_source`); a
   Chatterbox-clone source is a library voice id. (`sources` maps backend ->
   engine; each voice picks one via `source_backend`.) The source PCM is
   **cached** (`hosaka/cache.py`, `PcmCache`, bounded LRU by bytes,
   `SOURCE_CACHE_MAX_BYTES`) keyed on `(source, fragment text, backend, source
   params)` -- source-gen is ~89% of a request, so a repeat or a live `:speed` /
   RVC-knob re-tune (which don't enter the key) skips it: measured ~13x on a
   cached repeat. Editing one sentence replays the unchanged fragments from cache.

   The cache is **two-tier and disk-durable** (`SourceCache`): a small in-RAM LRU
   hot tier (`SOURCE_CACHE_RAM_BYTES`) backed by on-disk blobs under
   `~/.local/share/hosaka/cache/source/` (`SOURCE_CACHE_DIR`, untracked), one file
   per entry named `<sha256(version+key)>.f32` (raw float32 PCM). `get` checks
   RAM, then reads the disk blob into RAM, then misses; `put` writes RAM plus an
   atomic disk write (tmp + rename). Disk is bounded by `SOURCE_CACHE_DISK_BYTES`
   (3 GB ~= 2h of source), evicted LRU by file mtime on each put; startup is lazy
   (no preload). It **survives restarts** -- a repeat after a restart is served
   from disk (~0.8s vs ~5.5s cold). `SOURCE_CACHE_VERSION`, folded into the key
   hash, invalidates cleanly when source-gen logic or the Chatterbox/voice weights
   change (the one real staleness risk -- bump it on a model swap; stale blobs
   stop being addressed and age out by LRU). The server injects this cache
   (`main.py`); `RvcEngine` with no cache (tests) just regenerates. Caveat:
   temperature 0.3 is stochastic, so persisting freezes one realization until a
   knob/version change -- consistent replays, but a fresh take needs a knob nudge.
2. The full fragment PCM is piped to the `.venv-rvc` GPU sidecar
   (`rvc_sidecar.py`) over the `rvc_proto` wire (JSON header + length-prefixed
   float32).
3. The sidecar runs (per the voice's config): N `passes` of HuBERT/ContentVec
   encode → rmvpe F0 (+transpose on the first pass only) → faiss retrieval →
   net_g synthesis at the model's native **32 kHz** (erika) → resample 32k→24k.
   Then, because RVC hallucinates phonemes in the source's silent gaps, a `gate`
   mutes the output wherever the source was silent; finally a `speed` (when !=
   1.0) tempo-stretches the output (keeps pitch -- Chatterbox has no speed knob)
   via ffmpeg `atempo` (WSOLA; librosa's phase vocoder colored/smeared the voice,
   swapped out by A/B; `hosaka/tempo.py`, which the Chatterbox engine also uses
   for a Chatterbox voice's own speed, such as Clank's 1.2 saved in his library
   entry). `speed` is request-overridable: the request value wins
   over the voice's configured default (the REPL preloads that default on
   `:voice`, so `:speed` tunes it live). Framed PCM goes back on the pipe.
4. `RvcEngine` yields the converted PCM frames.

The source engine runs in the server process and RVC in the sidecar process, so
`app.py`'s request path, GPU queue, and serialization are completely unchanged.
Both GPU operations run sequentially inside the one held `charlie` lane per
request (an RVC voice sourced from Kokoro also holds nicole's lane). The two CUDA
contexts coexist at roughly 2.2 GB (server, slim Chatterbox) + 0.9 GB (sidecar)
≈ 3.1 GB of 16 (5.4 GB with the fp32 build).

`resolve_source()` in `config.py` validates the configured source against the
declared `(gender, accent)` tuple and raises a loud `ValueError` on mismatch so
misconfiguration is caught at startup, not silently. Kokoro's English is
American or British only; no other accents are supported as sources.

rvc-python self-manages its HuBERT and rmvpe checkpoints in its own package
directory; `scripts/setup_rvc_venv.sh` pre-seeds them via symlinks from
`~/.local/share/hosaka/rvc/` to avoid the auto-download. The sidecar therefore
takes no `--hubert`/`--rmvpe` args — only `--voice id=pth:index`.

Because rvc-python and fairseq print to stdout on model load and the sidecar's
stdout is the binary frame pipe, the sidecar redirects fd 1 → stderr at startup
and keeps the original fd for frames; library chatter cannot corrupt the protocol.
(The Piper sidecar was silent and never needed this.)

An RVC voice sourced from Kokoro uses the plain sentence split (same as Kokoro);
warm RTF is ~0.045, well inside the gapless budget. One sourced from Chatterbox
(Charlie) is split like Chatterbox (the ramp, and no fragment of a word or two),
since each of its fragments is one Chatterbox call (2027-01-02).

Adding a character = drop a model + index + one `RVC_VOICES` entry in `config.py`,
exactly like Piper. If `.venv-rvc`, the sidecar interpreter, or every voice's
model+index are absent, `_make_rvc()` returns `None` and the server runs the
other engines unchanged.

## Request path

`POST /v1/audio/speech` →

1. Resolve the backend (`400` if unknown).
2. Admit to the bounded request queue of its card, then wait for that card's GPU
   slot. There is one lane per card (`LANES` in `app.py`): `charlie` for Chatterbox
   and the RVC sidecar on the 5070 Ti, `reader` for Kokoro on the GTX 1660 and for
   Piper (CPU). A request holds every lane its engines touch (an RVC voice sourced
   from Kokoro holds both), taken in a fixed order so two requests cannot deadlock.
   Concurrent callers on a lane line up FIFO and are served one at a time; the cap
   check + reserve are atomic (no `await` between them) and all or nothing across
   lanes, so they can't both slip past a full queue. Only when a lane is full (depth
   `MAX_QUEUE`) does a request get `503`. Until 2026-12-29 one slot served every
   card, so a nicole line waited 10.6 s behind a Charlie line; measured that day in
   one process, nicole's first chunk took 0.53 s both alone and while Charlie
   spoke, and Charlie's real-time factor stayed at 1.37.
3. Normalize clock times (`hosaka/normalize.py` — `HH:MM`/am-pm and bare
   `1am` → words, so Chatterbox stops reading `13:45` as "thirteen thousand";
   the meridiem is rendered `A.M`/`P.M` because espeak reads `one AM` as the
   word "am" and a trailing dot is a sentence end), apply the
   custom-pronunciation lexicon (`hosaka/lexicon.py`), then split
   `input` into fragments (`hosaka/chunking.py`). For the Chatterbox path the
   cap **ramps** — fragment `k` is capped at `min(CHATTERBOX_MAX_CHARS,
   ceil(FIRST_FRAGMENT_MAX_CHARS * FRAGMENT_GROWTH**k))` — so the first fragment
   is small (fast first audio) and each later one stays inside the gapless budget
   at RTF ~0.8; an RVC voice with a Chatterbox source (Charlie) is split the
   same way. This fragment-size schedule, not any model "streaming" flag, is
   the real low-latency lever. No Chatterbox fragment is shorter than
   `CHATTERBOX_MIN_SENTENCE_CHARS`: a short sentence rides with its neighbour and
   a long sentence's short tail stays with the piece before it, since Chatterbox
   garbles a fragment of a word or two ("Good evening." alone, in every take).
   A whole text that is one such sentence is said a few times over and cut after
   the first saying (`hosaka/short_text.py`, `CHATTERBOX_SHORT_TEXT_REPEAT`).
   Kokoro keeps the
   plain sentence split (it streams sub-fragment audio itself). A **dash** (`--`,
   `---`, em/en) is split out as a
   deliberate pause: the chunker emits a pause sentinel (`chunking.pause_ms`)
   between the spoken fragments instead of a comma, and step 4 renders it as real
   silence (`DASH_PAUSE_MS`, scaled 2x for `---`, 3x for `----+`) without calling
   an engine — so the dash is never spoken and RVC can't hallucinate into it. The
   ramp continues across a pause (it does not reset the cap). A **sound tag**
   (`SOUND_TAGS`: `[laugh]`, `[evil laugh]`) is split out the same way as a sound
   sentinel (`chunking.sound_name`); any other bracket is read as text.
4. For each fragment: if it is a pause sentinel, yield `DASH_PAUSE_MS` of float32
   zeros and move on; a sound sentinel yields the voice's own recording
   (`hosaka/server/sounds.py`, `VOICE_SOUNDS`: Clank's laugh), cut to the sound and
   set to `SOUND_LEVEL`, or nothing for a voice without one; otherwise run the
   blocking `engine.stream()` in a worker
   thread (`run_in_executor`), pushing PCM bytes (or an exception) into an
   `asyncio.Queue`; an async generator drains the queue into a `StreamingResponse`.
5. The GPU slot is held until the worker thread has actually finished (the future
   is `shield`-awaited), even on client disconnect — preserving the one-per-card
   serialization invariant and surfacing engine errors instead of returning a
   silently truncated `200`.
6. A **per-generation watchdog** guards the slot: each queue read waits at most
   `GEN_TIMEOUT_S` (default 120s). If a generation makes no progress for that long
   the worker thread is presumed wedged on an uncancellable GPU call — it would
   hold its slot forever and hang every later request behind it. A Python
   thread can't be killed, so the only clean recovery is `_do_shutdown()` (same
   exit path as a fatal CUDA error); systemd respawns clean. This converts the
   old silent infinite hang into a bounded blip + restart.
7. The slot's **release is leased** to the generator (`_SlotLease`). The route
   admits + acquires the slot, but `_pcm_frames` releases it in its `finally`,
   and an async generator's `finally` only exists once its body has started. A
   client that disconnected while waiting in the queue kills the stream *before*
   that first step (the WS `start` marker send raises `WebSocketDisconnect`; the
   HTTP response start fails or is cancelled), which used to leave the slot held
   with nothing generating: the watchdog only times a *running* generation, so
   it never fired, every later request queued behind the phantom, and once the
   queue filled everyone got `503 busy` (the silent wedge of 2026-09-01, ~6h
   of downtime). Now the generator marks the lease taken as its first statement
   and the route (`release_if_untaken` in a `finally`; `_LeasedStreamingResponse`
   for HTTP, since Starlette drives the body after the route returns) gives the
   slot back itself whenever the generator never ran. The WS loop also closes the
   generator deterministically (`aclosing`) instead of leaving it to GC.

`WS /v1/audio/stream` is the persistent-session variant for a web client: each
JSON message (`SpeechRequest` shape) is one utterance; the server replies with a
`{"type":"start"}` marker, raw PCM binary frames, then `{"type":"end"}`. A
malformed / unknown-voice / over-cap request gets `{"type":"error"}` and leaves
the socket open. It shares the same `_resolve` validation, `_GpuQueue` admission
and `_pcm_frames` streaming core as the HTTP route -- only the transport differs.

A minimal browser demo client is bundled at `/app/` (`hosaka/web/`): an
AudioWorklet PCM player driven by the WebSocket endpoint. It is a reference /
local-test client; a real front end (e.g. on a public host) can lift the same
two files.

Other endpoints: `GET /health` (ready when the models are warmed),
`GET /v1/voices` (presets + library clips + Piper character voices),
`POST /shutdown` (clean `:quit --stop`).

## Data + audio

- **Audio contract:** raw PCM, 24 kHz, mono, float32 LE, everywhere. Engines
  resample to 24 kHz if a model differs.
- **Voice library** (`hosaka/library.py`): a directory of seed WAVs +
  `manifest.json` mapping voice-id → {path, source, params, created}. Lives in
  `~/.local/share/hosaka/voices` — outside the repo, so personal recordings never
  enter git. The repo ships a couple of Kokoro-rendered sample seeds.
- **Piper models** (`~/.local/share/hosaka/piper/<voice>/`): pretrained `.onnx`
  + `.onnx.json` character voices, untracked (weights are large; the Portal
  training audio is Valve copyright). Fetched by `scripts/fetch_glados_model.sh`;
  registered in `config.PIPER_VOICES`.
- **Pronunciation lexicon** (`hosaka/lexicon.py`): a flat `{word: respelling}`
  JSON at `~/.local/share/hosaka/lexicon.json` (untracked, alongside the voice
  library). Applied to `input` before chunking on every path (HTTP, WS, REPL,
  web) so it covers both backends — Kokoro and Chatterbox are plain text-driven,
  so respelling to a homophone (`Wai` → `Way`) is the one engine-agnostic lever.
  Matching is whole-word + case-insensitive; the server mtime-caches the file and
  recompiles only on edit. Managed live from the REPL via `:pron`.
- **Audio out** (`hosaka/audio.py`): `make_player()` picks the path. Native
  Linux → `PacatPlayer` (`pacat --raw`, PulseAudio). Under WSLg the RDP audio
  bridge adds static to all in-WSL playback, so audio plays on the **Windows**
  side instead: `FfplayPlayer` streams float32 PCM into a persistent `ffplay.exe`
  (gapless — fragment N plays while N+1 synthesizes, with a `PIPELINE_LEAD_MS`
  cushion, sized when Chatterbox ran at RTF ~1), falling back to `WinSoundPlayer` (whole-WAV
  per utterance) if ffmpeg isn't on the Windows side.

## VRAM lifecycle

On server start, when Charlie is in the engine set, the lifespan hook best-effort runs
`ollama stop gpt-oss:20b` to free VRAM (a nicole-only start leaves the LLM alone). It
then loads and warms the GPU models (a tiny synth each) so the first real
request is not a cold start. Models stay pinned for the session. Warmup also
spawns the Piper sidecar and warms each character voice (loaded into RAM, not
VRAM), so its first request is warm too.

### Two-card placement

The home box has two GPUs: the RTX 5070 Ti (sm_120, 16 GB) and a GTX 1660
(sm_75, 6 GB). `ENGINE_GPU` in `config.py` pins each engine to a card by NVIDIA
UUID, never by index -- torch numbers cards fastest-first, nvidia-smi in PCI
order, so the same index names different cards. `hosaka/gpu.py` maps a UUID to
`cuda:N` for the in-process engines (Kokoro, Chatterbox take a `device` arg);
the RVC sidecar gets `CUDA_VISIBLE_DEVICES=<uuid>` in its env, so its `cuda:0`
is that card. A UUID the box lacks falls back to the default card with a
warning (and the sidecar is then left unpinned).

The split is per engine, never one model across cards: Chatterbox's
autoregressive T3 would cross PCIe every token. Chatterbox (89% of Charlie's
time) stays on the 5070 Ti and Kokoro (nicole) goes to the 1660. RVC measured
fine on the 1660 too, but Charlie is kept whole on the fast card (owner call,
2026-11-09); flip `ENGINE_GPU["rvc"]` to move it. Measured 2026-11-09 (live
server sharing the 5070 Ti):

| Measure | all on 5070 Ti | Kokoro + RVC on 1660 |
|---|---|---|
| Kokoro first chunk | 0.27 s | 0.34 s |
| Kokoro+RVC RTF (warm, 4.2 s clip) | 0.31 | 0.28 |
| 1660 VRAM used | 0.1 GB | 2.2 GB (Kokoro ~0.9, RVC ~1.1) |

Placement does not move Chatterbox's RTF: with another process saturating the
CPU (load 24 on 12 cores), Chatterbox ran at RTF ~2.6-3.0 with or without the
split. Its tiny autoregressive steps are CPU-launch-bound (~9% GPU util), so a
busy CPU, not the card, is the first suspect for a slow Charlie. Until 2027-01-02 a
second one was chatterbox-streaming's unused attention spy, which made every line slower
than the one before until a restart; it is skipped now (`CHATTERBOX_SKIP_ALIGNMENT_SPY`,
numbers in `docs/rtf-dead-ends.md`). Since the same day T3's decode step runs as a
replayed CUDA graph (`hosaka/server/engines/t3_graph.py`, `CHATTERBOX_T3_GRAPH`): one
launch per speech token instead of hundreds, about 160 tokens a second against 28.
S3Gen's flow estimator, run ten times a fragment, is replayed the same way, one graph per
128-frame length bucket (`hosaka/server/engines/s3gen_graph.py`).

Torch cu128 ships sm_75 kernels, so both `.venv-server` and `.venv-rvc` run on
the 1660 as-is. Cross-engine audio moves as numpy over the pipe, so no tensor
ever crosses devices. All GPU work still serializes through the one admission
slot.

## Running it / startup

`scripts/start_server.sh` is the canonical launcher (uvicorn on
`127.0.0.1:8123`). It runs on WSL startup via the systemd *user* unit
`hosaka-server.service` (tracked under `scripts/systemd/`); `loginctl
enable-linger` makes it come up at boot without an interactive login. If the
server is down, the REPL defers to systemd when the unit is installed — waiting
for it, or starting it via `systemctl --user start` — and spawns its own
process only as a fallback when no unit exists, so it never competes with the
unit for the port. The decision is the pure `_startup_action` in `repl.py`.

## GPU-mode arbiter service

A second always-on service (`hosaka/server/main_gpu_mode.py`) runs under
`.venv-dev` on `127.0.0.1:8124`. It is GPU-free and torch-free; it arbitrates
the home-box GPU between the TTS server and ollama by shelling out to
`scripts/gpu_mode.sh` (systemctl start/stop of the two services). Routes:
`GET /mode` returns `{"mode": "homo"|"lomo"|"emo"|"idle"}`, and `POST /homo|/lomo|/emo|/idle`
transitions to that mode. All routes require `Authorization: Bearer $GPU_MODE_TOKEN`.

hosaka-server runs in **every** mode with nicole (Kokoro, GTX 1660) and GLaDOS
(Piper, CPU), so the reader voice is always on. The mode only decides who gets
the 5070 Ti: Charlie (Chatterbox + the RVC sidecar) or ollama. The modes
(computed by this service except `gone`):

| Mode | Meaning |
|------|---------|
| `homo` | Charlie kept loaded (it steps aside for Qwen or a game and comes back by itself), ollama down |
| `lomo` | Charlie not loaded, ollama left as it was (box busy with other work; nicole + GLaDOS serve). The droplet's strip button for "home computer on but busy" |
| `emo`  | ollama up, Charlie not loaded (nicole + GLaDOS still serve) |
| `idle` | ollama down, Charlie not loaded (nicole + GLaDOS still serve) |
| `mixed`| invariant violation: Charlie and ollama both up |
| `gone` | exec-fn cannot reach the home service (exec-fn label only; never returned by this service) |

At startup the server loads Charlie if the state file
`$XDG_STATE_HOME/hosaka/charlie` says `on` (`off` or missing: nicole only), read by
`hosaka/charlie_state.py` (env `HOSAKA_CHARLIE=1|0` overrides for a one-off run), so
a restart comes back in the same mode. A switch writes the file, then has the running
server load or drop Charlie in place (`POST /charlie/on|off`,
`hosaka/server/charlie_switch.py`), so nicole never stops. Loading runs in a worker
thread outside the GPU slot (31 s on a quiet box; 80 s live with the CPU busy, nicole
answering in 0.3 s meanwhile), and Charlie is published only when built and warm.
Dropping unpublishes first, then takes the GPU slot like any request, so each Charlie
stream already playing or queued finishes before the engines are freed. Measured live
2026-12-26: the drop takes about 1 s and the 5070 Ti goes from 7958 to 3023 MiB,
against 2640 before the load (`empty_cache`, and the RVC sidecar process ends). The
0.4 GB left is the server's CUDA context on that card (a bare one is 0.28 GB), which
stays until the server restarts. Freeing in place is why it replaced the older
restart (owner decision, 2026-12-26). `gpu_mode.sh` still restarts the server when it
cannot ask: the server is down, no token is found, the call fails, or the server
started nicole-only for Qwen (only a restart brings GLaDOS back). A nicole-only
server skips the startup `ollama stop` (only Charlie contends with the LLM), and a
Charlie request answers 400 `backend unavailable: rvc (Charlie loads only in GPU
mode homo)`. The 5070 Ti holds one of Charlie or a Qwen
model, and the most recently used one stays (`qwen_lock.sh`). Qwen keeps its
model server and sessions up all the time, so only a loaded model counts: a live
`ollama-server` lock whose `/api/ps` lists a model. `homo` first unloads it
(`unload_qwen_models`: `/api/generate` with `keep_alive` 0, which waits behind a
reply in progress, then up to 300 s for `/api/ps` to empty); Qwen's server stays
up idle and reloads on its next request. While a Qwen model is loaded the server
starts nicole only: `start_server.sh` sets `HOSAKA_CHARLIE=0 HOSAKA_GLADOS=0`
then (the droplet serves GLaDOS). If the model will not unload, `homo` is
refused; a refused switch answers 500 with the script's stderr. nicole fits
beside Qwen: measured 2026-11-27, Qwen's model leaves ~2.8 GB free on the GTX
1660 and Kokoro takes ~0.8 GB (4.1 of 6.1 GB with both). When Qwen takes the
5070 Ti from a loaded Charlie, the Qwen launcher (mates repo, `bin/qwen-gpu-take`)
calls `POST /charlie/off` and restarts hosaka-server only if that fails (owner
decision, 2026-12-27). Measured live 2026-12-27: same server process, a Charlie
stream already playing finished (the take waited 14 s for it), and the 5070 Ti
went from 6841 to 1913 MiB. `qwen stop`, when homo was the last mode asked for,
waits for Qwen's server to exit and then calls `POST /charlie/on` (a restart only
when that fails or the server started nicole-only for Qwen). Neither route stops the
ollama service: the load only unloads its model, and homo had already stopped it.
Seven loads and drops in a row (2026-12-27) left no growth: the 5070 Ti came back
to 3.0 to 3.2 GB after each drop and the server's RAM stayed at 7.1 to 7.4 GB. The
`hosaka-health` user unit (`scripts/hosaka-health`,
checks `/v1/voices` every minute) sends a server down two checks in a row to
the fixer (`notify -F`), which restarts it.

### Charlie stays loaded in homo

Charlie is meant to be up all the time in homo, the way nicole is (asked for 2026-12-29).
Every 30 s the gpu-mode service runs `gpu_mode.sh keep`. Charlie comes back by itself once
the 5070 Ti is free again: Qwen's model unloaded (after its 60 minutes idle, or when Qwen
work ends) or a game closed. It steps aside when a game or other program leaves less than
1024 MiB beside it, or when a Qwen model got loaded beside it. It never pushes: it loads only
with 4096 MiB free on the card (`hosaka/gpu_room.py`, read with the Windows nvidia-smi),
and not within 300 s of a drop, so it cannot race the Qwen load that dropped it. Measured
2026-12-29 on the slim build: Charlie holds about 2.5 GB idle and 2.8 GB at its peak while
speaking. Loading at 4096 free leaves the other program about 1.3 GB to grow. The Windows
driver never shows the card full: past it, it moves memory out to system RAM and the
reading stays at 290 to 810 MiB, so the step-aside line sits above that, at 1024. Stepping
aside leaves about 3.5 GB free, under 4096, so Charlie does not bounce straight back.
`start_server.sh` applies the same room rule at start. `keep` restarts the server
only to undo a start made while Qwen held the card (no GLaDOS then), and only with no
client connected on port 8123. Stepping aside for Qwen is what keeps the card from
overfilling: Qwen's loader reads free memory from the WSL driver, which does not see
Charlie's (15,011 MiB free there against 12,621 by the Windows reading, measured
2026-12-29), so beside Charlie it still takes its full 11.9 GB. A mode verb and `keep`
never run at once (`$XDG_STATE_HOME/hosaka/switch.lock`): a verb waits, `keep` skips its
round. The other modes are explicit asks to keep Charlie off, so `keep` does nothing
outside homo. The system ollama unit is enabled, so it comes up by itself with Linux, even
in homo; `keep` stops it once it has run 300 s with no model loaded and no client
connected (no answer counts as in use). Without that, Charlie stayed off for a day after
a restart (2026-12-31 to 2027-01-01).

```mermaid
%%{init: {"htmlLabels": false, "flowchart": {"htmlLabels": false},
  "themeCSS": ".edgeLabel rect {opacity: 1}"}}%%
flowchart TD
  R[every 30 s] --> H{homo asked?}
  H -- no --> N[nothing]
  H -- yes --> L{Charlie loaded?}
  L -- yes --> C{Qwen model, or under 1024 MiB free?}
  C -- yes --> D[step aside]
  C -- no --> N
  L -- no --> Q{Qwen model, ollama, or a drop under 300 s ago?}
  Q -- yes --> N
  Q -- no --> F{4096 MiB free?}
  F -- no --> N
  F -- yes --> B[load Charlie]
```

emo, idle and lomo all serve nicole without Charlie, so the state alone cannot
tell them apart. `gpu_mode.sh` keeps the last verb asked for in
`$XDG_STATE_HOME/hosaka/gpu-mode`: status says `lomo` while hosaka-server is up,
Charlie is off and lomo was the last ask; otherwise emo or idle by ollama. A
crash restart (systemd `Restart=`, or the exec-fn tts watchdog where installed)
boots from the same two files, so lomo stays kokoro-only.

The service runs as the systemd user unit `gpu-mode.service` (tracked under
`scripts/systemd/`), linger-enabled alongside `hosaka-server.service`. The
`hosaka-tunnel.service` reverse-forwards this port too, so the droplet's docker
bridge (`172.17.0.1:8124`) reaches the home service. Controlling ollama (a system
unit) requires sudo; `deploy/gpu-mode.sudoers` grants `wai` NOPASSWD for exactly
`systemctl start ollama` and `systemctl stop ollama` -- nothing wider. The
thin wrappers `~/bin/homo` and `~/bin/emo` call `scripts/gpu_mode.sh` directly
from the shell. On the exec-fn droplet, the owner-only `/api/hosaka/mode`
endpoint (protected router) proxies this service over the tunnel, and the
`/hosaka` page shows a `lomo|homo` control to owners only. The box's emo and idle
show there as lomo (nicole is up in all three), and an unreachable box or a TTS that
does not answer shows `unavailable` instead of the buttons. exec-fn confirms either
switch against the connected-user count, from when both restarted the server; now
homo cuts no one and lomo lets a playing Charlie stream finish.

## Remote / web access

The server binds loopback only. For remote use it is consumed by a separate app
(exec-fn, served at `wai-lau.net/hosaka`) that reverse-proxies the WebSocket to
this box over an SSH tunnel and gates it behind that app's session-cookie auth —
no ports are opened on the home box. The server also requires the bearer token from
`~/.config/hosaka/gpu-mode.env` on every route but `/health` and `/app/`
(`hosaka/auth.py`; exec-fn sends it as `GPU_MODE_TOKEN`). The bundled `/app/` client
is for local testing: open it as `/app/#token=<token>`.

The droplet also runs a piper-only container (`hosaka-piper:latest`, built from
`Dockerfile.piper`) that serves GLaDOS on port 8123. It is CPU-only (no torch),
with the GLaDOS `.onnx` baked in at image build time. The home box setup
(GPU server + all five venvs) is unchanged.

The custom-pronunciation **lexicon** (`DATA_DIR/lexicon.json`) is personal,
untracked data, so it is not baked into the image. The home box pushes it to the
droplet with `scripts/sync_lexicon.sh` (`rsync --inplace`), and the container
bind-mounts it read-only at `DATA_DIR/lexicon.json`. `rsync --inplace` preserves
the file's inode so the single-file bind mount sees the new mtime and hosaka's
`Lexicon` hot-reloads it live -- no container restart. Two triggers: the REPL
`:pron add/rm` command pushes **immediately** (it writes atomically -- tmp+rename
-- and calls the script directly, since a single-file inotify watch can miss the
rename); the `hosaka-lexicon-sync.path` systemd unit is a backup that catches
in-place manual edits. (Code-level normalization in `normalize.py` ships in the
image instead, so it reaches droplet glados only on an image rebuild.)

## Why five venvs

`.venv-server`, the bake CLI (`.venv-bake`), the Piper sidecar (`.venv-piper`),
and the RVC sidecar (`.venv-rvc`) are separate Python environments (plus
`.venv-dev` for the non-GPU test suite).

Parler hard-pins an old `transformers`, and Chatterbox needs
`transformers==4.46.3`; keeping Parler isolated means its dependency constraints
can never poison the live server. Piper pulls `onnxruntime` + its own numpy; even
though those happen to be compatible today, isolating them keeps the delicate
torch/Kokoro/Chatterbox stack untouchable, and lets piper stay a CPU-only process.

`.venv-rvc` requires **Python 3.10** (not the system 3.12) because fairseq 0.12.2
and its pinned omegaconf 2.0.6 / hydra-core 1.0.7 use the pre-3.11
mutable-default dataclass pattern that Python 3.11+ rejects; patching it cascades
into omegaconf's config validation. Python 3.10 is provided by `uv` as a prebuilt
standalone (no sudo, no compile). fairseq must be installed from git (not PyPI
0.12.2) because the wheel imports `torch._six`, removed in torch 2.0; it must be
built with `--no-build-isolation`, `setuptools<81`, and `pip<24.1` (modern pip
rejects omegaconf 2.0.6's metadata). The RVC sidecar is GPU-using but isolated
for these dependency reasons, not runtime ones.

All side environments communicate with the server only out-of-process — bake
writes a WAV to disk, the Piper sidecar streams PCM over a pipe, the RVC sidecar
streams PCM over a pipe — and the server venv imports neither Parler, piper, nor
rvc-python. See `scripts/setup_server_venv.sh`, `scripts/setup_bake_venv.sh`,
`scripts/setup_piper_venv.sh`, and `scripts/setup_rvc_venv.sh` for the exact
recipes.

## Module map

| Path | Responsibility |
|------|----------------|
| `hosaka/config.py` | constants: sample rate, ports, paths, defaults |
| `hosaka/chunking.py` | sentence-fragment splitter (low-latency lever) |
| `hosaka/normalize.py` | clock-time -> words pre-chunk pass (engine-agnostic) |
| `hosaka/lexicon.py` | custom-pronunciation respelling map (applied pre-chunk) |
| `hosaka/library.py` | voice library + JSON manifest |
| `hosaka/schemas.py` | request/response models, param clamping |
| `hosaka/audio.py` | playback players (ffplay / pacat / winsound) + `make_player` selection |
| `hosaka/server/app.py` | FastAPI app: lifespan, routes, GPU serialization |
| `hosaka/server/main.py` | wires engines + library into the app (uvicorn entry) |
| `hosaka/gpu.py` | per-engine GPU placement: NVIDIA UUID -> `cuda:N` (torch imported lazily) |
| `hosaka/server/engines/base.py` | `Engine` protocol + `EngineRegistry` |
| `hosaka/server/engines/kokoro_engine.py` | Kokoro presets engine |
| `hosaka/server/engines/chatterbox_engine.py` | Chatterbox cloning (quality mode) |
| `hosaka/server/engines/piper_engine.py` | Piper sidecar client (character voices) |
| `hosaka/server/engines/piper_sidecar.py` | Piper synth worker (runs in `.venv-piper`) |
| `hosaka/server/engines/piper_proto.py` | pipe wire protocol shared by both |
| `hosaka/server/engines/rvc_engine.py` | RVC sidecar client (wraps Kokoro source + drives sidecar) |
| `hosaka/server/engines/rvc_sidecar.py` | RVC synth worker (runs ONLY in `.venv-rvc`) |
| `hosaka/server/engines/rvc_proto.py` | RVC pipe wire protocol (JSON header + length-prefixed PCM) |
| `hosaka/cli/replcmd.py` | REPL colon-command parser |
| `hosaka/cli/repl.py` | REPL client (auto-spawn, stream, play) |
| `hosaka/cli/bake.py` | offline Parler voice-bake CLI |
| `scripts/` | venv setup, GPU verify, latency benchmark, e2e smoke |
