# CLAUDE.md

Guidance for Claude Code working in the hosaka repo. See `ARCHITECTURE.md` for
the full design and `README.md` for install + usage.

## What this is

A local near-real-time TTS tool: a FastAPI server holding two models resident in
VRAM (Kokoro for realtime presets, Chatterbox for cloning) plus a CPU Piper
sidecar for fixed character voices (GLaDOS), a GPU RVC sidecar for
voice-converted character voices (Charlie), a REPL client that streams PCM to
`pacat`, and an isolated offline Parler "bake" CLI that designs voices from text.
Single user, English only, runs on a Blackwell RTX 5070 Ti under WSL2.

## Environments — there are FIVE venvs, use the right one

| Venv | Holds | Use for |
|------|-------|---------|
| `.venv-dev` | pytest, pydantic, numpy, fastapi, httpx (NO torch) | the fast non-GPU test suite |
| `.venv-server` | torch cu128 + Kokoro + Chatterbox + server deps | running the server, GPU tests |
| `.venv-bake` | torch cu128 + Parler (pinned old transformers) | the bake CLI only |
| `.venv-piper` | piper-tts + onnxruntime + scipy (CPU, NO torch) | the Piper character-voice sidecar only |
| `.venv-rvc` | python3.10 (uv); torch cu128 + rvc-python + fairseq-git | the RVC voice-conversion sidecar only |

Run the non-GPU suite: `.venv-dev/bin/python -m pytest -m "not gpu"`
Run GPU tests:        `PYTHONPATH=$PWD .venv-server/bin/python -m pytest -m gpu`

GPU-touching code can only be imported in `.venv-server` (engines import
torch/kokoro/chatterbox). Pure-logic modules (chunking, library, schemas,
replcmd, audio, server/app with a FakeEngine) run in `.venv-dev`. The Piper
sidecar (`piper_sidecar.py`) imports piper/onnxruntime and runs ONLY in
`.venv-piper` — never import it from the server. Its client (`piper_engine.py`,
numpy + subprocess only) and the wire protocol (`piper_proto.py`) are pure and
tested in `.venv-dev` by driving a fake sidecar over a real pipe. The RVC
sidecar (`rvc_sidecar.py`) imports rvc-python/fairseq and runs ONLY in
`.venv-rvc`; its client (`rvc_engine.py`) and protocol (`rvc_proto.py`) are pure
and tested in `.venv-dev` the same way.

## Hard rules (these were learned the hard way — do not break them)

- **Blackwell sm_120:** install `torch==2.9.1+cu128` from the cu128 index FIRST,
  then TTS packages `--no-deps`, then re-add non-torch deps. Never trust
  `torch.cuda.is_available()` — run `scripts/verify_gpu.py` (real matmul,
  capability `(12, 0)`). Recipes: `scripts/setup_server_venv.sh`,
  `scripts/setup_bake_venv.sh`.
- **Chatterbox needs `transformers==4.46.3`.** Newer (5.x) breaks its alignment
  hook (attention weights come back `None`). Do not bump it in `.venv-server`.
- **Parler needs `protobuf>=4`** (sentencepiece wants the `builder` module);
  keep it isolated in `.venv-bake` — never let its deps near the server.
- **Piper runs CPU-only in `.venv-piper`, isolated by choice.** Its deps
  (onnxruntime + numpy) happen to match the server today, but the server venv
  must never import piper: it spawns `piper_sidecar.py` under `.venv-piper` and
  talks over the `piper_proto` pipe. Character voices are pretrained `.onnx`
  downloads (NO training here) — add one with a `PIPER_VOICES` entry +
  `scripts/fetch_glados_model.sh`. Setup: `scripts/setup_piper_venv.sh`.
  The GLaDOS Piper path is unchanged by the addition of RVC.
- **RVC requires Python 3.10 (not 3.12) in `.venv-rvc`.** fairseq 0.12.2 and its
  pinned omegaconf 2.0.6 / hydra-core 1.0.7 use the pre-3.11 mutable-default
  dataclass pattern that Python 3.11+ rejects. Python 3.10 is provided by `uv`
  as a prebuilt standalone (no sudo, no compile; headers included). fairseq must
  come from git (`git+https://github.com/facebookresearch/fairseq.git`), NOT the
  PyPI 0.12.2 wheel (it imports `torch._six`, removed in torch 2.0), built with
  `--no-build-isolation`; also requires `setuptools<81` (setuptools 81 removed
  `pkg_resources`) and `pip<24.1` for the legacy metadata. Full recipe:
  `scripts/setup_rvc_venv.sh`; gated by `scripts/verify_rvc.py` (real
  conversion, capability (12,0), warm RTF).
- **The server never imports rvc-python.** It spawns `rvc_sidecar.py` under
  `.venv-rvc` and talks over the `rvc_proto` pipe. rvc-python self-manages its
  HuBERT and rmvpe checkpoints in its own package directory; `setup_rvc_venv.sh`
  pre-seeds them via symlinks from `~/.local/share/hosaka/rvc/` so the
  auto-download never runs. The sidecar takes no `--hubert`/`--rmvpe` args.
- **RVC source is per-voice pluggable; emotion comes from the source.** RVC keeps
  the source's prosody/delivery and swaps only timbre, so a flat source yields a
  flat character. Kokoro is flat (realtime), so an expressive character sources
  from **Chatterbox cloning a real reference clip**: Charlie = Chatterbox clone of
  the `charlie_cb` library voice (exaggeration 0.4 / cfg_weight 0.5 / temperature
  0.3) -> RVC erika, plus per-voice `gate` + `passes` + `speed` (output tempo
  stretch via ffmpeg `atempo`/WSOLA -- librosa's phase vocoder colored/smeared
  the voice, swapped out by A/B; ffmpeg is a sidecar runtime dep). `speed` is
  request-overridable (live `:speed`): the request value wins over the voice's
  configured default (Charlie 1.1 -- 1.3 underran), which ships in `/v1/voices` as the voice's
  `speed` and the REPL preloads on `:voice` so it round-trips until tuned.
  A voice sets
  `source_backend` (`kokoro`|`chatterbox`) + `source` (+ `source_params`); the
  `sources` dict (in `_make_rvc`) maps backend -> engine. The `source_params` cb
  knobs are *defaults*, not fixed: `_source_pcm` merges a request's cb knobs
  (exaggeration/cfg_weight/temperature -- NOT speed, which is the RVC output
  stretch) over them, so `:exag` etc. tune Charlie live. `/v1/voices` ships each
  cb voice's defaults as `cb_params`; the REPL preloads them on `:voice` so the
  knobs round-trip the character until tuned. Kokoro sources still
  follow match-the-character -- `resolve_source` validates the
  `af_`/`am_`/`bf_`/`bm_` prefix (American/British only); a Chatterbox-clone
  source is just a library voice id. This is the quality path (~4-5s first audio),
  not realtime.
- **RVC silence gate.** RVC hallucinates phonemes in the source's silent gaps.
  Mitigated globally by `protect` 0.5 + `index_rate` 0.3, plus the sidecar's
  silence gate (the per-voice `gate` flag) which mutes the output wherever the
  source is silent.
- **RVC sidecar redirects stdout to stderr at startup.** rvc-python and fairseq
  print model-load messages to stdout, but the sidecar's stdout is the binary
  frame pipe. fd 1 is redirected to stderr before any imports so library chatter
  cannot corrupt the protocol. Do not remove this redirect.
- **Charlie's erika model is native 32 kHz; the sidecar resamples to 24k.** Do
  not change the model's synthesis sample rate. Adding an RVC character = drop
  model + index + one `RVC_VOICES` entry in `config.py` (data-only, like Piper).
- **Offered voices are curated to three:** `nicole` (kokoro -- a display alias
  for the `af_nicole` embedding via `KOKORO_ALIASES`; `KokoroEngine` maps it
  before KPipeline), `glados` (piper), `charlie` (rvc hybrid). `/v1/voices`
  carries a `cb` flag -- true when generation runs through Chatterbox (so the
  exaggeration/cfg_weight/temperature knobs apply) -- and the REPL `:voices`
  shows two columns: name + `cb`/`non-cb`. Library clips used only as an RVC
  source (e.g. `charlie_cb`) are hidden from the listing.
- **Audio:** install only `pulseaudio-utils` (client). NEVER `apt install
  pulseaudio` (the daemon) — it breaks WSLg audio. Never install Linux GPU
  drivers or `cuda`/`cuda-drivers` meta-packages inside WSL. WSLg's RDP bridge
  adds static to in-WSL playback, so on WSLg audio plays on the Windows side
  (`ffplay.exe` via ffmpeg, or a buffered `SoundPlayer` fallback); `pacat` is the
  native-Linux path. See `make_player` in `hosaka/audio.py`.
- **Chatterbox is quality mode, ~4s to first audio — by design.** Measured RTF
  ~0.8 (faster than realtime; the card just can't stream it sub-second). It
  delivers each fragment **whole**; do not "optimize" it into per-chunk streaming
  *within* a fragment — that reintroduces stutter. Fast first audio comes from
  the fragment-cap **ramp** (`FIRST_FRAGMENT_MAX_CHARS` / `FRAGMENT_GROWTH` in
  `config.py`, applied in `_fragments_for`), tuned to stay gapless at RTF ~0.8;
  see ARCHITECTURE.md. Realtime is the Kokoro preset path. Don't bother with bf16
  (T3 is overhead-bound, no gain; full cast crashes the s3tokenizer FFT). A lone
  RTF ~2.0 reading means the GPU is degrading toward a crash — re-measure after a
  clean restart, don't "fix" the model.
- **Two GPUs: place engines by UUID, never index.** `ENGINE_GPU` in
  `config.py` puts Chatterbox + the RVC sidecar (all of Charlie) on the 5070 Ti
  and Kokoro (nicole) on the GTX 1660 (sm_75, 6 GB). A slow Charlie is CPU
  contention first (T3 is launch-bound) -- check `uptime`/`top` before blaming
  placement. torch (fastest-first) and nvidia-smi (PCI order)
  number the cards oppositely. Split per engine only -- never one model across
  cards. See `### Two-card placement` in ARCHITECTURE.md.

## Conventions

- Audio is float32 LE PCM, 24 kHz, mono, everywhere. Resample at the engine
  boundary if a model differs.
- No Unicode emoji anywhere (code, comments, commits, docs). Plain text only.
- The server serializes GPU work with `asyncio.Semaphore(1)` behind a bounded
  FIFO wait queue (`_GpuQueue`, cap `MAX_QUEUE`): exactly one request touches the
  GPU at a time, the rest line up, and only a full queue returns `503`. The cap
  check + reserve (`try_admit`) must stay atomic (no `await` between them) and the
  executor future must be held until done. See `hosaka/server/app.py` — do not
  reintroduce an untracked `run_in_executor` future. A per-generation watchdog
  (`GEN_TIMEOUT_S`) bounds each queue read: a generation that makes no progress
  for that long is presumed wedged on an uncancellable GPU call (it would hold
  the slot forever) and triggers `_do_shutdown()` so systemd respawns clean.
  Do not remove it — the silent slot wedge under sustained load is what it cures.
  The watchdog only sees a *running* generation, so the slot's release is
  leased (`_SlotLease`): `_pcm_frames` releases in its `finally`, but if the
  generator never starts (client disconnected while queued -> the WS `start`
  send / HTTP response start fails before the first step) the route releases
  it itself. Without that the slot leaked silently until `503 busy` for everyone
  (2026-09-01). Keep `lease.take()` as the generator's first statement and
  `release_if_untaken` on every route exit path.
- Personal voice data lives in `~/.local/share/hosaka/voices` (untracked).
  Only the couple of sample seeds under `hosaka/sample_voices/` are committed.
- Piper character voices are pretrained `.onnx` models under
  `~/.local/share/hosaka/piper/<voice>/` (untracked); the sidecar resamples them
  22.05k->24k. Missing model/venv degrades gracefully (engine simply not built).
  Piper is CPU but for now still routes through the GPU admission queue.
- `start_server.sh` sets `HF_HUB_OFFLINE=1`: online, Kokoro's hub checks add
  ~80 s to every start. Fetch a new HF model with `HF_HUB_OFFLINE=0` once.
- The server runs persistently as the systemd user unit `hosaka-server.service`
  (execs `scripts/start_server.sh`), linger-enabled so it starts on WSL boot.
  Bound to `127.0.0.1:8123`. The REPL defers to this unit when installed —
  waiting for it, or `systemctl --user start`ing it if down — rather than
  spawning a competing process on the port; it spawns its own server only as a
  fallback when no unit exists (see `_startup_action` in `repl.py`). A spawn
  that races the unit for the port orphans and squats it, breaking the unit.
  For remote use it is reverse-proxied by the exec-fn app — see ARCHITECTURE.md.
- A second always-on user unit `gpu-mode.service` (tracked under `scripts/systemd/`)
  runs `hosaka/server/main_gpu_mode.py` under `.venv-dev` on `127.0.0.1:8124`.
  It is GPU-free and torch-free. It arbitrates the 5070 Ti between Charlie and
  ollama by shelling to `scripts/gpu_mode.sh`. **nicole is always on:**
  hosaka-server runs in every mode (homo/lomo/emo/idle) with nicole + GLaDOS; only homo loads Charlie
  (Chatterbox + RVC), chosen at server start from `$XDG_STATE_HOME/hosaka/charlie`
  (`hosaka/charlie_state.py`), so a switch in or out of homo restarts the server. lomo = nicole-only with ollama untouched; the last verb asked is kept in `$XDG_STATE_HOME/hosaka/gpu-mode` so status can report it.
  While Qwen holds the GPUs (`qwen_lock.sh`; an idle Qwen server with no model is stopped first) homo is refused and the server
  starts nicole-only (no Charlie, no GLaDOS: the droplet serves it); nicole fits
  on the 1660 beside Qwen. `hosaka-health.service` (`scripts/hosaka-health`)
  sends a down server to the fixer (`notify -F`), which restarts it.
  Never build Chatterbox at import unconditionally again. `~/bin/homo`
  and `~/bin/emo` are thin wrappers over that script. Ollama is a system unit,
  so `deploy/gpu-mode.sudoers` grants NOPASSWD for exactly `systemctl start/stop
  ollama` (nothing wider). The `hosaka-tunnel.service` reverse-forwards port
  8124 to the droplet (`172.17.0.1:8124`) so the exec-fn owner toggle can reach
  this service remotely. See `## GPU-mode arbiter service` in ARCHITECTURE.md.
- GLaDOS is also served on the droplet by `hosaka-piper:latest` (built from
  `Dockerfile.piper`): a CPU-only container, no torch, GLaDOS `.onnx` baked in,
  running `hosaka.server.main_piper:app` on port 8123. The home-box GPU server
  is unchanged. The personal `lexicon.json` is NOT baked in (untracked data);
  the home box pushes it via `scripts/sync_lexicon.sh` (`rsync --inplace`) and
  the container bind-mounts it read-only -- `rsync --inplace` keeps the inode so
  `Lexicon` hot-reloads it live without a restart. REPL `:pron add/rm` pushes
  immediately (`_push_lexicon` in `repl.py`, since the atomic tmp+rename write
  can dodge a single-file inotify watch); the `hosaka-lexicon-sync.path` systemd
  unit is a backup for in-place manual edits. `normalize.py` (code) instead
  reaches droplet glados only on an image rebuild -- run
  `scripts/update_glados_droplet.sh` after pushing such a change (pulls
  `/hosaka`, rebuilds `hosaka-piper`, recreates the service).

## Linting

`ruff` (lint + format) is configured in `pyproject.toml` and runs at commit via
`.pre-commit-config.yaml`. Before committing: `.venv-dev/bin/ruff check --fix`
and `.venv-dev/bin/ruff format`. Keep the suite green
(`.venv-dev/bin/python -m pytest -m "not gpu"`).

## Commits

This repo is prod: **always `git push origin main` immediately after every
commit**, so origin never lags the running/deployed code. (Overrides the default
"commit/push only when asked".)

## Verify a change end-to-end

`bash scripts/smoke_server.sh` starts the real server, hits all four backends
(Kokoro, Chatterbox, Piper/GLaDOS, RVC/Charlie), plays through `pacat`, and
shuts down.
`scripts/benchmark_latency.py` gates the Kokoro realtime path (<1s first chunk)
and reports Chatterbox quality-mode timing.

## Diagnosing audio gaps (measure, don't guess)

Audible gaps are almost always **underrun** (the next fragment isn't generated
when the current finishes playing), NOT seam/edge-silence padding. Prove the
cause before touching code:

1. Stream the voice over HTTP, timestamp every chunk, cluster chunks into
   per-fragment bursts (a >150 ms arrival gap = the server generating the next
   fragment), then simulate playback with the `PIPELINE_LEAD_MS` lead buffer to
   locate where the buffer starves. This is the gap test.
2. Compute **RTF** = generate-wall / audio-seconds. RTF > 1 means generation can
   never keep up on a long utterance — a fixed lead buffer cannot fix it; only
   stage-overlap or full-utterance pre-buffering can. The Charlie hybrid path
   (Chatterbox source + RVC, serialized through one GPU slot) sits at RTF ~1.3
   when healthy; ~1.7+ is GPU degradation — **restart the unit and re-measure**
   before "fixing" anything (see the RTF-2.0 rule above).
3. Sample `nvidia-smi` utilization during a generation: ~26% mean util. This
   looks like 74% free headroom but **it is not** — see the dead-ends below.

Punctuation only moves *where* seams land, never RTF. The chunker breaks on
sentence-enders (`. ! ?`); a dash is a pause (real injected silence), not a
break — see `chunking.split_fragments` / `DASH_PAUSE_MS`.

### RTF / GPU-idle: measured dead-ends (do not re-attempt)

The Charlie path is RTF ~1.1–1.3 healthy. Two "obvious" ways to reclaim the
~26%-util idle were measured and **rejected** — don't rebuild them:

- **Stage-overlap (RVC while next source generates): not worth it.** The
  per-fragment split is **Chatterbox source-gen 89% / RVC+resample+ffmpeg 11%**.
  Overlapping the two GPU stages hides only the 11% (ideal RTF 0.96 vs 1.08).
  Not worth destabilizing the `Semaphore(1)` + watchdog.
- **Two concurrent Chatterbox workers: actively worse.** Spike (two model
  instances, parallel `generate()`), measured twice: **0.75x and 0.90x** —
  concurrent always ran *slower* than sequential. The idle is latency bubbles
  *between* tiny dependent autoregressive T3 kernels, not free compute; a second
  CUDA stream contends for SMs/bandwidth instead of filling them. `nvidia-smi`
  util% is NOT exploitable headroom for autoregressive decode.

- **torch.compile on T3: slower.** Spike (`torch.compile(m.t3, ...)`,
  reduce-overhead and default, dynamic=True): **0.88x** both. The autoregressive
  sampling loop + growing KV cache force graph breaks; compile/dynamic machinery
  adds net cost. Don't retry compile on the whole T3 module.

Structural why (from the spike): `t3.tfmr` is an HF `LlamaModel` forced onto
**manual (eager) attention** because Chatterbox requests `output_attentions=True`
for its alignment hook (the same hook that pins transformers to 4.46.3). So every
T3 step runs slow attention, and `cfg_weight` makes it **two** forward passes per
step (cond + uncond). Those are the real costs — not anything parallelism or
compile can touch.

Levers not yet tried (each a quality/risk tradeoff, needs its own spike):
- **Lower/disable `cfg_weight`** — skips the uncond pass (~2x decode), but
  changes voice adherence/emotion; A/B before shipping.
- **Batch fragments into one `generate()`** — widens each kernel instead of
  adding a contending stream; unverified chatterbox-streaming support.
- **Cap T3 max decode tokens** (samples up to 1000/fragment) if it over-generates.

Otherwise treat RTF ~1.1 as the floor and make playback gapless by
**pre-buffering** (length-proportional lead or whole utterance), not by chasing
throughput. Injected dash pauses also add free buffer. The banked win is Charlie
`speed` 1.1 (gapless), not a throughput gain.
