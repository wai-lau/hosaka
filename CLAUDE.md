# CLAUDE.md

Rules for working in the hosaka repo. Design: `ARCHITECTURE.md`. Install and use:
`README.md`. HTTP and WebSocket API: `docs/API.md`. Owner decisions:
`docs/archaeology.md`.

## What this is

A local near-real-time TTS tool: one user, English only, on a Blackwell RTX 5070 Ti
(plus a GTX 1660) under WSL2. A FastAPI server keeps Kokoro (realtime presets) and
Chatterbox (cloning) in VRAM and drives two sidecars: Piper on CPU (GLaDOS) and RVC on
GPU (Charlie). A REPL client streams PCM to the speakers, and an offline Parler "bake"
CLI designs voices from text.

## Environments: five venvs, use the right one

| Venv | Holds | Use for |
|------|-------|---------|
| `.venv-dev` | pytest, pydantic, numpy, fastapi, httpx (NO torch) | the fast non-GPU test suite |
| `.venv-server` | torch cu128 + Kokoro + Chatterbox + server deps | running the server, GPU tests |
| `.venv-bake` | torch cu128 + Parler (pinned old transformers) | the bake CLI only |
| `.venv-piper` | piper-tts + onnxruntime + scipy (CPU, NO torch) | the Piper sidecar only |
| `.venv-rvc` | python3.10 (uv); torch cu128 + rvc-python + fairseq-git | the RVC sidecar only |

- Non-GPU suite: `.venv-dev/bin/python -m pytest -m "not gpu"`
- GPU tests: `PYTHONPATH=$PWD .venv-server/bin/python -m pytest -m gpu`
- GPU-touching code (the engines: torch, kokoro, chatterbox) imports only in
  `.venv-server`. Pure-logic modules (chunking, library, schemas, replcmd, audio,
  server/app with a FakeEngine) run in `.venv-dev`.
- A sidecar (`piper_sidecar.py`, `rvc_sidecar.py`) runs ONLY in its own venv: never
  import one from the server. Its client (`*_engine.py`, numpy + subprocess only) and
  wire protocol (`*_proto.py`) are pure, and are tested in `.venv-dev` by driving a fake
  sidecar over a real pipe.
- Why the venvs are split: `ARCHITECTURE.md` "Why five venvs".

## Hard rules (each one was learned the hard way)

- **Blackwell sm_120:** install `torch==2.9.1+cu128` from the cu128 index FIRST, then the
  TTS packages `--no-deps`, then re-add the non-torch deps. Never trust
  `torch.cuda.is_available()`: run `scripts/verify_gpu.py` (real matmul, capability
  `(12, 0)`). Recipes: `scripts/setup_server_venv.sh`, `scripts/setup_bake_venv.sh`.
- **Chatterbox needs `transformers==4.46.3`.** Newer (5.x) breaks its alignment hook
  (attention weights come back `None`). Do not bump it in `.venv-server`.
- **Parler needs `protobuf>=4`** (sentencepiece wants the `builder` module). Keep it
  isolated in `.venv-bake`; never let its deps near the server.
- **Piper is CPU-only in `.venv-piper`, isolated by choice.** Its deps happen to match
  the server today, but the server venv must never import piper: it spawns
  `piper_sidecar.py` and talks over the `piper_proto` pipe. Character voices are
  pretrained `.onnx` downloads (no training here): add one with a `PIPER_VOICES` entry
  and `scripts/fetch_glados_model.sh`. Setup: `scripts/setup_piper_venv.sh`.
- **RVC needs Python 3.10 in `.venv-rvc`** (not 3.12), fairseq from git (not the PyPI
  0.12.2 wheel) built with `--no-build-isolation`, `setuptools<81` and `pip<24.1`.
  Recipe: `scripts/setup_rvc_venv.sh`; gate: `scripts/verify_rvc.py` (real conversion,
  capability (12,0), warm RTF). Why: `ARCHITECTURE.md` "Why five venvs".
- **The server never imports rvc-python.** It spawns `rvc_sidecar.py` and talks over the
  `rvc_proto` pipe. `setup_rvc_venv.sh` pre-seeds the HuBERT and rmvpe checkpoints by
  symlink from `~/.local/share/hosaka/rvc/` so rvc-python's auto-download never runs;
  the sidecar takes no `--hubert` / `--rmvpe` args.
- **The RVC sidecar redirects stdout to stderr before any import.** Its stdout is the
  binary frame pipe, and rvc-python and fairseq print on model load. Do not remove the
  redirect.
- **Emotion comes from the RVC source.** RVC keeps the source's delivery and swaps only
  timbre, so a flat source gives a flat character. An expressive character sources from
  a Chatterbox clone of a real clip (Charlie); a Kokoro source must match the character
  (`resolve_source` checks the `af_`/`am_`/`bf_`/`bm_` prefix, American or British
  only). A voice's Chatterbox knobs in `source_params` are defaults a request may
  override; `speed` is the RVC output stretch (ffmpeg `atempo`, so ffmpeg is a sidecar
  runtime dep), not a Chatterbox knob. This is the quality path (~4-5 s to first
  audio), not realtime. Design: `ARCHITECTURE.md` "Character voices 2: RVC"; tuned
  values and their reasons: `hosaka/config.py`.
- **RVC hallucinates phonemes in the source's silent gaps.** Keep `protect` 0.5 and
  `index_rate` 0.3 (global) and the per-voice silence `gate`, which mutes the output
  wherever the source is silent.
- **Charlie's erika model is native 32 kHz; the sidecar resamples to 24k.** Do not
  change the model's synthesis sample rate. A new RVC character is data only: model +
  index + one `RVC_VOICES` entry in `config.py`, like Piper.
- **Offered voices are curated to three:** `nicole` (Kokoro; a display alias for the
  `af_nicole` embedding via `KOKORO_ALIASES`), `glados` (Piper), `charlie` (RVC hybrid).
  Library clips used only as an RVC source (such as `charlie_cb`) stay hidden from the
  listing. The listing's fields (`cb`, `cb_params`, `speed`): `docs/API.md`.
- **Audio:** install only `pulseaudio-utils` (the client). On WSLg, audio plays on the
  Windows side (`ffplay.exe` via ffmpeg, or a buffered `SoundPlayer` fallback) because
  the RDP bridge adds static to in-WSL playback; `pacat` is the native-Linux path. See
  `make_player` in `hosaka/audio.py`.
- **Chatterbox is quality mode, about 4 s to first audio, by design** (measured RTF
  ~0.8). It delivers each fragment whole: do not "optimize" it into per-chunk streaming
  within a fragment, which brings the stutter back. Fast first audio comes from the
  fragment-cap ramp (`FIRST_FRAGMENT_MAX_CHARS` / `FRAGMENT_GROWTH` in `config.py`,
  applied in `_fragments_for`); realtime is the Kokoro preset path. Skip bf16 (T3 is
  overhead-bound, no gain; a full cast crashes the s3tokenizer FFT). A lone RTF ~2.0
  reading means the GPU is degrading toward a crash: re-measure after a clean restart,
  don't "fix" the model. Details: `ARCHITECTURE.md` "Realtime vs quality".
- **Two GPUs: place engines by UUID, never by index** (`ENGINE_GPU` in `config.py`):
  torch (fastest-first) and nvidia-smi (PCI order) number the cards oppositely. All of
  Charlie (Chatterbox + the RVC sidecar) sits on the 5070 Ti and Kokoro (nicole) on the
  GTX 1660. Split per engine only, never one model across cards. A slow Charlie is CPU
  contention first (T3 is launch-bound): check `uptime`/`top` before blaming placement.
  Details: `ARCHITECTURE.md` "Two-card placement".

## Conventions

- Audio is float32 LE PCM, 24 kHz, mono, everywhere. Resample at the engine boundary if
  a model differs.
- No Unicode emoji anywhere (code, comments, commits, docs). Plain text only.
- **One request on the GPU at a time** (`hosaka/server/app.py`): `asyncio.Semaphore(1)`
  behind a bounded FIFO wait queue (`_GpuQueue`, cap `MAX_QUEUE`); the rest line up and
  only a full queue returns `503`. Each guard below cures a real outage
  (`ARCHITECTURE.md` "Request path"); keep all four:
  - `try_admit` stays atomic: no `await` between the cap check and the reserve.
  - The executor future is held until done. Never reintroduce an untracked
    `run_in_executor` future.
  - The per-generation watchdog (`GEN_TIMEOUT_S`) stays: a generation with no progress
    for that long is presumed wedged on an uncancellable GPU call (it would hold the
    slot forever), so it triggers `_do_shutdown()` and systemd respawns clean.
  - The slot's release is leased (`_SlotLease`): `lease.take()` is the generator's first
    statement and `release_if_untaken` runs on every route exit path. Without it, a
    client that disconnects while queued leaks the slot until everyone gets `503 busy`
    (2026-09-01).
- Personal voice data lives in `~/.local/share/hosaka/voices` and Piper models in
  `~/.local/share/hosaka/piper/<voice>/` (both untracked). Only the sample seeds under
  `hosaka/sample_voices/` are committed. A missing model or venv degrades gracefully:
  that engine is simply not built.
- `start_server.sh` sets `HF_HUB_OFFLINE=1`: online, Kokoro's hub checks add ~80 s to
  every start. Fetch a new HF model with `HF_HUB_OFFLINE=0` once.

## Services (this checkout is production)

The systemd user units run straight from this working tree, linger-enabled so they
start on WSL boot. Design: `ARCHITECTURE.md` "Running it / startup", "GPU-mode arbiter
service" and "Remote / web access".

- `hosaka-server.service` runs `scripts/start_server.sh` on `127.0.0.1:8123`. Never
  spawn a second server on the port: a spawn that races the unit orphans and squats it,
  breaking the unit. The REPL defers to the unit (waits for it, or starts it with
  `systemctl --user start`) and spawns its own only when no unit exists
  (`_startup_action` in `repl.py`).
- `gpu-mode.service` (`hosaka/server/main_gpu_mode.py` under `.venv-dev`, on
  `127.0.0.1:8124`, no GPU, no torch) arbitrates the 5070 Ti between Charlie and ollama
  by shelling to `scripts/gpu_mode.sh`; `~/bin/homo` and `~/bin/emo` are thin wrappers
  over that script.
- **nicole is always on.** hosaka-server runs in every mode (homo/lomo/emo/idle) with
  nicole + GLaDOS; only homo loads Charlie (Chatterbox + RVC), chosen at server start
  (`hosaka/charlie_state.py`), so a switch in or out of homo restarts the server. Never
  build Chatterbox at import unconditionally again.
- While Qwen holds the GPUs (`scripts/qwen_lock.sh`) homo is refused and the server
  starts nicole-only (no Charlie, no GLaDOS: the droplet serves GLaDOS). An idle Qwen
  server with no model loaded is stopped first.
- `hosaka-health.service` (`scripts/hosaka-health`) sends a down server to the fixer
  (`notify -F`), which restarts it.
- Ollama is a system unit, so `deploy/gpu-mode.sudoers` grants NOPASSWD for exactly
  `systemctl start/stop ollama`. Nothing wider.
- `hosaka-tunnel.service` reverse-forwards ports 8123 and 8124 to the droplet, where
  exec-fn proxies them for remote use.
- GLaDOS is also served on the droplet by the CPU-only `hosaka-piper` container
  (`Dockerfile.piper`, `hosaka.server.main_piper:app`). Code is baked into the image:
  after pushing a change to it (`normalize.py`, `main_piper.py`, `Dockerfile.piper`),
  run `scripts/update_glados_droplet.sh` (pulls `/hosaka`, rebuilds, recreates the
  service). The lexicon is untracked data: `scripts/sync_lexicon.sh` pushes it live
  (`rsync --inplace` keeps the inode, so the container hot-reloads it); the REPL
  `:pron add/rm` pushes at once and `hosaka-lexicon-sync.path` is the backup.
- The droplet login is never written in this repo: scripts get it from
  `scripts/droplet_host.sh` (`HOSAKA_DROPLET`, else `DROPLET` in `~/.secrets`).

## Checks

- Hooks: `bash scripts/install_hooks.sh` on a fresh clone. At commit,
  `.pre-commit-config.yaml` runs `ruff` (lint + format, `pyproject.toml`) and
  `line-length-check`; at push, `scripts/git-hooks/pre-push` runs `public-leak-check`.
- Lines stay within 100 characters (markdown table rows 160). The hook checks staged
  added lines; this file must pass `line-length-check --all CLAUDE.md`.
- Before committing: `.venv-dev/bin/ruff check --fix`, `.venv-dev/bin/ruff format`, and
  the non-GPU suite green.
- End to end: `bash scripts/smoke_server.sh` starts the real server, hits all four
  backends (Kokoro, Chatterbox, Piper/GLaDOS, RVC/Charlie), plays through `pacat`, and
  shuts down. `scripts/benchmark_latency.py` gates the Kokoro realtime path (<1 s first
  chunk) and reports Chatterbox quality-mode timing.

## Audio gaps: measure, don't guess

Audible gaps are almost always underrun (the next fragment is not generated when the
current one finishes playing), not seam or edge-silence padding. Prove the cause before
touching code: the gap test, the RTF arithmetic and the measured dead ends are in
`docs/diagnosing-audio-gaps.md`.

- Do not re-attempt the measured dead ends: stage overlap (RVC while the next source
  generates), two concurrent Chatterbox workers, `torch.compile` on T3.
- The Charlie path runs at RTF ~1.1-1.3 when healthy; ~1.7+ is GPU degradation: restart
  the unit and re-measure before "fixing" anything.
- Treat RTF ~1.1 as the floor and make playback gapless by pre-buffering, not by chasing
  throughput.
- Punctuation only moves where seams land, never RTF: the chunker breaks on `. ! ?`,
  and a dash is a pause (injected silence), not a break.
