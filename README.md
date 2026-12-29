# hosaka

Local near-real-time text to speech for one user, in English. It runs under WSL2 on a
Blackwell RTX 5070 Ti, with a GTX 1660 as a second card.

- `ARCHITECTURE.md`: the design (engines, request path, GPU modes, remote access).
- `docs/API.md`: the HTTP and WebSocket API.
- `docs/archaeology.md`: decisions and the reasons for them.
- `docs/superpowers/specs/`: the original design specs, kept as a record.

## Voices

The server offers three voices:

| Voice | Engine | Notes |
|-------|--------|-------|
| `nicole` | Kokoro, on the GTX 1660 | Realtime: first audio in well under a second. Always on. |
| `glados` | Piper, on the CPU | Pretrained character voice. |
| `charlie` | Chatterbox clone, then RVC, on the 5070 Ti | Quality mode: about 4 to 5 s to first audio. Loads only in GPU mode `homo`. |

You can also clone any reference clip with Chatterbox (`:clone <id|path>`), and bake a voice
from a text description once with Parler (`hosaka-bake`), then clone that.

## Install (WSL2, Blackwell sm_120)

Rules that keep the box working:

- Use the setup scripts. Their install order and version pins matter: torch from the
  cu128 index first, then the TTS packages with `--no-deps`, Chatterbox on
  `transformers==4.46.3`.
- Never trust `torch.cuda.is_available()` on its own. Run `scripts/verify_gpu.py`, which does
  a real matmul and should print capability `(12, 0)`.
- Install only `pulseaudio-utils` (the client). Never `apt install pulseaudio`: the daemon
  breaks WSLg audio.
- Never install Linux GPU drivers or the `cuda` / `cuda-drivers` packages inside WSL. The GPU
  comes through the Windows driver.

Each engine has its own venv, so their dependencies never meet:

| Venv | Recipe | What it runs |
|------|--------|--------------|
| `.venv-server` | `bash scripts/setup_server_venv.sh` | the server: Kokoro and Chatterbox |
| `.venv-bake` | `bash scripts/setup_bake_venv.sh` | the Parler bake CLI only |
| `.venv-piper` | `bash scripts/setup_piper_venv.sh`, then `bash scripts/fetch_glados_model.sh` | the Piper sidecar (CPU, no torch) |
| `.venv-rvc` | `bash scripts/setup_rvc_venv.sh`, then `bash scripts/fetch_rvc_model.sh` | the RVC sidecar (Python 3.10) |
| `.venv-dev` | no script | the non-GPU tests, ruff, and the gpu-mode service (fastapi, uvicorn, httpx, pytest; no torch) |

Also needed: `sudo apt install -y espeak-ng pulseaudio-utils`, and ffmpeg on the **Windows**
side (`winget install Gyan.FFmpeg`) for gapless playback under WSLg. Without it, playback
falls back to buffering each whole utterance. The RVC sidecar also needs ffmpeg in WSL.

Piper and RVC are optional. If a venv or model is missing, that engine is not built
and the rest of the server runs as usual.

Models, voice clips and the pronunciation lexicon live under `~/.local/share/hosaka/` and are
not tracked. A new Piper voice is a model under `~/.local/share/hosaka/piper/<voice>/` plus a
`PIPER_VOICES` entry in `hosaka/config.py`. A new RVC voice is a model, an index and one
`RVC_VOICES` entry.

## Auth

Every server route except `/health` and the `/app/` page needs a bearer token. Put it in
`~/.config/hosaka/gpu-mode.env` as `GPU_MODE_TOKEN=...` (mode 600). The REPL, the server and
the gpu-mode service all read it from there, and `GPU_MODE_TOKEN` in the environment wins.

## Run it as a service

```
cp scripts/systemd/*.service scripts/systemd/*.path ~/.config/systemd/user/
systemctl --user daemon-reload
systemctl --user enable --now hosaka-server.service gpu-mode.service hosaka-health.service
loginctl enable-linger "$USER"   # start at WSL boot, no login needed
```

`hosaka-server` runs `scripts/start_server.sh` on `127.0.0.1:8123`. `hosaka-health` checks
it every minute and reports a server that stays down. `hosaka-tunnel` and
`hosaka-lexicon-sync` are for remote use (see `ARCHITECTURE.md`, "Remote / web access").

## Use

```
.venv-server/bin/python -m hosaka.cli.repl
```

Type a line and press Enter to hear it. If the server is down, the REPL starts or waits for
the systemd unit. It spawns its own server only when no unit is installed.

The line is edited with readline: arrow keys and Ctrl-A / Ctrl-E move, Up and Down recall
history (kept in `~/.local/share/hosaka/repl_history`), Ctrl-C drops the line and Ctrl-D quits.

| Command | What it does |
|---------|--------------|
| `:voice <name> [text]` | Switch voice. The backend comes from the voice list; any text after the name is spoken at once. |
| `:clone <id\|path>` | Clone a library clip, or add a WAV and clone it. |
| `:backend kokoro\|chatterbox\|piper\|rvc` | Force a backend (rarely needed). |
| `:exag` `:cfg` `:temp` `:speed` `:vol <0-100>` | Tune. The first three are Chatterbox knobs (Charlie too). `:voice` loads the voice's own tuning. |
| `:pron add <word> <respelling>` | Fix a mispronounced word by respelling it (`:pron add colonel kernel`). Also `:pron list` and `:pron rm <word>`. |
| `:voices` | List the voices, marking which ones take the Chatterbox knobs. |
| `:status` | Show the current voice and knob settings. |
| `:help`, `:quit`, `:quit --stop` | Help; quit; quit and stop the server. |

Bake a voice from a description (offline, in the bake venv), then clone it in the REPL with
`:clone calm_brit`:

```
.venv-bake/bin/python -m hosaka.cli.bake \
  "A calm, deep British male voice, very clear audio, moderate pace." \
  --out calm_brit
```

The server also serves a small browser client. Open `http://127.0.0.1:8123/app/#token=<token>`;
the token stays in the page and never reaches the server's logs.

## GPU modes

The 5070 Ti is shared between Charlie and a local LLM (ollama). `scripts/gpu_mode.sh <mode>`
switches it, and the gpu-mode service on `127.0.0.1:8124` exposes the same switch over HTTP.

| Mode | Charlie | ollama | nicole and glados |
|------|---------|--------|-------------------|
| `homo` | kept loaded | stopped | up |
| `lomo` | not loaded | left as it is | up |
| `emo` | not loaded | started | up |
| `idle` | not loaded | stopped | up |

A switch loads or drops Charlie inside the running server, so nicole never drops out. In
`homo`, Charlie makes room when Qwen or a game needs the card and comes back by itself once
the card is free again. It loads only when there is room to spare.
`scripts/gpu_mode.sh status` prints the current mode.

## Realtime vs quality

Measured on the RTX 5070 Ti under WSL2:

Kokoro is the realtime path, with a real-time factor of about 0.04 and the first chunk in
about 60 ms. Chatterbox is the quality path. Its real-time factor is about 0.8, so it runs
faster than realtime, but first audio still takes seconds. Each fragment is generated whole
and then played, which avoids stutter. A short first fragment brings first audio to about
3 to 4 s, and each later fragment is ready before the previous one finishes playing.

## Develop

```
bash scripts/install_hooks.sh                       # once per clone
.venv-dev/bin/python -m pytest -m "not gpu"         # fast suite, no GPU
PYTHONPATH=$PWD .venv-server/bin/python -m pytest -m gpu
bash scripts/smoke_server.sh                        # real server, all four backends
```

Commits run ruff (lint and format) and a line-length check.

## Accepted constraints

- Cloning takes several seconds per line on this hardware.
- No pitch knob. RVC voices set a fixed transpose in their config.
- Chatterbox output carries a Perth watermark that can't be removed. Local use only.
- Parler is the least maintained piece, so it stays isolated in its own venv and runs
  offline only.
