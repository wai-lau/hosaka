# CLAUDE.md

What every session in the hosaka repo needs. Design: `ARCHITECTURE.md`. Install and use:
`README.md`. HTTP and WebSocket API: `docs/API.md`. Owner decisions:
`docs/archaeology.md`.

## What this is

A local near-real-time TTS tool: one user, English only, on a Blackwell RTX 5070 Ti
(plus a GTX 1660) under WSL2. A FastAPI server keeps Kokoro (realtime presets) and
Chatterbox (cloning) in VRAM and drives two sidecars: Piper on CPU (GLaDOS) and RVC on
GPU (Charlie). A REPL client streams PCM to the speakers, and an offline Parler "bake"
CLI designs voices from text.

## Where the other rules are

Rules for one part of the tree load on their own when a matching file is read or edited
(`.claude/rules/`):

- `venvs.md`: install order and version pins (setup scripts, `pyproject.toml`).
- `engines.md`: Chatterbox, RVC, Piper, the offered voices, GPU placement
  (`hosaka/server/engines/`, `hosaka/config.py`).
- `server.md`: the GPU-slot guards, one slot per card (`hosaka/server/app.py`).
- `services.md`: systemd units, GPU modes, the droplet (`scripts/`, `deploy/`).

Procedures are skills (`.claude/skills/`): `diagnose-audio-gaps` for gaps, stutter, a
slow voice, or any idea for a speed-up.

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
  import one from the server.

## Always

- Never install or upgrade a package in a venv by hand. The recipes are
  `scripts/setup_*_venv.sh`; their order and pins are load-bearing (torch cu128 first,
  Chatterbox on `transformers==4.46.3`, Parler isolated, RVC on Python 3.10).
- Never trust `torch.cuda.is_available()`: run `scripts/verify_gpu.py` (a real matmul).
- Audio is float32 LE PCM, 24 kHz, mono, everywhere. Resample at the engine boundary if
  a model differs.
- No Unicode emoji anywhere (code, comments, commits, docs). Plain text only.
- Personal voice data, models and the lexicon live under `~/.local/share/hosaka/`
  (untracked). Only the sample seeds under `hosaka/sample_voices/` are committed.
- Gaps, stutter or a slow voice: measure before touching code. One slow reading means
  restart the unit and re-measure, not "fix" the model.

## This checkout is production

The systemd user units (`hosaka-server`, `gpu-mode`, `hosaka-health`, `hosaka-tunnel`,
`hosaka-lexicon-sync`) run straight from this working tree: a script is live at its next
run, Python at the next server restart.

- Never spawn a second server on `127.0.0.1:8123`: the unit owns the port, and a spawn
  that races it orphans and squats the port.
- nicole is always on. Only GPU mode homo loads Charlie; a switch loads or drops it
  inside the running server, and in homo `gpu_mode.sh keep` (run by the gpu-mode
  service) brings it back after Qwen or a game, never pushing either off the card.
- Code baked into the droplet's GLaDOS image (`normalize.py`, `main_piper.py`,
  `Dockerfile.piper`) reaches it only on a rebuild: after pushing such a change, run
  `scripts/update_glados_droplet.sh`.
- The droplet login is never written in this repo: scripts get it from
  `scripts/droplet_host.sh` (`HOSAKA_DROPLET`, else `DROPLET` in `~/.secrets`).

## Checks

- Hooks: `bash scripts/install_hooks.sh` on a fresh clone. At commit,
  `.pre-commit-config.yaml` runs `ruff` (lint + format, `pyproject.toml`) and
  `line-length-check`; at push, `scripts/git-hooks/pre-push` runs `public-leak-check`.
- Lines stay within 100 characters (markdown table rows 160). The hook checks staged
  added lines; this file and the files under `.claude/` must pass
  `line-length-check --all`.
- Before committing: `.venv-dev/bin/ruff check --fix`, `.venv-dev/bin/ruff format`, and
  the non-GPU suite green.
- End to end: `bash scripts/smoke_server.sh` starts the real server, hits all four
  backends (Kokoro, Chatterbox, Piper/GLaDOS, RVC/Charlie), plays through `pacat`, and
  shuts down. `scripts/benchmark_latency.py` gates the Kokoro realtime path (<1 s first
  chunk) and reports Chatterbox quality-mode timing.
