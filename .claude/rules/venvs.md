---
paths:
  - "scripts/setup_*_venv.sh"
  - "scripts/verify_*.py"
  - "scripts/fetch_*_model.sh"
  - "pyproject.toml"
  - "uv.lock"
  - "Dockerfile.piper"
  - ".pre-commit-config.yaml"
---

# Venv and install rules

Loaded with the setup scripts and dependency files. Each rule was learned the hard way.
Why the venvs are split: `ARCHITECTURE.md` "Why five venvs".

- **Blackwell sm_120:** install `torch==2.9.1+cu128` from the cu128 index FIRST, then the
  TTS packages `--no-deps`, then re-add the non-torch deps. Never trust
  `torch.cuda.is_available()`: run `scripts/verify_gpu.py` (real matmul, capability
  `(12, 0)`). Recipes: `scripts/setup_server_venv.sh`, `scripts/setup_bake_venv.sh`.
- **Chatterbox needs `transformers==4.46.3`.** Newer (5.x) breaks its alignment hook
  (attention weights come back `None`). Do not bump it in `.venv-server`.
- **Parler needs `protobuf>=4`** (sentencepiece wants the `builder` module). Keep it
  isolated in `.venv-bake`; never let its deps near the server.
- **Piper is CPU-only in `.venv-piper`, isolated by choice.** Its deps happen to match
  the server today, but the server venv must never import piper. Character voices are
  pretrained `.onnx` downloads (no training here): add one with a `PIPER_VOICES` entry
  and `scripts/fetch_glados_model.sh`. Setup: `scripts/setup_piper_venv.sh`.
- **RVC needs Python 3.10 in `.venv-rvc`** (not 3.12), fairseq from git (not the PyPI
  0.12.2 wheel) built with `--no-build-isolation`, `setuptools<81` and `pip<24.1`.
  Recipe: `scripts/setup_rvc_venv.sh`; gate: `scripts/verify_rvc.py` (real conversion,
  capability (12,0), warm RTF). The script pre-seeds the HuBERT and rmvpe checkpoints by
  symlink from `~/.local/share/hosaka/rvc/` so rvc-python's auto-download never runs.
- **Audio packages:** install only `pulseaudio-utils` (the client). The `pulseaudio`
  daemon package breaks WSLg audio.
