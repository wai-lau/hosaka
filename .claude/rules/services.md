---
paths:
  - "scripts/*.sh"
  - "scripts/hosaka-health"
  - "scripts/systemd/**"
  - "deploy/**"
  - "hosaka/{gpu_mode,charlie_state}.py"
  - "hosaka/server/main_gpu_mode.py"
  - "hosaka/cli/repl.py"
  - "tests/test_{gpu_mode,gpu_mode_sh,qwen_lock,charlie_off,droplet_host}.py"
---

# Service rules: systemd units, GPU modes, the droplet

Loaded with the scripts, unit files and GPU-mode code. Design: `ARCHITECTURE.md` "Running
it / startup", "GPU-mode arbiter service" and "Remote / web access".

- `hosaka-server.service` runs `scripts/start_server.sh` on `127.0.0.1:8123`,
  linger-enabled so it starts on WSL boot. The REPL defers to the unit (waits for it, or
  starts it with `systemctl --user start`) and spawns its own server only when no unit
  exists (`_startup_action` in `repl.py`): a spawn that races the unit for the port
  orphans and squats it, breaking the unit.
- `start_server.sh` sets `HF_HUB_OFFLINE=1`: online, Kokoro's hub checks add ~80 s to
  every start. Fetch a new HF model with `HF_HUB_OFFLINE=0` once.
- `gpu-mode.service` (`hosaka/server/main_gpu_mode.py` under `.venv-dev`, on
  `127.0.0.1:8124`, no GPU, no torch) arbitrates the 5070 Ti between Charlie and ollama
  by shelling to `scripts/gpu_mode.sh`; `~/bin/homo` and `~/bin/emo` are thin wrappers
  over that script.
- **nicole is always on.** hosaka-server runs in every mode (homo/lomo/emo/idle) with
  nicole + GLaDOS; only homo loads Charlie (Chatterbox + RVC). A switch writes
  `$XDG_STATE_HOME/hosaka/charlie` (read at start, `hosaka/charlie_state.py`), then
  loads or drops Charlie in the running server (`POST /charlie/on|off`); it restarts
  the server only when it cannot ask (no token, server down, a Qwen-forced start).
  lomo is nicole-only with ollama untouched; the last mode asked for is kept in
  `$XDG_STATE_HOME/hosaka/gpu-mode` so status can report it.
- **Charlie stays loaded in homo.** The gpu-mode service runs `gpu_mode.sh keep` every
  30 s: Charlie comes back once Qwen's model is gone and the 5070 Ti has room, and steps
  aside for a Qwen model or a game (`hosaka/gpu_room.py`). Keep it unable to push: it
  loads only with room to spare, waits out the hold after a drop, restarts the server
  only with no client connected, and does nothing outside homo. Mode verbs and `keep`
  share `switch.lock`. In homo it stops the system ollama that comes up with Linux, but
  only after 300 s with no model loaded and no client connected.
- The 5070 Ti holds one of Charlie or a Qwen model (`scripts/qwen_lock.sh`). homo first
  unloads Qwen's model (its server stays up, idle) and is refused if it will not unload.
  While a Qwen model is loaded the server starts nicole-only (no Charlie, no GLaDOS: the
  droplet serves GLaDOS); nicole fits on the GTX 1660 beside Qwen. Qwen locks alone and
  an idle Qwen server do not count.
- `hosaka-health.service` (`scripts/hosaka-health`) sends a down server to the fixer
  (`notify -F`), which restarts it.
- Ollama is a system unit, so `deploy/gpu-mode.sudoers` grants NOPASSWD for exactly
  `systemctl start/stop ollama`. Nothing wider.
- `hosaka-tunnel.service` reverse-forwards ports 8123 and 8124 to the droplet
  (`172.17.0.1`), where exec-fn proxies them: the TTS for remote use, and the owner's
  mode toggle. Both need the token in `~/.config/hosaka/gpu-mode.env` (8123: every route
  but `/health`); a new client reads it with `hosaka/auth.py` or, in exec-fn, `GPU_MODE_TOKEN`.
- **GLaDOS on the droplet:** the CPU-only `hosaka-piper:latest` container
  (`Dockerfile.piper`, no torch, the GLaDOS `.onnx` baked in) runs
  `hosaka.server.main_piper:app` on port 8123. Code is baked into the image, so it
  reaches the droplet only on a rebuild: after pushing a change to it (`normalize.py`,
  `main_piper.py`, `Dockerfile.piper`), run `scripts/update_glados_droplet.sh` (pulls
  `/hosaka`, rebuilds the image, recreates the service).
- **The lexicon is untracked data**, not baked in. `scripts/sync_lexicon.sh` pushes it
  with `rsync --inplace`, which keeps the inode, so the container's read-only bind mount
  hot-reloads it with no restart. The REPL `:pron add/rm` pushes at once
  (`_push_lexicon` in `repl.py`, since its atomic tmp+rename write can dodge a
  single-file inotify watch); `hosaka-lexicon-sync.path` is the backup for manual edits.
- The droplet login is never written in this repo: scripts get it from
  `scripts/droplet_host.sh` (`HOSAKA_DROPLET`, else `DROPLET` in `~/.secrets`).
