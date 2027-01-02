---
paths:
  - "hosaka/server/engines/**"
  - "hosaka/server/app.py"
  - "hosaka/{config,chunking,gpu,cache,audio}.py"
  - "tests/test_*{engine,rvc,piper,gpu,chunking,audio}*.py"
  - "tests/fake_*_sidecar.py"
---

# Voice-engine rules

Loaded with the engines, `app.py`, `config.py`, chunking, GPU placement and playback.
Design: `ARCHITECTURE.md` "Five engines, one decision" and "Two-card placement".

## Sidecars

- A sidecar (`piper_sidecar.py`, `rvc_sidecar.py`) runs ONLY in its own venv. The server
  never imports piper or rvc-python: it spawns the sidecar and talks over the
  `piper_proto` / `rvc_proto` pipe. The client (`*_engine.py`, numpy + subprocess only)
  and the protocol are pure, and are tested in `.venv-dev` with a fake sidecar on a real
  pipe.
- **The RVC sidecar redirects stdout to stderr before any import.** Its stdout is the
  binary frame pipe, and rvc-python and fairseq print on model load. Do not remove the
  redirect. The sidecar takes no `--hubert` / `--rmvpe` args (the checkpoints are
  pre-seeded by `scripts/setup_rvc_venv.sh`).
- A missing model or venv degrades gracefully: that engine is simply not built.

## RVC (Charlie)

- **Emotion comes from the RVC source.** RVC keeps the source's delivery and swaps only
  timbre, so a flat source gives a flat character. An expressive character sources from
  a Chatterbox clone of a real clip (Charlie); a Kokoro source must match the character
  (`resolve_source` checks the `af_`/`am_`/`bf_`/`bm_` prefix, American or British
  only). A voice's Chatterbox knobs in `source_params` are defaults a request may
  override; `speed` is the RVC output stretch (ffmpeg `atempo`, `hosaka/tempo.py`, so
  ffmpeg is a sidecar runtime dep), not a Chatterbox knob. Charlie's source never gets a
  speed: the Chatterbox engine stretches a fragment only for a speed sent to it. This is
  the quality path (about 1.4 s to first audio since 2027-01-02), not realtime. Design:
  `ARCHITECTURE.md` "Character voices 2: RVC"; tuned values and their reasons: the
  comments in `hosaka/config.py`.
- **RVC hallucinates phonemes in the source's silent gaps.** Keep `protect` 0.5 and
  `index_rate` 0.3 (global) and the per-voice silence `gate`, which mutes the output
  wherever the source is silent.
- **Charlie's erika model is native 32 kHz; the sidecar resamples to 24k.** Do not
  change the model's synthesis sample rate. A new RVC character is data only: model +
  index + one `RVC_VOICES` entry in `config.py`, like Piper.

## Chatterbox

- **Quality mode: each fragment whole, by design** (RTF about 0.3 since 2027-01-02). It delivers
  each fragment whole: do not "optimize" it into per-chunk streaming within a fragment,
  which brings the stutter back. Fast first audio comes from the fragment-cap ramp
  (`FIRST_FRAGMENT_MAX_CHARS` / `FRAGMENT_GROWTH` in `config.py`, applied in
  `_fragments_for`); realtime is the Kokoro preset path. Details: `ARCHITECTURE.md`
  "Realtime vs quality".
- Skip bf16: T3 is overhead-bound (no gain) and a full cast crashes the s3tokenizer FFT.
- **T3's alignment spy is skipped** (`CHATTERBOX_SKIP_ALIGNMENT_SPY`): chatterbox-streaming
  hooks layer 9 on every call and never lets go, and forces slow attention in every layer,
  for a check it never runs. `skip_alignment_spy` keeps the spy when the installed
  package calls that check. Numbers: `docs/rtf-dead-ends.md`.
- **T3's decode loop is a replayed CUDA graph** (`CHATTERBOX_T3_GRAPH`, `t3_graph.py`): it
  copies chatterbox-streaming 0.1.3's sampling, so a package upgrade means checking it
  against the package's `T3.inference` (same seeds: likeness, pitch, the recognizer).
- **S3Gen's flow estimator runs as CUDA graphs** (`CHATTERBOX_S3GEN_GRAPH`, `s3gen_graph.py`),
  one per 128-frame bucket, the input padded with masked zeros. That holds only while the
  estimator is causal with per-frame norms: check padded against plain after an upgrade.
  Warm-up captures the buckets and prepares every library voice, so the first request after
  a load pays for neither (it cost ~2 s of first sound).
- **Chatterbox runs slim** (`CHATTERBOX_SLIM`): T3 and S3Gen's flow in fp16 on the card,
  the vocoder fp32, and everything that only reads the reference clip (s3tokenizer,
  speaker and voice encoders) stays on the CPU, used once per voice. Keep the vocoder and
  the s3tokenizer in fp32. A change here is checked by ear against the files in
  `.archaeology/charlie-small/` (same seed: same length, likeness 1.00).
- **S3Gen gets only speech tokens in its vocabulary** (`_keep_speech_tokens_in_vocab`):
  T3 can sample an id past the 6561 speech tokens, and S3Gen's embedding then made a
  device-side assert that killed the CUDA context. Keep the filter.
- Two things once read as a GPU degrading toward a crash were Chatterbox's own: the hook
  leak (slower with every line) and the out-of-vocabulary token (the gather assert), both
  fixed 2027-01-02. A slow reading now: re-measure after a clean restart, don't "fix" the
  model. Gaps or a slow voice: use the `diagnose-audio-gaps` skill before changing code.

## Voices and placement

- **Offered voices are curated:** `nicole` and `emma` (Kokoro; display aliases
  for `af_nicole` and `bf_emma` via `KOKORO_ALIASES`; the id's first letter picks the
  pronunciation, one model), `glados` (Piper), `charlie` (RVC hybrid),
  `clank_cb` (a Chatterbox library clone). Library clips used only as an RVC source (such
  as `charlie_cb`) stay hidden from the listing. The listing's fields (`name`, `cb`,
  `cb_params`, `speed`): `docs/API.md`. A voice's own sounds (`VOICE_SOUNDS`, Clank's
  laugh for `[laugh]`) are personal recordings under `SOUNDS_DIR`, never in git.
- **Two GPUs: place engines by UUID, never by index** (`ENGINE_GPU` in `config.py`):
  torch (fastest-first) and nvidia-smi (PCI order) number the cards oppositely. All of
  Charlie (Chatterbox + the RVC sidecar) sits on the 5070 Ti and Kokoro (nicole) on the
  GTX 1660. Split per engine only, never one model across cards. A slow Charlie is CPU
  contention first (T3 is launch-bound): check `uptime`/`top` before blaming placement.
- **Playback:** on WSLg, audio plays on the Windows side (`ffplay.exe` via ffmpeg, or a
  buffered `SoundPlayer` fallback) because the RDP bridge adds static to in-WSL
  playback; `pacat` is the native-Linux path. See `make_player` in `hosaka/audio.py`.
