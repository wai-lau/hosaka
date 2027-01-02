# hosaka HTTP / WS API

Base URL: `http://127.0.0.1:8123` (loopback only). Also reachable remotely as the
`/hosaka` page inside exec-fn (`https://wai-lau.net/hosaka`), which reverse-proxies
the WebSocket over an SSH tunnel and gates it behind that app's auth. PCM is
float32 LE, 24 kHz, mono everywhere.

## Auth
Every route except `/health` and the `/app/` page needs the gpu-mode token, the
`GPU_MODE_TOKEN` in `~/.config/hosaka/gpu-mode.env` (an environment variable of the same
name wins). Send `Authorization: Bearer <token>`. Without it, HTTP routes answer `401`
and the WebSocket handshake is refused. A browser can't set headers on a WebSocket, so it
can send the subprotocol `bearer.<token>` instead. The server checks the token in constant
time. With no token configured, every call gets `401`. The REPL, the scripts and exec-fn
read the token from the same places (`hosaka/auth.py`).

## GET /health
`{"status": "ok"}` once the models are loaded and warmed. Open without a token, so
health checks need no secret.

## GET /v1/voices
List of `{id, backend, source, description, name, cb, cb_params, speed}`. `backend` is
`kokoro` (presets), `chatterbox` (cloneable library clips), `piper` or `rvc` (character
voices). `source` is `preset|recording|bake|kokoro|piper|rvc`. `description` is a short
blurb (preset character, or the bake prompt). `name` is what a voice list shows people,
such as `Clank (full sound)`; null means show the id.

`cb` is true when generation runs through Chatterbox, so the `exaggeration`,
`cfg_weight` and `temperature` knobs apply. For an RVC voice whose source is a
Chatterbox clone, or a library clip whose entry saves its own knobs, `cb_params` holds
its default values for those knobs (a request that leaves a knob out gets that value),
and `speed` is the voice's default output speed (an RVC voice's, or one a library clip's
entry saves, such as Clank's 1.2); both are null for other voices. A
client preloads
them when the voice is selected, so the knobs start at the character's defaults. Library
clips used only as an RVC source (such as `charlie_cb`) are not listed. The REPL's
`:voices` prints two columns: the name, then `cb` or `non-cb`.

## POST /v1/audio/speech
Request body:
```json
{
  "input": "text to speak",
  "backend": "piper | kokoro | chatterbox | rvc",
  "voice": "glados | nicole | emma | charlie | <library voice id>",
  "params": {"exaggeration": 0.5, "cfg_weight": 0.4,
             "temperature": 0.8, "speed": 1.0}
}
```
`backend` and `voice` default to `piper` / `glados`. Every `params` knob is optional and
clamped to its range. A knob left out takes the voice's tuned default (for Charlie, its
Chatterbox values and speed from `/v1/voices`); for a voice with none, the values shown
above. A knob that is sent always wins.
A sound tag in `input`, `[laugh]` or `[evil laugh]` (any case or spacing), plays the
voice's own recording there, unstretched (Clank has a laugh); a voice without one leaves
the tag out silently. Any other bracket is read as text.
Response: `200`, `Content-Type: application/octet-stream` — a chunked stream of
raw float32 LE PCM (24 kHz mono). Concatenate chunks and play, or pipe to a PCM
player. `400` for an unknown backend/voice. `503` only when the request queue is
full: requests normally wait in a bounded FIFO for their card's GPU slot rather
than being rejected. nicole and GLaDOS share one slot and Charlie has the other, so they
never wait for each other.

## WS /v1/audio/stream
Persistent-session variant for a web client. Send one JSON message per utterance
(same shape as `POST /v1/audio/speech`). The server replies with:
- a `{"type":"start"}` text frame,
- N binary frames of raw float32 LE PCM (24 kHz mono),
- a `{"type":"end"}` text frame.

A malformed / unknown-voice / over-cap request gets `{"type":"error","detail":…}`
and the socket stays open for the next utterance. Same `_GpuQueue` admission and
GPU serialization as the HTTP route.

## GET /app/
A bundled browser demo client — voice dropdown (with descriptions), param
sliders, and an AudioWorklet PCM player driving the WebSocket. Reference /
local-test UI; same-origin, so no CORS needed. Open it as `/app/#token=<token>`: the page
reads the token from the URL fragment, which the browser never sends to the server.

## GET /charlie
`{"charlie": "on"|"off"|"loading"}`: whether Charlie (Chatterbox + RVC) is loaded in this
server. Needs the token.

## POST /charlie/on, POST /charlie/off
Load or drop Charlie in the running server; `scripts/gpu_mode.sh` calls these for GPU mode
homo and for leaving it. Both need the token, are idempotent and answer like
`GET /charlie` once done. `on` builds and warms Charlie outside the GPU slot (31 to 80 s;
nicole keeps serving), then publishes it; a failed build answers 500 and leaves Charlie off.
`off` refuses new Charlie requests at once, waits for Charlie's GPU slot so a Charlie stream
already playing or queued finishes, then frees the memory. A server built without a
`CharlieControl` (the droplet's GLaDOS container) answers 501.

## POST /shutdown
Signals the server process to exit (used by the REPL `:quit --stop`). Needs the token.
