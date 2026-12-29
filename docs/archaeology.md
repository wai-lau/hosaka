# Decisions

Owner decisions about this repo, newest first: when, what was decided, and why.
The design they led to is in `ARCHITECTURE.md`.

| When | Decision | Why |
|---|---|---|
| 2026-12-29 | One test load of Qwen that leaves 2.8 GB of the 5070 Ti for Charlie, with Charlie loaded beside it, late at night and only while the machine is otherwise idle; Qwen goes back to normal afterwards. | The owner wants the measured slowdown before deciding whether Charlie should stay on the card beside Qwen. |
| 2026-12-29 | In homo Charlie stays loaded like nicole: it steps aside for Qwen or a game and comes back by itself once the 5070 Ti has room, never pushing either off. | The owner asked for Charlie and nicole both loaded all the time; the slim build leaves room for it. |
| 2026-12-29 | Charlie's Chatterbox runs slim: T3 and the flow in fp16, the reference-clip parts on the CPU; the fp32 build stays one setting away for some days. | The owner chose it by ear over a light Piper copy; it keeps the sound and knobs and takes Charlie from 5.4 to about 3.1 GB of the 5070 Ti. |
| 2026-12-27 | Qwen taking the 5070 Ti drops Charlie in the running server, not by a restart. | nicole keeps speaking; Qwen gets all but 0.4 GB. |
| 2026-12-26 | homo and lomo load and drop Charlie inside the running server; nicole never restarts. | Measured: a drop frees Charlie's memory in about 1 s (all but the server's 0.4 GB CUDA context), so the old reason for a restart no longer holds. |
| 2026-12-26 | Pin ollama to the RTX 5070 Ti. | In emo it could put layers on the GTX 1660 beside nicole. |
| 2026-12-11 | One model on the 5070 Ti, the last used stays: homo unloads a loaded Qwen model. | Qwen now keeps its server and sessions up all the time. |
| 2026-12-09 | Every TTS route but `/health` needs the gpu-mode token, `/shutdown` included. | The tunnel published the server to the droplet's docker network with no auth. |
| 2026-12-09 | A request that leaves out a voice knob gets that voice's tuned default. | Clients that sent no knobs got generic values, not Charlie's. |
| 2026-12-08 | Agent rules load by need: a core CLAUDE.md, path-scoped rules, procedures as skills. | The core file loads in full every session. |
| 2026-12-08 | Commits are checked for line length, and pushes for private details. | Owner rules for every repo; this one is public. |
| 2026-12-08 | Finished plans and the generated code graph left the tracked tree; specs stay. | The plans are built; the graph is rebuilt on demand. |
| 2026-12-08 | This log replaced the answer log, and owner quotes left the tree and its history. | The repo is public. |
| 2026-12-08 | The droplet login left the tree and its history; scripts read it from `~/.secrets`. | The repo is public. |
| 2026-12-07 | homo first stops an idle Qwen model server; a loaded model or live session still blocks. | An idle server's GPU lock kept Charlie out. |
| 2026-11-27 | A TTS server that stays down goes to the fixer, which restarts it. | The server had been down with nothing noticing. |
| 2026-11-26 | The remote mode strip offers lomo and homo only; it reads unavailable when the home box is down. | nicole is always on: there is no off mode. |
| 2026-11-25 | nicole stays loaded on the GTX 1660 in every GPU mode; only homo adds Charlie. | The reader voice stays on without holding the fast card. |
| 2026-11-09 | Charlie (Chatterbox and RVC) stays whole on the RTX 5070 Ti. | Owner call; RVC also measured fine on the GTX 1660. |
