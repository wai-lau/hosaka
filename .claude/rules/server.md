---
paths:
  - "hosaka/server/app.py"
  - "hosaka/server/main*.py"
  - "tests/test_server.py"
  - "tests/test_main_piper.py"
---

# Server rules: one request on the GPU at a time

Loaded with the FastAPI app and its entry points. Design: `ARCHITECTURE.md` "Request
path".

The server serializes GPU work with `asyncio.Semaphore(1)` behind a bounded FIFO wait
queue (`_GpuQueue`, cap `MAX_QUEUE`): exactly one request touches the GPU, the rest line
up, and only a full queue returns `503`. Each guard below cures a real outage. Keep all
four:

- `try_admit` stays atomic: no `await` between the cap check and the reserve.
- The executor future is held until done. Never reintroduce an untracked
  `run_in_executor` future.
- The per-generation watchdog (`GEN_TIMEOUT_S`) stays: a generation with no progress for
  that long is presumed wedged on an uncancellable GPU call (it would hold the slot
  forever), so it triggers `_do_shutdown()` and systemd respawns clean. It is what cures
  the silent slot wedge under sustained load.
- The slot's release is leased (`_SlotLease`), because the watchdog only sees a running
  generation: `lease.take()` is the generator's first statement and `release_if_untaken`
  runs on every route exit path. Without it, a client that disconnects while queued
  leaks the slot until everyone gets `503 busy` (2026-09-01).

Also:

- Never build Chatterbox at import unconditionally again: the engine set is chosen at
  server start (`hosaka/charlie_state.py`), and only GPU mode homo loads Charlie.
- Piper is CPU, but for now it still routes through the GPU admission queue.
