"""Load or drop Charlie (Chatterbox + RVC) inside the running server.

GPU mode homo loads Charlie and the other modes drop it; scripts/gpu_mode.sh calls these
routes, so a switch never restarts the server and nicole (Kokoro, GTX 1660) never stops.

- Loading takes 31 s on a quiet box (80 s live with the CPU busy). It runs in a worker
  thread OUTSIDE the GPU slot, so nicole keeps serving meanwhile, and Charlie is
  published only once it is built and warm.
- Dropping unpublishes first (a new Charlie request gets the "homo" error at once), then
  takes the GPU slot like any request. Every request resolves its engine and joins the
  slot's FIFO line in one step, with no await between, so each Charlie stream already
  playing or waiting finishes before the engines are freed.
- Each switch runs as its own task, shielded from the route: a client that hangs up
  mid-load does not strand a half-built Charlie or skip the free.

Pure: no torch. The build and the free come in a CharlieControl (main.py's torch pair,
or a fake in tests), so this runs in .venv-dev.
"""

import asyncio
from collections.abc import Callable

from fastapi import FastAPI, HTTPException

from hosaka.server.engines.base import CharlieControl, EngineRegistry


def add_charlie_routes(
    app: FastAPI,
    registry: EngineRegistry,
    gpu_queue,
    control: CharlieControl | None,
    auth: list,
    *,
    stop_llm: Callable[[], None],
    on_load_error: Callable[[BaseException], None],
) -> None:
    """GET /charlie, POST /charlie/on, POST /charlie/off. `control` None (the droplet's
    GLaDOS container) makes the switches 501. `on_load_error` sees a failed build first,
    so a fatal CUDA error can still exit the process for a clean respawn."""
    lock = asyncio.Lock()
    loading = False
    running: set[asyncio.Task] = set()  # a task with no reference can be collected

    def state() -> str:
        if registry.chatterbox is not None or registry.rvc is not None:
            return "on"
        return "loading" if loading else "off"

    async def load() -> None:
        nonlocal loading
        async with lock:
            if state() == "on":
                return
            loop = asyncio.get_running_loop()
            loading = True
            try:
                await loop.run_in_executor(None, stop_llm)
                chatterbox, rvc = await loop.run_in_executor(None, control.load)
            finally:
                loading = False
            registry.chatterbox, registry.rvc = chatterbox, rvc

    async def drop() -> None:
        async with lock:
            chatterbox, rvc = registry.chatterbox, registry.rvc
            if chatterbox is None and rvc is None:
                return
            registry.chatterbox = registry.rvc = None
            gpu_queue.force_admit()
            try:
                await gpu_queue.acquire()
            except BaseException:
                gpu_queue.undo_admit()
                raise
            try:
                loop = asyncio.get_running_loop()
                await loop.run_in_executor(None, control.release, chatterbox, rvc)
            finally:
                gpu_queue.release()

    async def switch(job) -> dict:
        if control is None:
            raise HTTPException(status_code=501, detail="this server cannot switch Charlie")
        task = asyncio.ensure_future(job())
        running.add(task)
        task.add_done_callback(running.discard)
        await asyncio.shield(task)
        return {"charlie": state()}

    @app.get("/charlie", dependencies=auth)
    def charlie():
        return {"charlie": state()}

    @app.post("/charlie/on", dependencies=auth)
    async def charlie_on():
        try:
            return await switch(load)
        except HTTPException:
            raise
        except Exception as exc:
            on_load_error(exc)
            detail = f"Charlie did not load: {exc}"[:200]
            raise HTTPException(status_code=500, detail=detail) from exc

    @app.post("/charlie/off", dependencies=auth)
    async def charlie_off():
        return await switch(drop)
