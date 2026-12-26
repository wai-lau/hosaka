from collections.abc import Callable, Iterator
from dataclasses import dataclass
from typing import Protocol

import numpy as np


class Engine(Protocol):
    def stream(self, text: str, voice: str, params: dict) -> Iterator[np.ndarray]: ...

    def warmup(self) -> None: ...


@dataclass
class EngineRegistry:
    kokoro: Engine | None = None
    chatterbox: Engine | None = None
    piper: Engine | None = None  # optional CPU sidecar (character voices)
    rvc: Engine | None = None  # optional GPU sidecar (converted character voices)

    def get(self, backend: str) -> Engine | None:
        if backend == "kokoro":
            return self.kokoro
        if backend == "chatterbox":
            return self.chatterbox
        if backend == "piper":
            if self.piper is None:
                raise KeyError("piper backend not available")
            return self.piper
        if backend == "rvc":
            if self.rvc is None:
                raise KeyError("rvc backend not available")
            return self.rvc
        raise KeyError(f"unknown backend: {backend}")

    def warmup_all(self) -> None:
        if self.kokoro is not None:
            self.kokoro.warmup()
        if self.chatterbox is not None:
            self.chatterbox.warmup()
        if self.piper is not None:
            self.piper.warmup()
        if self.rvc is not None:
            self.rvc.warmup()


@dataclass(frozen=True)
class CharlieControl:
    """How a running server builds and frees Charlie (Chatterbox + the RVC sidecar), for
    the in-place GPU-mode switch (hosaka/server/charlie_switch.py). main.py supplies the
    torch-side pair; tests supply fakes.

    load():  build and warm both engines, returning (chatterbox, rvc); rvc may be None
             when RVC is not set up. Frees whatever it built if it fails.
    release(chatterbox, rvc): free their GPU memory and stop the sidecar for good.
    """

    load: Callable[[], tuple[Engine | None, Engine | None]]
    release: Callable[[Engine | None, Engine | None], None]
