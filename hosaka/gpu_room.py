"""Room for Charlie on the RTX 5070 Ti, read from the Windows nvidia-smi.

Charlie stays loaded in GPU mode homo, but never pushes another program (a game) off the
card: it loads only with CHARLIE_ROOM_MIB free and steps aside when less than
CHARLIE_YIELD_MIB is left beside it (config.py has the measurements behind both).
scripts/gpu_mode.sh (`keep`) and scripts/start_server.sh ask through the command line:

    python -m hosaka.gpu_room room      exit 0: room to load Charlie
    python -m hosaka.gpu_room crowded   exit 0: too little left beside a loaded Charlie

Each prints the reading. With no reading (no Windows nvidia-smi, a timeout), `room` says
yes and `crowded` says no: Charlie then behaves as it did before this check existed.

Always the Windows copy of nvidia-smi: each run of the Linux one leaves objects in the
Windows driver until Windows restarts. HOSAKA_NVIDIA_SMI overrides it (tests). Pure: no
torch, safe in .venv-dev.
"""

import os
import subprocess
import sys
from collections.abc import Callable

from hosaka.config import CHARLIE_ROOM_MIB, CHARLIE_YIELD_MIB, ENGINE_GPU

NVIDIA_SMI = "/mnt/c/Windows/System32/nvidia-smi.exe"


def free_mib(uuid: str = ENGINE_GPU["chatterbox"], run: Callable = subprocess.run) -> int | None:
    """Free memory on the card with this UUID, in MiB; None when it cannot be read."""
    cmd = [
        os.environ.get("HOSAKA_NVIDIA_SMI", NVIDIA_SMI),
        "--query-gpu=memory.free",
        "--format=csv,noheader,nounits",
        "-i",
        uuid,
    ]
    try:
        out = run(cmd, capture_output=True, text=True, timeout=15, check=True).stdout
        return int(out.strip())
    except (OSError, subprocess.SubprocessError, ValueError):
        return None


def has_room(free: int | None) -> bool:
    return free is None or free >= CHARLIE_ROOM_MIB


def crowded(free: int | None) -> bool:
    return free is not None and free < CHARLIE_YIELD_MIB


def main(argv: list[str] | None = None, read: Callable[[], int | None] = free_mib) -> int:
    args = sys.argv[1:] if argv is None else argv
    if args not in (["room"], ["crowded"]):
        print("usage: python -m hosaka.gpu_room {room|crowded}", file=sys.stderr)
        return 2
    free = read()
    shown = "unreadable" if free is None else f"{free} MiB"
    print(f"5070 Ti free: {shown}")
    yes = has_room(free) if args == ["room"] else crowded(free)
    return 0 if yes else 1


if __name__ == "__main__":
    sys.exit(main())
