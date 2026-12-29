# Room for Charlie on the 5070 Ti (hosaka/gpu_room.py): Charlie loads only with room to
# spare and steps aside when a game leaves too little beside it.
import subprocess
import sys
from pathlib import Path

from hosaka import gpu_room
from hosaka.config import CHARLIE_ROOM_MIB, CHARLIE_YIELD_MIB, ENGINE_GPU

REPO = Path(__file__).resolve().parent.parent


def _smi(tmp_path: Path, body: str) -> Path:
    """A fake nvidia-smi that, like the real one, refuses a query it does not know."""
    p = tmp_path / "nvidia-smi.exe"
    p.write_text(
        "#!/bin/sh\n"
        'echo "$*" >> "$(dirname "$0")/smi.log"\n'
        '[ "$1" = --query-gpu=memory.free ] && [ "$2" = --format=csv,noheader,nounits ] '
        '&& [ "$3" = -i ] || { echo "Invalid combination" >&2; exit 2; }\n'
        f"{body}\n"
    )
    p.chmod(0o755)
    return p


def _cli(tmp_path, smi: Path, verb: str):
    env = {"PATH": "/usr/bin:/bin", "HOSAKA_NVIDIA_SMI": str(smi), "PYTHONPATH": str(REPO)}
    return subprocess.run(
        [sys.executable, "-m", "hosaka.gpu_room", verb],
        capture_output=True,
        text=True,
        env=env,
        cwd=tmp_path,
    )


def test_free_reads_the_charlie_card_by_uuid(tmp_path, monkeypatch):
    smi = _smi(tmp_path, r"printf '11768\r\n'")  # the Windows copy ends lines with CR LF
    monkeypatch.setenv("HOSAKA_NVIDIA_SMI", str(smi))
    assert gpu_room.free_mib() == 11768
    assert (tmp_path / "smi.log").read_text().split()[-1] == ENGINE_GPU["chatterbox"]


def test_no_reading_is_none(tmp_path, monkeypatch):
    monkeypatch.setenv("HOSAKA_NVIDIA_SMI", str(tmp_path / "missing.exe"))
    assert gpu_room.free_mib() is None
    monkeypatch.setenv("HOSAKA_NVIDIA_SMI", str(_smi(tmp_path, "echo '[N/A]'")))
    assert gpu_room.free_mib() is None
    monkeypatch.setenv("HOSAKA_NVIDIA_SMI", str(_smi(tmp_path, "exit 9")))
    assert gpu_room.free_mib() is None


def test_room_and_crowded_thresholds():
    assert gpu_room.has_room(CHARLIE_ROOM_MIB)
    assert not gpu_room.has_room(CHARLIE_ROOM_MIB - 1)
    assert gpu_room.crowded(CHARLIE_YIELD_MIB - 1)
    assert not gpu_room.crowded(CHARLIE_YIELD_MIB)
    # No reading: behave as before the check existed (load, never step aside).
    assert gpu_room.has_room(None)
    assert not gpu_room.crowded(None)


def test_stepping_aside_starts_above_the_drivers_floor():
    # Filling the card, the Windows driver kept 290 to 810 MiB showing free while it moved
    # memory out to system RAM (measured 2026-12-29): a full card must read as crowded.
    assert all(gpu_room.crowded(free) for free in (292, 637, 776, 811))


def test_stepping_aside_cannot_bounce_straight_back():
    # Charlie holds about 2.5 GB idle (measured 2026-12-29); dropping it at the yield line
    # must leave less than the room line, or it would load again on the next round.
    assert CHARLIE_YIELD_MIB + 2500 < CHARLIE_ROOM_MIB


def test_cli_exit_codes(tmp_path):
    fakes = {}
    for name, body in (("lots", "echo 9000"), ("little", "echo 500"), ("none", "exit 3")):
        (tmp_path / name).mkdir()
        fakes[name] = _smi(tmp_path / name, body)
    lots, little, none = fakes["lots"], fakes["little"], fakes["none"]
    assert _cli(tmp_path, lots, "room").returncode == 0
    assert _cli(tmp_path, little, "room").returncode == 1
    assert _cli(tmp_path, lots, "crowded").returncode == 1
    r = _cli(tmp_path, little, "crowded")
    assert r.returncode == 0 and "500 MiB" in r.stdout
    assert _cli(tmp_path, none, "room").returncode == 0
    r = _cli(tmp_path, none, "crowded")
    assert r.returncode == 1 and "unreadable" in r.stdout
    assert _cli(tmp_path, lots, "bogus").returncode == 2
