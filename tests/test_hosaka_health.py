# tests/test_hosaka_health.py
#
# scripts/hosaka-health loops forever; each test runs it for a moment with fake curl
# (the server never answers), systemctl (the unit is active, started AGE seconds ago),
# journalctl and notify on PATH, then reads what it logged.
import subprocess
import textwrap
from pathlib import Path

SCRIPT = Path(__file__).resolve().parent.parent / "scripts" / "hosaka-health"


def _run(tmp_path: Path, age: int) -> str:
    bindir = tmp_path / "bin"
    bindir.mkdir()
    fakes = {
        "curl": "printf 000\n",
        "journalctl": "exit 0\n",
        "notify": f'echo "$@" >> "{tmp_path}/notify.log"\n',
        "systemctl": textwrap.dedent("""\
            case "$*" in
              *is-active*) echo active ;;
              *InactiveExitTimestampMonotonic*)
                now=$(awk '{printf "%d", $1 * 1000000}' /proc/uptime)
                echo $(( now - AGE * 1000000 )) ;;
            esac
            """),
    }
    for name, body in fakes.items():
        f = bindir / name
        f.write_text("#!/usr/bin/env bash\n" + body)
        f.chmod(0o755)
    env = {
        "PATH": f"{bindir}:/usr/bin:/bin",
        "HOME": str(tmp_path),
        "XDG_STATE_HOME": str(tmp_path / "xdg"),
        "AGE": str(age),
        "HOSAKA_HEALTH_NOTIFY": str(bindir / "notify"),
        "HOSAKA_HEALTH_EVERY": "0.1",
    }
    proc = subprocess.Popen([str(SCRIPT)], stdout=subprocess.PIPE, text=True, env=env)
    try:
        out, _ = proc.communicate(timeout=2)
    except subprocess.TimeoutExpired:
        proc.kill()
        out, _ = proc.communicate()
    return out


def test_active_unit_still_loading_is_not_down(tmp_path):
    # Type=simple: the unit reads "active" while the models load after a start.
    assert "down:" not in _run(tmp_path, age=30)
    assert not (tmp_path / "notify.log").exists()


def test_active_unit_past_start_grace_is_down(tmp_path):
    assert "down: code=000 unit=active" in _run(tmp_path, age=3600)
    assert "hosaka TTS is down" in (tmp_path / "notify.log").read_text()
