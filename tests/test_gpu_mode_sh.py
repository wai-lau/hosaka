# tests/test_gpu_mode_sh.py
#
# Modes (always-on nicole): hosaka-server runs in every mode with nicole (Kokoro,
# GTX 1660) + GLaDOS. The mode decides Charlie (Chatterbox + RVC, 5070 Ti) vs ollama:
#   homo -> Charlie loaded, ollama off
#   emo  -> ollama on, Charlie not loaded
#   idle -> ollama off, Charlie not loaded
# The state file $XDG_STATE_HOME/hosaka/charlie ("on"/"off") picks Charlie at server
# start. A switch rewrites it, then asks the running server to load or drop Charlie in
# place (POST /charlie/on|off), so nicole never stops. The script needs the gpu-mode
# token for that; with none (every test above "in place" below) it restarts the server,
# as it did before the in-place switch existed.
import fcntl
import os
import subprocess
import sys
import textwrap
import time
from pathlib import Path

import pytest

from tests.test_qwen_lock import fake_curl

SCRIPT = Path(__file__).resolve().parent.parent / "scripts" / "gpu_mode.sh"


def _fake_bin(tmp_path: Path, ollama: str, hosaka: str, charlie: str | None = None) -> Path:
    """A bin dir with fake `systemctl` + `sudo` on PATH, plus the Charlie state file.

    `systemctl is-active ollama`            -> $ollama (from state file)
    `systemctl --user is-active hosaka...`  -> $hosaka (from state file)
    start/stop/restart mutate the state files and log the verb + unit.
    `sudo X...`                             -> exec X... (so sudo is transparent)
    """
    bindir = tmp_path / "bin"
    bindir.mkdir()
    (tmp_path / "ollama.state").write_text(ollama)
    (tmp_path / "hosaka.state").write_text(hosaka)
    if charlie is not None:
        (tmp_path / "xdg" / "hosaka").mkdir(parents=True)
        (tmp_path / "xdg" / "hosaka" / "charlie").write_text(charlie + "\n")
    sysctl = bindir / "systemctl"
    sysctl.write_text(
        textwrap.dedent(f"""\
        #!/usr/bin/env bash
        args=("$@"); [ "${{args[0]}}" = "--user" ] && unset 'args[0]' && args=("${{args[@]}}")
        verb="${{args[0]}}"; unit="${{args[1]}}"
        case "$unit" in
          *hosaka*) sf="{tmp_path}/hosaka.state";;
          *) sf="{tmp_path}/ollama.state";;
        esac
        case "$verb" in
          is-active) cat "$sf";;
          show)  # show -p MainPID --value hosaka-server | -p ActiveEnterTimestamp ... ollama
            case "$*" in
              *ActiveEnterTimestamp*) cat "{tmp_path}/ollama.since" 2>/dev/null;;
              *) cat "{tmp_path}/mainpid" 2>/dev/null;;
            esac;;
          start|restart)
            # record which Charlie setting the server would boot with
            c=$(cat "{tmp_path}/xdg/hosaka/charlie" 2>/dev/null || echo none)
            echo active > "$sf"; echo "$verb $unit charlie=$c" >> "{tmp_path}/calls.log";;
          stop)  echo inactive > "$sf"; echo "stop $unit"  >> "{tmp_path}/calls.log";;
        esac
    """)
    )
    sudo = bindir / "sudo"
    sudo.write_text('#!/usr/bin/env bash\nexec "$@"\n')
    for f in (sysctl, sudo):
        f.chmod(0o755)
    return bindir


def _run(tmp_path, bindir, arg, **extra):
    env = {
        "PATH": f"{bindir}:/usr/bin:/bin",
        "HOME": str(tmp_path / "home"),
        "XDG_STATE_HOME": str(tmp_path / "xdg"),
        "QWEN_UNLOAD_TIMEOUT": "2",
        # Never the real server on 8123: a test that sends a token talks to fake_server.
        "HOSAKA_URL": "http://hosaka.test",
        **extra,
    }
    return subprocess.run([str(SCRIPT), arg], capture_output=True, text=True, env=env)


def _log(tmp_path) -> str:
    p = tmp_path / "calls.log"
    return p.read_text() if p.exists() else ""


def _charlie(tmp_path) -> str:
    return (tmp_path / "xdg" / "hosaka" / "charlie").read_text().strip()


def _qwen_lock(tmp_path):
    d = tmp_path / "xdg" / "qwen" / "locks"
    d.mkdir(parents=True, exist_ok=True)
    (d / str(os.getpid())).write_text("opencode\n")  # a live pid: this test process


# --- status ---------------------------------------------------------------


def test_status_homo(tmp_path):
    bindir = _fake_bin(tmp_path, ollama="inactive", hosaka="active", charlie="on")
    assert _run(tmp_path, bindir, "status").stdout.strip() == "homo"


def test_status_nicole_only_is_idle(tmp_path):
    bindir = _fake_bin(tmp_path, ollama="inactive", hosaka="active", charlie="off")
    assert _run(tmp_path, bindir, "status").stdout.strip() == "idle"


def test_status_no_state_file_is_idle(tmp_path):
    bindir = _fake_bin(tmp_path, ollama="inactive", hosaka="active")
    assert _run(tmp_path, bindir, "status").stdout.strip() == "idle"


def test_status_emo_with_nicole_up(tmp_path):
    bindir = _fake_bin(tmp_path, ollama="active", hosaka="active", charlie="off")
    assert _run(tmp_path, bindir, "status").stdout.strip() == "emo"


def test_status_emo_with_hosaka_down(tmp_path):
    bindir = _fake_bin(tmp_path, ollama="active", hosaka="inactive", charlie="on")
    assert _run(tmp_path, bindir, "status").stdout.strip() == "emo"


def test_status_flag_on_but_server_down_is_idle(tmp_path):
    bindir = _fake_bin(tmp_path, ollama="inactive", hosaka="inactive", charlie="on")
    assert _run(tmp_path, bindir, "status").stdout.strip() == "idle"


def test_status_mixed(tmp_path):
    bindir = _fake_bin(tmp_path, ollama="active", hosaka="active", charlie="on")
    assert _run(tmp_path, bindir, "status").stdout.strip() == "mixed"


def _server_env(tmp_path, charlie: str, **more) -> subprocess.Popen:
    """A stand-in server process started with HOSAKA_CHARLIE=charlie, named as MainPID."""
    env = {**os.environ, "HOSAKA_CHARLIE": charlie, **more}
    proc = subprocess.Popen(["sleep", "30"], env=env)
    (tmp_path / "mainpid").write_text(f"{proc.pid}\n")
    return proc


def test_status_flag_on_but_server_forced_nicole_only_is_not_homo(tmp_path):
    # Qwen held the GPUs at start: start_server.sh forced HOSAKA_CHARLIE=0, flag stays on.
    bindir = _fake_bin(tmp_path, ollama="inactive", hosaka="active", charlie="on")
    proc = _server_env(tmp_path, "0")
    try:
        assert _run(tmp_path, bindir, "status").stdout.strip() == "idle"
        r = _run(tmp_path, bindir, "homo")
        assert "already homo" not in r.stdout
        assert "restart hosaka-server charlie=on" in _log(tmp_path)
    finally:
        proc.kill()


def test_status_forced_nicole_only_with_ollama_is_emo_not_mixed(tmp_path):
    bindir = _fake_bin(tmp_path, ollama="active", hosaka="active", charlie="on")
    proc = _server_env(tmp_path, "0")
    try:
        assert _run(tmp_path, bindir, "status").stdout.strip() == "emo"
    finally:
        proc.kill()


# --- switches -------------------------------------------------------------


def test_homo_stops_ollama_restarts_hosaka_with_charlie(tmp_path):
    bindir = _fake_bin(tmp_path, ollama="active", hosaka="active", charlie="off")
    r = _run(tmp_path, bindir, "homo")
    assert r.returncode == 0, r.stderr
    log = _log(tmp_path)
    assert "stop ollama" in log
    assert "restart hosaka-server charlie=on" in log
    assert log.index("stop ollama") < log.index("restart hosaka-server")
    assert _charlie(tmp_path) == "on"
    assert _run(tmp_path, bindir, "status").stdout.strip() == "homo"


def test_homo_from_down_server_starts_it(tmp_path):
    bindir = _fake_bin(tmp_path, ollama="inactive", hosaka="inactive")
    r = _run(tmp_path, bindir, "homo")
    assert r.returncode == 0, r.stderr
    assert "hosaka-server charlie=on" in _log(tmp_path)
    assert _run(tmp_path, bindir, "status").stdout.strip() == "homo"


def test_homo_goes_on_beside_a_qwen_session_lock(tmp_path):
    # Qwen's sessions run permanently; only a loaded model holds the 5070 Ti.
    bindir = _fake_bin(tmp_path, ollama="inactive", hosaka="active", charlie="off")
    _qwen_lock(tmp_path)
    r = _run(tmp_path, bindir, "homo")
    assert r.returncode == 0, r.stderr
    assert "restart hosaka-server charlie=on" in _log(tmp_path)


def _qwen_server(tmp_path, bindir, sticky: bool) -> subprocess.Popen:
    """A live Qwen ollama server with a model loaded (see tests/test_qwen_lock.py)."""
    fake_curl(bindir, tmp_path, '{"models":[{"name":"qwen3:30b"}]}', sticky)
    srv = subprocess.Popen(
        ["sleep", "30"], env={"PATH": "/usr/bin:/bin", "OLLAMA_HOST": "127.0.0.1:1"}
    )
    d = tmp_path / "xdg" / "qwen" / "locks"
    d.mkdir(parents=True, exist_ok=True)
    (d / str(srv.pid)).write_text("ollama-server\n")
    return srv


def test_homo_unloads_qwen_model_then_loads_charlie(tmp_path):
    bindir = _fake_bin(tmp_path, ollama="inactive", hosaka="active", charlie="off")
    srv = _qwen_server(tmp_path, bindir, sticky=False)
    try:
        r = _run(tmp_path, bindir, "homo")
        assert r.returncode == 0, r.stderr
        gen = (tmp_path / "generate.log").read_text()
        assert '"model":"qwen3:30b"' in gen and '"keep_alive":0' in gen
        assert "restart hosaka-server charlie=on" in _log(tmp_path)
        assert _charlie(tmp_path) == "on"
        assert srv.poll() is None  # Qwen's server stays up, idle
    finally:
        srv.kill()
        srv.wait()


def test_homo_refused_when_qwen_model_never_unloads(tmp_path):
    bindir = _fake_bin(tmp_path, ollama="inactive", hosaka="active", charlie="off")
    srv = _qwen_server(tmp_path, bindir, sticky=True)
    try:
        r = _run(tmp_path, bindir, "homo")
        assert r.returncode == 1
        assert "qwen" in r.stderr
        assert _log(tmp_path) == ""
        assert _charlie(tmp_path) == "off"
    finally:
        srv.kill()
        srv.wait()


def test_emo_drops_charlie_keeps_nicole_then_starts_ollama(tmp_path):
    bindir = _fake_bin(tmp_path, ollama="inactive", hosaka="active", charlie="on")
    r = _run(tmp_path, bindir, "emo")
    assert r.returncode == 0, r.stderr
    log = _log(tmp_path)
    assert "restart hosaka-server charlie=off" in log
    assert "start ollama" in log
    assert log.index("restart hosaka-server") < log.index("start ollama")  # free VRAM first
    assert "stop hosaka-server" not in log
    assert (tmp_path / "hosaka.state").read_text().strip() == "active"
    assert _run(tmp_path, bindir, "status").stdout.strip() == "emo"


def test_emo_from_idle_does_not_restart_nicole(tmp_path):
    bindir = _fake_bin(tmp_path, ollama="inactive", hosaka="active", charlie="off")
    r = _run(tmp_path, bindir, "emo")
    assert r.returncode == 0, r.stderr
    log = _log(tmp_path)
    assert "hosaka-server" not in log  # nicole keeps serving, no blip
    assert "start ollama" in log


def test_idle_drops_charlie_and_ollama_keeps_nicole(tmp_path):
    bindir = _fake_bin(tmp_path, ollama="active", hosaka="active", charlie="on")
    r = _run(tmp_path, bindir, "idle")
    assert r.returncode == 0, r.stderr
    log = _log(tmp_path)
    assert "stop ollama" in log
    assert "restart hosaka-server charlie=off" in log
    assert "stop hosaka-server" not in log
    assert _charlie(tmp_path) == "off"
    assert _run(tmp_path, bindir, "status").stdout.strip() == "idle"


def test_idle_brings_down_server_back_up(tmp_path):
    bindir = _fake_bin(tmp_path, ollama="active", hosaka="inactive", charlie="off")
    r = _run(tmp_path, bindir, "idle")
    assert r.returncode == 0, r.stderr
    assert "hosaka-server charlie=off" in _log(tmp_path)
    assert (tmp_path / "hosaka.state").read_text().strip() == "active"


def test_emo_while_qwen_holds_gpu_brings_nicole_up(tmp_path):
    # nicole fits beside Qwen on the GTX 1660, so a down server is started
    # (start_server.sh then forces Charlie + GLaDOS off on its own).
    bindir = _fake_bin(tmp_path, ollama="inactive", hosaka="inactive", charlie="on")
    _qwen_lock(tmp_path)
    r = _run(tmp_path, bindir, "emo")
    assert r.returncode == 0, r.stderr
    log = _log(tmp_path)
    assert "restart hosaka-server charlie=off" in log
    assert "start ollama" in log
    assert _charlie(tmp_path) == "off"


def test_homo_already_homo_is_noop(tmp_path):
    bindir = _fake_bin(tmp_path, ollama="inactive", hosaka="active", charlie="on")
    r = _run(tmp_path, bindir, "homo")
    assert r.returncode == 0
    assert _log(tmp_path) == ""
    assert "already" in r.stdout


def test_idle_already_idle_is_noop(tmp_path):
    bindir = _fake_bin(tmp_path, ollama="inactive", hosaka="active", charlie="off")
    r = _run(tmp_path, bindir, "idle")
    assert r.returncode == 0
    assert _log(tmp_path) == ""


# --- lomo -------------------------------------------------------------------


def _asked(tmp_path) -> str:
    return (tmp_path / "xdg" / "hosaka" / "gpu-mode").read_text().strip()


def test_lomo_from_homo_drops_charlie_keeps_nicole(tmp_path):
    bindir = _fake_bin(tmp_path, ollama="inactive", hosaka="active", charlie="on")
    r = _run(tmp_path, bindir, "lomo")
    assert r.returncode == 0, r.stderr
    log = _log(tmp_path)
    assert "restart hosaka-server charlie=off" in log
    assert "stop hosaka-server" not in log
    assert "ollama" not in log  # lomo leaves ollama as it is
    assert _charlie(tmp_path) == "off"
    assert _asked(tmp_path) == "lomo"
    assert _run(tmp_path, bindir, "status").stdout.strip() == "lomo"


def test_lomo_leaves_running_ollama_up(tmp_path):
    bindir = _fake_bin(tmp_path, ollama="active", hosaka="active", charlie="off")
    r = _run(tmp_path, bindir, "lomo")
    assert r.returncode == 0, r.stderr
    assert _log(tmp_path) == ""  # nicole-only already: no blip, ollama kept
    assert _run(tmp_path, bindir, "status").stdout.strip() == "lomo"


def test_lomo_starts_down_server_kokoro_only(tmp_path):
    bindir = _fake_bin(tmp_path, ollama="inactive", hosaka="inactive")
    r = _run(tmp_path, bindir, "lomo")
    assert r.returncode == 0, r.stderr
    assert "hosaka-server charlie=off" in _log(tmp_path)
    assert _run(tmp_path, bindir, "status").stdout.strip() == "lomo"


def test_lomo_survives_server_restart(tmp_path):
    # A crash + systemd/watchdog restart boots from the state files: still lomo,
    # still no Charlie.
    bindir = _fake_bin(tmp_path, ollama="inactive", hosaka="active", charlie="on")
    _run(tmp_path, bindir, "lomo")
    (tmp_path / "hosaka.state").write_text("inactive")
    assert _run(tmp_path, bindir, "status").stdout.strip() == "idle"  # down is not lomo
    (tmp_path / "hosaka.state").write_text("active")
    assert _charlie(tmp_path) == "off"
    assert _run(tmp_path, bindir, "status").stdout.strip() == "lomo"


def test_homo_from_lomo_loads_charlie(tmp_path):
    bindir = _fake_bin(tmp_path, ollama="inactive", hosaka="active", charlie="on")
    _run(tmp_path, bindir, "lomo")
    (tmp_path / "calls.log").unlink()
    r = _run(tmp_path, bindir, "homo")
    assert r.returncode == 0, r.stderr
    assert "restart hosaka-server charlie=on" in _log(tmp_path)
    assert _run(tmp_path, bindir, "status").stdout.strip() == "homo"


def test_idle_from_lomo_is_not_a_noop(tmp_path):
    bindir = _fake_bin(tmp_path, ollama="active", hosaka="active", charlie="off")
    _run(tmp_path, bindir, "lomo")
    r = _run(tmp_path, bindir, "idle")
    assert r.returncode == 0, r.stderr
    assert "stop ollama" in _log(tmp_path)
    assert _run(tmp_path, bindir, "status").stdout.strip() == "idle"


def test_already_lomo_is_noop(tmp_path):
    bindir = _fake_bin(tmp_path, ollama="inactive", hosaka="active", charlie="off")
    _run(tmp_path, bindir, "lomo")
    r = _run(tmp_path, bindir, "lomo")
    assert "already lomo" in r.stdout


# --- in place: the running server loads and drops Charlie -------------------------

TOKEN = {"GPU_MODE_TOKEN": "t0k"}


def fake_server(bindir: Path, tmp_path: Path, charlie: str, post_ok: bool = True) -> None:
    """A fake `curl` playing hosaka-server's /charlie routes at http://hosaka.test.

    GET /charlie answers from server.charlie; POST /charlie/on|off sets it and logs
    "POST /charlie/<x>" to calls.log (or fails like `curl -f` on a 500 when not post_ok).
    A Qwen server's /api/ps answers from ps.json when the test writes one.
    Headers read from stdin (`-H @-`) go to headers.log, the argv to argv.log.
    """
    (tmp_path / "server.charlie").write_text(charlie + "\n")
    curl = bindir / "curl"
    curl.write_text(
        textwrap.dedent(f"""\
        #!/usr/bin/env bash
        echo "$*" >> "{tmp_path}/argv.log"
        method=GET url=
        while [ $# -gt 0 ]; do
          case $1 in
            -X) method=$2; shift ;;
            -m) shift ;;
            -H) [ "$2" = @- ] && cat >> "{tmp_path}/headers.log"; shift ;;
            http*) url=$1 ;;
          esac
          shift
        done
        sf="{tmp_path}/server.charlie"
        case "$method $url" in
          "GET http://hosaka.test/charlie") printf '{{"charlie":"%s"}}\\n' "$(cat "$sf")" ;;
          *"/api/ps") [ -f "{tmp_path}/ps.json" ] || exit 7; cat "{tmp_path}/ps.json" ;;
          "POST http://hosaka.test/charlie/"*)
            {"" if post_ok else "exit 22"}
            to=${{url##*/}}; echo "$to" > "$sf"; echo "POST /charlie/$to" >> "{tmp_path}/calls.log"
            printf '{{"charlie":"%s"}}\\n' "$to" ;;
          *) exit 7 ;;
        esac
    """)
    )
    curl.chmod(0o755)


def test_homo_loads_charlie_in_place_without_a_restart(tmp_path):
    bindir = _fake_bin(tmp_path, ollama="active", hosaka="active", charlie="off")
    fake_server(bindir, tmp_path, "off")
    r = _run(tmp_path, bindir, "homo", **TOKEN)
    assert r.returncode == 0, r.stderr
    log = _log(tmp_path)
    assert "POST /charlie/on" in log
    assert "restart hosaka-server" not in log
    assert log.index("stop ollama") < log.index("POST /charlie/on")  # free the card first
    assert _charlie(tmp_path) == "on"  # a later restart still comes back in homo
    assert _run(tmp_path, bindir, "status", **TOKEN).stdout.strip() == "homo"


def test_lomo_drops_charlie_in_place(tmp_path):
    bindir = _fake_bin(tmp_path, ollama="inactive", hosaka="active", charlie="on")
    fake_server(bindir, tmp_path, "on")
    r = _run(tmp_path, bindir, "lomo", **TOKEN)
    assert r.returncode == 0, r.stderr
    log = _log(tmp_path)
    assert "POST /charlie/off" in log
    assert "restart hosaka-server" not in log
    assert _charlie(tmp_path) == "off"
    assert _run(tmp_path, bindir, "status", **TOKEN).stdout.strip() == "lomo"


def test_emo_frees_charlie_before_starting_ollama(tmp_path):
    bindir = _fake_bin(tmp_path, ollama="inactive", hosaka="active", charlie="on")
    fake_server(bindir, tmp_path, "on")
    r = _run(tmp_path, bindir, "emo", **TOKEN)
    assert r.returncode == 0, r.stderr
    log = _log(tmp_path)
    assert "restart hosaka-server" not in log
    assert log.index("POST /charlie/off") < log.index("start ollama")


def test_a_failed_in_place_switch_falls_back_to_a_restart(tmp_path):
    bindir = _fake_bin(tmp_path, ollama="inactive", hosaka="active", charlie="off")
    fake_server(bindir, tmp_path, "off", post_ok=False)
    r = _run(tmp_path, bindir, "homo", **TOKEN)
    assert r.returncode == 0, r.stderr
    assert "restart hosaka-server charlie=on" in _log(tmp_path)


def test_a_server_started_nicole_only_for_qwen_restarts_for_homo(tmp_path):
    # start_server.sh dropped GLaDOS too while Qwen held the GPUs: only a restart
    # brings it back, so homo restarts rather than loading Charlie in place.
    bindir = _fake_bin(tmp_path, ollama="inactive", hosaka="active", charlie="on")
    fake_server(bindir, tmp_path, "off")
    proc = _server_env(tmp_path, "0", HOSAKA_GLADOS="0")
    try:
        r = _run(tmp_path, bindir, "homo", **TOKEN)
        assert r.returncode == 0, r.stderr
        log = _log(tmp_path)
        assert "restart hosaka-server charlie=on" in log
        assert "POST /charlie" not in log
    finally:
        proc.kill()


def test_status_believes_the_live_server_over_the_flag(tmp_path):
    bindir = _fake_bin(tmp_path, ollama="inactive", hosaka="active", charlie="on")
    fake_server(bindir, tmp_path, "off")
    assert _run(tmp_path, bindir, "status", **TOKEN).stdout.strip() == "idle"
    (tmp_path / "server.charlie").write_text("on\n")
    (tmp_path / "xdg" / "hosaka" / "charlie").write_text("off\n")
    assert _run(tmp_path, bindir, "status", **TOKEN).stdout.strip() == "homo"


def test_status_while_charlie_loads_is_not_homo(tmp_path):
    bindir = _fake_bin(tmp_path, ollama="inactive", hosaka="active", charlie="on")
    fake_server(bindir, tmp_path, "loading")
    assert _run(tmp_path, bindir, "status", **TOKEN).stdout.strip() == "idle"


def test_the_token_file_is_read_and_sent_on_stdin_not_argv(tmp_path):
    bindir = _fake_bin(tmp_path, ollama="inactive", hosaka="active", charlie="off")
    fake_server(bindir, tmp_path, "off")
    cfg = tmp_path / "home" / ".config" / "hosaka"
    cfg.mkdir(parents=True)
    (cfg / "gpu-mode.env").write_text("GPU_MODE_TOKEN=filetok\n")
    r = _run(tmp_path, bindir, "homo")
    assert r.returncode == 0, r.stderr
    assert "POST /charlie/on" in _log(tmp_path)
    assert "Authorization: Bearer filetok" in (tmp_path / "headers.log").read_text()
    assert "filetok" not in (tmp_path / "argv.log").read_text()


def test_a_down_server_is_started_not_switched(tmp_path):
    bindir = _fake_bin(tmp_path, ollama="inactive", hosaka="inactive", charlie="off")
    fake_server(bindir, tmp_path, "off")
    r = _run(tmp_path, bindir, "homo", **TOKEN)
    assert r.returncode == 0, r.stderr
    log = _log(tmp_path)
    assert "hosaka-server charlie=on" in log
    assert "POST /charlie" not in log


# --- keep: Charlie stays loaded in homo, and never pushes -------------------------------


def _keep(tmp_path, free: int | None = 11000, flag="off", flag_age=1000, live="off", **kw):
    """A homo box for `keep`: the 5070 Ti shows `free` MiB (None: unreadable), the server
    answers /charlie with `live`, the charlie flag was written `flag_age` s ago."""
    bindir = _fake_bin(tmp_path, ollama=kw.pop("ollama", "inactive"), hosaka="active")
    flagf = tmp_path / "xdg" / "hosaka" / "charlie"
    flagf.parent.mkdir(parents=True, exist_ok=True)
    flagf.write_text(flag + "\n")
    t = time.time() - flag_age
    os.utime(flagf, (t, t))
    (tmp_path / "xdg" / "hosaka" / "gpu-mode").write_text(kw.pop("asked", "homo") + "\n")
    fake_server(bindir, tmp_path, live, post_ok=kw.pop("post_ok", True))
    smi = bindir / "nvidia-smi.exe"
    smi.write_text("#!/bin/sh\n" + ("exit 3\n" if free is None else f"echo {free}\n"))
    ss = bindir / "ss"  # established connections on the server port, from ss.out
    ss.write_text(f'#!/bin/sh\ncat "{tmp_path}/ss.out" 2>/dev/null; exit 0\n')
    for f in (smi, ss):
        f.chmod(0o755)
    env = {**TOKEN, "HOSAKA_PYTHON": sys.executable, "HOSAKA_NVIDIA_SMI": str(smi), **kw}
    return bindir, env


def _qwen_model_loaded(tmp_path) -> subprocess.Popen:
    """A live Qwen server lock whose /api/ps lists a model (fake_server answers it)."""
    (tmp_path / "ps.json").write_text('{"models":[{"name":"qwen4:35b"}]}\n')
    srv = subprocess.Popen(
        ["sleep", "30"], env={"PATH": "/usr/bin:/bin", "OLLAMA_HOST": "127.0.0.1:1"}
    )
    d = tmp_path / "xdg" / "qwen" / "locks"
    d.mkdir(parents=True, exist_ok=True)
    (d / str(srv.pid)).write_text("ollama-server\n")
    return srv


def test_keep_brings_charlie_back_once_the_card_is_free(tmp_path):
    bindir, env = _keep(tmp_path, free=11000)
    r = _run(tmp_path, bindir, "keep", **env)
    assert r.returncode == 0, r.stderr
    assert "POST /charlie/on" in _log(tmp_path)
    assert "restart" not in _log(tmp_path)
    assert _charlie(tmp_path) == "on"
    assert "Charlie is back (5070 Ti free: 11000 MiB)" in r.stdout


def test_keep_waits_for_room_and_never_pushes(tmp_path):
    bindir, env = _keep(tmp_path, free=3000)  # a game holds most of the card
    r = _run(tmp_path, bindir, "keep", **env)
    assert r.returncode == 0, r.stderr
    assert _log(tmp_path) == ""
    assert _charlie(tmp_path) == "off"
    assert r.stdout == ""  # quiet while it waits: the service logs every round's output


def test_keep_waits_while_a_qwen_model_is_loaded(tmp_path):
    bindir, env = _keep(tmp_path, free=11000)
    srv = _qwen_model_loaded(tmp_path)
    try:
        r = _run(tmp_path, bindir, "keep", **env)
        assert r.returncode == 0, r.stderr
        assert _log(tmp_path) == ""
    finally:
        srv.kill()
        srv.wait()


def test_keep_waits_out_the_hold_after_a_drop(tmp_path):
    # Qwen's take turned the flag off a moment ago: its model may still be loading.
    bindir, env = _keep(tmp_path, flag_age=5)
    assert _run(tmp_path, bindir, "keep", **env).returncode == 0
    assert _log(tmp_path) == ""
    r = _run(tmp_path, bindir, "keep", **env, HOSAKA_KEEP_HOLD_S="2")
    assert "POST /charlie/on" in _log(tmp_path), r.stdout


def test_keep_does_nothing_outside_homo(tmp_path):
    for asked in ("lomo", "emo", "idle"):
        (tmp_path / asked).mkdir()
        bindir, env = _keep(tmp_path / asked, asked=asked)
        r = _run(tmp_path / asked, bindir, "keep", **env)
        assert r.returncode == 0, r.stderr
        assert _log(tmp_path / asked) == ""


def _ollama(tmp_path, up_s: float = 3600, models: str | None = "[]", client: bool = False):
    """The system ollama has been active `up_s` seconds, /api/ps lists `models` (None: no
    answer), and `client` puts an open connection in ss's output."""
    since = time.strftime("%a %Y-%m-%d %H:%M:%S %Z", time.localtime(time.time() - up_s))
    (tmp_path / "ollama.since").write_text(since + "\n")
    if models is not None:
        (tmp_path / "ps.json").write_text('{"models":' + models + "}\n")
    if client:
        (tmp_path / "ss.out").write_text("ESTAB 0 0 127.0.0.1:11434 127.0.0.1:51000\n")


def test_keep_stops_an_idle_ollama_that_came_up_with_linux(tmp_path):
    # homo asks for ollama off, but its unit starts by itself at boot; keep stopped there
    # for days (2026-12-31 to 2027-01-01) with Charlie off.
    bindir, env = _keep(tmp_path, ollama="active")
    _ollama(tmp_path)
    r = _run(tmp_path, bindir, "keep", **env)
    assert r.returncode == 0, r.stderr
    log = _log(tmp_path)
    assert log.index("stop ollama") < log.index("POST /charlie/on")  # free the card first
    assert _charlie(tmp_path) == "on"
    assert "stopped the system ollama" in r.stdout and "Charlie is back" in r.stdout


@pytest.mark.parametrize(
    "why",
    [
        {"models": '[{"name":"gpt-oss:20b"}]'},  # a model is loaded
        {"client": True},  # someone is talking to it
        {"up_s": 60},  # just started, perhaps by hand: given the hold's time
        {"models": None},  # no answer: counted as in use
    ],
)
def test_keep_leaves_an_ollama_that_may_be_in_use_alone(tmp_path, why):
    bindir, env = _keep(tmp_path, ollama="active")
    _ollama(tmp_path, **why)
    assert _run(tmp_path, bindir, "keep", **env).returncode == 0
    assert _log(tmp_path) == ""


def test_keep_leaves_a_loaded_charlie_with_room_alone(tmp_path):
    bindir, env = _keep(tmp_path, free=9000, flag="on", live="on")
    r = _run(tmp_path, bindir, "keep", **env)
    assert r.returncode == 0, r.stderr
    assert _log(tmp_path) == "" and r.stdout == ""


def test_keep_steps_aside_when_a_game_needs_the_room(tmp_path):
    bindir, env = _keep(tmp_path, free=500, flag="on", live="on")
    r = _run(tmp_path, bindir, "keep", **env)
    assert r.returncode == 0, r.stderr
    assert "POST /charlie/off" in _log(tmp_path)
    assert "restart" not in _log(tmp_path)
    assert _charlie(tmp_path) == "off"  # held off, and a restart comes up without it
    assert (tmp_path / "xdg" / "hosaka" / "gpu-mode").read_text().strip() == "homo"
    assert "stepped aside (5070 Ti free: 500 MiB, too little beside it)" in r.stdout


def test_keep_steps_aside_for_a_qwen_model_loaded_beside_it(tmp_path):
    bindir, env = _keep(tmp_path, free=9000, flag="on", live="on")
    srv = _qwen_model_loaded(tmp_path)
    try:
        r = _run(tmp_path, bindir, "keep", **env)
        assert "POST /charlie/off" in _log(tmp_path), r.stdout
        assert "a Qwen model is loaded" in r.stdout
    finally:
        srv.kill()
        srv.wait()


def test_keep_leaves_a_loading_charlie_alone(tmp_path):
    bindir, env = _keep(tmp_path, free=500, flag="on", live="loading")
    assert _run(tmp_path, bindir, "keep", **env).returncode == 0
    assert _log(tmp_path) == ""


def test_keep_with_no_reading_behaves_as_before(tmp_path):
    # No Windows nvidia-smi: load as homo always did, and never step aside on a guess.
    bindir, env = _keep(tmp_path, free=None)
    assert _run(tmp_path, bindir, "keep", **env).returncode == 0
    assert "POST /charlie/on" in _log(tmp_path)
    (tmp_path / "on").mkdir()
    bindir, env = _keep(tmp_path / "on", free=None, flag="on", live="on")
    assert _run(tmp_path / "on", bindir, "keep", **env).returncode == 0
    assert _log(tmp_path / "on") == ""


def test_a_failed_keep_load_is_held_off(tmp_path):
    bindir, env = _keep(tmp_path, post_ok=False)
    r = _run(tmp_path, bindir, "keep", **env)
    assert r.returncode == 0, r.stderr
    assert "did not load" in r.stdout
    assert _charlie(tmp_path) == "off"  # the next try waits out the hold
    assert _run(tmp_path, bindir, "keep", **env).stdout == ""


def test_keep_restarts_a_qwen_time_start_only_with_no_client(tmp_path):
    # The server came up nicole-only while Qwen held the card (no GLaDOS): only a restart
    # brings GLaDOS back, and a restart would cut a connected client.
    bindir, env = _keep(tmp_path)
    proc = _server_env(tmp_path, "0", HOSAKA_GLADOS="0")
    try:
        (tmp_path / "ss.out").write_text("ESTAB 0 0 127.0.0.1:8123 127.0.0.1:5000\n")
        assert _run(tmp_path, bindir, "keep", **env).returncode == 0
        assert _log(tmp_path) == ""
        (tmp_path / "ss.out").write_text("")
        r = _run(tmp_path, bindir, "keep", **env)
        assert "restart hosaka-server charlie=on" in _log(tmp_path), r.stdout
        assert "POST /charlie" not in _log(tmp_path)
    finally:
        proc.kill()


def test_keep_skips_its_round_while_a_switch_runs(tmp_path):
    bindir, env = _keep(tmp_path)
    with open(tmp_path / "xdg" / "hosaka" / "switch.lock", "a") as held:
        fcntl.flock(held, fcntl.LOCK_EX)  # a mode switch is running
        r = _run(tmp_path, bindir, "keep", **env)
        assert r.returncode == 0, r.stderr
        assert _log(tmp_path) == ""
    assert _run(tmp_path, bindir, "keep", **env).returncode == 0
    assert "POST /charlie/on" in _log(tmp_path)


def test_a_mode_verb_waits_for_a_switch_already_running(tmp_path):
    bindir, env = _keep(tmp_path, asked="lomo")
    with open(tmp_path / "xdg" / "hosaka" / "switch.lock", "a") as held:
        fcntl.flock(held, fcntl.LOCK_EX)  # keep is loading Charlie
        envp = {
            "PATH": f"{bindir}:/usr/bin:/bin",
            "HOME": str(tmp_path / "home"),
            "XDG_STATE_HOME": str(tmp_path / "xdg"),
            "HOSAKA_URL": "http://hosaka.test",
            **env,
        }
        verb = subprocess.Popen([str(SCRIPT), "homo"], env=envp, stdout=subprocess.DEVNULL)
        time.sleep(0.5)
        assert verb.poll() is None  # waiting its turn
        assert _log(tmp_path) == ""
    assert verb.wait(timeout=10) == 0
    assert "POST /charlie/on" in _log(tmp_path)


def test_a_qwen_request_while_keep_reads_the_card_wins(tmp_path):
    # Qwen's take writes the flag off on every request: one that lands while keep reads
    # the card must stop the load (here the fake nvidia-smi plays that request).
    bindir, env = _keep(tmp_path)
    flagf = tmp_path / "xdg" / "hosaka" / "charlie"
    (bindir / "nvidia-smi.exe").write_text(f'#!/bin/sh\necho off > "{flagf}"\necho 11000\n')
    r = _run(tmp_path, bindir, "keep", **env)
    assert r.returncode == 0, r.stderr
    assert _log(tmp_path) == ""
    assert _charlie(tmp_path) == "off"
