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
import os
import subprocess
import textwrap
from pathlib import Path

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
          show) cat "{tmp_path}/mainpid" 2>/dev/null;;  # show -p MainPID --value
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
