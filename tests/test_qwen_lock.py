# tests/test_qwen_lock.py
import subprocess
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parent.parent / "scripts"


def _check(state: Path):
    env = {"PATH": "/usr/bin:/bin", "HOME": str(state / "home"), "XDG_STATE_HOME": str(state)}
    return subprocess.run(
        ["bash", "-c", f". {SCRIPTS}/qwen_lock.sh; refuse_if_qwen_holds_gpu"],
        capture_output=True,
        text=True,
        env=env,
    )


def _lock(state: Path, pid: int) -> Path:
    d = state / "qwen" / "locks"
    d.mkdir(parents=True, exist_ok=True)
    f = d / str(pid)
    f.write_text("opencode\n")
    return f


def _dead_pid() -> int:
    p = subprocess.Popen(["true"])
    p.wait()
    return p.pid


def test_no_locks_dir_starts(tmp_path):
    assert _check(tmp_path).returncode == 0


def test_live_session_lock_alone_does_not_hold(tmp_path):
    # Qwen's sessions run permanently now; a session lock alone does not keep Charlie out.
    sleeper = subprocess.Popen(["sleep", "30"])
    try:
        f = _lock(tmp_path, sleeper.pid)
        r = _check(tmp_path)
        assert r.returncode == 0, r.stderr
        assert f.exists()
        assert sleeper.poll() is None
    finally:
        sleeper.kill()
        sleeper.wait()


def test_dead_lock_is_cleared_and_start_goes_on(tmp_path):
    f = _lock(tmp_path, _dead_pid())
    r = _check(tmp_path)
    assert r.returncode == 0
    assert not f.exists()


def _server(tmp_path: Path, ps_json: str, sticky: bool = False):
    """A live 'ollama server' (sleep with OLLAMA_HOST set) + its ollama-server lock, and a
    fake curl on PATH: GET /api/ps prints the ps state file; POST /api/generate logs its
    body and, unless sticky, empties the ps state (the model unloads)."""
    bindir = tmp_path / "bin"
    bindir.mkdir()
    fake_curl(bindir, tmp_path, ps_json, sticky)
    srv = subprocess.Popen(
        ["sleep", "30"], env={"PATH": "/usr/bin:/bin", "OLLAMA_HOST": "127.0.0.1:1"}
    )
    f = _lock(tmp_path, srv.pid)
    f.write_text("ollama-server\n")
    return srv, f, bindir


def fake_curl(bindir: Path, root: Path, ps_json: str, sticky: bool = False) -> None:
    (root / "ps.json").write_text(ps_json + "\n")
    unload = ":" if sticky else f"echo '{{\"models\":[]}}' > {root}/ps.json"
    curl = bindir / "curl"
    curl.write_text(
        f"""#!/bin/sh
url= data=
while [ $# -gt 0 ]; do
  case $1 in
    -d|--data) data=$2; shift ;;
    -m|-X|-H) shift ;;
    http*) url=$1 ;;
  esac
  shift
done
case $url in
  */api/ps) cat {root}/ps.json ;;
  */api/generate) echo "$url $data" >> {root}/generate.log; {unload}; echo '{{}}' ;;
  *) exit 7 ;;
esac
"""
    )
    curl.chmod(0o755)


def _run(state: Path, bindir: Path, fn: str):
    env = {
        "PATH": f"{bindir}:/usr/bin:/bin",
        "HOME": str(state / "home"),
        "XDG_STATE_HOME": str(state),
        "QWEN_UNLOAD_TIMEOUT": "2",
    }
    return subprocess.run(
        ["bash", "-c", f". {SCRIPTS}/qwen_lock.sh; {fn}"],
        capture_output=True,
        text=True,
        env=env,
    )


def _generate_log(tmp_path: Path) -> str:
    p = tmp_path / "generate.log"
    return p.read_text() if p.exists() else ""


def test_idle_server_does_not_hold_and_is_not_killed(tmp_path):
    srv, f, bindir = _server(tmp_path, '{"models":[]}')
    try:
        r = _run(tmp_path, bindir, "refuse_if_qwen_holds_gpu")
        assert r.returncode == 0, r.stderr
        r = _run(tmp_path, bindir, "unload_qwen_models")
        assert r.returncode == 0, r.stderr
        assert _generate_log(tmp_path) == ""  # nothing loaded: nothing to unload
        assert f.exists()
        assert srv.poll() is None
    finally:
        srv.kill()
        srv.wait()


def test_server_with_model_loaded_holds(tmp_path):
    srv, f, bindir = _server(tmp_path, '{"models":[{"name":"qwen3:30b","model":"qwen3:30b"}]}')
    try:
        r = _run(tmp_path, bindir, "refuse_if_qwen_holds_gpu")
        assert r.returncode == 1
        assert "qwen has a model loaded on the 5070 Ti" in r.stderr
        assert f.exists()
        assert srv.poll() is None
    finally:
        srv.kill()
        srv.wait()


def test_unload_posts_keep_alive_zero_and_keeps_server(tmp_path):
    srv, f, bindir = _server(tmp_path, '{"models":[{"name":"qwen3:30b","model":"qwen3:30b"}]}')
    try:
        r = _run(tmp_path, bindir, "unload_qwen_models && refuse_if_qwen_holds_gpu")
        assert r.returncode == 0, r.stderr
        log = _generate_log(tmp_path)
        assert "http://127.0.0.1:1/api/generate" in log
        assert '"model":"qwen3:30b"' in log
        assert '"keep_alive":0' in log
        assert f.exists()
        assert srv.poll() is None  # the server stays up for Qwen's sessions
    finally:
        srv.kill()
        srv.wait()


def test_unload_fails_when_model_stays_loaded(tmp_path):
    ps = '{"models":[{"name":"qwen3:30b"}]}'
    srv, f, bindir = _server(tmp_path, ps, sticky=True)
    try:
        r = _run(tmp_path, bindir, "unload_qwen_models")
        assert r.returncode == 1
        assert "still loaded" in r.stderr
        assert '"keep_alive":0' in _generate_log(tmp_path)
        assert srv.poll() is None
    finally:
        srv.kill()
        srv.wait()
