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


def test_live_lock_refuses(tmp_path):
    sleeper = subprocess.Popen(["sleep", "30"])
    try:
        f = _lock(tmp_path, sleeper.pid)
        r = _check(tmp_path)
        assert r.returncode == 1
        assert "qwen is using the GPU (1 session(s)); close them or run `qwen stop`" in r.stderr
        assert f.exists()
    finally:
        sleeper.kill()
        sleeper.wait()


def test_dead_lock_is_cleared_and_start_goes_on(tmp_path):
    f = _lock(tmp_path, _dead_pid())
    r = _check(tmp_path)
    assert r.returncode == 0
    assert not f.exists()


def test_live_lock_blocks_even_with_stale_one(tmp_path):
    sleeper = subprocess.Popen(["sleep", "30"])
    try:
        _lock(tmp_path, sleeper.pid)
        stale = _lock(tmp_path, _dead_pid())
        r = _check(tmp_path)
        assert r.returncode == 1
        assert "(1 session(s))" in r.stderr
        assert not stale.exists()
    finally:
        sleeper.kill()
        sleeper.wait()


def _server(tmp_path: Path, ps_json: str):
    """A live 'ollama server' (sleep with OLLAMA_HOST set) + its ollama-server lock, and a
    fake curl on PATH that answers /api/ps with ps_json."""
    bindir = tmp_path / "bin"
    bindir.mkdir()
    curl = bindir / "curl"
    curl.write_text(f"#!/bin/sh\necho '{ps_json}'\n")
    curl.chmod(0o755)
    srv = subprocess.Popen(
        ["sleep", "30"], env={"PATH": "/usr/bin:/bin", "OLLAMA_HOST": "127.0.0.1:1"}
    )
    f = _lock(tmp_path, srv.pid)
    f.write_text("ollama-server\n")
    return srv, f, bindir


def _release_then_check(state: Path, bindir: Path):
    env = {
        "PATH": f"{bindir}:/usr/bin:/bin",
        "HOME": str(state / "home"),
        "XDG_STATE_HOME": str(state),
    }
    return subprocess.run(
        [
            "bash",
            "-c",
            f". {SCRIPTS}/qwen_lock.sh; release_idle_qwen_server; refuse_if_qwen_holds_gpu",
        ],
        capture_output=True,
        text=True,
        env=env,
    )


def test_idle_server_is_stopped_and_homo_goes_on(tmp_path):
    srv, f, bindir = _server(tmp_path, '{"models":[]}')
    try:
        r = _release_then_check(tmp_path, bindir)
        assert r.returncode == 0, r.stderr
        assert "stopped idle qwen server" in r.stderr
        assert not f.exists()
        assert srv.wait(timeout=5) is not None
    finally:
        srv.kill()
        srv.wait()


def test_server_with_model_loaded_still_blocks(tmp_path):
    srv, f, bindir = _server(tmp_path, '{"models":[{"name":"qwen"}]}')
    try:
        r = _release_then_check(tmp_path, bindir)
        assert r.returncode == 1
        assert f.exists()
        assert srv.poll() is None
    finally:
        srv.kill()
        srv.wait()


def test_session_lock_is_not_released(tmp_path):
    sleeper = subprocess.Popen(["sleep", "30"])
    bindir = tmp_path / "bin"
    bindir.mkdir()
    try:
        f = _lock(tmp_path, sleeper.pid)  # an opencode session lock, not the server's
        r = _release_then_check(tmp_path, bindir)
        assert r.returncode == 1
        assert f.exists()
        assert sleeper.poll() is None
    finally:
        sleeper.kill()
        sleeper.wait()
