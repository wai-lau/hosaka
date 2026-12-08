# tests/test_droplet_host.py
"""The droplet login is never written in this repo: scripts/droplet_host.sh resolves it
from HOSAKA_DROPLET or ~/.secrets, and the two scripts that ssh to the droplet stop with
a message when it is unknown. ssh and rsync are faked, so nothing leaves the test box."""

import subprocess
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parent.parent / "scripts"
UNKNOWN = "droplet host unknown"


def _host(home: Path, **extra):
    env = {"PATH": "/usr/bin:/bin", "HOME": str(home), **extra}
    return subprocess.run(
        ["bash", "-c", f"set -euo pipefail; . {SCRIPTS}/droplet_host.sh; droplet_host"],
        capture_output=True,
        text=True,
        env=env,
    )


def _secrets(home: Path, text: str) -> None:
    (home / ".secrets").write_text(text)


def test_reads_droplet_from_secrets(tmp_path):
    _secrets(tmp_path, "export OTHER=x\nexport DROPLET=deploy@example.com\n")
    r = _host(tmp_path)
    assert r.returncode == 0
    assert r.stdout == "deploy@example.com\n"


def test_override_wins_over_secrets(tmp_path):
    _secrets(tmp_path, "export DROPLET=deploy@example.com\n")
    r = _host(tmp_path, HOSAKA_DROPLET="other@example.org")
    assert r.stdout == "other@example.org\n"


def test_no_secrets_and_no_override_fails_with_a_message(tmp_path):
    r = _host(tmp_path)
    assert r.returncode == 1
    assert r.stdout == ""
    assert UNKNOWN in r.stderr


def test_secrets_without_droplet_fails(tmp_path):
    _secrets(tmp_path, "export OTHER=x\n")
    r = _host(tmp_path)
    assert r.returncode == 1
    assert UNKNOWN in r.stderr


def test_a_failing_line_in_secrets_does_not_hide_droplet(tmp_path):
    # ~/.secrets is written for an interactive shell; the caller's set -eu must not apply.
    _secrets(tmp_path, 'false\necho "$UNSET_VAR" >/dev/null\nexport DROPLET=deploy@example.com\n')
    assert _host(tmp_path).stdout == "deploy@example.com\n"


def test_other_secrets_stay_out_of_the_caller(tmp_path):
    _secrets(tmp_path, "export DROPLET=deploy@example.com\nexport OTHER=leaked\n")
    r = subprocess.run(
        [
            "bash",
            "-c",
            f'. {SCRIPTS}/droplet_host.sh; droplet_host >/dev/null; echo "${{OTHER:-clean}}"',
        ],
        capture_output=True,
        text=True,
        env={"PATH": "/usr/bin:/bin", "HOME": str(tmp_path)},
    )
    assert r.stdout == "clean\n"


def _fake_bin(tmp_path: Path) -> Path:
    """ssh and rsync stand-ins that only record their arguments."""
    bindir = tmp_path / "bin"
    bindir.mkdir()
    for name in ("ssh", "rsync"):
        f = bindir / name
        f.write_text(f'#!/bin/sh\necho "{name} $*" >> "{tmp_path}/calls"\n')
        f.chmod(0o755)
    return bindir


def _run_script(name: str, tmp_path: Path, **extra):
    home = tmp_path / "home"
    home.mkdir(exist_ok=True)
    env = {"PATH": f"{_fake_bin(tmp_path)}:/usr/bin:/bin", "HOME": str(home), **extra}
    r = subprocess.run(["bash", str(SCRIPTS / name)], capture_output=True, text=True, env=env)
    calls = tmp_path / "calls"
    return r, (calls.read_text().splitlines() if calls.exists() else [])


def _lexicon(tmp_path: Path) -> Path:
    f = tmp_path / "home" / ".local" / "share" / "hosaka" / "lexicon.json"
    f.parent.mkdir(parents=True)
    f.write_text("{}")
    return f


def test_sync_lexicon_pushes_to_the_resolved_host(tmp_path):
    src = _lexicon(tmp_path)
    r, calls = _run_script("sync_lexicon.sh", tmp_path, HOSAKA_DROPLET="deploy@example.com")
    assert r.returncode == 0, r.stderr
    assert calls == [
        "ssh deploy@example.com mkdir -p /srv/hosaka-piper",
        f"rsync --inplace -z {src} deploy@example.com:/srv/hosaka-piper/lexicon.json",
    ]


def test_sync_lexicon_stops_before_ssh_when_host_unknown(tmp_path):
    _lexicon(tmp_path)
    r, calls = _run_script("sync_lexicon.sh", tmp_path)
    assert r.returncode != 0
    assert UNKNOWN in r.stderr
    assert calls == []


def test_sync_lexicon_without_a_lexicon_is_a_clean_no_op(tmp_path):
    r, calls = _run_script("sync_lexicon.sh", tmp_path)
    assert r.returncode == 0
    assert "nothing to sync" in r.stdout
    assert calls == []


def test_update_glados_sshes_to_the_resolved_host(tmp_path):
    r, calls = _run_script(
        "update_glados_droplet.sh", tmp_path, HOSAKA_DROPLET="deploy@example.com"
    )
    assert r.returncode == 0, r.stderr
    # One ssh call; its remote command spans several logged lines.
    assert [c for c in calls if c.startswith("ssh ")] == ["ssh deploy@example.com set -e"]
    assert not any(c.startswith("rsync ") for c in calls)


def test_update_glados_stops_before_ssh_when_host_unknown(tmp_path):
    r, calls = _run_script("update_glados_droplet.sh", tmp_path)
    assert r.returncode != 0
    assert UNKNOWN in r.stderr
    assert calls == []
