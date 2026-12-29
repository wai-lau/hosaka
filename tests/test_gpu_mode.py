from fastapi.testclient import TestClient

from hosaka.server.main_gpu_mode import create_gpu_mode_app

TOKEN = "test-token"
AUTH = {"Authorization": f"Bearer {TOKEN}"}


class FakeRunner:
    """Records actions; returns a scripted mode. `status` returns self.mode."""

    def __init__(self, mode="idle"):
        self.mode = mode
        self.calls = []

    def __call__(self, action):
        self.calls.append(action)
        if action == "status":
            return self.mode
        # action verbs settle into the matching mode
        self.mode = {"homo": "homo", "lomo": "lomo", "emo": "emo", "idle": "idle"}[action]
        return self.mode


def _client(runner):
    return TestClient(create_gpu_mode_app(runner=runner, token=TOKEN))


def test_mode_returns_status():
    c = _client(FakeRunner(mode="homo"))
    r = c.get("/mode", headers=AUTH)
    assert r.status_code == 200
    assert r.json() == {"mode": "homo"}


def test_post_emo_dispatches_and_returns_mode():
    runner = FakeRunner(mode="homo")
    r = _client(runner).post("/emo", headers=AUTH)
    assert r.status_code == 200
    assert r.json() == {"mode": "emo"}
    assert "emo" in runner.calls


def test_post_idle_dispatches():
    runner = FakeRunner(mode="homo")
    r = _client(runner).post("/idle", headers=AUTH)
    assert r.json() == {"mode": "idle"}
    assert "idle" in runner.calls


def test_post_homo_dispatches():
    runner = FakeRunner(mode="idle")
    r = _client(runner).post("/homo", headers=AUTH)
    assert r.json() == {"mode": "homo"}
    assert "homo" in runner.calls


def test_missing_token_is_401():
    assert _client(FakeRunner()).get("/mode").status_code == 401


def test_bad_token_is_401():
    c = _client(FakeRunner())
    assert c.get("/mode", headers={"Authorization": "Bearer nope"}).status_code == 401


def test_runner_failure_is_500():
    def boom(action):
        raise RuntimeError("systemctl exploded")

    r = _client(boom).post("/emo", headers=AUTH)
    assert r.status_code == 500


def test_mixed_is_repaired_to_idle_label():
    # parse_mode collapses the both-up invariant violation so it is never shown.
    from hosaka.gpu_mode import parse_mode

    assert parse_mode("mixed") == "idle"
    assert parse_mode("homo") == "homo"


def test_post_lomo_dispatches_and_returns_mode():
    runner = FakeRunner(mode="homo")
    r = _client(runner).post("/lomo", headers=AUTH)
    assert r.status_code == 200
    assert r.json() == {"mode": "lomo"}
    assert "lomo" in runner.calls


def test_post_lomo_requires_token():
    r = _client(FakeRunner()).post("/lomo")
    assert r.status_code == 401


def test_lomo_status_is_displayed():
    from hosaka.gpu_mode import parse_mode

    assert parse_mode("lomo\n") == "lomo"


# --- keep: the loop that keeps Charlie loaded in homo -----------------------------------


def test_keep_runs_in_a_loop_and_is_no_route():
    import time

    runner = FakeRunner(mode="homo")
    runner_calls = runner.calls

    def run(action):
        if action == "keep":
            runner_calls.append("keep")
            return ""
        return runner(action)

    app = create_gpu_mode_app(runner=run, token=TOKEN, keep_every=0.02)
    with TestClient(app) as c:  # the context runs the lifespan, as uvicorn does
        deadline = time.monotonic() + 3
        while runner_calls.count("keep") < 3 and time.monotonic() < deadline:
            time.sleep(0.01)
        assert runner_calls.count("keep") >= 3
        assert c.post("/keep", headers=AUTH).status_code == 404
    n = runner_calls.count("keep")
    time.sleep(0.1)
    assert runner_calls.count("keep") <= n + 1  # the loop stops with the app


def test_a_failing_keep_round_does_not_end_the_loop(capsys):
    import subprocess
    import time

    rounds = []

    def run(action):
        rounds.append(action)
        if len(rounds) == 1:
            raise subprocess.CalledProcessError(1, "keep", stderr="no token")
        return "keep: Charlie is back" if len(rounds) == 2 else ""

    with TestClient(create_gpu_mode_app(runner=run, token=TOKEN, keep_every=0.02)):
        deadline = time.monotonic() + 3
        while len(rounds) < 3 and time.monotonic() < deadline:
            time.sleep(0.01)
    assert len(rounds) >= 3
    out = capsys.readouterr().out
    assert "keep failed: no token" in out
    assert "keep: Charlie is back" in out


def test_no_keep_loop_without_keep_every():
    import time

    runner = FakeRunner(mode="homo")
    with TestClient(create_gpu_mode_app(runner=runner, token=TOKEN)):
        time.sleep(0.05)
    assert "keep" not in runner.calls
