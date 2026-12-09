from hosaka.schemas import SpeechParams, SpeechRequest, clamp_params, request_params


def test_request_defaults():
    r = SpeechRequest(input="hi")
    assert r.backend == "piper"
    assert r.voice == "glados"
    assert r.params.exaggeration == 0.5
    assert r.stream is True


def test_clamp_bounds_values():
    p = SpeechParams(exaggeration=5.0, cfg_weight=-1.0, temperature=9.0, speed=0.01)
    c = clamp_params(p)
    assert 0.0 <= c.exaggeration <= 2.0
    assert 0.0 <= c.cfg_weight <= 1.0
    assert 0.1 <= c.temperature <= 2.0
    assert 0.5 <= c.speed <= 2.0


def test_clamp_leaves_valid_values():
    p = SpeechParams(exaggeration=0.6, cfg_weight=0.4, temperature=0.8, speed=1.1)
    assert clamp_params(p) == p


def test_request_params_keeps_only_sent_knobs():
    # No params sent: nothing reaches the engine, so the voice's tuned defaults apply.
    assert request_params(SpeechRequest(input="hi").params) == {}
    sent = SpeechRequest(input="hi", params={"speed": 9.0, "temperature": 1.1}).params
    assert request_params(sent) == {"speed": 2.0, "temperature": 1.1}  # clamped, rest unset
