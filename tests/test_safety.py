import pytest

from traffic.safety import SafetyLayer


def run(layer, request, seconds):
    return [layer.step(request) for _ in range(seconds)]


def max_green_run(states):
    best = current = 0
    for _, kind in states:
        current = current + 1 if kind == "green" else 0
        best = max(best, current)
    return best


def test_switch_goes_yellow_then_allred_then_green():
    sl = SafetyLayer()
    run(sl, None, 8)
    states = run(sl, 2, 6)
    assert [k for _, k in states] == ["yellow"] * 3 + ["allred"] * 2 + ["green"]
    assert states[0][0] == 0 and states[-1][0] == 2
    assert sl.current_phase == 2 and sl.green_elapsed == 1


def test_request_ignored_before_min_green():
    sl = SafetyLayer()
    run(sl, None, 5)
    assert not sl.can_switch
    assert sl.step(2) == (0, "green")


def test_no_request_keeps_green_until_max():
    sl = SafetyLayer()
    states = run(sl, None, 60)
    assert max_green_run(states) == 60 and sl.must_switch


def test_forced_switch_at_max_green():
    sl = SafetyLayer()
    states = run(sl, 0, 66)                       # keeps requesting the current phase
    assert max_green_run(states) == 60
    assert [k for _, k in states[60:65]] == ["yellow"] * 3 + ["allred"] * 2
    assert states[65] == (1, "green")             # next in order


def test_forced_switch_may_be_redirected_to_another_phase():
    sl = SafetyLayer()
    run(sl, None, 60)
    assert run(sl, 3, 6)[-1] == (3, "green")


def test_requests_during_a_transition_are_ignored():
    sl = SafetyLayer()
    run(sl, None, 8)
    sl.step(2)
    assert not sl.can_switch and not sl.must_switch
    assert run(sl, 1, 5)[-1] == (2, "green")


def test_invalid_phase_rejected():
    with pytest.raises(ValueError):
        SafetyLayer().step(4)
