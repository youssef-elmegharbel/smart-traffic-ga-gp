import itertools

import numpy as np
import pytest

from traffic.config import load_settings
from traffic.controllers import FixedTimeController, make_controller
from traffic.safety import SafetyLayer
from traffic.scenarios import PATTERNS, TURN_SHARES, Scenario
from traffic.sim import run_episode, run_many

S = load_settings()
FIXED = {"kind": "fixed", "greens": [30, 15, 30, 15]}


def scenario(profile, name="sim", seed=5, duration=900):
    return Scenario(name, seed, PATTERNS["balanced"], TURN_SHARES, profile, None, duration)


MEDIUM = scenario([(0, 1200.0)])


def green_runs(phase_series):
    """(code, length) for every run that is complete inside the series."""
    runs = [(code, len(list(g))) for code, g in itertools.groupby(phase_series.tolist())]
    return runs[1:-1]


def test_fixed_controller_requests_next_phase_after_its_green():
    sl, ctrl = SafetyLayer(), FixedTimeController([20, 10, 25, 12])
    ctrl.reset(MEDIUM)
    states = [sl.step(ctrl.request(t, None, sl)) for t in range(300)]
    runs = [(k, len(list(g))) for k, g in itertools.groupby(states)]
    greens = [(st.phase, n) for st, n in runs if st.kind == "green"][:5]
    assert greens == [(0, 20), (1, 10), (2, 25), (3, 12), (0, 20)]


def test_unknown_controller_kind_rejected():
    with pytest.raises(ValueError):
        make_controller({"kind": "nope"})


@pytest.mark.sumo
def test_fixed_baseline_runs_and_reports_all_metrics():
    r = run_episode(MEDIUM, FIXED, S)
    assert set(r.metrics) >= {"mean_delay", "avg_wait", "avg_queue", "max_queue", "throughput", "avg_travel_time",
                              "max_wait", "n_longwait", "n_switches", "n_uninserted", "n_unfinished"}
    assert len(r.queue_series) == len(r.phase_series) == S.episode.measure_s
    assert r.metrics["throughput"] > 150 and 0 < r.metrics["mean_delay"] < 200
    assert r.metrics["max_queue"] == r.queue_series.max()
    assert r.metrics["avg_queue"] == pytest.approx(r.queue_series.mean())
    assert r.metrics["avg_travel_time"] > 600 / 13.89


@pytest.mark.sumo
def test_signal_shown_in_sumo_follows_the_fixed_plan():
    r = run_episode(MEDIUM, FIXED, S)
    for code, length in green_runs(r.phase_series):
        expected = {0: 30, 1: 15, 2: 30, 3: 15, -1: 3, -2: 2}[code]
        assert length == expected
    # 110 s cycle with four switches
    assert r.metrics["n_switches"] == pytest.approx(900 / 110 * 4, abs=2)


@pytest.mark.sumo
def test_warmup_excluded():
    r = run_episode(scenario([(0, 900.0), (300, 0.0)]), FIXED, S)
    assert r.metrics["throughput"] == 0 and r.metrics["mean_delay"] == 0 and r.metrics["n_unfinished"] == 0


@pytest.mark.sumo
def test_uninserted_vehicles_count_in_delay():
    r = run_episode(scenario([(0, 9000.0)], name="over"), FIXED, S)
    assert r.metrics["n_uninserted"] > 0
    assert r.metrics["mean_delay"] > r.metrics["avg_wait"]
    n = r.metrics["throughput"] + r.metrics["n_unfinished"] + r.metrics["n_uninserted"]
    assert n == r.metrics["n_vehicles"]


@pytest.mark.sumo
def test_episode_deterministic_across_processes():
    a, b = run_many([(MEDIUM, FIXED)] * 2, S, workers=2)
    here = run_episode(MEDIUM, FIXED, S)
    assert a.metrics == b.metrics == here.metrics
    assert np.array_equal(a.queue_series, here.queue_series)


@pytest.mark.sumo
def test_run_many_keeps_input_order():
    quiet, busy = scenario([(0, 200.0)], name="q"), scenario([(0, 1500.0)], name="b")
    a, b = run_many([(quiet, FIXED), (busy, FIXED)], S, workers=2)
    assert a.metrics["n_vehicles"] < b.metrics["n_vehicles"]


@pytest.mark.sumo
def test_actuated_runs_within_safety_limits():
    r = run_episode(MEDIUM, {"kind": "actuated"}, S)
    assert r.metrics["throughput"] > 0 and r.metrics["n_switches"] > 0
    for code, length in green_runs(r.phase_series):
        if code >= 0:
            assert S.safety.min_green <= length <= S.safety.max_green
        else:
            assert length == {-1: 3, -2: 2}[code]
    plain = run_episode(MEDIUM, FIXED, S)
    assert r.metrics["mean_delay"] != plain.metrics["mean_delay"]
