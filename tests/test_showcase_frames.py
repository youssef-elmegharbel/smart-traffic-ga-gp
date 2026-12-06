import json

import numpy as np
import pytest

import traffic  # noqa: F401  (must come before pandas)

from traffic.config import load_settings
from traffic.controllers import GPController, Observation
from traffic.safety import SafetyLayer
from traffic.scenarios import PATTERNS, TURN_SHARES, Scenario
from traffic.showcase.frames import record_episode
from traffic.sim import run_episode

SC = Scenario("short", 5, PATTERNS["ew_heavy"], TURN_SHARES, [(0, 1400.0)], "medium", 200)
RULE = "if_gt(mul(approaching, is_green), max(5, is_green), approaching, pdiv(wait_max, 10))"
SPECS = {"baseline": {"kind": "fixed", "greens": [30, 15, 30, 15]}, "gp": {"kind": "gp", "expr": RULE},
         "actuated": {"kind": "actuated"}}


@pytest.mark.sumo
@pytest.mark.parametrize("name", SPECS)
def test_recording_changes_nothing_and_frames_agree_with_the_metrics(name):
    s = load_settings()
    plain = run_episode(SC, SPECS[name], s)
    frames = []
    seen = record_episode(SC, SPECS[name], s, frames.append)

    assert seen.metrics == plain.metrics
    np.testing.assert_array_equal(seen.queue_series, plain.queue_series)
    np.testing.assert_array_equal(seen.phase_series, plain.phase_series)
    warmup = s.episode.warmup_s
    assert [f["t"] for f in frames] == list(range(warmup + SC.duration_s))
    assert [f["q"] for f in frames[warmup:]] == list(plain.queue_series)
    assert frames[-1]["n"] == plain.metrics["throughput"]
    assert all(len(f["s"]) == 12 and len(f["c"]) % 5 == 0 for f in frames)
    cars = np.array([v for f in frames for v in f["c"]]).reshape(-1, 5)
    assert np.abs(cars[:, 1:3]).max() <= 3100          # decimetres, within the 300 m arms
    assert any("gp" in f for f in frames) == (name == "gp")
    json.dumps(frames, allow_nan=False)


def test_the_gp_controller_remembers_its_last_scores():
    ctrl = GPController("pdiv(queue, sub(queue, queue))")
    zeros = np.zeros(4)
    safety = SafetyLayer()
    safety.green_elapsed = 10
    ctrl.request(40, Observation(zeros, zeros, zeros, zeros, zeros, 0, 10), safety)
    t, scores, chosen = ctrl.last_eval
    assert t == 40 and list(scores) == [1, 1, 1, 1] and chosen == 0


def test_scores_that_are_not_finite_become_null():
    from traffic.showcase.frames import gp_entry
    assert gp_entry((3, np.array([1.25, -np.inf, 2.0, np.nan]), None)) == {"s": [1.25, None, 2.0, None], "c": None}
