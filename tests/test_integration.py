import pandas as pd
import pytest

from traffic.controllers import PlanSelectorController, make_controller
from traffic.integration import hourly_plan_schedule, level_accuracy, selector_specs, window_hours
from traffic.levels import DemandLevels
from traffic.safety import SafetyLayer
from traffic.scenarios import PATTERNS, TURN_SHARES, Scenario

LV = DemandLevels(volumes={"light": 1000.0, "medium": 3000.0, "heavy": 5000.0}, v_ref=6000.0)
PLANS = {"light": [10, 8, 10, 8], "medium": [30, 15, 30, 15], "heavy": [50, 20, 50, 20]}
DAY = pd.date_range("2018-05-22", periods=24, freq="h")
C = Scenario("C_weekday_2018-05-22", 1001, PATTERNS["balanced"], TURN_SHARES, [(0, 100.0)], None, 24 * 900)


def active_plan(controller, t):
    """Drive a safety layer from the start up to second t and return the plan then in force."""
    controller.reset(None)
    layer = SafetyLayer()
    for second in range(t + 1):
        layer.step(controller.request(second, None, layer))
    return controller.greens


def test_schedule_maps_prediction_to_nearest_plan():
    idx = DAY[:3]
    sched = hourly_plan_schedule(idx, pd.Series([LV.volumes["light"], 1e9, LV.volumes["medium"]], idx), LV, PLANS)
    assert sched == [PLANS["light"], PLANS["heavy"], PLANS["medium"]]


def test_schedule_refuses_a_missing_prediction():
    with pytest.raises(KeyError):
        hourly_plan_schedule(DAY[:2], pd.Series([1000.0], DAY[:1]), LV, PLANS)


def test_selector_changes_plan_at_segment_boundary():
    plans = [[20, 10, 20, 10], [40, 20, 40, 20]]
    c = PlanSelectorController(plans, segment_s=900)
    cycle = sum(plans[0]) + 4 * 5
    assert active_plan(c, 899) == plans[0]
    assert active_plan(c, 900 + cycle) == plans[1]


def test_selector_waits_for_the_cycle_to_end():
    plans = [[20, 10, 20, 10], [40, 20, 40, 20]]
    c = PlanSelectorController(plans, segment_s=130)     # cycle is 80 s, boundary falls mid-cycle
    assert active_plan(c, 140) == plans[0]
    assert active_plan(c, 165) == plans[1]


def test_selector_offset_shifts_boundaries_past_the_warmup():
    plans = [[20, 10, 20, 10], [40, 20, 40, 20]]
    c = PlanSelectorController(plans, segment_s=900, offset_s=300)
    assert active_plan(c, 1190) == plans[0] and active_plan(c, 1290) == plans[1]


def test_selector_spec():
    c = make_controller({"kind": "selector", "schedule": [PLANS["light"]], "segment_s": 900, "offset_s": 300})
    assert isinstance(c, PlanSelectorController)


def test_level_accuracy_perfect_for_oracle():
    actual = pd.Series([900.0, 3100.0, 5200.0, 2900.0])
    acc = level_accuracy(pd.DataFrame({"oracle": actual, "flat": 3000.0}), actual, LV)
    assert acc["oracle"] == 1.0 and acc["flat"] == 0.5


def test_window_hours_come_from_the_scenario():
    assert window_hours(C).equals(DAY)


def test_selector_specs_cover_every_model_and_the_oracle():
    predictions = pd.DataFrame({"actual": 5000.0, "ridge": 1000.0, "stacking": 3000.0}, index=DAY)
    specs = selector_specs(C, predictions, LV, PLANS, warmup_s=300, segment_s=900)
    assert set(specs) == {"selector_ridge", "selector_stacking", "selector_oracle"}
    assert specs["selector_oracle"]["schedule"] == [PLANS["heavy"]] * 24
    assert specs["selector_ridge"]["schedule"] == [PLANS["light"]] * 24
    assert specs["selector_ridge"]["offset_s"] == 300 and specs["selector_ridge"]["segment_s"] == 900
