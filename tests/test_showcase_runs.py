import dataclasses

import pandas as pd
import pytest

import traffic  # noqa: F401  (must come before pandas)

from traffic.config import load_settings
from traffic.levels import DemandLevels, volume_to_rate
from traffic.scenarios import PATTERNS, TURN_SHARES, Scenario, save_sets
from traffic.showcase import data, runs

LEVELS = DemandLevels({"light": 1000.0, "medium": 3000.0, "heavy": 5000.0}, v_ref=6000.0)
RULE = "if_gt(mul(approaching, is_green), max(5, is_green), approaching, pdiv(wait_max, 10))"


def sc(name, seed, level="medium"):
    return Scenario(name, seed, PATTERNS["balanced"], TURN_SHARES, [(0, 500.0)], level, 900)


@pytest.fixture
def s(tmp_path):
    base = load_settings()
    s = dataclasses.replace(base, paths=dataclasses.replace(
        base.paths, scenario_dir=tmp_path / "sc", results_dir=tmp_path / "results", net_dir=tmp_path / "net"))
    day = Scenario("C_weekday_2018-05-22", 1001, PATTERNS["balanced"], TURN_SHARES, [(0, 500.0)], None, 21600)
    save_sets({"test_A": [sc("A_medium_balanced", 1001), sc("A_medium_balanced", 1002)],
               "test_B": [sc("B_changing", 1001, None)], "test_C": [day]}, s.paths.scenario_dir / "sets.json")
    return s


@pytest.fixture
def art():
    index = pd.date_range("2018-05-22", periods=24, freq="h", name="time")
    predictions = pd.DataFrame({"actual": 1000.0, "stacking": 5000.0, "lgbm": 3000.0}, index=index)
    return {"plans": {"light": [9, 8, 12, 8], "medium": [22, 8, 21, 8], "heavy": [42, 9, 45, 11]},
            "gp": RULE, "levels": LEVELS, "predictions": predictions}


def test_a_test_scenario_is_found_with_its_seed_and_default_methods(s):
    test_set, found, methods = runs.parse_request({"scenario": "A_medium_balanced", "seed": "1002"}, s, LEVELS)
    assert (test_set, found.name, found.seed) == ("test_A", "A_medium_balanced", 1002)
    assert methods == ["baseline", "ga", "gp"]


def test_custom_traffic_takes_the_nearest_demand_level(s):
    params = {"scenario": "custom", "volume": "1900", "n": "3", "e": "1", "s": "3", "w": "1", "left": "0.4",
              "seed": "7", "methods": "gp,actuated"}
    test_set, found, methods = runs.parse_request(params, s, LEVELS)
    assert test_set is None and methods == ["gp", "actuated"]
    assert found.pattern == {"N": 0.375, "E": 0.125, "S": 0.375, "W": 0.125}
    assert found.turns == pytest.approx({"left": 0.4, "through": 0.5, "right": 0.1})
    assert found.rate_profile == [(0, 1900.0)] and found.duration_s == 900 and found.seed == 7
    assert volume_to_rate(5000, LEVELS, s.levels.max_rate_vph) == 2000
    assert found.level == "heavy"


GOOD = {"scenario": "custom", "volume": "1000", "n": "1", "e": "1", "s": "1", "w": "1", "left": "0.2", "seed": "1"}


@pytest.mark.parametrize("change", [
    {"volume": "-5"}, {"volume": "99999"}, {"volume": "nan"}, {"volume": "abc"}, {"left": "0.9"}, {"left": "inf"},
    {"n": "0", "e": "0", "s": "0", "w": "0"}, {"n": "-1"}, {"seed": "1.5"}, {"seed": "-1"},
    {"methods": "magic"}, {"methods": ""}, {"scenario": "nope"}, {"scenario": "C_weekday_2018-05-22"}])
def test_bad_requests_are_refused_with_a_reason(s, change):
    with pytest.raises(ValueError, match=r"\w"):
        runs.parse_request(GOOD | change, s, LEVELS)


def test_the_ga_choice_says_which_plan_it_uses(s, art):
    choices = runs.method_choices("test_B", sc("B_changing", 1001, None), ["ga", "baseline"], s, art)
    assert list(choices) == ["ga", "baseline"]
    assert choices["ga"]["spec"] == {"kind": "fixed", "greens": [22, 8, 21, 8]}
    assert "medium" in choices["ga"]["label"]
    custom = runs.method_choices(None, sc("custom", 1, "heavy"), ["ga"], s, art)
    assert custom["ga"]["spec"]["greens"] == [42, 9, 45, 11] and "heavy" in custom["ga"]["label"]


def test_saved_metrics_are_looked_up_and_compared(s):
    out = s.paths.results_dir / "eval"
    out.mkdir(parents=True)
    pd.DataFrame([{"scenario": "A_medium_balanced", "seed": 1001, "method": "ga_level", "mean_delay": 12.5,
                   "throughput": 40.0}]).to_csv(out / "test_A.csv", index=False)
    found = sc("A_medium_balanced", 1001)
    saved = runs.saved_metrics("test_A", found, "ga", s)
    assert saved["mean_delay"] == 12.5
    assert runs.matches({"mean_delay": 12.5, "throughput": 40.0, "extra": 1}, saved) is True
    assert runs.matches({"mean_delay": 12.6, "throughput": 40.0}, saved) is False
    assert runs.matches({"mean_delay": 1.0}, runs.saved_metrics("test_A", found, "gp", s)) is None
    assert runs.saved_metrics(None, found, "ga", s) is None


def test_the_rule_becomes_a_tree():
    tree = data.expr_tree(RULE)
    assert tree["label"] == "if_gt" and [c["label"] for c in tree["children"]] == ["mul", "max", "approaching", "pdiv"]
    assert [c["label"] for c in tree["children"][3]["children"]] == ["wait_max", "10"]


def test_forecast_shows_each_day_with_the_level_the_selector_picked(s, art):
    days = data.forecast_data(s, art)["days"]
    assert [d["name"] for d in days] == ["C_weekday_2018-05-22"]
    assert days[0]["series"]["actual"] == [1000.0] * 24
    assert days[0]["picked"] == ["heavy"] * 24 and days[0]["true"] == ["light"] * 24
