import xml.etree.ElementTree as ET

import numpy as np
import pandas as pd
import pytest

from traffic.config import load_settings
from traffic.levels import DemandLevels
from traffic.scenarios import (Scenario, load_sets, pattern_name, save_sets, scenario_sets, select_window,
                               write_routes)

LV = DemandLevels(volumes={"light": 1500.0, "medium": 3500.0, "heavy": 5500.0}, v_ref=6500.0)
S = load_settings()


def frame(start="2017-12-01", end="2018-03-31 23:00"):
    idx = pd.date_range(start, end, freq="h", name="date_time")
    return pd.DataFrame(
        {
            "traffic_volume": 1000 + 100 * idx.hour,
            "temp": 280.0,
            "rain_1h": 0.0,
            "snow_1h": 0.0,
            "clouds_all": 0,
            "weather_main": "Clear",
            "holiday": idx.normalize() == pd.Timestamp("2018-01-15"),
        },
        index=idx,
    )


@pytest.fixture(scope="module")
def sets():
    return scenario_sets(LV, S, frame())


def constant(rate=1200.0, seed=1, duration=900):
    return Scenario("t", seed, {"N": 0.25, "S": 0.25, "E": 0.25, "W": 0.25},
                    {"left": 0.2, "through": 0.7, "right": 0.1}, [(0, rate)], "medium", duration)


def departures(path):
    return [(float(v.get("depart")), v.get("route")) for v in ET.parse(path).getroot().iter("vehicle")]


def test_seeds_never_shared_between_sets(sets):
    seeds = {k: {sc.seed for sc in v} for k, v in sets.items()}
    test = seeds["test_A"] | seeds["test_B"] | seeds["test_C"]
    assert seeds["train"].isdisjoint(seeds["val"]) and seeds["train"].isdisjoint(test)
    assert seeds["val"].isdisjoint(test)


def test_test_sets_sizes(sets):
    assert len(sets["train"]) == 27 and len(sets["val"]) == 45
    assert len(sets["test_A"]) == 9 * 10 and len(sets["test_B"]) == 4 * 10 and len(sets["test_C"]) == 3


def test_every_pattern_and_turn_share_sums_to_one(sets):
    for group in sets.values():
        for sc in group:
            assert sum(sc.pattern.values()) == pytest.approx(1) and sum(sc.turns.values()) == pytest.approx(1)


def test_changing_demand_goes_light_heavy_medium(sets):
    sc = next(sc for sc in sets["test_B"] if pattern_name(sc) == "changing")
    rates = [r for _, r in sc.rate_profile]
    assert sc.level is None and [t for t, _ in sc.rate_profile] == [0, 400, 800]
    assert rates[0] < rates[2] < rates[1]


def test_set_c_is_weekday_weekend_holiday_with_one_segment_per_hour(sets):
    names = [sc.name for sc in sets["test_C"]]
    assert [n.split("_")[1] for n in names] == ["weekday", "weekend", "holiday"]
    assert names[2].endswith("2018-01-15")
    sc = sets["test_C"][0]
    assert sc.duration_s == 24 * 900 and len(sc.rate_profile) == 24 and sc.level is None
    assert [t for t, _ in sc.rate_profile][:3] == [0, 1200, 2100]      # warm-up shares hour 0's rate
    day = pd.Timestamp(sc.name.split("_")[2])
    volume = 1000 + 100 * 5
    assert sc.rate_profile[5][1] == pytest.approx(volume / LV.v_ref * S.levels.max_rate_vph)
    assert day.year == 2018


def test_window_rejects_gap():
    df = frame()
    gap = pd.date_range("2018-02-10", periods=5, freq="h")
    with pytest.raises(ValueError):
        select_window(df.drop(gap), gap[0] - pd.Timedelta(hours=2), hours=24)
    assert len(select_window(df, gap[0], hours=24)) == 24


def test_set_c_skips_days_the_predictor_cannot_cover():
    df = frame()
    first = scenario_sets(LV, S, df)["test_C"][0].name.split("_")[2]
    hole = pd.Timestamp(first) - pd.Timedelta(hours=168 - 3)      # breaks a lag for that day
    again = scenario_sets(LV, S, df.drop(hole))["test_C"][0].name.split("_")[2]
    assert again != first


def test_scenario_json_roundtrip(sets, tmp_path):
    sc = sets["test_B"][-1]
    assert Scenario.from_json(sc.to_json()) == sc
    save_sets(sets, tmp_path / "sets.json")
    assert load_sets(tmp_path / "sets.json") == sets


def test_route_file_is_seeded_sorted_and_matches_rate(tmp_path):
    a = departures(write_routes(constant(), None, tmp_path / "a", warmup_s=300))
    b = departures(write_routes(constant(), None, tmp_path / "b", warmup_s=300))
    c = departures(write_routes(constant(seed=2), None, tmp_path / "c", warmup_s=300))
    assert a == b and a != c
    assert [t for t, _ in a] == sorted(t for t, _ in a)
    assert 0 <= a[0][0] and a[-1][0] < 1200
    assert len(a) == pytest.approx(1200 * 1200 / 3600, rel=0.15)
    lefts = np.mean([r.endswith("left") for _, r in a])
    assert lefts == pytest.approx(0.2, abs=0.07)


def test_route_rate_follows_profile(tmp_path):
    sc = Scenario("p", 3, constant().pattern, constant().turns, [(0, 0.0), (600, 1800.0)], None, 900)
    deps = departures(write_routes(sc, None, tmp_path, warmup_s=300))
    assert deps and min(t for t, _ in deps) >= 600
