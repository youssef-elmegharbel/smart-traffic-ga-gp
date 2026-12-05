import numpy as np
import pandas as pd
import pytest

from traffic.data import FEATURE_EXCLUDE, feature_columns, make_features, split

H = pd.Timedelta(hours=1)
CFG = {"train": [2012, 2016], "val": [2017, 2017], "test": [2018, 2018]}


def hourly(start="2016-01-01", n=500):
    idx = pd.date_range(start, periods=n, freq="h", name="date_time")
    return pd.DataFrame(
        {
            "traffic_volume": np.arange(n) * 3 + 7,
            "temp": 250.0 + np.arange(n) * 0.01,
            "rain_1h": 0.0,
            "snow_1h": 0.0,
            "clouds_all": np.arange(n) % 100,
            "weather_main": np.where(np.arange(n) % 2 == 0, "Clear", "Rain"),
            "holiday": False,
        },
        index=idx,
    )


def test_lags_follow_timestamps_not_rows():
    df = hourly()
    missing = df.index[300]
    f = make_features(df.drop(missing))
    t = missing + H                      # its lag_1 hour is absent
    assert t not in f.index
    assert missing + 2 * H not in f.index and missing + 3 * H not in f.index
    assert missing + 24 * H not in f.index and missing + 168 * H not in f.index
    assert missing - H not in f.index            # its target hour is absent
    assert missing + 5 * H in f.index
    assert f.loc[missing + 5 * H, "lag_1"] == df.loc[missing + 4 * H, "traffic_volume"]


def test_target_is_next_hour_and_weather_is_current():
    df = hourly()
    f = make_features(df)
    t = df.index[200]
    assert f.loc[t, "y"] == df.loc[t + H, "traffic_volume"]
    assert f.loc[t, "temp"] == df.loc[t, "temp"]
    assert f.loc[t, "clouds_all"] == df.loc[t, "clouds_all"]
    for k in (0, 1, 2, 3, 24, 168):
        assert f.loc[t, f"lag_{k}"] == df.loc[t - k * H, "traffic_volume"]
    assert f.loc[t, "weather_Clear"] + f.loc[t, "weather_Rain"] == 1


def test_calendar_features_describe_the_current_hour():
    df = hourly()
    df.loc["2016-01-10", "holiday"] = True
    f = make_features(df)
    t = pd.Timestamp("2016-01-10 13:00")
    assert (f.loc[t, "hour"], f.loc[t, "weekday"], f.loc[t, "month"], f.loc[t, "holiday"]) == (13, 6, 1, 1)


def test_feature_columns_exclude_target_and_reference_lag():
    cols = feature_columns(make_features(hourly()))
    assert "y" not in cols and "lag_167" not in cols and "lag_168" in cols and "lag_0" in cols     # lag_0 = volume at t
    assert set(FEATURE_EXCLUDE) == {"y", "lag_167"}


def test_split_has_no_overlap_and_respects_years():
    f = make_features(hourly("2016-12-01", 24 * 450))
    parts = split(f, CFG)
    assert parts["train"].index.max() < parts["val"].index.min() <= parts["val"].index.max() < parts["test"].index.min()
    # assignment follows the year of the target hour, not of the prediction time
    new_year = pd.Timestamp("2016-12-31 23:00")
    assert new_year in parts["val"].index and new_year not in parts["train"].index
