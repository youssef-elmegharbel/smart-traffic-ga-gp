import pandas as pd

from traffic.data import clean

H = pd.Timedelta(hours=1)


def frame(times, **cols):
    times = [pd.Timestamp(t) for t in times]
    n = len(times)
    base = {
        "date_time": times,
        "traffic_volume": list(range(100, 100 + n)),
        "temp": [280.0 + i for i in range(n)],
        "rain_1h": [0.0] * n,
        "snow_1h": [0.0] * n,
        "clouds_all": [10] * n,
        "weather_main": ["Clear"] * n,
        "holiday": ["None"] * n,
    }
    base.update(cols)
    return pd.DataFrame(base)


def hours(start, n):
    return list(pd.date_range(start, periods=n, freq="h"))


def test_duplicate_hours_kept_once():
    ts = pd.Timestamp("2016-01-01 01:00")
    df = frame(["2016-01-01 00:00", ts, ts], weather_main=["Clear", "Rain", "Mist"])
    out, rep = clean(df)
    assert out.index.is_unique and rep["n_duplicates_removed"] == 1
    assert out.loc[ts, "weather_main"] == "Rain"


def test_holiday_spread_to_whole_day():
    times = hours("2016-07-04", 48)
    holiday = ["None"] * 48
    holiday[0] = "Independence Day"
    out, _ = clean(frame(times, holiday=holiday))
    assert out.loc["2016-07-04", "holiday"].all()
    assert not out.loc["2016-07-05", "holiday"].any()


def test_missing_holiday_text_is_not_a_holiday():
    out, _ = clean(frame(hours("2016-07-05", 3), holiday=[None, float("nan"), "None"]))
    assert not out["holiday"].any()


def test_zero_kelvin_and_extreme_rain_filled():
    times = hours("2016-01-01", 5)
    out, rep = clean(frame(times, temp=[280, 281, 0, 283, 284], rain_1h=[0.5, 0.7, 0.0, 9831.3, 0.0]))
    assert out.loc[times[2], "temp"] == out.loc[times[2] - H, "temp"] == 281
    assert out.loc[times[3], "rain_1h"] == out.loc[times[3] - H, "rain_1h"] == 0.0
    assert rep["n_temp_fixed"] == 1 and rep["n_rain_fixed"] == 1


def test_gap_reported():
    times = hours("2016-01-01", 5) + hours("2016-01-11 05:00", 5)
    out, rep = clean(frame(times))
    assert rep["gaps"] == [(pd.Timestamp("2016-01-01 05:00"), pd.Timestamp("2016-01-11 04:00"))]
    assert len(out) == 10          # missing hours stay absent


def test_short_hole_is_not_a_gap():
    times = hours("2016-01-01", 5) + hours("2016-01-01 10:00", 5)
    assert clean(frame(times))[1]["gaps"] == []
