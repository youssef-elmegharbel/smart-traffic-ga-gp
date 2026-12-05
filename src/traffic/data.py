"""Loading and cleaning of the Metro Interstate Traffic Volume dataset."""
import pandas as pd

COLUMNS = ["traffic_volume", "temp", "rain_1h", "snow_1h", "clouds_all", "weather_main", "holiday"]
HOUR = pd.Timedelta(hours=1)


def load_raw(path) -> pd.DataFrame:
    return pd.read_csv(path, parse_dates=["date_time"])


def clean(df: pd.DataFrame, rain_max_mm: float = 100.0, gap_hours: int = 24) -> tuple[pd.DataFrame, dict]:
    """Return one row per hour, indexed by time, and a report of what was changed.

    Missing hours are not filled in; they stay absent from the index.
    """
    df = df.copy()
    df["date_time"] = pd.to_datetime(df["date_time"])

    # The raw file names a holiday only on its 00:00 row (and "None" elsewhere).
    named = df["holiday"].notna() & (df["holiday"].astype(str) != "None")
    holiday_days = set(df.loc[named, "date_time"].dt.normalize())

    # One row per hour: duplicates differ only in the weather description.
    df = df.sort_values("date_time", kind="stable")
    n_before = len(df)
    df = df.drop_duplicates("date_time", keep="first").set_index("date_time")
    n_duplicates = n_before - len(df)

    df["holiday"] = df.index.normalize().isin(holiday_days)

    bad_temp = df["temp"] <= 0
    bad_rain = df["rain_1h"] > rain_max_mm
    for col, bad in (("temp", bad_temp), ("rain_1h", bad_rain)):
        values = df[col].astype(float).mask(bad)
        df[col] = values.ffill().bfill()

    step = df.index.to_series().diff()
    gaps = [
        (end - delta + HOUR, end - HOUR)
        for end, delta in step[step > pd.Timedelta(hours=gap_hours + 1)].items()
    ]
    report = {
        "n_duplicates_removed": int(n_duplicates),
        "n_temp_fixed": int(bad_temp.sum()),
        "n_rain_fixed": int(bad_rain.sum()),
        "gaps": gaps,
        "date_min": df.index.min(),
        "date_max": df.index.max(),
    }
    return df[COLUMNS], report
