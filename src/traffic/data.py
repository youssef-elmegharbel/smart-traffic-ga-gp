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


LAGS = (0, 1, 2, 3, 24, 168)       # lag_0 is the volume of hour t, known when predicting t + 1
# lag_167 is "same hour last week" for the t+1 target; only the reference model reads it.
REFERENCE_LAG = 167
FEATURE_EXCLUDE = ("y", f"lag_{REFERENCE_LAG}")


def make_features(df: pd.DataFrame, lags=LAGS) -> pd.DataFrame:
    """One row per prediction time t; the target y is the volume at t + 1 h.

    Lags are looked up by timestamp. Rows with a missing lag or target are dropped.
    Weather and calendar fields describe hour t only.
    """
    volume = df["traffic_volume"]
    index = df.index

    def volume_at(offset_hours: int):
        return volume.reindex(index + pd.Timedelta(hours=offset_hours)).to_numpy(dtype=float)

    feat = pd.DataFrame({f"lag_{k}": volume_at(-k) for k in (*lags, REFERENCE_LAG)}, index=index)
    feat["hour"] = index.hour
    feat["weekday"] = index.weekday
    feat["month"] = index.month
    feat["holiday"] = df["holiday"].astype(int)
    for col in ("temp", "rain_1h", "snow_1h", "clouds_all"):
        feat[col] = df[col].astype(float)
    feat = feat.join(pd.get_dummies(df["weather_main"], prefix="weather", dtype=int))
    feat["y"] = volume_at(1)
    return feat.dropna()


def feature_columns(feat: pd.DataFrame) -> list[str]:
    """The model inputs of a feature frame."""
    return [c for c in feat.columns if c not in FEATURE_EXCLUDE]


def split(feat: pd.DataFrame, split_cfg: dict) -> dict[str, pd.DataFrame]:
    """Split by the year of the target hour (t + 1 h)."""
    year = (feat.index + HOUR).year
    return {name: feat[(year >= lo) & (year <= hi)] for name, (lo, hi) in split_cfg.items()}
