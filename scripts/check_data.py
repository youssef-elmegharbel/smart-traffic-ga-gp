"""Print the cleaning report, the rows per year and the rows each split keeps."""
import traffic  # noqa: F401  (must come before pandas)
import pandas as pd

from traffic.config import load_settings
from traffic.data import clean, load_raw, make_features, split


def main() -> None:
    s = load_settings()
    raw = load_raw(s.paths.raw_csv)
    df, report = clean(raw, s.data.rain_max_mm, s.data.gap_hours)
    print(f"raw rows: {len(raw)}, hourly rows: {len(df)}")
    print(f"date range: {report['date_min']} to {report['date_max']}")
    print(f"duplicates removed: {report['n_duplicates_removed']}")
    print(f"temp fixed: {report['n_temp_fixed']}, rain fixed: {report['n_rain_fixed']}")
    print(f"gaps longer than {s.data.gap_hours} h:")
    for start, end in report["gaps"]:
        print(f"  {start} to {end} ({(end - start).days + 1} days)")
    print("hourly rows per year:")
    print(df.groupby(df.index.year).size().to_string())
    feat = make_features(df, s.data.lags)
    print(f"rows with all lags and a target: {len(feat)}")
    for name, part in split(feat, s.data.split).items():
        target = part.index + pd.Timedelta(hours=1)
        print(f"  {name}: {len(part)} rows, target hours {target.min()} to {target.max()}")


if __name__ == "__main__":
    main()
