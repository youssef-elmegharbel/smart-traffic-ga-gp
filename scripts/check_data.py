"""Print the cleaning report and the number of rows per year."""
import traffic  # noqa: F401  (must come before pandas)
from traffic.config import load_settings
from traffic.data import clean, load_raw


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


if __name__ == "__main__":
    main()
