"""Tune the base models, stack them and score everything on the test year."""
import json
import time

import traffic  # noqa: F401  (must come before pandas)
import pandas as pd

from traffic.config import load_settings
from traffic.data import clean, feature_columns, load_raw, make_features, split
from traffic.ensemble import BASE_MODELS, Stacker, prediction_metrics, seasonal_naive, tune, xy


def main() -> None:
    s = load_settings()
    df, _ = clean(load_raw(s.paths.raw_csv), s.data.rain_max_mm, s.data.gap_hours)
    parts = split(make_features(df, s.data.lags), s.data.split)
    train, val, test = parts["train"], parts["val"], parts["test"]
    out = s.paths.results_dir / "ensemble"
    out.mkdir(parents=True, exist_ok=True)

    params = {}
    for name in BASE_MODELS:
        start = time.perf_counter()
        params[name] = tune(name, *xy(train), s.ensemble.grids[name], s)
        print(f"{name}: {params[name]} ({time.perf_counter() - start:.0f} s)", flush=True)

    stacker = Stacker(s.ensemble.random_state).fit(train, val, params)
    X_test, y_test = xy(test)
    predictions = pd.DataFrame({"same_hour_last_week": seasonal_naive(test)}, index=test.index)
    predictions = predictions.join(stacker.predict_bases(X_test))
    predictions["average"] = predictions[list(BASE_MODELS)].mean(axis=1)
    predictions["stacking"] = stacker.predict(X_test)

    metrics = pd.DataFrame([{"model": name, **prediction_metrics(y_test, predictions[name])}
                            for name in predictions.columns])
    metrics.to_csv(out / "metrics.csv", index=False)

    # indexed by the predicted hour (t + 1), with the true volume alongside
    predictions.index = predictions.index + pd.Timedelta(hours=1)
    predictions.index.name = "time"
    predictions.insert(0, "actual", y_test.to_numpy())
    predictions.to_csv(out / "test_predictions.csv")

    (out / "weights.json").write_text(
        json.dumps({"weights": stacker.weights_, "intercept": stacker.intercept_}, indent=2), encoding="utf-8")
    (out / "params.json").write_text(json.dumps(params, indent=2), encoding="utf-8")

    booster = stacker.bases_["lgbm"].estimator.booster_
    importance = pd.DataFrame({"feature": feature_columns(test),
                               "gain": booster.feature_importance(importance_type="gain")})
    importance.sort_values("gain", ascending=False).to_csv(out / "feature_importance.csv", index=False)

    print(metrics.to_string(index=False))
    print("combiner weights:", {k: round(v, 3) for k, v in stacker.weights_.items()},
          "intercept:", round(stacker.intercept_, 1))
    print(f"test hours: {predictions.index.min()} to {predictions.index.max()} ({len(predictions)} rows)")


if __name__ == "__main__":
    main()
