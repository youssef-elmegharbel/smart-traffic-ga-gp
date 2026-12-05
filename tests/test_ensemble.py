import dataclasses

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import Ridge
from sklearn.model_selection import GridSearchCV

from traffic.config import load_settings
from traffic.data import feature_columns, make_features, split
from traffic.ensemble import BASE_MODELS, Stacker, prediction_metrics, seasonal_naive, tune, xy

S = load_settings()
H = pd.Timedelta(hours=1)


def raw_frame():
    idx = pd.date_range("2016-10-01", "2018-02-01", freq="h", name="date_time")
    rng = np.random.default_rng(0)
    volume = 3000 + 2000 * np.sin(2 * np.pi * idx.hour / 24) - 500 * (idx.weekday > 4) + rng.normal(0, 150, len(idx))
    return pd.DataFrame({"traffic_volume": volume, "temp": 280.0, "rain_1h": 0.0, "snow_1h": 0.0,
                         "clouds_all": 0, "weather_main": "Clear", "holiday": False}, index=idx)


@pytest.fixture(scope="module")
def feat():
    return make_features(raw_frame())


@pytest.fixture(scope="module")
def parts(feat):
    p = split(feat, S.data.split)
    return p["train"], p["val"], p["test"]


@pytest.fixture(scope="module")
def stacker(parts):
    return Stacker().fit(parts[0], parts[1], params={})


def test_four_base_models_and_features_exclude_target(parts):
    assert set(BASE_MODELS) == {"ridge", "rf", "lgbm", "mlp"}
    X, y = xy(parts[0])
    assert list(X.columns) == feature_columns(parts[0]) and "lag_167" not in X and y.name == "y"


def test_every_base_model_learns_the_pattern(stacker, parts):
    X, y = xy(parts[2])
    preds = stacker.predict_bases(X)
    for name in BASE_MODELS:
        assert prediction_metrics(y, preds[name])["r2"] > 0.8, name


def test_combiner_weights_non_negative(stacker):
    assert set(stacker.weights_) == set(BASE_MODELS) and all(w >= 0 for w in stacker.weights_.values())


def test_combiner_fitted_on_val_not_train(parts, monkeypatch):
    calls, original = [], Ridge.fit

    def spy(self, X, y, *a, **k):
        if self.positive:
            calls.append((len(X), np.asarray(y)))
        return original(self, X, y, *a, **k)

    monkeypatch.setattr(Ridge, "fit", spy)
    Stacker().fit(parts[0], parts[1], params={})
    assert len(calls) == 1 and calls[0][0] == len(parts[1])
    assert np.array_equal(calls[0][1], parts[1]["y"].to_numpy())


def test_combiner_sees_predictions_of_train_only_bases(parts, monkeypatch):
    seen, original = [], Ridge.fit

    def spy(self, X, y, *a, **k):
        if self.positive:
            seen.append(np.asarray(X))
        return original(self, X, y, *a, **k)

    monkeypatch.setattr(Ridge, "fit", spy)
    Stacker().fit(parts[0], parts[1], params={})
    alone = BASE_MODELS["ridge"]().fit(*xy(parts[0])).predict(xy(parts[1])[0])
    assert np.allclose(seen[0][:, list(BASE_MODELS).index("ridge")], alone)


def test_bases_refit_on_train_plus_val_with_combiner_frozen(stacker, parts):
    assert all(m.n_rows_seen_ == len(parts[0]) + len(parts[1]) for m in stacker.bases_.values())
    X = xy(parts[2])[0]
    manual = stacker.intercept_ + sum(stacker.weights_[n] * stacker.predict_bases(X)[n] for n in BASE_MODELS)
    assert np.allclose(stacker.predict(X), manual)


def test_params_reach_the_base_models(parts):
    st = Stacker().fit(parts[0], parts[1], params={"rf": {"n_estimators": 7}})
    assert len(st.bases_["rf"].estimator.estimators_) == 7


def test_tuning_never_sees_val_or_test(parts, monkeypatch):
    seen, original = [], GridSearchCV.fit

    def spy(self, X, y, *a, **k):
        seen.append(X)
        return original(self, X, y, *a, **k)

    monkeypatch.setattr(GridSearchCV, "fit", spy)
    best = tune("ridge", *xy(parts[0]), {"model__alpha": [0.1, 1000.0]}, S)
    assert best == {"model__alpha": 0.1}
    assert seen[0].index.max() < parts[1].index.min() and seen[0].index.is_monotonic_increasing


def test_configured_grids_fit_their_models(parts):
    X, y = xy(parts[0].iloc[:600])
    s = dataclasses.replace(S, ensemble=dataclasses.replace(S.ensemble, cv_splits=2))
    for name, grid in S.ensemble.grids.items():
        first = {k: v[:1] for k, v in grid.items()}
        assert set(tune(name, X, y, first, s)) == set(grid)


def test_seasonal_reference_uses_same_hour_last_week(feat):
    raw = raw_frame()
    reference = pd.Series(seasonal_naive(feat), index=feat.index)
    t = feat.index[500]
    assert reference.loc[t] == raw.loc[t + H - 168 * H, "traffic_volume"]


def test_prediction_metrics():
    m = prediction_metrics([1, 2, 3, 4], [1, 2, 3, 8])
    assert m["mae"] == pytest.approx(1.0) and m["rmse"] == pytest.approx(2.0) and m["r2"] == pytest.approx(1 - 16 / 5)
