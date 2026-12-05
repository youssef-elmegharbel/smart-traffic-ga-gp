"""Next-hour traffic volume: four base models, tuning, stacking and metrics."""
import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from sklearn.compose import TransformedTargetRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from traffic.data import REFERENCE_LAG, feature_columns


def _ridge(random_state: int = 42):
    return Pipeline([("scale", StandardScaler()), ("model", Ridge())])


def _forest(random_state: int = 42):
    return RandomForestRegressor(n_estimators=200, n_jobs=-1, random_state=random_state)


def _lightgbm(random_state: int = 42):
    return LGBMRegressor(random_state=random_state, n_jobs=-1, deterministic=True, force_col_wise=True,
                         verbosity=-1)


def _network(random_state: int = 42):
    mlp = MLPRegressor(hidden_layer_sizes=(64, 32), early_stopping=True, max_iter=500, random_state=random_state)
    # the target is scaled too: volumes in the thousands train the network very slowly
    return Pipeline([("scale", StandardScaler()),
                     ("model", TransformedTargetRegressor(regressor=mlp, transformer=StandardScaler()))])


BASE_MODELS = {"ridge": _ridge, "rf": _forest, "lgbm": _lightgbm, "mlp": _network}


def xy(part: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    return part[feature_columns(part)], part["y"]


def tune(name: str, X, y, grid: dict, settings) -> dict:
    """Best hyperparameters by time-ordered cross-validation inside the given years."""
    search = GridSearchCV(
        BASE_MODELS[name](settings.ensemble.random_state), grid,
        cv=TimeSeriesSplit(n_splits=settings.ensemble.cv_splits), scoring="neg_mean_absolute_error",
    )
    search.fit(X.sort_index(), y.sort_index())
    return search.best_params_


class _Counted:
    """A base model that remembers how many rows it was last fitted on."""

    def __init__(self, estimator):
        self.estimator = estimator
        self.n_rows_seen_ = 0

    def fit(self, X, y):
        self.estimator.fit(X, y)
        self.n_rows_seen_ = len(X)
        return self

    def predict(self, X):
        return self.estimator.predict(X)


class Stacker:
    """Non-negative ridge combination of the base models.

    The combiner learns from predictions on the validation year of bases fitted on the
    training years. The bases are then refitted on both, and the combiner stays frozen.
    """

    def __init__(self, random_state: int = 42):
        self.random_state = random_state

    def fit(self, train: pd.DataFrame, val: pd.DataFrame, params: dict) -> "Stacker":
        self.bases_ = {
            name: _Counted(factory(self.random_state).set_params(**params.get(name, {})))
            for name, factory in BASE_MODELS.items()
        }
        self._fit_bases(train)
        X_val, y_val = xy(val)
        self.combiner_ = Ridge(positive=True).fit(self.predict_bases(X_val), y_val)
        self.weights_ = {name: float(w) for name, w in zip(self.bases_, self.combiner_.coef_)}
        self.intercept_ = float(self.combiner_.intercept_)
        self._fit_bases(pd.concat([train, val]))
        return self

    def _fit_bases(self, data: pd.DataFrame) -> None:
        X, y = xy(data)
        for model in self.bases_.values():
            model.fit(X, y)

    def predict_bases(self, X: pd.DataFrame) -> pd.DataFrame:
        return pd.DataFrame({name: m.predict(X) for name, m in self.bases_.items()}, index=X.index)

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return self.combiner_.predict(self.predict_bases(X))


def seasonal_naive(feat: pd.DataFrame) -> np.ndarray:
    """"Same hour last week" for the target hour t + 1, that is the volume at t - 167 h."""
    return feat[f"lag_{REFERENCE_LAG}"].to_numpy()


def prediction_metrics(y, yhat) -> dict:
    return {
        "mae": float(mean_absolute_error(y, yhat)),
        "rmse": float(np.sqrt(mean_squared_error(y, yhat))),
        "r2": float(r2_score(y, yhat)),
    }
