"""Use the next-hour volume prediction to choose which GA plan runs each hour."""
import pandas as pd

from traffic.levels import level_for_volume
from traffic.scenarios import WINDOW_HOURS


def window_hours(sc) -> pd.DatetimeIndex:
    """The 24 real hours a test C scenario replays (its name ends with the date)."""
    day = pd.Timestamp(sc.name.rsplit("_", 1)[1])
    return pd.date_range(day, periods=WINDOW_HOURS, freq="h")


def hourly_plan_schedule(hours: pd.DatetimeIndex, predictions: pd.Series, levels, plans: dict) -> list:
    """One plan per hour: the plan of the demand level nearest to that hour's prediction."""
    return [list(plans[level_for_volume(float(predictions.loc[hour]), levels)]) for hour in hours]


def selector_specs(sc, predictions: pd.DataFrame, levels, plans: dict, warmup_s: int, segment_s: int) -> dict:
    """A plan-selector controller per prediction model, plus one that knows the true volume."""
    hours = window_hours(sc)
    sources = {name: predictions[name] for name in predictions.columns if name != "actual"}
    sources["oracle"] = predictions["actual"]
    return {
        f"selector_{name}": {"kind": "selector", "segment_s": segment_s, "offset_s": warmup_s,
                             "schedule": hourly_plan_schedule(hours, series, levels, plans)}
        for name, series in sources.items()
    }


def level_accuracy(pred: pd.DataFrame, actual: pd.Series, levels) -> pd.Series:
    """Share of hours in which each model picks the same level as the true volume."""
    truth = actual.map(lambda v: level_for_volume(v, levels))
    return pd.Series({name: float((pred[name].map(lambda v: level_for_volume(v, levels)) == truth).mean())
                      for name in pred.columns})
