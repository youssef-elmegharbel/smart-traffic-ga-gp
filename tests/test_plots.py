import dataclasses
import itertools

import numpy as np
import pandas as pd

from traffic import plots
from traffic.config import load_settings
from traffic.evaluate import METRICS, write_statistics
from traffic.levels import DemandLevels, save_levels

METHODS_AB = ("baseline", "actuated", "ga_level", "ga_single", "gp")
METHODS_C = ("baseline", "actuated", "ga_single", "gp", "selector_stacking", "selector_oracle")


def fake_results(root):
    s = load_settings()
    s = dataclasses.replace(s, paths=dataclasses.replace(s.paths, results_dir=root))
    rng = np.random.default_rng(0)
    (root / "eval" / "series").mkdir(parents=True)
    layouts = {
        "test_A": (METHODS_AB, [("A_heavy_ns_heavy", "heavy", "ns_heavy"), ("A_light_balanced", "light", "balanced")]),
        "test_B": (METHODS_AB, [("B_changing", "varying", "changing"), ("B_light_uneven_turns", "light", "uneven_turns")]),
        "test_C": (METHODS_C, [("C_weekday_2018-05-22", "varying", "weekday")]),
    }
    for test_set, (methods, scenarios) in layouts.items():
        rows, series = [], {}
        for (name, level, pattern), seed, method in itertools.product(scenarios, (1, 2, 3), methods):
            rows.append({"test_set": test_set, "scenario": name, "seed": seed, "level": level, "pattern": pattern,
                         "method": method, **{m: float(rng.uniform(1, 9)) for m in METRICS}})
            if seed == 1:
                series[f"{name}|1|{method}"] = rng.integers(0, 30, 1800)
        df = pd.DataFrame(rows)
        df.to_csv(root / "eval" / f"{test_set}.csv", index=False)
        np.savez(root / "eval" / "series" / f"{test_set}.npz", **series)
        write_statistics(df, test_set, s)
    (root / "ga").mkdir()
    (root / "gp").mkdir()
    for level, run in itertools.product(("light", "medium", "heavy"), range(3)):
        pd.DataFrame({"gen": range(4), "min": rng.uniform(1, 2, 4), "avg": rng.uniform(2, 3, 4)}).to_csv(
            root / "ga" / f"logbook_{level}_{run}.csv", index=False)
    for run in range(3):
        pd.DataFrame({"gen": range(4), "min": rng.uniform(1, 2, 4), "avg": rng.uniform(2, 3, 4)}).to_csv(
            root / "gp" / f"logbook_{run}.csv", index=False)
    ens = root / "ensemble"
    ens.mkdir()
    names = ["same_hour_last_week", "ridge", "rf", "lgbm", "mlp", "average", "stacking"]
    pd.DataFrame({"model": names, "mae": rng.uniform(1, 9, 7), "rmse": rng.uniform(1, 9, 7), "r2": 0.9}).to_csv(
        ens / "metrics.csv", index=False)
    idx = pd.date_range("2018-01-01", periods=500, freq="h", name="time")
    pred = pd.DataFrame({n: rng.uniform(0, 6000, 500) for n in ["actual", *names]}, index=idx)
    pred.to_csv(ens / "test_predictions.csv")
    pd.DataFrame({"feature": list("abc"), "gain": [3.0, 2.0, 1.0]}).to_csv(ens / "feature_importance.csv", index=False)
    save_levels(DemandLevels({"light": 1000.0, "medium": 3000.0, "heavy": 5000.0}, 6000.0), root / "levels.json")
    return s


def test_every_figure_is_drawn_from_the_result_files(tmp_path):
    s = fake_results(tmp_path / "results")
    made = plots.make_all(s)
    names = {p.name for p in made}
    assert {"methods_by_load_test_A.png", "methods_by_load_test_B.png", "methods_by_load_test_C.png",
            "queue_over_time_test_A.png", "queue_over_time_test_B.png", "queue_over_time_test_C.png",
            "fitness_curves.png", "ensemble_vs_models.png", "pred_vs_actual.png", "error_by_hour.png",
            "feature_importance.png", "level_accuracy.png"} <= names
    assert all(p.stat().st_size > 3000 for p in made)
    accuracy = pd.read_csv(s.paths.results_dir / "ensemble" / "level_accuracy.csv", index_col="model")
    assert "stacking" in accuracy.index and accuracy["accuracy"].between(0, 1).all()


def test_missing_results_are_skipped_not_fatal(tmp_path):
    s = load_settings()
    s = dataclasses.replace(s, paths=dataclasses.replace(s.paths, results_dir=tmp_path / "empty"))
    assert plots.make_all(s) == []
