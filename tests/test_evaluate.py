import dataclasses
import json

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from traffic import evaluate as ev
from traffic.config import load_settings
from traffic.evaluate import evaluate, method_specs, paired_tests, summarize
from traffic.levels import DemandLevels, save_levels
from traffic.scenarios import PATTERNS, TURN_SHARES, UNEVEN_TURNS, Scenario, save_sets
from traffic.sim import EpisodeResult

PLANS = {"light": [10, 8, 10, 8], "medium": [30, 15, 30, 15], "heavy": [50, 20, 50, 20]}
DAY = pd.date_range("2018-05-22", periods=24, freq="h")


def sc(name, seed, level, duration=900):
    return Scenario(name, seed, PATTERNS["balanced"], TURN_SHARES, [(0, 500.0)], level, duration)


@pytest.fixture
def s(tmp_path):
    base = load_settings()
    s = dataclasses.replace(base, paths=dataclasses.replace(
        base.paths, results_dir=tmp_path / "results", scenario_dir=tmp_path / "scenarios"))
    results = s.paths.results_dir
    for sub in ("ga", "gp", "ensemble"):
        (results / sub).mkdir(parents=True)
    (results / "ga" / "plans.json").write_text(json.dumps(PLANS))
    (results / "gp" / "best.txt").write_text("raw: queue\nsimplified: queue\n")
    pd.DataFrame({"actual": 5000.0, "stacking": 3000.0, "ridge": 1000.0}, index=DAY.rename("time")).to_csv(
        results / "ensemble" / "test_predictions.csv")
    save_levels(DemandLevels({"light": 1000.0, "medium": 3000.0, "heavy": 5000.0}, 6000.0), results / "levels.json")
    seeds = s.seeds.test
    save_sets({
        "test_A": [sc(f"A_{lvl}_balanced", seed, lvl) for lvl in ("light", "heavy") for seed in seeds[:3]],
        "test_B": [Scenario("B_changing", seeds[0], PATTERNS["balanced"], UNEVEN_TURNS, [(0, 500.0)], None, 900)],
        "test_C": [sc("C_weekday_2018-05-22", seeds[0], None, 24 * 900)],
    }, s.paths.scenario_dir / "sets.json")
    return s


@pytest.fixture
def fake_runner(monkeypatch):
    calls = []

    def run(pairs, settings, workers=None):
        calls.extend(pairs)
        return [EpisodeResult({"mean_delay": float(sc_.seed), "avg_wait": 1.0},
                              np.full(sc_.duration_s, 2), np.zeros(sc_.duration_s)) for sc_, _ in pairs]

    monkeypatch.setattr(ev, "_run", run)
    return calls


def test_methods_get_identical_scenarios_and_seeds(s, fake_runner):
    df = evaluate("test_A", s)
    per_method = df.groupby("method")[["scenario", "seed"]].apply(
        lambda g: frozenset(map(tuple, g.to_numpy().tolist())))
    assert per_method.nunique() == 1 and len(per_method.iloc[0]) == 6
    assert set(per_method.index) == {"baseline", "actuated", "ga_level", "ga_single", "gp"}
    assert (df["mean_delay"] == df["seed"]).all()          # rows are not shuffled against results
    saved = pd.read_csv(s.paths.results_dir / "eval" / "test_A.csv")
    assert len(saved) == len(df) == 30
    series = np.load(s.paths.results_dir / "eval" / "series" / "test_A.npz")
    assert len(series.files) == 2 * 5                       # first seed of each scenario, every method


def test_ga_level_uses_the_level_plan(s):
    specs = method_specs("test_A", sc("A_heavy_balanced", 1001, "heavy"), s)
    assert specs["ga_level"]["greens"] == PLANS["heavy"] and specs["ga_single"]["greens"] == PLANS["medium"]
    assert specs["baseline"]["greens"] == [30, 15, 30, 15] and specs["gp"]["expr"] == "queue"


def test_ga_level_falls_back_to_medium_for_changing_demand(s):
    assert method_specs("test_B", sc("B_changing", 1001, None), s)["ga_level"]["greens"] == PLANS["medium"]


def test_set_c_compares_selectors_instead_of_ga_level(s):
    specs = method_specs("test_C", sc("C_weekday_2018-05-22", 1001, None, 24 * 900), s)
    assert set(specs) == {"baseline", "actuated", "ga_single", "gp",
                          "selector_stacking", "selector_ridge", "selector_oracle"}
    assert specs["selector_oracle"]["offset_s"] == 300 and len(specs["selector_oracle"]["schedule"]) == 24


def test_set_c_runs_every_window_with_every_seed(s, fake_runner):
    df = evaluate("test_C", s)
    assert sorted(df.loc[df.method == "baseline", "seed"]) == s.seeds.test[: s.eval.test_c_seeds]
    assert set(df["pattern"]) == {"weekday"}


def test_smoke_limits_scenarios_and_seeds(s, fake_runner):
    df = evaluate("test_A", s, max_scenarios=2, max_seeds=2)
    assert df["scenario"].nunique() == 2 and df["seed"].nunique() == 2


def toy(values_by_method, shuffle=False):
    rows = [{"test_set": "test_A", "scenario": "A_light_balanced", "level": "light", "seed": seed,
             "method": method, "avg_wait": value}
            for method, values in values_by_method.items() for seed, value in enumerate(values)]
    df = pd.DataFrame(rows)
    return df.sample(frac=1, random_state=3) if shuffle else df


def test_ci_matches_scipy():
    x = [10.0, 12.0, 9.0, 15.0, 11.0]
    out = summarize(toy({"gp": x}), "avg_wait")
    lo, hi = stats.t.interval(0.95, len(x) - 1, loc=np.mean(x), scale=stats.sem(x))
    row = out.loc[("test_A", "light", "gp")]
    assert row[["ci_lo", "ci_hi"]].tolist() == pytest.approx([lo, hi])
    assert row["mean"] == pytest.approx(np.mean(x)) and row["n"] == 5


def test_ci_averages_per_seed_before_spreading_over_seeds():
    a = toy({"gp": [1.0, 3.0]})
    b = a.assign(scenario="A_light_ns_heavy", avg_wait=a["avg_wait"] + 10)
    row = summarize(pd.concat([a, b]), "avg_wait").loc[("test_A", "light", "gp")]
    assert row["n"] == 2 and row["mean"] == pytest.approx(7.0)


def test_constant_values_give_a_zero_width_interval():
    row = summarize(toy({"gp": [4.0, 4.0, 4.0]}), "avg_wait").iloc[0]
    assert row["ci_lo"] == row["ci_hi"] == 4.0


def test_paired_test_uses_matched_seeds():
    rng = np.random.default_rng(0)
    base = rng.normal(30, 5, 12)
    gp = base - rng.normal(3, 2, 12)
    p = paired_tests(toy({"gp": gp, "baseline": base}, shuffle=True), "avg_wait", [("gp", "baseline")])
    assert p.iloc[0]["p"] == pytest.approx(stats.wilcoxon(gp, base).pvalue)
    assert p.iloc[0]["mean_diff"] == pytest.approx(np.mean(gp - base)) and p.iloc[0]["n"] == 12


def test_paired_test_is_also_reported_per_seed():
    """Scenarios that share a seed are not independent, so the seed is a second pairing unit."""
    rng = np.random.default_rng(1)
    parts = []
    for k, name in enumerate(("A_light_balanced", "A_light_ns_heavy")):
        base = rng.normal(30 + 10 * k, 5, 8)
        gp = base - rng.normal(2, 2, 8)
        parts.append(toy({"gp": gp, "baseline": base}).assign(scenario=name))
    df = pd.concat(parts)
    means = df.groupby(["seed", "method"])["avg_wait"].mean().unstack()
    row = paired_tests(df, "avg_wait", [("gp", "baseline")]).iloc[0]
    assert row["n"] == 16 and row["n_seed"] == 8
    assert row["p_seed"] == pytest.approx(stats.wilcoxon(means["gp"], means["baseline"]).pvalue)


def test_paired_test_of_identical_methods_and_missing_methods():
    df = toy({"gp": [1.0, 2.0, 3.0], "baseline": [1.0, 2.0, 3.0]})
    p = paired_tests(df, "avg_wait", [("gp", "baseline"), ("ga_level", "baseline")])
    assert len(p) == 1 and p.iloc[0]["p"] == 1.0


def test_statistics_tables_are_written(tmp_path, s):
    rows = [{"test_set": "test_A", "scenario": "A_light_balanced", "level": "light", "pattern": "balanced",
             "seed": seed, "method": method, **{m: seed + k for m in ev.METRICS}}
            for seed in range(5) for k, method in enumerate(("baseline", "gp"))]
    (s.paths.results_dir / "eval").mkdir(exist_ok=True)
    ev.write_statistics(pd.DataFrame(rows), "test_A", s)
    out = s.paths.results_dir / "eval"
    overall = pd.read_csv(out / "test_A_summary_by_overall.csv")
    assert set(overall["metric"]) == set(ev.METRICS) and set(overall["n"]) == {5}
    paired = pd.read_csv(out / "test_A_paired_tests.csv")
    assert set(paired["metric"]) == set(ev.METRICS) and (paired["mean_diff"] == 1).all()
