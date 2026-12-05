"""Run every method on the test sets and compare them statistically."""
import dataclasses
import json

import numpy as np
import pandas as pd
from scipy import stats

from traffic.gp import load_best
from traffic.integration import selector_specs
from traffic.levels import load_levels
from traffic.scenarios import load_sets, pattern_name
from traffic.sim import run_many

_run = run_many          # patched in tests
TEST_SETS = ("test_A", "test_B", "test_C")
METRICS = ("mean_delay", "avg_wait", "avg_queue", "max_queue", "throughput", "avg_travel_time", "max_wait",
           "n_longwait", "n_switches", "n_uninserted", "n_unfinished")
DEFAULT_PAIRS = (("gp", "baseline"), ("gp", "actuated"), ("gp", "ga_single"),
                 ("ga_level", "baseline"), ("ga_single", "baseline"))
SELECTOR_PAIRS = (("selector_stacking", "baseline"), ("selector_stacking", "actuated"),
                  ("selector_stacking", "ga_single"), ("selector_stacking", "gp"),
                  ("selector_stacking", "selector_oracle"), ("selector_stacking", "selector_same_hour_last_week"))


def load_artifacts(settings) -> dict:
    """Everything the earlier experiments produced that the methods need."""
    results = settings.paths.results_dir
    return {
        "plans": json.loads((results / "ga" / "plans.json").read_text(encoding="utf-8")),
        "gp": load_best(results / "gp" / "best.txt"),
        "levels": load_levels(results / "levels.json"),
        "predictions": pd.read_csv(results / "ensemble" / "test_predictions.csv", index_col="time",
                                   parse_dates=["time"]),
    }


def method_specs(test_set: str, sc, settings, artifacts: dict | None = None) -> dict[str, dict]:
    """The controller spec of each method on one scenario."""
    art = artifacts or load_artifacts(settings)
    fixed = lambda greens: {"kind": "fixed", "greens": list(greens)}
    specs = {
        "baseline": fixed(settings.baseline.greens),
        "actuated": {"kind": "actuated"},
        "ga_single": fixed(art["plans"]["medium"]),
        "gp": {"kind": "gp", "expr": art["gp"], "decision_interval_s": settings.gp.decision_interval_s},
    }
    if test_set == "test_C":
        specs |= selector_specs(sc, art["predictions"], art["levels"], art["plans"],
                                settings.episode.warmup_s, settings.episode.measure_s)
    else:
        # GA-level is told the demand level; with changing demand it can only use medium
        specs["ga_level"] = fixed(art["plans"][sc.level or "medium"])
    return specs


def _scenarios(test_set: str, settings) -> list:
    group = load_sets(settings.paths.scenario_dir / "sets.json")[test_set]
    if test_set != "test_C":
        return group
    seeds = settings.seeds.test[: settings.eval.test_c_seeds]
    return [dataclasses.replace(sc, seed=seed) for sc in group for seed in seeds]


def evaluate(test_set: str, settings, max_scenarios: int | None = None,
             max_seeds: int | None = None) -> pd.DataFrame:
    """One row per (scenario, seed, method); saved to results/eval/<test_set>.csv."""
    scenarios = _scenarios(test_set, settings)
    if max_scenarios:
        names = list(dict.fromkeys(sc.name for sc in scenarios))[:max_scenarios]
        scenarios = [sc for sc in scenarios if sc.name in names]
    if max_seeds:
        seeds = sorted({sc.seed for sc in scenarios})[:max_seeds]
        scenarios = [sc for sc in scenarios if sc.seed in seeds]

    artifacts = load_artifacts(settings)
    jobs = [(sc, method, spec) for sc in scenarios
            for method, spec in method_specs(test_set, sc, settings, artifacts).items()]
    results = _run([(sc, spec) for sc, _, spec in jobs], settings)

    rows, series, first_seed = [], {}, {}
    for (sc, method, _), result in zip(jobs, results):
        rows.append({"test_set": test_set, "scenario": sc.name, "seed": sc.seed,
                     "level": sc.level or "varying", "pattern": pattern_name(sc), "method": method,
                     **result.metrics})
        if first_seed.setdefault(sc.name, sc.seed) == sc.seed:
            series[f"{sc.name}|{sc.seed}|{method}"] = result.queue_series
    df = pd.DataFrame(rows)

    out = settings.paths.results_dir / "eval"
    (out / "series").mkdir(parents=True, exist_ok=True)
    df.to_csv(out / f"{test_set}.csv", index=False)
    np.savez_compressed(out / "series" / f"{test_set}.npz", **series)
    return df


def summarize(df: pd.DataFrame, metric: str, by: str = "level") -> pd.DataFrame:
    """Mean and 95% t-interval over seeds, per (test set, group, method).

    Scenarios that share a group are first averaged within each seed, so that n counts
    independent seeds rather than rows.
    """
    per_seed = df.groupby(["test_set", by, "method", "seed"])[metric].mean()
    rows = {}
    for key, x in per_seed.groupby(level=[0, 1, 2]):
        x = x.to_numpy()
        mean, n = float(x.mean()), len(x)
        sem = float(stats.sem(x)) if n > 1 else np.nan
        if n > 1 and sem > 0:
            lo, hi = stats.t.interval(0.95, n - 1, loc=mean, scale=sem)
        else:
            lo = hi = mean if n > 1 else np.nan
        rows[key] = {"mean": mean, "ci_lo": float(lo), "ci_hi": float(hi), "n": n}
    out = pd.DataFrame.from_dict(rows, orient="index")
    out.index = pd.MultiIndex.from_tuples(out.index, names=["test_set", by, "method"])
    return out


def _wilcoxon_p(a, b) -> float:
    """Two-sided Wilcoxon signed-rank p-value; 1 when the two samples are identical."""
    return 1.0 if np.allclose(a - b, 0) else float(stats.wilcoxon(a, b).pvalue)


def paired_tests(df: pd.DataFrame, metric: str, pairs=DEFAULT_PAIRS + SELECTOR_PAIRS) -> pd.DataFrame:
    """Two-sided Wilcoxon signed-rank test per pair of methods.

    ``p`` pairs on matched (scenario, seed). Scenarios that share a seed are not
    independent, so ``p_seed`` first averages the scenarios within each seed, the same
    unit the confidence intervals use.
    """
    rows = []
    for test_set, group in df.groupby("test_set"):
        table = group.pivot_table(index=["scenario", "seed"], columns="method", values=metric)
        for a, b in pairs:
            if a not in table or b not in table:
                continue
            both = table[[a, b]].dropna()
            seeds = both.groupby(level="seed").mean()
            rows.append({"test_set": test_set, "metric": metric, "a": a, "b": b,
                         "mean_diff": float((both[a] - both[b]).mean()),
                         "p": _wilcoxon_p(both[a], both[b]), "n": len(both),
                         "p_seed": _wilcoxon_p(seeds[a], seeds[b]), "n_seed": len(seeds)})
    columns = ["test_set", "metric", "a", "b", "mean_diff", "p", "n", "p_seed", "n_seed"]
    return pd.DataFrame(rows, columns=columns)


def write_statistics(df: pd.DataFrame, test_set: str, settings) -> None:
    """Summary tables (by level, by condition and overall) and the paired tests of one set."""
    out = settings.paths.results_dir / "eval"
    for by in ("level", "pattern", "test_set"):
        frames = []
        for metric in METRICS:
            data = df.assign(overall="all") if by == "test_set" else df
            table = summarize(data, metric, "overall" if by == "test_set" else by)
            frames.append(table.reset_index().assign(metric=metric))
        name = "overall" if by == "test_set" else by
        pd.concat(frames).to_csv(out / f"{test_set}_summary_by_{name}.csv", index=False)
    pd.concat([paired_tests(df, metric) for metric in METRICS]).to_csv(
        out / f"{test_set}_paired_tests.csv", index=False)
