import dataclasses
import json

import pytest

from traffic import ga
from traffic.config import load_settings
from traffic.ga import evolve_ga, repair, select_final_ga
from traffic.scenarios import PATTERNS, TURN_SHARES, Scenario


def small_settings(pop=20, gens=15, results_dir=None):
    s = load_settings()
    s = dataclasses.replace(s, ga=dataclasses.replace(s.ga, pop=pop, gens=gens))
    if results_dir:
        s = dataclasses.replace(s, paths=dataclasses.replace(s.paths, results_dir=results_dir))
    return s


def toy_eval(population, scenarios, settings):
    return [float(sum((g - 40) ** 2 for g in ind)) for ind in population]


def sc(level):
    return Scenario(f"val_{level}_balanced", 101, PATTERNS["balanced"], TURN_SHARES, [(0, 500.0)], level, 900)


def test_repair_rounds_and_clips():
    assert repair([7.4, 8.6, 61.0, 30.49]) == [8, 9, 60, 30]


def test_ga_improves_on_toy_fitness(monkeypatch):
    monkeypatch.setattr(ga, "_evaluate_batch", toy_eval)
    r = evolve_ga("medium", 0, small_settings(), scenarios=[])
    assert r.best_fitness < r.logbook[0]["min"]
    assert all(8 <= g <= 60 and isinstance(g, int) for g in r.best)
    assert r.best_fitness == toy_eval([r.best], [], None)[0]
    assert [row["gen"] for row in r.logbook] == list(range(16))


def test_elitism_never_loses_the_best(monkeypatch):
    monkeypatch.setattr(ga, "_evaluate_batch", toy_eval)
    mins = [row["min"] for row in evolve_ga("medium", 3, small_settings(), []).logbook]
    assert mins == sorted(mins, reverse=True)


def test_ga_is_seeded(monkeypatch):
    monkeypatch.setattr(ga, "_evaluate_batch", toy_eval)
    ss = small_settings(pop=10, gens=4)
    a, b, c = (evolve_ga("medium", seed, ss, []) for seed in (7, 7, 8))
    assert a.best == b.best and a.logbook == b.logbook
    assert a.logbook != c.logbook


def test_only_training_scenarios_of_the_level_are_used_and_counted(monkeypatch):
    seen, genomes = set(), []

    def spy(population, scenarios, settings):
        seen.update(s.level for s in scenarios)
        genomes.extend(tuple(i) for i in population)
        return toy_eval(population, scenarios, settings)

    monkeypatch.setattr(ga, "_evaluate_batch", spy)
    r = evolve_ga("heavy", 1, small_settings(pop=8, gens=3), [sc("light"), sc("heavy"), sc("heavy")])
    assert seen == {"heavy"}
    assert len(genomes) == len(set(genomes))               # identical plans are not simulated twice
    assert r.n_sim_evals == len(genomes) * 2


def test_final_plan_is_the_best_run_on_validation(monkeypatch, tmp_path):
    monkeypatch.setattr(ga, "_evaluate_batch", toy_eval)
    ss = small_settings(results_dir=tmp_path)
    fake = lambda best: ga.GAResult(best, 0.0, [], 0, 0.0)
    runs = {level: [fake([10, 10, 10, 10]), fake([38, 41, 40, 40]), fake([55, 55, 55, 55])]
            for level in ("light", "medium", "heavy")}
    plans = select_final_ga(runs, [sc("light"), sc("medium"), sc("heavy")], ss)
    assert plans["medium"] == [38, 41, 40, 40]
    assert json.loads((tmp_path / "ga" / "plans.json").read_text()) == plans
