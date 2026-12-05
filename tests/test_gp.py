import dataclasses
import random
from types import SimpleNamespace

import numpy as np
import pytest
from deap import gp

from traffic import gp as gpmod
from traffic.config import load_settings
from traffic.controllers import GPController, Observation, make_controller
from traffic.gp import draw, evolve_gp, generation_subset, make_pset, select_final_gp, simplify
from traffic.scenarios import PATTERNS, TURN_SHARES, Scenario


def obs(queue=(0, 0, 0, 0), current=0, green=10, since=(0, 0, 0, 0)):
    q = np.array(queue, float)
    zero = np.zeros(4)
    return Observation(q, zero.copy(), zero.copy(), zero.copy(), np.array(since, float), current, green)


def safety(current=0, green=10, can=True, must=False):
    return SimpleNamespace(current_phase=current, green_elapsed=green, can_switch=can, must_switch=must, in_green=True)


def small_settings(pop=30, gens=5, results_dir=None):
    s = load_settings()
    s = dataclasses.replace(s, gp=dataclasses.replace(s.gp, pop=pop, gens=gens))
    if results_dir:
        s = dataclasses.replace(s, paths=dataclasses.replace(s.paths, results_dir=results_dir))
    return s


def toy_eval(population, scenarios, settings):
    # rewards big trees, so the depth limit is actually pushed against
    return [100.0 - len(ind) - 5 * ind.height for ind in population]


def scenarios(n_per_level=9):
    return [Scenario(f"t_{level}_{i}", 1, PATTERNS["balanced"], TURN_SHARES, [(0, 500.0)], level, 900)
            for level in ("light", "medium", "heavy") for i in range(n_per_level)]


def test_pset_has_the_required_functions_and_terminals():
    pset = make_pset()
    assert {p.name for p in pset.primitives[object]} == {"add", "sub", "mul", "pdiv", "min", "max", "if_gt"}
    assert pset.arguments == ["queue", "wait_total", "wait_max", "approaching", "since_served", "is_green",
                              "green_elapsed", "others_queue"]


def test_protected_functions():
    f = gp.compile("if_gt(pdiv(queue, wait_total), 2, 10, pdiv(queue, 0))", make_pset())
    q = np.array([6.0, 1.0])
    assert f(q, np.array([2.0, 2.0]), 0, 0, 0, 0, 0, 0).tolist() == [10.0, 1.0]


def test_controller_picks_longest_queue_with_simple_rule():
    assert GPController("queue").request(10, obs(queue=[1, 9, 2, 0]), safety()) == 1


def test_each_phase_sees_its_own_green_and_other_queues():
    assert GPController("is_green").request(10, obs(current=2), safety(current=2)) in (None, 2)
    assert GPController("others_queue").request(10, obs(queue=[5, 0, 3, 4], current=0), safety()) == 1


def test_tie_keeps_current_phase():
    assert GPController("1").request(10, obs(current=2), safety(current=2)) in (None, 2)


def test_gp_nan_scores_keep_current_phase():
    c = GPController("pdiv(queue, 0) * 0 * 1e400")
    assert c.request(10, obs(queue=[1, 2, 3, 4], current=3), safety(current=3)) in (None, 3)


def test_nan_current_phase_loses_to_a_finite_score():
    # queue * 1e308 * 10 overflows for non-empty queues only
    c = GPController("queue * 1e308 * 10 + queue")
    assert c.request(10, obs(queue=[3, 0, 0, 0]), safety()) == 1


def test_forced_switch_chooses_other_phase():
    c = GPController("queue")
    assert c.request(60, obs(queue=[9, 1, 0, 0], green=60), safety(green=60, must=True)) == 1


def test_decides_only_every_interval_and_after_min_green():
    c = GPController("queue", decision_interval_s=5)
    o = obs(queue=[0, 9, 0, 0])
    assert c.request(7, o, safety(green=7, can=False)) is None
    assert c.request(8, o, safety(green=8)) == 1
    assert c.request(9, o, safety(green=9)) is None
    assert c.request(13, o, safety(green=13)) == 1


def test_spec_builds_a_gp_controller():
    c = make_controller({"kind": "gp", "expr": "queue", "decision_interval_s": 5})
    assert isinstance(c, GPController) and c.uses_observation


def test_depth_limit_respected(monkeypatch):
    monkeypatch.setattr(gpmod, "_evaluate_batch", toy_eval)
    r = evolve_gp(0, small_settings(), [])
    tree = gp.PrimitiveTree.from_string(r.best_expr, make_pset())
    assert tree.height <= 6 and len(tree) == r.size
    assert [row["gen"] for row in r.logbook] == list(range(6))


def test_gp_is_seeded(monkeypatch):
    monkeypatch.setattr(gpmod, "_evaluate_batch", toy_eval)
    s = small_settings(pop=12, gens=3)
    assert evolve_gp(4, s, []).best_expr == evolve_gp(4, s, []).best_expr
    assert evolve_gp(4, s, []).logbook != evolve_gp(5, s, []).logbook


def test_subset_rotates_is_seeded_and_covers_all_levels():
    pool = scenarios()
    a, b, c = generation_subset(pool, 1, 0, 6), generation_subset(pool, 1, 0, 6), generation_subset(pool, 1, 1, 6)
    assert a == b and a != c and len(a) == 6
    assert sorted(sc.level for sc in a) == sorted(["light", "medium", "heavy"] * 2)


def test_final_choice_is_made_on_all_training_scenarios(monkeypatch):
    sizes = []

    def spy(population, chosen, settings):
        sizes.append(len(chosen))
        return toy_eval(population, chosen, settings)

    monkeypatch.setattr(gpmod, "_evaluate_batch", spy)
    r = evolve_gp(0, small_settings(pop=10, gens=2), scenarios())
    assert sizes == [6, 6, 6, 27]
    assert r.n_sim_evals > 3 * 6


def test_simplify_is_equivalent():
    assert simplify("add(queue, mul(0, wait_total))") == "queue"
    assert simplify("pdiv(queue, sub(1, 1))") == "1"


def test_simplified_formula_computes_the_same_scores():
    import sympy as sp

    pset = make_pset()
    random.seed(1)
    pdiv = sp.Function("pdiv")
    for _ in range(40):
        tree = gp.PrimitiveTree(gp.genHalfAndHalf(pset, 1, 4))
        values = [random.uniform(0, 20) for _ in pset.arguments]
        expected = float(gp.compile(tree, pset)(*values))
        formula = sp.sympify(simplify(str(tree)), locals={n: sp.Symbol(n, real=True) for n in pset.arguments}
                             | {"pdiv": pdiv})
        got = formula.subs({sp.Symbol(n, real=True): v for n, v in zip(pset.arguments, values)})
        got = got.replace(pdiv, lambda a, b: sp.Integer(1) if abs(b) < 1e-6 else a / b)
        assert float(got) == pytest.approx(expected, rel=1e-6, abs=1e-6), str(tree)


def test_draw_writes_a_picture(tmp_path):
    draw("add(queue, if_gt(wait_max, 10, 1, 0.5))", tmp_path / "tree.png")
    assert (tmp_path / "tree.png").stat().st_size > 1000


def test_final_rule_is_the_best_run_on_validation(monkeypatch, tmp_path):
    def by_name(population, chosen, settings):
        return [0.0 if str(ind) == "queue" else 5.0 for ind in population]

    monkeypatch.setattr(gpmod, "_evaluate_batch", by_name)
    runs = [gpmod.GPResult(e, 0.0, [], 0, 0.0, 1) for e in ("wait_max", "queue", "approaching")]
    assert select_final_gp(runs, scenarios(1), small_settings(results_dir=tmp_path)) == "queue"
    assert gpmod.load_best(tmp_path / "gp" / "best.txt") == "queue"
    assert "simplified: queue" in (tmp_path / "gp" / "best.txt").read_text()
