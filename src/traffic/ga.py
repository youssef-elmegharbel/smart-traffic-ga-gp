"""Genetic algorithm for fixed signal timing: 4 green durations per demand level."""
import json
import random
import statistics
import time
from dataclasses import dataclass

from deap import base, creator, tools

from traffic.fitness import ga_fitness
from traffic.sim import run_many

if not hasattr(creator, "TrafficGAFitness"):
    creator.create("TrafficGAFitness", base.Fitness, weights=(-1.0,))
    creator.create("TrafficPlan", list, fitness=creator.TrafficGAFitness)


@dataclass
class GAResult:
    best: list             # 4 green times, s
    best_fitness: float    # on the training scenarios
    logbook: list          # one dict per generation: gen, min, avg, std
    n_sim_evals: int       # episodes actually simulated
    wall_s: float


def repair(ind, lo: int = 8, hi: int = 60) -> list[int]:
    """Round genes to whole seconds and clip them to the legal green range."""
    return [int(min(hi, max(lo, round(g)))) for g in ind]


def _evaluate_batch(population, scenarios, settings) -> list[float]:
    specs = [{"kind": "fixed", "greens": list(ind)} for ind in population]
    results = run_many([(sc, spec) for spec in specs for sc in scenarios], settings)
    n = len(scenarios)
    return [ga_fitness(results[i * n:(i + 1) * n], settings.fitness) for i in range(len(specs))]


def evolve_ga(level: str, run_seed: int, settings, scenarios) -> GAResult:
    """One evolution run on the training scenarios of one demand level."""
    start = time.perf_counter()
    cfg = settings.ga
    lo, hi = settings.safety.min_green, settings.safety.max_green
    scenarios = [sc for sc in scenarios if sc.level == level]
    random.seed(run_seed)             # DEAP operators draw from the global generator
    known: dict[tuple, float] = {}    # the simulator is deterministic, so plans are cached
    simulated = 0

    def evaluate(population):
        nonlocal simulated
        new = list(dict.fromkeys(tuple(ind) for ind in population if tuple(ind) not in known))
        if new:
            known.update(zip(new, _evaluate_batch([list(g) for g in new], scenarios, settings)))
            simulated += len(new) * len(scenarios)
        for ind in population:
            ind.fitness.values = (known[tuple(ind)],)

    population = [creator.TrafficPlan(random.randint(lo, hi) for _ in range(4)) for _ in range(cfg.pop)]
    evaluate(population)
    elite = tools.HallOfFame(cfg.elites)
    logbook = []

    def record(gen):
        elite.update(population)
        values = [ind.fitness.values[0] for ind in population]
        logbook.append({"gen": gen, "min": min(values), "avg": statistics.fmean(values),
                        "std": statistics.pstdev(values)})

    record(0)
    for gen in range(1, cfg.gens + 1):
        parents = tools.selTournament(population, cfg.pop - cfg.elites, tournsize=cfg.tournsize)
        children = [creator.TrafficPlan(p) for p in parents]
        for a, b in zip(children[::2], children[1::2]):
            if random.random() < cfg.cx_prob:
                tools.cxBlend(a, b, alpha=cfg.blend_alpha)
        for child in children:
            if random.random() < cfg.mut_prob:
                tools.mutGaussian(child, mu=0.0, sigma=cfg.mut_sigma, indpb=cfg.mut_indpb)
            child[:] = repair(child, lo, hi)
        evaluate(children)
        survivors = []
        for best in elite:
            keep = creator.TrafficPlan(best)
            keep.fitness.values = best.fitness.values
            survivors.append(keep)
        population = survivors + children
        record(gen)

    return GAResult(list(elite[0]), elite[0].fitness.values[0], logbook, simulated, time.perf_counter() - start)


def select_final_ga(results_by_level: dict, val_scenarios, settings) -> dict[str, list[int]]:
    """Per level, keep the run whose plan does best on the validation scenarios."""
    out = settings.paths.results_dir / "ga"
    out.mkdir(parents=True, exist_ok=True)
    plans, rows = {}, ["level,run,plan,validation_fitness,chosen"]
    for level, runs in results_by_level.items():
        scenarios = [sc for sc in val_scenarios if sc.level == level]
        scores = _evaluate_batch([r.best for r in runs], scenarios, settings)
        winner = min(range(len(runs)), key=scores.__getitem__)
        plans[level] = list(runs[winner].best)
        rows += [f"{level},{i},{'-'.join(map(str, r.best))},{score:.4f},{int(i == winner)}"
                 for i, (r, score) in enumerate(zip(runs, scores))]
    (out / "plans.json").write_text(json.dumps(plans, indent=2), encoding="utf-8")
    (out / "validation.csv").write_text("\n".join(rows) + "\n", encoding="utf-8")
    return plans
