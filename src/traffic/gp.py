"""Genetic programming of an adaptive signal rule, with simplification and drawing."""
import random
import statistics
import time
from dataclasses import dataclass
from operator import attrgetter
from pathlib import Path

import sympy as sp
from deap import base, creator, gp, tools

from traffic.fitness import gp_fitness
from traffic.gp_primitives import PDIV_EPS, TERMINALS, make_pset
from traffic.sim import run_many

FINALISTS = 5       # best trees of the last generation, re-scored on all training scenarios

if not hasattr(creator, "TrafficGPFitness"):
    creator.create("TrafficGPFitness", base.Fitness, weights=(-1.0,))
    creator.create("TrafficRule", gp.PrimitiveTree, fitness=creator.TrafficGPFitness)


@dataclass
class GPResult:
    best_expr: str
    best_fitness: float    # on all training scenarios
    logbook: list          # one dict per generation: gen, min, avg, std, best_size
    n_sim_evals: int
    wall_s: float
    size: int


def _evaluate_batch(population, scenarios, settings) -> list[float]:
    interval = settings.gp.decision_interval_s
    specs = [{"kind": "gp", "expr": str(ind), "decision_interval_s": interval} for ind in population]
    results = run_many([(sc, spec) for spec in specs for sc in scenarios], settings)
    n = len(scenarios)
    return [gp_fitness(results[i * n:(i + 1) * n], len(ind), settings.fitness, settings.episode.measure_s)
            for i, ind in enumerate(population)]


def generation_subset(scenarios, run_seed: int, gen: int, size: int) -> list:
    """A rotating training subset with the same number of scenarios from every level."""
    rng = random.Random(run_seed * 100_003 + gen)
    by_level: dict = {}
    for sc in scenarios:
        by_level.setdefault(sc.level, []).append(sc)
    if not by_level:
        return []
    each = size // len(by_level)
    chosen = [sc for group in by_level.values() for sc in rng.sample(group, min(each, len(group)))]
    rest = [sc for sc in scenarios if sc not in chosen]
    return chosen + rng.sample(rest, min(size - len(chosen), len(rest)))


def evolve_gp(run_seed: int, settings, scenarios) -> GPResult:
    start = time.perf_counter()
    cfg = settings.gp
    pset = make_pset()
    random.seed(run_seed)              # DEAP and the ephemeral constants use the global generator
    simulated = 0

    toolbox = base.Toolbox()
    toolbox.register("grow", gp.genHalfAndHalf, pset=pset, min_=cfg.init_min_depth, max_=cfg.init_max_depth)
    toolbox.register("subtree", gp.genFull, min_=0, max_=2)
    toolbox.register("mate", gp.cxOnePoint)

    def mutate(individual):
        if random.random() < 0.5:
            return gp.mutUniform(individual, expr=toolbox.subtree, pset=pset)
        return gp.mutNodeReplacement(individual, pset=pset)

    toolbox.register("mutate", mutate)
    limit = gp.staticLimit(key=attrgetter("height"), max_value=cfg.max_depth)
    toolbox.decorate("mate", limit)
    toolbox.decorate("mutate", limit)

    def evaluate(population, chosen):
        nonlocal simulated
        unique = {str(ind): ind for ind in population}
        scores = dict(zip(unique, _evaluate_batch(list(unique.values()), chosen, settings)))
        simulated += len(unique) * len(chosen)
        for ind in population:
            ind.fitness.values = (scores[str(ind)],)

    population = [creator.TrafficRule(toolbox.grow()) for _ in range(cfg.pop)]
    logbook = []
    for gen in range(cfg.gens + 1):
        # the subset changes every generation, so everyone (elites too) is scored again
        evaluate(population, generation_subset(scenarios, run_seed, gen, cfg.subset_size))
        values = [ind.fitness.values[0] for ind in population]
        leader = tools.selBest(population, 1)[0]
        logbook.append({"gen": gen, "min": min(values), "avg": statistics.fmean(values),
                        "std": statistics.pstdev(values), "best_size": len(leader)})
        if gen == cfg.gens:
            break
        elites = [toolbox.clone(ind) for ind in tools.selBest(population, cfg.elites)]
        children = [toolbox.clone(ind) for ind in
                    tools.selTournament(population, cfg.pop - cfg.elites, tournsize=cfg.tournsize)]
        for i in range(1, len(children), 2):
            if random.random() < cfg.cx_prob:
                children[i - 1], children[i] = toolbox.mate(children[i - 1], children[i])
        for i in range(len(children)):
            if random.random() < cfg.mut_prob:
                (children[i],) = toolbox.mutate(children[i])
        population = elites + children

    ranked = sorted(population, key=lambda ind: ind.fitness.values[0])
    finalists = list({str(ind): toolbox.clone(ind) for ind in ranked}.values())[:FINALISTS]
    evaluate(finalists, list(scenarios))
    best = tools.selBest(finalists, 1)[0]
    return GPResult(str(best), best.fitness.values[0], logbook, simulated,
                    time.perf_counter() - start, len(best))


# --- explaining the evolved rule ---------------------------------------------------

def _parse(expr: str) -> gp.PrimitiveTree:
    return gp.PrimitiveTree.from_string(expr, make_pset())


def _to_sympy(tree):
    symbols = {name: sp.Symbol(name, real=True) for name in TERMINALS}
    pdiv_fn = sp.Function("pdiv")

    def divide(a, b):
        if b.is_number:
            return sp.Integer(1) if abs(b) < PDIV_EPS else a / b
        return pdiv_fn(a, b)       # kept as is: a / b would differ where b is zero

    ops = {
        "add": lambda a, b: a + b,
        "sub": lambda a, b: a - b,
        "mul": lambda a, b: a * b,
        "pdiv": divide,
        "min": sp.Min,
        "max": sp.Max,
        "if_gt": lambda a, b, c, d: sp.Piecewise((c, a > b), (d, True)),
    }
    nodes = iter(tree)

    def build():
        node = next(nodes)
        if isinstance(node, gp.Primitive):
            return ops[node.name](*[build() for _ in range(node.arity)])
        text = node.format()
        return symbols[text] if text in symbols else sp.sympify(text)

    return build()


def simplify(expr: str) -> str:
    """The same rule as a shorter formula. pdiv stays where its denominator can vary."""
    return str(_to_sympy(_parse(expr)))


def draw(expr: str, path) -> None:
    """Save a diagram of the expression tree."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    nodes, edges, labels = gp.graph(_parse(expr))
    children: dict = {n: [] for n in nodes}
    for parent, child in edges:
        children[parent].append(child)
    position, next_leaf = {}, 0

    def place(node, depth):
        nonlocal next_leaf
        if not children[node]:
            x = next_leaf
            next_leaf += 1
        else:
            xs = [place(c, depth + 1) for c in children[node]]
            x = (xs[0] + xs[-1]) / 2
        position[node] = (x, -depth)
        return x

    place(0, 0)
    depth = -min(y for _, y in position.values())
    fig, ax = plt.subplots(figsize=(max(6, next_leaf * 1.1), max(3, (depth + 1) * 1.0)))
    for parent, child in edges:
        (x0, y0), (x1, y1) = position[parent], position[child]
        ax.plot([x0, x1], [y0, y1], color="0.6", zorder=1)
    for node in nodes:
        x, y = position[node]
        label = labels[node]
        label = f"{label:.3g}" if isinstance(label, float) else str(label)
        leaf = not children[node]
        ax.text(x, y, label, ha="center", va="center", fontsize=9, zorder=2,
                bbox=dict(boxstyle="round", fc="#e8f1fb" if leaf else "#fdf0d5", ec="0.4"))
    ax.set_xlim(-0.7, next_leaf - 0.3)
    ax.set_ylim(-depth - 0.5, 0.5)
    ax.axis("off")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def load_best(path) -> str:
    first = Path(path).read_text(encoding="utf-8").splitlines()[0]
    return first.removeprefix("raw: ")


def select_final_gp(results, val_scenarios, settings) -> str:
    """Keep the run whose rule does best on the validation scenarios."""
    out = settings.paths.results_dir / "gp"
    out.mkdir(parents=True, exist_ok=True)
    trees = [creator.TrafficRule(_parse(r.best_expr)) for r in results]
    scores = _evaluate_batch(trees, list(val_scenarios), settings)
    winner = min(range(len(results)), key=scores.__getitem__)
    expr = results[winner].best_expr
    rows = ["run,size,validation_fitness,chosen"] + [
        f"{i},{r.size},{score:.4f},{int(i == winner)}" for i, (r, score) in enumerate(zip(results, scores))]
    (out / "validation.csv").write_text("\n".join(rows) + "\n", encoding="utf-8")
    (out / "best.txt").write_text(
        f"raw: {expr}\nsimplified: {simplify(expr)}\nrun: {winner}\nnodes: {len(trees[winner])}\n"
        f"validation fitness: {scores[winner]:.4f}\n", encoding="utf-8")
    return expr
