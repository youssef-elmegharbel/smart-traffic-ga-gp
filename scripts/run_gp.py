"""Evolve the adaptive signal rule: several independent GP runs.

Passing --pop or --gens makes it a smoke run, written under results/smoke/.
"""
import argparse
import dataclasses
import statistics

import traffic  # noqa: F401  (must come before pandas)

from traffic.config import load_settings
from traffic.gp import draw, evolve_gp, select_final_gp, simplify
from traffic.scenarios import load_sets


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pop", type=int)
    parser.add_argument("--gens", type=int)
    args = parser.parse_args()

    s = load_settings()
    sets = load_sets(s.paths.scenario_dir / "sets.json")
    if args.pop or args.gens:
        s = dataclasses.replace(
            s, gp=dataclasses.replace(s.gp, pop=args.pop or s.gp.pop, gens=args.gens or s.gp.gens),
            paths=dataclasses.replace(s.paths, results_dir=s.paths.results_dir / "smoke"))
    out = s.paths.results_dir / "gp"
    out.mkdir(parents=True, exist_ok=True)

    results = []
    runs_csv = ["run,seed,train_fitness,size,sim_evals,wall_s,expr"]
    for number, seed in enumerate(s.gp.run_seeds[: s.gp.runs]):
        r = evolve_gp(seed, s, sets["train"])
        results.append(r)
        rows = ["gen,min,avg,std,best_size"] + [
            f"{g['gen']},{g['min']:.4f},{g['avg']:.4f},{g['std']:.4f},{g['best_size']}" for g in r.logbook]
        (out / f"logbook_{number}.csv").write_text("\n".join(rows) + "\n", encoding="utf-8")
        runs_csv.append(f'{number},{seed},{r.best_fitness:.4f},{r.size},{r.n_sim_evals},{r.wall_s:.1f},"{r.best_expr}"')
        print(f"run {number}: fitness {r.best_fitness:.2f}, {r.size} nodes, {r.n_sim_evals} episodes "
              f"in {r.wall_s:.0f} s\n  {simplify(r.best_expr)}", flush=True)
    (out / "runs.csv").write_text("\n".join(runs_csv) + "\n", encoding="utf-8")

    fitness = [r.best_fitness for r in results]
    (out / "summary.csv").write_text(
        "runs,best_fitness_mean,best_fitness_std,sim_evals,wall_s\n"
        f"{len(results)},{statistics.fmean(fitness):.4f},"
        f"{statistics.stdev(fitness) if len(fitness) > 1 else 0.0:.4f},"
        f"{sum(r.n_sim_evals for r in results)},{sum(r.wall_s for r in results):.1f}\n", encoding="utf-8")

    best = select_final_gp(results, sets["val"], s)
    draw(best, out / "best_tree.png")
    print("final rule (chosen on validation):", best)
    print("simplified:", simplify(best))


if __name__ == "__main__":
    main()
