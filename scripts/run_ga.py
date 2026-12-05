"""Evolve fixed signal plans: several independent runs per demand level.

Passing --pop or --gens makes it a smoke run, written under results/smoke/.
"""
import argparse
import dataclasses
import statistics

import traffic  # noqa: F401  (must come before pandas)

from traffic.config import load_settings
from traffic.ga import evolve_ga, select_final_ga
from traffic.levels import LEVEL_NAMES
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
            s, ga=dataclasses.replace(s.ga, pop=args.pop or s.ga.pop, gens=args.gens or s.ga.gens),
            paths=dataclasses.replace(s.paths, results_dir=s.paths.results_dir / "smoke"))
    out = s.paths.results_dir / "ga"
    out.mkdir(parents=True, exist_ok=True)

    results, summary = {}, ["level,runs,best_fitness_mean,best_fitness_std,sim_evals,wall_s"]
    for level in LEVEL_NAMES:
        runs = []
        for number, seed in enumerate(s.ga.run_seeds[: s.ga.runs]):
            r = evolve_ga(level, seed, s, sets["train"])
            runs.append(r)
            rows = ["gen,min,avg,std"] + [f"{g['gen']},{g['min']:.4f},{g['avg']:.4f},{g['std']:.4f}"
                                          for g in r.logbook]
            (out / f"logbook_{level}_{number}.csv").write_text("\n".join(rows) + "\n", encoding="utf-8")
            print(f"{level} run {number}: plan {r.best}, fitness {r.best_fitness:.2f}, "
                  f"{r.n_sim_evals} episodes in {r.wall_s:.0f} s", flush=True)
        results[level] = runs
        best = [r.best_fitness for r in runs]
        summary.append(f"{level},{len(runs)},{statistics.fmean(best):.4f},"
                       f"{statistics.stdev(best) if len(best) > 1 else 0.0:.4f},"
                       f"{sum(r.n_sim_evals for r in runs)},{sum(r.wall_s for r in runs):.1f}")
    (out / "summary.csv").write_text("\n".join(summary) + "\n", encoding="utf-8")
    print("final plans (chosen on validation):", select_final_ga(results, sets["val"], s))


if __name__ == "__main__":
    main()
