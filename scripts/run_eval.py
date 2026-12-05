"""Run every method on one test set and write the metric and statistics tables.

--smoke runs 2 scenarios x 2 seeds and writes under results/smoke/. It needs the GA and
GP outputs there (run_ga.py and run_gp.py with --pop/--gens create them).
"""
import argparse
import dataclasses
import shutil
import time

import traffic  # noqa: F401  (must come before pandas)

from traffic.config import load_settings
from traffic.evaluate import TEST_SETS, evaluate, summarize, write_statistics


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--set", dest="test_set", choices=TEST_SETS, required=True)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()

    s = load_settings()
    limits = {}
    if args.smoke:
        real = s.paths.results_dir
        s = dataclasses.replace(s, paths=dataclasses.replace(s.paths, results_dir=real / "smoke"))
        (s.paths.results_dir / "ensemble").mkdir(parents=True, exist_ok=True)
        for name in ("levels.json", "ensemble/metrics.csv", "ensemble/test_predictions.csv",
                     "ensemble/feature_importance.csv"):
            shutil.copy(real / name, s.paths.results_dir / name)
        limits = {"max_scenarios": 2, "max_seeds": 2}

    start = time.perf_counter()
    df = evaluate(args.test_set, s, **limits)
    write_statistics(df, args.test_set, s)
    print(f"{args.test_set}: {len(df)} episodes in {time.perf_counter() - start:.0f} s")
    overall = summarize(df.assign(overall="all"), "mean_delay", "overall")
    print(overall.droplevel([0, 1]).sort_values("mean").round(2).to_string())


if __name__ == "__main__":
    main()
