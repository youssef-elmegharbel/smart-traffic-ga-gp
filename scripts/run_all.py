"""Run every experiment in order. Steps whose outputs exist are skipped unless --force."""
import argparse
import shutil
import subprocess
import sys
import time
from pathlib import Path

import traffic  # noqa: F401  (must come before pandas)

from traffic.config import DEFAULT_SETTINGS, PROJECT_ROOT, load_settings

SCRIPTS = Path(__file__).resolve().parent


def steps(s) -> list[tuple[list[str], list[Path]]]:
    """(script and arguments, files that show it already ran)"""
    results = s.paths.results_dir
    return [
        (["build_scenarios.py"], [s.paths.scenario_dir / "sets.json", results / "levels.json"]),
        (["run_ensemble.py"], [results / "ensemble" / "metrics.csv", results / "ensemble" / "test_predictions.csv"]),
        (["run_ga.py"], [results / "ga" / "plans.json"]),
        (["run_gp.py"], [results / "gp" / "best.txt"]),
        *[(["run_eval.py", "--set", t], [results / "eval" / f"{t}.csv", results / "eval" / f"{t}_paired_tests.csv"])
          for t in ("test_A", "test_B", "test_C")],
        (["make_plots.py"], []),
    ]


def _execute(args: list[str]) -> None:
    subprocess.run([sys.executable, str(SCRIPTS / args[0]), *args[1:]], check=True, cwd=PROJECT_ROOT)


def run(s, force: bool, execute=_execute) -> None:
    for args, outputs in steps(s):
        name = " ".join(args)
        if outputs and not force and all(path.exists() for path in outputs):
            print(f"== {name}: outputs exist, skipped", flush=True)
            continue
        if args[0] == "run_eval.py":
            freeze_settings(s)
        print(f"== {name}", flush=True)
        start = time.perf_counter()
        execute(args)
        print(f"== {name}: done in {time.perf_counter() - start:.0f} s", flush=True)


def freeze_settings(s) -> None:
    """Keep a copy of the settings (fitness weights included) as they were before testing."""
    s.paths.results_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy(PROJECT_ROOT / DEFAULT_SETTINGS, s.paths.results_dir / "run_settings.yaml")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--force", action="store_true", help="rerun every step")
    run(load_settings(), parser.parse_args().force)


if __name__ == "__main__":
    main()
