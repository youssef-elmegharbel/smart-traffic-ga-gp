"""Draw all figures from the result files. --smoke reads and writes results/smoke/."""
import argparse
import dataclasses

import traffic  # noqa: F401  (must come before pandas)

from traffic.config import load_settings
from traffic.plots import make_all


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    s = load_settings()
    if args.smoke:
        s = dataclasses.replace(s, paths=dataclasses.replace(s.paths, results_dir=s.paths.results_dir / "smoke"))
    for path in make_all(s):
        print(path)


if __name__ == "__main__":
    main()
