"""Record the fallback showcase: results/showcase/replay.html, which opens by double click.

Needs the outputs of the full run (results/). Every recorded run is checked against the
saved evaluation, and nothing is written if one differs.

    python scripts/record_showcase.py
"""
import argparse
import sys

import traffic  # noqa: F401  (must come before pandas)

from traffic.config import load_settings
from traffic.showcase.record import record_all


def main() -> None:
    argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter).parse_args()
    s = load_settings()
    try:
        path = record_all(s)
    except (FileNotFoundError, RuntimeError, ValueError) as error:
        sys.exit(f"Not recorded: {error}")
    print(f"Written {path} ({path.stat().st_size / 1e6:.1f} MB). Open it by double click.")


if __name__ == "__main__":
    main()
