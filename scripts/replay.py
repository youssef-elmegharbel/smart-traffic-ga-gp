"""Visual demo: watch methods side by side in the SUMO viewer on one test scenario.

Needs the outputs of the full run (results/). Examples:

    python scripts/replay.py --scenario A_heavy_ew_heavy
    python scripts/replay.py --scenario B_changing --method baseline gp actuated --paused
"""
import argparse
import ctypes
import sys

import traffic  # noqa: F401  (must come before pandas)

import pandas as pd

from traffic.config import load_settings
from traffic.evaluate import method_specs
from traffic.replay import find_scenario, pick_methods, replay

SHOWN = ("mean_delay", "avg_wait", "avg_queue", "max_wait", "throughput")


def screen_size() -> tuple[int, int]:
    if sys.platform == "win32":
        user32 = ctypes.windll.user32
        return user32.GetSystemMetrics(0), user32.GetSystemMetrics(1)
    return 1920, 1080


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--scenario", required=True, help="a test scenario name; a wrong name lists them all")
    parser.add_argument("--method", nargs="+", help="default: baseline, the GA plan and gp")
    parser.add_argument("--seed", type=int, help="default: the first test seed")
    parser.add_argument("--delay", type=int, default=100, help="milliseconds per simulated second (default 100)")
    parser.add_argument("--paused", action="store_true", help="wait for the play button in each window")
    parser.add_argument("--close", action="store_true", help="close the windows when the episode ends")
    args = parser.parse_args()

    s = load_settings()
    try:
        test_set, sc = find_scenario(args.scenario, s, args.seed)
        specs = pick_methods(method_specs(test_set, sc, s), args.method)
    except ValueError as error:
        parser.error(str(error))

    print(f"{sc.name}, seed {sc.seed}. Windows from left to right: {', '.join(specs)}.")
    print(f"The first {s.episode.warmup_s} simulated seconds are warm-up and are not measured."
          + ("" if args.close else " When a window says the simulation ended, dismiss the box and close the "
                                   "window; the metrics print once all windows are closed."))
    results = replay(sc, specs, s, screen_size(), delay_ms=args.delay, autostart=not args.paused,
                     close=args.close)

    table = pd.DataFrame(results).T[list(SHOWN)]
    print(table.round(1).to_string())
    saved = s.paths.results_dir / "eval" / f"{test_set}.csv"
    if saved.exists():
        rows = pd.read_csv(saved)
        rows = rows[(rows.scenario == sc.name) & (rows.seed == sc.seed)].set_index("method")
        common = [m for m in table.index if m in rows.index]
        if common:
            gap = (table.loc[common] - rows.loc[common, list(SHOWN)]).abs().to_numpy().max()
            print("These match the saved evaluation results." if gap < 1e-6
                  else f"These differ from the saved evaluation results by up to {gap:.2f}; "
                       "did you close a window before the episode ended?")


if __name__ == "__main__":
    main()
