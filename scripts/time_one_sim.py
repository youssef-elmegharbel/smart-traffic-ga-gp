"""Time one episode per demand level; the result sizes the GA and GP runs."""
import time

import traffic  # noqa: F401  (must come before pandas)

from traffic.config import load_settings
from traffic.scenarios import load_sets, pattern_name
from traffic.sim import run_episode


def main() -> None:
    s = load_settings()
    sets = load_sets(s.paths.scenario_dir / "sets.json")
    fixed = {"kind": "fixed", "greens": s.baseline.greens}
    lines = [f"{'scenario':<24}{'controller':<10}{'s':>6}{'vehicles':>10}{'throughput':>12}"
             f"{'delay s':>9}{'avg queue':>11}{'uninserted':>12}"]
    seen = set()
    for sc in sets["train"]:
        key = (sc.level, pattern_name(sc))
        if key in seen:
            continue
        seen.add(key)
        for name, spec in (("baseline", fixed), ("actuated", {"kind": "actuated"})):
            start = time.perf_counter()
            m = run_episode(sc, spec, s).metrics
            took = time.perf_counter() - start
            lines.append(f"{sc.level + ' ' + pattern_name(sc):<24}{name:<10}{took:>6.2f}{m['n_vehicles']:>10.0f}"
                         f"{m['throughput']:>12.0f}{m['mean_delay']:>9.1f}{m['avg_queue']:>11.1f}"
                         f"{m['n_uninserted']:>12.0f}")
    text = "\n".join(lines)
    print(text)
    s.paths.results_dir.mkdir(parents=True, exist_ok=True)
    (s.paths.results_dir / "timing.txt").write_text(text + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
