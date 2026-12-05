"""Build the network, fit the demand levels and write every scenario and route file."""
import traffic  # noqa: F401  (must come before pandas)

from traffic.config import load_settings
from traffic.data import clean, load_raw
from traffic.levels import fit_levels, save_levels, volume_to_rate
from traffic.network import build_network
from traffic.scenarios import save_sets, scenario_sets, write_routes


def main() -> None:
    s = load_settings()
    net = build_network(s.paths.net_dir)
    df, _ = clean(load_raw(s.paths.raw_csv), s.data.rain_max_mm, s.data.gap_hours)

    lo, hi = s.data.split["train"]
    train_volume = df[(df.index.year >= lo) & (df.index.year <= hi)]["traffic_volume"]
    levels = fit_levels(train_volume, s.levels.percentiles, s.levels.reference_percentile)
    save_levels(levels, s.paths.results_dir / "levels.json")
    for name, volume in levels.volumes.items():
        print(f"{name}: dataset volume {volume:.0f} veh/h -> "
              f"{volume_to_rate(volume, levels, s.levels.max_rate_vph):.0f} veh/h at the intersection")

    sets = scenario_sets(levels, s, df)
    save_sets(sets, s.paths.scenario_dir / "sets.json")
    for name, group in sets.items():
        for sc in group:
            write_routes(sc, net, s.paths.scenario_dir / name, s.episode.warmup_s)
        print(f"{name}: {len(group)} scenarios")
    print("test C windows:", ", ".join(sc.name for sc in sets["test_C"]))


if __name__ == "__main__":
    main()
