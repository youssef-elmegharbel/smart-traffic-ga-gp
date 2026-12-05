"""Traffic scenarios: demand description, route files and the scenario sets."""
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from traffic.data import make_features
from traffic.levels import LEVEL_NAMES, volume_to_rate
from traffic.network import APPROACHES, DESTINATION, TURNS

PATTERNS = {
    "balanced": {"N": 0.25, "S": 0.25, "E": 0.25, "W": 0.25},
    "ns_heavy": {"N": 0.35, "S": 0.35, "E": 0.15, "W": 0.15},
    "ew_heavy": {"N": 0.15, "S": 0.15, "E": 0.35, "W": 0.35},
}
TURN_SHARES = {"left": 0.2, "through": 0.7, "right": 0.1}
UNEVEN_TURNS = {"left": 0.4, "through": 0.5, "right": 0.1}
CHANGING_PROFILE = ((0, "light"), (400, "heavy"), (800, "medium"))
WINDOW_HOURS = 24


@dataclass(frozen=True)
class Scenario:
    name: str
    seed: int
    pattern: dict        # share of arrivals per approach, sums to 1
    turns: dict          # left, through and right shares
    rate_profile: list   # (start time in s from simulation start, total veh/h)
    level: str | None    # None when demand changes during the run
    duration_s: int      # measured seconds; the warm-up comes on top

    def to_json(self) -> str:
        return json.dumps(asdict(self))

    @classmethod
    def from_json(cls, text: str) -> "Scenario":
        data = json.loads(text)
        data["rate_profile"] = [(int(t), float(r)) for t, r in data["rate_profile"]]
        return cls(**data)


def pattern_name(sc: Scenario) -> str:
    """The condition label encoded in a set scenario's name (balanced, changing, ...)."""
    for label in ("uneven_turns", "changing", *PATTERNS):
        if sc.name.endswith(label):
            return label
    return sc.name.split("_")[1] if sc.name.startswith("C_") else "other"


def write_routes(sc: Scenario, net, out_dir, warmup_s: int = 300) -> Path:
    """Write one explicit <vehicle> per arrival, so scheduled departures are known exactly.

    In every second each movement gets a vehicle with probability rate/3600, drawn from a
    generator seeded by the scenario, so all controllers face identical demand.
    """
    total = warmup_s + sc.duration_s
    rate = np.zeros(total)
    for start, vph in sc.rate_profile:
        rate[start:] = vph
    movements = [(a, t) for a in APPROACHES for t in TURNS]
    share = np.array([sc.pattern[a] * sc.turns[t] for a, t in movements])
    arrivals = np.random.default_rng(sc.seed).random((total, len(movements))) < np.outer(rate, share) / 3600.0

    lines = ["<routes>", '    <vType id="car"/>']
    lines += [f'    <route id="{a}_{t}" edges="{a}2C C2{DESTINATION[a][t]}"/>' for a, t in movements]
    for n, (second, m) in enumerate(zip(*np.nonzero(arrivals))):
        a, t = movements[m]
        lines.append(f'    <vehicle id="v{n}" type="car" route="{a}_{t}" depart="{second}" '
                     'departLane="best" departSpeed="max"/>')
    lines.append("</routes>")

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"{sc.name}_s{sc.seed}.rou.xml"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def select_window(df_clean: pd.DataFrame, start: pd.Timestamp, hours: int = WINDOW_HOURS) -> pd.Series:
    """Volumes of `hours` consecutive hours. A window with any missing hour is rejected."""
    wanted = pd.date_range(start, periods=hours, freq="h")
    missing = wanted.difference(df_clean.index)
    if len(missing):
        raise ValueError(f"window starting {start} is missing {len(missing)} hours, first {missing[0]}")
    return df_clean.loc[wanted, "traffic_volume"]


def _window_days(df_clean: pd.DataFrame, test_years) -> list[tuple[str, pd.Timestamp]]:
    """Pick a weekday, a weekend day and a holiday from the test years.

    A day qualifies when all of its hours are present and the predictor has a feature
    row for each of them. Among qualifying days the middle one of each kind is taken.
    """
    predictable = make_features(df_clean).index + pd.Timedelta(hours=1)
    per_day = pd.Series(1, index=predictable).groupby(predictable.normalize()).size()
    present = df_clean.groupby(df_clean.index.normalize()).size()
    lo, hi = test_years
    days = [d for d, n in per_day.items()
            if n == WINDOW_HOURS and present.get(d, 0) == WINDOW_HOURS and lo <= d.year <= hi]
    holiday = [d for d in days if bool(df_clean.loc[d, "holiday"])]
    plain = [d for d in days if d not in holiday]
    weekdays = [d for d in plain if d.weekday() in (1, 2, 3)]
    weekends = [d for d in plain if d.weekday() == 5]
    if not weekdays or not weekends:
        raise ValueError("test period has no complete weekday and Saturday for test set C")
    chosen = [("weekday", weekdays[len(weekdays) // 2]), ("weekend", weekends[len(weekends) // 2])]
    if holiday:
        chosen.append(("holiday", holiday[len(holiday) // 2]))
    else:
        chosen.append(("weekday2", weekdays[len(weekdays) // 4]))
    return chosen


def scenario_sets(levels, settings, df_clean: pd.DataFrame) -> dict[str, list[Scenario]]:
    max_rate = settings.levels.max_rate_vph
    duration = settings.episode.measure_s
    rates = {name: volume_to_rate(levels.volumes[name], levels, max_rate) for name in LEVEL_NAMES}

    def grid(prefix, seeds):
        return [
            Scenario(f"{prefix}_{level}_{name}", seed, dict(shares), dict(TURN_SHARES),
                     [(0, rates[level])], level, duration)
            for level in LEVEL_NAMES for name, shares in PATTERNS.items() for seed in seeds
        ]

    test_seeds = settings.seeds.test[: settings.eval.test_seeds_per_scenario]
    test_b = [
        Scenario(f"B_{level}_uneven_turns", seed, dict(PATTERNS["balanced"]), dict(UNEVEN_TURNS),
                 [(0, rates[level])], level, duration)
        for level in LEVEL_NAMES for seed in test_seeds
    ]
    profile = [(t, rates[level]) for t, level in CHANGING_PROFILE]
    test_b += [
        Scenario("B_changing", seed, dict(PATTERNS["balanced"]), dict(TURN_SHARES), list(profile), None, duration)
        for seed in test_seeds
    ]

    test_c = []
    for (kind, day), seed in zip(_window_days(df_clean, settings.data.split["test"]), test_seeds):
        volumes = select_window(df_clean, day)
        hourly = [volume_to_rate(v, levels, max_rate) for v in volumes]
        # hour i is measured in [warmup + i*duration, ...); the warm-up runs at hour 0's rate
        starts = [0] + [settings.episode.warmup_s + i * duration for i in range(1, WINDOW_HOURS)]
        test_c.append(Scenario(f"C_{kind}_{day.date()}", seed, dict(PATTERNS["balanced"]), dict(TURN_SHARES),
                               list(zip(starts, hourly)), None, WINDOW_HOURS * duration))

    return {
        "train": grid("train", settings.seeds.train[: settings.ga.train_seeds]),
        "val": grid("val", settings.seeds.val),
        "test_A": grid("A", test_seeds),
        "test_B": test_b,
        "test_C": test_c,
    }


def save_sets(sets: dict, path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    data = {name: [json.loads(sc.to_json()) for sc in group] for name, group in sets.items()}
    path.write_text(json.dumps(data, indent=1), encoding="utf-8")


def load_sets(path) -> dict[str, list[Scenario]]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return {name: [Scenario.from_json(json.dumps(sc)) for sc in group] for name, group in data.items()}
