"""What the page asks for: a scenario, a seed and methods, checked and turned into specs."""
import math

import pandas as pd

from traffic.evaluate import method_specs
from traffic.levels import LEVEL_NAMES, volume_to_rate
from traffic.replay import find_scenario
from traffic.scenarios import TURN_SHARES, Scenario, load_sets

METHODS = ("baseline", "ga", "gp", "actuated")
DEFAULT_METHODS = ("baseline", "ga", "gp")
LABELS = {"baseline": "Fixed 30/15 s", "gp": "GP rule", "actuated": "SUMO actuated"}
LIVE_SETS = ("test_A", "test_B")          # test C days are six simulated hours each
VOLUME_VPH = (100.0, 2400.0)
LEFT_SHARE = (0.0, 0.6)
MAX_SEED = 99_999


def live_scenarios(settings) -> list[dict]:
    sets = load_sets(settings.paths.scenario_dir / "sets.json")
    found = {sc.name: test_set for test_set in LIVE_SETS for sc in sets.get(test_set, [])}
    return [{"name": name, "set": test_set} for name, test_set in found.items()]


def _number(params: dict, key: str, low: float, high: float) -> float:
    try:
        value = float(params[key])
    except (KeyError, ValueError):
        raise ValueError(f"{key} must be a number") from None
    if not (math.isfinite(value) and low <= value <= high):
        raise ValueError(f"{key} must be between {low:g} and {high:g}")
    return value


def _seed(text: str) -> int:
    if not (text.isascii() and text.isdigit() and int(text) <= MAX_SEED):
        raise ValueError(f"seed must be a whole number from 0 to {MAX_SEED}")
    return int(text)


def custom_scenario(params: dict, settings, levels) -> Scenario:
    volume = _number(params, "volume", *VOLUME_VPH)
    weights = {a: _number(params, a.lower(), 0.0, 100.0) for a in ("N", "E", "S", "W")}
    total = sum(weights.values())
    if total <= 0:
        raise ValueError("at least one approach needs a share above 0")
    left = _number(params, "left", *LEFT_SHARE)
    right = TURN_SHARES["right"]
    rates = {name: volume_to_rate(levels.volumes[name], levels, settings.levels.max_rate_vph)
             for name in LEVEL_NAMES}
    level = min(rates, key=lambda name: abs(rates[name] - volume))
    return Scenario("custom", _seed(params.get("seed", "")), {a: w / total for a, w in weights.items()},
                    {"left": left, "through": 1.0 - right - left, "right": right},
                    [(0, volume)], level, settings.episode.measure_s)


def parse_request(params: dict[str, str], settings, levels) -> tuple[str | None, Scenario, list[str]]:
    """(test set or None for custom traffic, scenario, method keys). ValueError says what is wrong."""
    text = params.get("methods")
    methods = list(DEFAULT_METHODS) if text is None else list(dict.fromkeys(m for m in text.split(",") if m))
    if not methods or any(m not in METHODS for m in methods):
        raise ValueError(f"choose methods from: {', '.join(METHODS)}")
    name = params.get("scenario", "")
    if name == "custom":
        return None, custom_scenario(params, settings, levels), methods
    names = [row["name"] for row in live_scenarios(settings)]
    if name not in names:
        raise ValueError(f"unknown scenario {name!r}; choose custom or one of: {', '.join(names)}")
    seed = _seed(params["seed"]) if "seed" in params else None
    test_set, sc = find_scenario(name, settings, seed)
    return test_set, sc, methods


def _saved_name(key: str) -> str:
    return "ga_level" if key == "ga" else key


def method_choices(test_set: str | None, sc, keys, settings, artifacts: dict) -> dict[str, dict]:
    """Label and controller spec of each asked method, as the evaluation builds them."""
    specs = method_specs(test_set or "test_A", sc, settings, artifacts)
    choices = {}
    for key in keys:
        spec = specs[_saved_name(key)]
        label = LABELS.get(key) or f"GA plan, {sc.level or 'medium'} level ({'/'.join(map(str, spec['greens']))} s)"
        choices[key] = {"label": label, "spec": spec}
    return choices


def saved_metrics(test_set: str | None, sc, key: str, settings) -> dict | None:
    """The evaluation's row for this scenario, seed and method, if there is one."""
    if test_set is None:
        return None
    path = settings.paths.results_dir / "eval" / f"{test_set}.csv"
    if not path.exists():
        return None
    rows = pd.read_csv(path)
    rows = rows[(rows.scenario == sc.name) & (rows.seed == sc.seed) & (rows.method == _saved_name(key))]
    return rows.iloc[0].to_dict() if len(rows) else None


def matches(metrics: dict, saved: dict | None) -> bool | None:
    if saved is None:
        return None
    return all(abs(value - saved[name]) < 1e-6 for name, value in metrics.items() if name in saved)
