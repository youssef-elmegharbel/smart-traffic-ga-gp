"""Demand levels taken from the training years, and rescaling to arrival rates."""
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

LEVEL_NAMES = ("light", "medium", "heavy")


@dataclass(frozen=True)
class DemandLevels:
    volumes: dict      # level name -> dataset volume (veh/h)
    v_ref: float       # training volume mapped to the maximum arrival rate


def fit_levels(train_volumes, percentiles=(25, 50, 90), reference_percentile: float = 99) -> DemandLevels:
    values = np.asarray(train_volumes, dtype=float)
    volumes = {name: float(np.percentile(values, p)) for name, p in zip(LEVEL_NAMES, percentiles)}
    return DemandLevels(volumes=volumes, v_ref=float(np.percentile(values, reference_percentile)))


def volume_to_rate(v: float, levels: DemandLevels, max_rate_vph: float) -> float:
    """Total arrival rate (veh/h) at the simulated intersection for a dataset volume."""
    return max(0.0, min(v / levels.v_ref, 1.0)) * max_rate_vph


def level_for_volume(v: float, levels: DemandLevels) -> str:
    return min(levels.volumes, key=lambda name: abs(levels.volumes[name] - v))


def save_levels(levels: DemandLevels, path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(asdict(levels), indent=2), encoding="utf-8")


def load_levels(path) -> DemandLevels:
    return DemandLevels(**json.loads(Path(path).read_text(encoding="utf-8")))
