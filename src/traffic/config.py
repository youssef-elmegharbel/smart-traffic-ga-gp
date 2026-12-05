"""Load config/settings.yaml into a tree of frozen dataclasses."""
from dataclasses import dataclass, fields
from pathlib import Path

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SETTINGS = "config/settings.yaml"


@dataclass(frozen=True)
class Paths:
    raw_csv: Path
    net_dir: Path
    scenario_dir: Path
    results_dir: Path


@dataclass(frozen=True)
class Seeds:
    train: list
    val: list
    test: list


@dataclass(frozen=True)
class Safety:
    yellow: int
    all_red: int
    min_green: int
    max_green: int


@dataclass(frozen=True)
class Episode:
    warmup_s: int
    measure_s: int
    step_s: int


@dataclass(frozen=True)
class Baseline:
    greens: list


@dataclass(frozen=True)
class GA:
    pop: int
    gens: int
    tournsize: int
    elites: int
    train_seeds: int
    runs: int
    run_seeds: list
    cx_prob: float
    mut_prob: float
    blend_alpha: float
    mut_sigma: float
    mut_indpb: float


@dataclass(frozen=True)
class GP:
    pop: int
    gens: int
    tournsize: int
    elites: int
    max_depth: int
    decision_interval_s: int
    runs: int
    run_seeds: list
    cx_prob: float
    mut_prob: float
    subset_size: int
    init_min_depth: int
    init_max_depth: int


@dataclass(frozen=True)
class Fitness:
    w_queue: float
    w_longwait: float
    longwait_s: int
    w_switch: float
    w_size: float


@dataclass(frozen=True)
class Levels:
    percentiles: list
    reference_percentile: float
    max_rate_vph: float


@dataclass(frozen=True)
class Data:
    lags: list
    split: dict
    rain_max_mm: float
    gap_hours: int


@dataclass(frozen=True)
class Ensemble:
    random_state: int
    cv_splits: int
    grids: dict


@dataclass(frozen=True)
class Eval:
    test_seeds_per_scenario: int
    test_c_seeds: int
    workers: int | None


@dataclass(frozen=True)
class Settings:
    paths: Paths
    seeds: Seeds
    safety: Safety
    episode: Episode
    baseline: Baseline
    ga: GA
    gp: GP
    fitness: Fitness
    levels: Levels
    data: Data
    ensemble: Ensemble
    eval: Eval


def load_settings(path: str | Path = DEFAULT_SETTINGS) -> Settings:
    """Read the settings file. Relative paths are taken from the project root."""
    path = Path(path)
    if not path.is_absolute() and not path.exists():
        path = PROJECT_ROOT / path
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    raw["paths"] = {k: PROJECT_ROOT / v for k, v in raw["paths"].items()}
    return Settings(**{f.name: f.type(**raw[f.name]) for f in fields(Settings)})
