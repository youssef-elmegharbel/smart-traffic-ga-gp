"""Everything the page needs besides the traffic itself."""
from pathlib import Path

import pandas as pd
from deap import gp

from traffic.evaluate import load_artifacts
from traffic.gp_primitives import make_pset
from traffic.levels import level_for_volume
from traffic.scenarios import load_sets
from traffic.showcase import runs
from traffic.integration import window_hours


def expr_tree(expr: str) -> dict:
    """The evolved expression as nested {"label", "children"}."""
    nodes = iter(gp.PrimitiveTree.from_string(expr, make_pset()))

    def build() -> dict:
        node = next(nodes)
        if isinstance(node, gp.Primitive):
            return {"label": node.name, "children": [build() for _ in range(node.arity)]}
        return {"label": str(node.value).removeprefix("ARG"), "children": []}

    return build()


def forecast_data(settings, artifacts: dict) -> dict:
    """The test C days: actual and predicted volume per hour, and the level the selector picked."""
    predictions, levels = artifacts["predictions"], artifacts["levels"]
    days = []
    for sc in load_sets(settings.paths.scenario_dir / "sets.json").get("test_C", []):
        rows = predictions.loc[window_hours(sc)]
        days.append({"name": sc.name,
                     "series": {name: [round(float(v), 1) for v in rows[name]] for name in rows.columns},
                     "picked": [level_for_volume(float(v), levels) for v in rows["stacking"]],
                     "true": [level_for_volume(float(v), levels) for v in rows["actual"]]})
    path = settings.paths.results_dir / "ensemble" / "metrics.csv"
    metrics = pd.read_csv(path).to_dict("records") if path.exists() else []
    return {"days": days, "metrics": metrics, "levels": levels.volumes}


def _simplified_rule(settings) -> str:
    path = Path(settings.paths.results_dir) / "gp" / "best.txt"
    lines = path.read_text(encoding="utf-8").splitlines() if path.exists() else []
    return next((line.removeprefix("simplified: ") for line in lines if line.startswith("simplified: ")), "")


def page_data(settings, live: bool, recordings: list, artifacts: dict | None = None) -> dict:
    art = artifacts or load_artifacts(settings)
    return {
        "live": live,
        "scenarios": runs.live_scenarios(settings),
        "seeds": list(settings.seeds.test),
        "warmup": settings.episode.warmup_s,
        "gp": {"expr": art["gp"], "simplified": _simplified_rule(settings), "tree": expr_tree(art["gp"])},
        "forecast": forecast_data(settings, art),
        "recordings": recordings,
    }
