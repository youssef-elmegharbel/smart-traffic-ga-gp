"""Record chosen scenarios and write the stand-alone fallback page."""
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from traffic.evaluate import load_artifacts
from traffic.replay import find_scenario
from traffic.showcase import runs
from traffic.showcase.data import page_data
from traffic.showcase.frames import record_episode
from traffic.showcase.page import build_page, pack
from traffic.sim import ensure_network, worker_count

# B_heavy_uneven_turns is there because the GA plans do poorly on it
SCENARIOS = ("A_medium_balanced", "A_heavy_ew_heavy", "B_changing", "B_heavy_uneven_turns")
SEED = 1001


def output_dir(settings) -> Path:
    return settings.paths.results_dir / "showcase"


def load_recordings(settings) -> list[dict]:
    """The recordings made earlier, so the live page can fall back to them."""
    path = output_dir(settings) / "recordings.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else []


def _record_one(job) -> dict:
    sc, test_set, key, choice, settings = job
    frames: list = []
    metrics = record_episode(sc, choice["spec"], settings, frames.append).metrics
    matches = runs.matches(metrics, runs.saved_metrics(test_set, sc, key, settings))
    return {"key": key, "label": choice["label"], "frames": frames, "metrics": metrics, "matches": matches}


def record_all(settings, scenarios=SCENARIOS, seed: int = SEED) -> Path:
    art = load_artifacts(settings)
    ensure_network(settings)
    recordings = []
    with ProcessPoolExecutor(max_workers=min(worker_count(settings), len(runs.METHODS))) as pool:
        for name in scenarios:
            test_set, sc = find_scenario(name, settings, seed)
            choices = runs.method_choices(test_set, sc, runs.METHODS, settings, art)
            methods = list(pool.map(_record_one, [(sc, test_set, k, c, settings) for k, c in choices.items()]))
            wrong = [m["key"] for m in methods if m["matches"] is not True]
            if wrong:
                raise RuntimeError(f"{name}: {', '.join(wrong)} did not match results/eval/{test_set}.csv")
            print(f"{name}: " + ", ".join(f"{m['key']} {m['metrics']['mean_delay']:.1f} s" for m in methods))
            recording = {"scenario": sc.name, "seed": sc.seed, "official": True,
                         "warmup": settings.episode.warmup_s, "duration": sc.duration_s, "methods": methods}
            recordings.append({"scenario": sc.name, "seed": sc.seed, "packed": pack(recording)})
    out = output_dir(settings)
    out.mkdir(parents=True, exist_ok=True)
    (out / "recordings.json").write_text(json.dumps(recordings), encoding="utf-8")
    page = out / "replay.html"
    page.write_text(build_page(page_data(settings, False, recordings, art)), encoding="utf-8")
    return page
