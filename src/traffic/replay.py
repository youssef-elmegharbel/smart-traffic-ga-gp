"""Watch methods drive the same scenario in the SUMO viewer, one window per method.

The episode is run by the same code as the measured experiments, so the vehicles, the
signal decisions and the final metrics are those of the evaluation.
"""
import dataclasses
import tempfile
import xml.etree.ElementTree as ET
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from xml.sax.saxutils import quoteattr

from traffic.scenarios import Scenario, load_sets
from traffic.sim import ensure_network, run_episode

TEST_SETS = ("test_A", "test_B", "test_C")
VIEW_ZOOM = 350                  # 100 shows the whole 600 m network
LABEL_OFFSET_M = (-45.0, 40.0)   # from the junction, in the empty north-west corner


def find_scenario(name: str, settings, seed: int | None = None) -> tuple[str, Scenario]:
    """(test set, scenario) for a scenario name; the first test seed unless one is given."""
    sets = load_sets(settings.paths.scenario_dir / "sets.json")
    for test_set in TEST_SETS:
        found = [sc for sc in sets.get(test_set, []) if sc.name == name]
        if not found:
            continue
        if seed is None:
            # test C stores one scenario per day, with the seed replaced during evaluation
            seed = settings.seeds.test[0] if test_set == "test_C" else found[0].seed
        return test_set, dataclasses.replace(found[0], seed=seed)
    names = sorted({sc.name for test_set in TEST_SETS for sc in sets.get(test_set, [])})
    raise ValueError(f"unknown scenario {name!r}; choose one of: {', '.join(names)}")


def pick_methods(specs: dict, names: list[str] | None) -> dict:
    """The asked methods in the asked order; by default baseline, GA and GP."""
    if not names:
        ga = "selector_stacking" if "selector_stacking" in specs else "ga_level"
        names = ["baseline", ga, "gp"]
    unknown = [n for n in names if n not in specs]
    if unknown:
        raise ValueError(f"unknown method {', '.join(unknown)}; choose from: {', '.join(specs)}")
    return {n: specs[n] for n in names}


def tile(n: int, screen: tuple[int, int]) -> list[tuple[int, int, int, int]]:
    """(x, y, width, height) of n equal windows side by side, above the taskbar."""
    width, height = screen[0] // n, screen[1] - 80
    return [(i * width, 0, width, height) for i in range(n)]


def write_view(net: Path, label: str, delay_ms: int, folder) -> tuple[Path, Path]:
    """Viewer settings centred on the junction, and a file that writes the method's name on the map."""
    junction = next(j for j in ET.parse(net).getroot().iter("junction") if j.get("id") == "C")
    x, y = float(junction.get("x")), float(junction.get("y"))
    view = Path(folder) / "view.settings.xml"
    view.write_text(
        '<viewsettings>\n'
        '    <scheme name="replay">\n'
        '        <background backgroundColor="51,110,60"/>\n'
        '        <vehicles vehicleQuality="2"/>\n'
        '        <pois poiName_show="1" poiName_size="90" poiName_color="yellow" poiName_constantSize="1"/>\n'
        '    </scheme>\n'
        f'    <viewport zoom="{VIEW_ZOOM}" x="{x}" y="{y}"/>\n'
        f'    <delay value="{delay_ms}"/>\n'
        '</viewsettings>\n', encoding="utf-8")
    poi = Path(folder) / "label.add.xml"
    poi.write_text(
        '<additional>\n'
        f'    <poi id={quoteattr(label)} x="{x + LABEL_OFFSET_M[0]}" y="{y + LABEL_OFFSET_M[1]}" '
        'color="yellow" layer="200" width="1" height="1"/>\n'
        '</additional>\n', encoding="utf-8")
    return view, poi


def replay_one(sc: Scenario, label: str, spec: dict, settings, window: tuple[int, int, int, int],
               delay_ms: int = 100, autostart: bool = True, close: bool = False) -> dict:
    """Show one method in its own viewer window and return the episode's metrics."""
    x, y, width, height = window
    with tempfile.TemporaryDirectory(prefix="replay_") as tmp:
        view, poi = write_view(ensure_network(settings), label, delay_ms, tmp)
        args = ["--gui-settings-file", str(view), "--window-pos", f"{x},{y}",
                "--window-size", f"{width},{height}",
                "--start", "true" if autostart else "false",
                "--quit-on-end", "true" if close else "false"]
        return run_episode(sc, spec, settings, gui=True, gui_args=args, additional=[poi]).metrics


def replay(sc: Scenario, specs: dict, settings, screen: tuple[int, int], **options) -> dict[str, dict]:
    """Open every method side by side, wait for all of them, and return metrics per method."""
    ensure_network(settings)
    windows = tile(len(specs), screen)
    with ProcessPoolExecutor(max_workers=len(specs)) as pool:
        jobs = {name: pool.submit(replay_one, sc, name, spec, settings, window, **options)
                for (name, spec), window in zip(specs.items(), windows)}
        return {name: job.result() for name, job in jobs.items()}
