import dataclasses
import json
import sys
import types
import xml.etree.ElementTree as ET

import numpy as np
import pytest

from traffic import replay as rp
from traffic import sim
from traffic.config import load_settings
from traffic.network import build_network
from traffic.scenarios import PATTERNS, TURN_SHARES, Scenario, save_sets

FIXED = {"kind": "fixed", "greens": [30, 15, 30, 15]}


def sc(name, seed):
    return Scenario(name, seed, PATTERNS["balanced"], TURN_SHARES, [(0, 500.0)], "medium", 900)


@pytest.fixture
def s(tmp_path):
    base = load_settings()
    s = dataclasses.replace(base, paths=dataclasses.replace(
        base.paths, scenario_dir=tmp_path / "scenarios", net_dir=tmp_path / "net"))
    save_sets({"train": [sc("T_medium_balanced", 1)],
               "test_A": [sc("A_medium_balanced", 1001), sc("A_medium_balanced", 1002)]},
              s.paths.scenario_dir / "sets.json")
    return s


def test_scenario_is_found_by_name_with_the_first_seed_by_default(s):
    assert rp.find_scenario("A_medium_balanced", s) == ("test_A", sc("A_medium_balanced", 1001))
    assert rp.find_scenario("A_medium_balanced", s, seed=1002)[1].seed == 1002


def test_any_test_seed_can_be_replayed(s):
    """Test C stores one scenario per day and is evaluated with several seeds."""
    assert rp.find_scenario("A_medium_balanced", s, seed=1007)[1].seed == 1007


def test_unknown_scenario_names_the_choices(s):
    with pytest.raises(ValueError, match="A_medium_balanced"):
        rp.find_scenario("nope", s)


def test_methods_are_picked_in_the_order_asked():
    specs = {"baseline": FIXED, "gp": {"kind": "gp"}, "ga_level": FIXED}
    assert list(rp.pick_methods(specs, ["gp", "baseline"])) == ["gp", "baseline"]
    assert list(rp.pick_methods(specs, None)) == ["baseline", "ga_level", "gp"]
    with pytest.raises(ValueError, match="ga_level"):
        rp.pick_methods(specs, ["magic"])


def test_default_methods_use_the_forecast_selector_on_real_days():
    specs = {"baseline": FIXED, "gp": FIXED, "selector_stacking": FIXED, "ga_single": FIXED}
    assert list(rp.pick_methods(specs, None)) == ["baseline", "selector_stacking", "gp"]


def test_windows_sit_side_by_side_without_overlapping():
    boxes = rp.tile(3, (1920, 1080))
    assert [x for x, _, _, _ in boxes] == [0, 640, 1280]
    assert all(w == 640 and 0 < h <= 1080 for _, _, w, h in boxes)


def test_view_is_centred_on_the_junction_and_labelled(tmp_path):
    net = build_network(tmp_path / "net")
    view, label = rp.write_view(net, "GP rule", 80, tmp_path)
    junction = next(j for j in ET.parse(net).getroot().iter("junction") if j.get("id") == "C")
    root = ET.parse(view).getroot()
    port = root.find("viewport")
    assert (float(port.get("x")), float(port.get("y"))) == (float(junction.get("x")), float(junction.get("y")))
    assert root.find("delay").get("value") == "80"
    assert ET.parse(label).getroot().find("poi").get("id") == "GP rule"


def test_replay_opens_the_viewer_with_its_window_and_label(s, monkeypatch):
    seen = {}

    def fake_episode(scenario, spec, settings, gui=False, gui_args=(), additional=()):
        seen.update(scenario=scenario, spec=spec, gui=gui, args=list(gui_args),
                    labels=[ET.parse(p).getroot().find("poi").get("id") for p in additional])
        return sim.EpisodeResult({"mean_delay": 1.5}, np.zeros(1), np.zeros(1))

    monkeypatch.setattr(rp, "run_episode", fake_episode)
    out = rp.replay_one(sc("A_medium_balanced", 1001), "gp", FIXED, s, (640, 0, 640, 900), delay_ms=50,
                        autostart=True, close=True)
    args = dict(zip(seen["args"][::2], seen["args"][1::2]))
    assert out == {"mean_delay": 1.5} and seen["gui"] is True and seen["spec"] == FIXED
    assert args["--window-pos"] == "640,0" and args["--window-size"] == "640,900"
    assert args["--start"] == "true" and args["--quit-on-end"] == "true" and "--gui-settings-file" in args
    assert seen["labels"] == ["gp"]


class _Stop(Exception):
    pass


@pytest.mark.parametrize("spec", [FIXED, {"kind": "actuated"}])
def test_episode_passes_viewer_options_and_extra_files_to_sumo(s, monkeypatch, tmp_path, spec):
    commands = []

    def start(cmd):
        commands.append(cmd)
        raise _Stop

    monkeypatch.setitem(sys.modules, "traci", types.SimpleNamespace(start=start))
    label = tmp_path / "label.add.xml"
    label.write_text("<additional/>", encoding="utf-8")
    with pytest.raises(_Stop):
        sim.run_episode(sc("A_medium_balanced", 1001), spec, s, gui=True, gui_args=["--window-pos", "1,2"],
                        additional=[label])
    cmd = commands[0]
    assert cmd[0].endswith("sumo-gui") and cmd[cmd.index("--window-pos") + 1] == "1,2"
    assert cmd.count("-a") == 1 and str(label) in cmd[cmd.index("-a") + 1].split(",")
    assert len(cmd[cmd.index("-a") + 1].split(",")) == (2 if spec["kind"] == "actuated" else 1)
