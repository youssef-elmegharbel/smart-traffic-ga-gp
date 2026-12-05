import dataclasses
import importlib.util
from pathlib import Path

import yaml

from traffic.config import load_settings

spec = importlib.util.spec_from_file_location("run_all", Path(__file__).resolve().parents[1] / "scripts" / "run_all.py")


def load():
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def settings(tmp_path):
    s = load_settings()
    return dataclasses.replace(s, paths=dataclasses.replace(
        s.paths, results_dir=tmp_path / "results", scenario_dir=tmp_path / "scen"))


def test_steps_run_in_order_and_finished_ones_are_skipped(tmp_path):
    mod, s, ran = load(), settings(tmp_path), []
    (s.paths.results_dir / "ga").mkdir(parents=True)
    (s.paths.results_dir / "ga" / "plans.json").write_text("{}")
    mod.run(s, force=False, execute=ran.append)
    assert ran == [["build_scenarios.py"], ["run_ensemble.py"], ["run_gp.py"], ["run_eval.py", "--set", "test_A"],
                   ["run_eval.py", "--set", "test_B"], ["run_eval.py", "--set", "test_C"], ["make_plots.py"]]
    ran.clear()
    mod.run(s, force=True, execute=ran.append)
    assert ["run_ga.py"] in ran and len(ran) == 8


def test_settings_are_frozen_before_the_first_test_run(tmp_path):
    mod, s, seen = load(), settings(tmp_path), []
    frozen = s.paths.results_dir / "run_settings.yaml"
    mod.run(s, force=False, execute=lambda args: seen.append((args[0], frozen.exists())))
    assert dict(seen)["run_eval.py"] is True
    assert yaml.safe_load(frozen.read_text())["fitness"]["w_queue"] == s.fitness.w_queue
