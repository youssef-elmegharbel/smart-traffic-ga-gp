import os
import subprocess
import sys
from pathlib import Path

import pytest


@pytest.mark.sumo
def test_libsumo_loads_with_pandas_in_a_fresh_process():
    code = "import traffic, pandas, sklearn, lightgbm, deap, sympy, libsumo, sumolib, traci"
    run = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert run.returncode == 0, run.stderr


@pytest.mark.sumo
def test_sumo_home_points_at_a_working_install():
    sumo_bin = Path(os.environ["SUMO_HOME"]) / "bin" / "sumo.exe"
    run = subprocess.run([str(sumo_bin), "--version"], capture_output=True, text=True)
    assert run.returncode == 0 and "Eclipse SUMO" in run.stdout
