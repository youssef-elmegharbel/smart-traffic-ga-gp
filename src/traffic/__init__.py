"""Smart traffic management package.

Import this package before pandas or anything else that loads pyarrow.
libsumo 1.29.0 and the pyarrow installed in the shared environment ship
clashing Arrow DLLs on Windows, so pyarrow is hidden from this process.
The project does not need it.
"""
import os
import sys

import sumo

sys.modules.setdefault("pyarrow", None)
os.environ.setdefault("SUMO_HOME", sumo.SUMO_HOME)
