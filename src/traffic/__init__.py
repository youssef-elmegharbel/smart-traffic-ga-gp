"""Smart traffic management package.

Import this package before pandas or anything else that loads pyarrow.
libsumo 1.29.0 and the pyarrow installed in the shared environment ship
clashing Arrow DLLs on Windows, so importing pyarrow is blocked in this process.
The project does not need it.
"""
import os
import sys
from importlib.abc import Loader, MetaPathFinder
from importlib.machinery import ModuleSpec

import sumo


class _NoPyarrow(MetaPathFinder, Loader):
    """Makes `import pyarrow` raise ImportError.

    Putting None into sys.modules would do that too, but scikit-learn only checks
    whether the key exists and then crashes on the None.
    """

    def find_spec(self, name, path=None, target=None):
        if name == "pyarrow" or name.startswith("pyarrow."):
            return ModuleSpec(name, self)
        return None

    def create_module(self, spec):
        raise ImportError(f"{spec.name} is blocked here: its DLLs clash with libsumo")

    def exec_module(self, module):
        raise ImportError("pyarrow is blocked here")


if "pyarrow" not in sys.modules:
    sys.meta_path.insert(0, _NoPyarrow())
os.environ.setdefault("SUMO_HOME", sumo.SUMO_HOME)
