from __future__ import annotations

import sys
import warnings

try:
    from dolfinx import *
except ModuleNotFoundError:
    warnings.warn("No FEniCSx installation found on system. Please check whether it is found correctly. "
                  "The FEniCSx adapter might not work as expected.\n\n")

from .fenicsxprecice import Adapter
from .coupling_mesh import CouplingMesh

if sys.version_info >= (3, 8):
    from importlib.metadata import version
else:
    from importlib_metadata import version

__version__: str
try:
    __version__ = version("fenicsxprecice")
except Exception:
    __version__ = "0.0.0+unknown"
