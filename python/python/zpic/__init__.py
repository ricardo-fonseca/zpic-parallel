"""ZPIC - Python interface to the ZPIC plasma simulation codes

Codes, imported on first use:

    zpic.em2d     2D electromagnetic PIC, Yee (finite difference) solver
    zpic.em2ds    2D electromagnetic PIC, spectral solver
    zpic.q3d      quasi-3D electromagnetic PIC, cylindrical modes

Each code can be built for two backends, `openmp` (CPU) and `cuda` (single
GPU). `zpic.<code>` uses the selected backend, see set_backend(); the
backends can also be used explicitly, e.g. `from zpic.cuda import em2d`.

    zpic.available()        codes built for each backend
    zpic.set_backend(name)  'openmp', 'cuda' or 'auto' (default, also set
                            through the ZPIC_BACKEND environment variable)
    zpic.backend()          current backend

Example
-------

    from zpic import em2d
    sim = em2d.Simulation((16,16), (16,16), (25.6, 25.6), 0.07,
                          species = [em2d.Species("electrons", -1, (4,4))])
"""

import importlib
from importlib import metadata as _metadata

from ._backend import BACKENDS, CODES, available, backend, set_backend

try:
    __version__ = _metadata.version("zpic")
except _metadata.PackageNotFoundError:     # not installed (e.g. source tree)
    __version__ = "unknown"

__all__ = list(CODES) + list(BACKENDS) + ["available", "backend", "set_backend", "__version__"]

def __getattr__(name):
    if name in CODES or name in BACKENDS:
        return importlib.import_module(f".{name}", __name__)
    raise AttributeError(f"module 'zpic' has no attribute {name!r}")

def __dir__():
    return sorted(list(globals().keys()) + list(CODES) + list(BACKENDS))
