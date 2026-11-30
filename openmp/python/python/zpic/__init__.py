"""ZPIC - Python interface to the ZPIC plasma simulation codes (OpenMP version)

Codes are available as subpackages, imported on first use:

    zpic.em2d     2D electromagnetic PIC, Yee (finite difference) solver
    zpic.em2ds    2D electromagnetic PIC, spectral solver (requires FFTW)
    zpic.q3d      quasi-3D electromagnetic PIC, cylindrical modes

Example
-------

    from zpic import em2d
    sim = em2d.Simulation((16,16), (16,16), (25.6, 25.6), 0.07,
                          species = [em2d.Species("electrons", -1, (4,4))])
"""

import importlib

CODES = ("em2d", "em2ds", "q3d")

__all__ = list(CODES) + ["available"]

def available():
    """Codes included in this build"""
    out = []
    for code in CODES:
        try:
            importlib.import_module(f".{code}._core", __name__)
            out.append(code)
        except ImportError:
            pass
    return tuple(out)

def __getattr__(name):
    if name in CODES:
        try:
            return importlib.import_module(f".{name}", __name__)
        except ImportError as e:
            raise ImportError(f"zpic.{name} is not available in this build ({e})") from e
    raise AttributeError(f"module 'zpic' has no attribute {name!r}")

def __dir__():
    return sorted(list(globals().keys()) + list(CODES))
