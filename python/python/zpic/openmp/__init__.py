"""ZPIC codes, OpenMP (CPU) backend

    zpic.openmp.em2d     2D electromagnetic PIC, Yee (finite difference) solver
    zpic.openmp.em2ds    2D electromagnetic PIC, spectral solver (FFTW)
    zpic.openmp.q3d      quasi-3D electromagnetic PIC, cylindrical modes
"""

from .._backend import CODES, has_code as _has_code, package_getattr as _getattr

__all__ = list(CODES) + ["available"]

def available():
    """Codes built for this backend"""
    return tuple(c for c in CODES if _has_code("openmp", c))

def __getattr__(name):
    return _getattr(__name__, name)

def __dir__():
    return sorted(list(globals().keys()) + list(CODES))
