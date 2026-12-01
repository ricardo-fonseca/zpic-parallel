"""ZPIC codes, CUDA (single GPU) backend

    zpic.cuda.em2d     2D electromagnetic PIC, Yee (finite difference) solver
    zpic.cuda.em2ds    2D electromagnetic PIC, spectral solver (cuFFT)
    zpic.cuda.q3d      quasi-3D electromagnetic PIC, cylindrical modes
"""

from .._backend import CODES, has_code as _has_code, package_getattr as _getattr
from .._backend import gpu_count as device_count

__all__ = list(CODES) + ["available", "device_count"]

def available():
    """Codes built for this backend (whether or not a GPU is visible, see device_count())"""
    return tuple(c for c in CODES if _has_code("cuda", c))

def __getattr__(name):
    return _getattr(__name__, name)

def __dir__():
    return sorted(list(globals().keys()) + list(CODES))
