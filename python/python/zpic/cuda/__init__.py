"""ZPIC codes, CUDA (single GPU) backend

    zpic.cuda.em2d     2D electromagnetic PIC, Yee (finite difference) solver
    zpic.cuda.em2ds    2D electromagnetic PIC, spectral solver (cuFFT)
    zpic.cuda.q3d      quasi-3D electromagnetic PIC, cylindrical modes

GPU queries (they work, and report no devices, without a GPU or CUDA driver):

    device_count()     number of visible CUDA devices
    devices()          (name, compute capability, memory [bytes], SMs) per device
    status()           why no device is visible ('' if there are devices)
"""

from .._backend import CODES, has_code as _has_code, package_getattr as _getattr
from .._backend import gpu_count as device_count

__all__ = list(CODES) + ["available", "device_count", "devices", "status"]

def available():
    """Codes built for this backend (whether or not a GPU is visible, see device_count())"""
    return tuple(c for c in CODES if _has_code("cuda", c))

def devices():
    """Visible CUDA devices, as a list of (name, (major, minor), memory [bytes], multiprocessors)"""
    try:
        from . import _runtime
    except ImportError:
        return []
    return _runtime.devices()

def status():
    """Reason why no CUDA device is visible, or '' if there are devices"""
    try:
        from . import _runtime
    except ImportError as e:
        return f"cuda backend not built ({e})"
    return _runtime.status()

def __getattr__(name):
    return _getattr(__name__, name)

def __dir__():
    return sorted(list(globals().keys()) + list(CODES))
