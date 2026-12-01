"""Backend selection

The codes are built for one or more backends:

    openmp    CPU, OpenMP + SIMD
    cuda      single GPU (CUDA)

Each backend is a subpackage (zpic.openmp, zpic.cuda) holding its own build of
each code (zpic.openmp.em2d, zpic.cuda.em2d, ...). The top level modules
zpic.em2d, zpic.em2ds and zpic.q3d are aliases of the code in the selected
backend, set the first time any of them is imported.
"""

from __future__ import annotations

import importlib
import os

BACKENDS = ("openmp", "cuda")
CODES    = ("em2d", "em2ds", "q3d")

# Backend requested through set_backend() (None: use $ZPIC_BACKEND or 'auto')
_requested = None

# Backend bound to the zpic.<code> aliases (None: no alias resolved yet)
_bound = None

def _check_name(name):
    if not isinstance(name, str) or name.lower() not in BACKENDS + ("auto",):
        valid = ", ".join(repr(b) for b in BACKENDS + ("auto",))
        raise ValueError(f"Invalid backend {name!r}; expected one of {valid}")
    return name.lower()

def has_code(backend, code):
    """True if `code` is built for `backend` and its extension can be loaded"""
    try:
        importlib.import_module(f"zpic.{backend}.{code}._core")
        return True
    except ImportError:
        return False

def available():
    """Codes built for each backend, e.g. {'openmp': ('em2d', 'q3d'), 'cuda': ()}"""
    return { b: tuple(c for c in CODES if has_code(b, c)) for b in BACKENDS }

def gpu_count():
    """Number of visible CUDA devices (0 if the cuda backend is not built)"""
    try:
        from .cuda import _runtime
    except ImportError:
        return 0
    return _runtime.device_count()

def _auto():
    """'auto' selection: cuda if it is built and a GPU is visible, otherwise openmp"""
    if any(has_code("cuda", c) for c in CODES) and gpu_count() > 0:
        return "cuda"
    return "openmp"

def _selected():
    name = _requested
    if name is None:
        name = _check_name(os.environ.get("ZPIC_BACKEND", "auto"))
    return _auto() if name == "auto" else name

def backend():
    """Current backend: the one bound to zpic.<code>, or the one that would be used"""
    return _bound if _bound is not None else _selected()

def set_backend(name):
    """Select the backend used by zpic.em2d, zpic.em2ds and zpic.q3d

    Parameters
    ----------
    name : str
        'openmp', 'cuda' or 'auto' (cuda if it is built and a GPU is
        visible, otherwise openmp). Overrides $ZPIC_BACKEND.

    Raises
    ------
    ValueError
        Invalid name, or backend not included in this build
    RuntimeError
        A different backend is already in use: zpic.<code> is bound to a
        backend the first time it is imported. The explicit zpic.openmp.<code>
        and zpic.cuda.<code> modules can always be used.
    """
    global _requested
    name = _check_name(name)
    if name != "auto" and not any(available()[name]):
        raise ValueError(f"Backend {name!r} is not available in this build")
    target = _auto() if name == "auto" else name
    if _bound is not None and target != _bound:
        raise RuntimeError(
            f"zpic is already using the {_bound!r} backend; use zpic.{target}.<code> "
            f"to access the {target!r} backend explicitly")
    _requested = name

def resolve(code):
    """Module for `code` in the selected backend, binding the backend on first use"""
    global _bound
    b = backend()
    try:
        module = importlib.import_module(f"zpic.{b}.{code}")
    except ImportError as e:
        raise ImportError(
            f"zpic.{code} is not available for the {b!r} backend in this build ({e})") from e
    _bound = b
    return module

def package_getattr(package, name):
    """Lazy access to the codes of a backend package (zpic.openmp.em2d, ...)"""
    if name in CODES:
        try:
            return importlib.import_module(f".{name}", package)
        except ImportError as e:
            raise ImportError(f"{package}.{name} is not available in this build ({e})") from e
    raise AttributeError(f"module {package!r} has no attribute {name!r}")
