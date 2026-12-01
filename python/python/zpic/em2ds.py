"""Alias of zpic.<backend>.em2ds for the selected backend, see zpic.set_backend()"""
import sys as _sys
from ._backend import resolve as _resolve
_sys.modules[__name__] = _resolve("em2ds")
