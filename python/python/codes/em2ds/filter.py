"""Spectral filters for the charge / current density"""
from . import _core

Digital = _core.filter.Digital
None_   = _core.filter.None_
Lowpass = _core.filter.Lowpass

__all__ = ["Digital", "None_", "Lowpass"]
