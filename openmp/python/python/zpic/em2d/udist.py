"""Velocity distributions"""
from . import _core
from .._shared import modules as _m
_m.populate(globals(), _m.udist_classes(_core))
