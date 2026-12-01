"""Plasma density profiles (directions 'z' or 'r')"""
from . import _core
from zpic._shared import modules as _m
_m.populate(globals(), _m.density_classes(_core, _core.cyl))
