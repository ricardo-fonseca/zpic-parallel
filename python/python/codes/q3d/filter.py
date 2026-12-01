"""Digital filters for the current density (axis 'z', 'r' or 'zr')"""
from . import _core
from zpic._shared import modules as _m
_m.populate(globals(), _m.binomial_filter_classes(_core, "zr"))
