"""Digital filters for the current density (axis 'x', 'y' or 'xy')"""
from . import _core
from .._shared import modules as _m
_m.populate(globals(), _m.binomial_filter_classes(_core, "xy"))
