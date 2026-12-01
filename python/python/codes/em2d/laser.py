"""Laser pulses

Parameters can be given as keyword arguments or set as attributes, e.g.
`laser.Gaussian(start = 17.0, fwhm = 2.0, a0 = 1.0, omega0 = 10.0, W0 = 4.0)`,
then use `.add(sim.emf)`
"""
from . import _core
from zpic._shared import modules as _m
_m.populate(globals(), _m.laser_classes(_core))
