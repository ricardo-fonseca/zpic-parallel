"""Builders for the density / udist / laser / filter submodules of each code"""

from __future__ import annotations

from . import util

def density_classes(core, dir_enum):
    """Density profile classes, accepting string directions ('x', 'y' / 'z', 'r')"""

    class Step(core.density.Step):
        """Step profile: density n0 for positions >= pos along dir"""
        def __init__(self, dir, n0, pos):
            super().__init__(util.enum(dir_enum, dir, "direction"), n0, pos)

    class Slab(core.density.Slab):
        """Slab profile: density n0 for begin <= position < end along dir"""
        def __init__(self, dir, n0, begin, end):
            super().__init__(util.enum(dir_enum, dir, "direction"), n0, begin, end)

    return dict(
        Profile = core.density.Profile, None_ = core.density.None_,
        Uniform = core.density.Uniform, Sphere = core.density.Sphere,
        Step = Step, Slab = Slab )

def udist_classes(core):
    return dict(
        Type = core.udist.Type, Zero = core.udist.Zero, None_ = core.udist.Zero,
        Cold = core.udist.Cold, Thermal = core.udist.Thermal, ThermalCorr = core.udist.ThermalCorr )

def laser_classes(core):
    """Laser classes, parameters can be given as keyword arguments"""

    class PlaneWave(core.laser.PlaneWave):
        """Plane wave laser pulse, parameters as keyword arguments or attributes"""
        def __init__(self, **kwargs):
            super().__init__()
            util.set_params(self, kwargs)

    class Gaussian(core.laser.Gaussian):
        """Gaussian beam laser pulse, parameters as keyword arguments or attributes"""
        def __init__(self, **kwargs):
            super().__init__()
            util.set_params(self, kwargs)

    return dict( Pulse = core.laser.Pulse, PlaneWave = PlaneWave, Gaussian = Gaussian )

def binomial_filter_classes(core, default_axis):
    """Binomial / compensated filters (real space), accepting string axis"""
    axis_enum = core.filter.axis

    class Binomial(core.filter.Binomial):
        """Binomial (1,2,1) filter applied `order` times along axis"""
        def __init__(self, axis = default_axis, order = 1):
            super().__init__(util.enum(axis_enum, axis, "filter axis"), order)

    class Compensated(core.filter.Compensated):
        """Binomial filter applied `order` times along axis, followed by a compensator pass"""
        def __init__(self, axis = default_axis, order = 1):
            super().__init__(util.enum(axis_enum, axis, "filter axis"), order)

    return dict( axis = axis_enum, Digital = core.filter.Digital, None_ = core.filter.None_,
        Binomial = Binomial, Compensated = Compensated )

def populate(module_globals, classes):
    for name, cls in classes.items():
        # Give classes defined in this file a proper name
        if isinstance(cls, type) and cls.__module__ == __name__:
            cls.__module__ = module_globals["__name__"]
            cls.__qualname__ = name
    module_globals.update(classes)
    module_globals["__all__"] = list(classes)
