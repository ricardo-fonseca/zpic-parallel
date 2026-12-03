"""ZPIC EM2D - 2D electromagnetic PIC code, Yee solver

Example
-------

    from zpic import em2d

    electrons = em2d.Species("electrons", -1, (4,4),
        udist = em2d.udist.ThermalCorr((0.1, 0.1, 0.1), (0, 0, +0.6)))
    positrons = em2d.Species("positrons", +1, (4,4),
        udist = em2d.udist.ThermalCorr((0.1, 0.1, 0.1), (0, 0, -0.6)))

    sim = em2d.Simulation((16,16), (16,16), (25.6, 25.6), 0.07,
                          species = [electrons, positrons])
    sim.run(35.0)
    sim.current.plot('z')
"""

from __future__ import annotations

from . import _core
from zpic._shared import util as _u
from zpic._shared import plot as _p
from zpic._shared.simulation import simulation_base as _simulation_base

from . import density, udist, laser, filter

from ._core import EMF, Current, cart, edge, fcomp, part, phasespace, courant

__all__ = [
    "Simulation", "Species", "Cathode", "EMF", "Current",
    "density", "udist", "laser", "filter",
    "cart", "edge", "fcomp", "part", "phasespace",
    "courant", "sys_info", "build_info",
]

def sys_info():
    """Print system information"""
    print(_core.sys_info(), end = "")

def build_info():
    """Print build information"""
    print(_core.build_info(), end = "")

# ---------------------------------------------------------------------------
# Argument conversion
# ---------------------------------------------------------------------------

def _field(f):
    return _u.enum(_core.EMF.field, f.lower() if isinstance(f, str) else f, "field")

def _fc(fc):
    return _u.enum(_core.fcomp.cart, fc, "field component")

def _pquant(q):
    return _u.enum(_core.part.quant, q, "particle quantity")

def _phquant(q):
    return _u.enum(_core.phasespace.quant, q, "phasespace quantity")

_PH_ORDER = [ "x", "y", "ux", "uy", "uz" ]
_qlabels  = { 'x':'x', 'y':'y', 'ux':'u_x', 'uy':'u_y', 'uz':'u_z' }
_qunits   = { 'x':r'c/\omega_n', 'y':r'c/\omega_n', 'ux':'c', 'uy':'c', 'uz':'c' }
_xt, _yt  = _p.axis_title("x", r"c/\omega_n"), _p.axis_title("y", r"c/\omega_n")

def _range(obj):
    """Grid range in the lab frame (includes the moving window motion)"""
    m = obj.motion
    return [[m, m + float(obj.box[0])], [0.0, float(obj.box[1])]]

# ---------------------------------------------------------------------------
# Species
# ---------------------------------------------------------------------------

class Species(_core.Species):
    """Particle species

    Parameters
    ----------
    name : str
        Species name (used for diagnostics)
    m_q : float
        Mass over charge ratio
    ppc : (int, int)
        Number of particles per cell
    udist : udist.Type, optional
        Initial velocity distribution (default: at rest)
    density : density.Profile, optional
        Density profile (default: uniform, n0 = 1)
    push : str, optional
        Particle pusher, 'boris' (default) or 'euler'
    bc : optional
        Boundary conditions ('open', 'periodic' or 'reflecting'), see
        set_bc(). Usually set through Simulation.set_bc()
    """
    def __init__(self, name, m_q, ppc, *, udist = None, density = None, push = None, bc = None):
        super().__init__(name, m_q, tuple(ppc), udist = udist, density = density)
        if push is not None:
            self.push_type = _u.enum(_core.Species.pusher, push, "pusher")
        if bc is not None:
            self.set_bc(bc)

class Cathode(_core.Cathode):
    """Particle species injected continuously from an x wall

    Parameters
    ----------
    name : str
        Species name
    m_q : float
        Mass over charge ratio
    ppc : (int, int)
        Number of particles per cell
    wall : str
        Injection wall along x: 'lower' or 'upper'
    ufl : float
        Fluid generalized velocity (sign is ignored, direction is set by wall)
    **kwargs
        Additional parameters: start, end, uth, n0, inj_current
    """
    def __init__(self, name, m_q, ppc, wall, ufl, **kwargs):
        super().__init__(name, m_q, tuple(ppc), _u.enum(_core.edge, wall, "edge"), ufl)
        _u.set_params(self, kwargs)

# ---------------------------------------------------------------------------
# Simulation
# ---------------------------------------------------------------------------

# Physical boundary type -> (emf, current, species) boundary types, see
# em2d::simulation::validate_bc()
_PHYS_BC = {
    "periodic":  ("periodic", "periodic",      "periodic"),
    "open":      ("none",     "none",          "open"),
    "pec":       ("pec",      "pec",           "reflecting"),
    "pmc":       ("pmc",      "pmc",           "reflecting"),
    "absorbing": ("pec",      "pec_absorbing", "open"),
}

def _split_bc(v):
    lo, up = _u.pair(v, "boundary")
    for t in (lo, up):
        if t not in _PHYS_BC:
            raise ValueError(f"Invalid boundary type {t!r}; expected one of " +
                ", ".join(repr(k) for k in _PHYS_BC))
    return [ tuple(_PHYS_BC[t][i] for t in (lo, up)) for i in range(3) ]

class Simulation(_simulation_base(_core.Simulation)):
    """EM2D simulation

    Parameters
    ----------
    ntiles : (int, int)
        Number of tiles along x and y
    nx : (int, int)
        Tile size (number of cells) along x and y
    box : (float, float)
        Simulation box size
    dt : float
        Time step, must be below the Courant limit (see em2d.courant())
    periodic : (bool, bool), optional
        Periodic boundaries along x and y, defaults to (True, True). Non
        periodic directions default to open boundaries, see set_bc()
    species : list of Species, optional
        Species to add to the simulation
    moving_window : bool, optional
        Use a moving window along x (requires periodic[0] = False)
    """
    def __init__(self, ntiles, nx, box, dt, *, periodic = (True, True),
                 species = None, moving_window = False):
        periodic = _u.pair(periodic, "periodic")
        super().__init__(tuple(ntiles), tuple(nx), tuple(box), dt,
            (bool(periodic[0]), bool(periodic[1])))
        self._init_base(species, moving_window)

    def set_bc(self, x = None, y = None):
        """Set consistent boundary conditions on the fields, current and all
        species, e.g. `sim.set_bc(x = 'pec')` or `sim.set_bc(x = ('absorbing', 'open'))`

        Boundary types (per edge):
          'periodic'   periodic (must match the `periodic` simulation parameter)
          'open'       open boundary, particles leave the box
          'pec'        perfect electric conductor wall, particles are reflected
          'pmc'        perfect magnetic conductor wall, particles are reflected
          'absorbing'  conducting wall absorbing particles (emf pec,
                       current pec_absorbing, species open)
        """
        sx = _split_bc(x) if x is not None else [None] * 3
        sy = _split_bc(y) if y is not None else [None] * 3
        self.emf.set_bc(x = sx[0], y = sy[0])
        self.current.set_bc(x = sx[1], y = sy[1])
        for sp in self._species:
            sp.set_bc(x = sx[2], y = sy[2])
        self.validate_bc()

# ---------------------------------------------------------------------------
# String arguments, boundary conditions and plotting
# ---------------------------------------------------------------------------

EMF.set_bc            = _u.set_bc_method(_core.EMF.bc_type)
Current.set_bc        = _u.set_bc_method(_core.Current.bc_type)
_core.Species.set_bc  = _u.set_bc_method(_core.Species.bc_type)

_emf_gather, _emf_save = _core.EMF.gather, _core.EMF.save

def _emf_gather_s(self, fld, fc):
    """Gather a field component into a new 2D array, shape (ny, nx).
    fld: 'E' or 'B', fc: 'x', 'y' or 'z'"""
    return _emf_gather(self, _field(fld), _fc(fc))

def _emf_save_s(self, fld, fc):
    """Save a field component to disk (EMF/). fld: 'E' or 'B', fc: 'x', 'y' or 'z'"""
    return _emf_save(self, _field(fld), _fc(fc))

def _emf_plot(self, fld, fc, **kwargs):
    """Plot an EM field component (fld: 'E' or 'B', fc: 'x', 'y' or 'z').
    Additional arguments are passed on to visxd.plot2d()"""
    label = "{}_{}".format(_field(fld).name.upper(), _fc(fc).name)
    return _p.grid2d(self.gather(fld, fc), _range(self), label, r"m_e c \omega_n e^{-1}",
        self.t, _xt, _yt, **kwargs)

def _emf_vplot(self, fld, lines = False, density = 1.0, **kwargs):
    """Plot the in-plane magnitude of an EM field ('E' or 'B'), optionally
    with field lines. Additional arguments are passed on to visxd.plot2d()"""
    return _p.vplot(self.gather(fld, 'x'), self.gather(fld, 'y'), _range(self),
        _field(fld).name.upper(), r"m_e c \omega_n e^{-1}", self.t, _xt, _yt,
        lines, density, **kwargs)

EMF.gather, EMF.save, EMF.plot, EMF.vplot = _emf_gather_s, _emf_save_s, _emf_plot, _emf_vplot

_cur_gather, _cur_save = _core.Current.gather, _core.Current.save

def _cur_gather_s(self, fc):
    """Gather a current component ('x', 'y' or 'z') into a new 2D array"""
    return _cur_gather(self, _fc(fc))

def _cur_save_s(self, fc):
    """Save a current component ('x', 'y' or 'z') to disk (CURRENT/)"""
    return _cur_save(self, _fc(fc))

def _cur_plot(self, fc, **kwargs):
    """Plot a current density component ('x', 'y' or 'z').
    Additional arguments are passed on to visxd.plot2d()"""
    label = "J_{}".format(_fc(fc).name)
    return _p.grid2d(self.gather(fc), _range(self), label, r"e \omega_n^2 / c",
        self.t, _xt, _yt, **kwargs)

def _cur_vplot(self, lines = False, density = 1.0, **kwargs):
    """Plot the in-plane magnitude of the current density, optionally with
    current lines. Additional arguments are passed on to visxd.plot2d()"""
    return _p.vplot(self.gather('x'), self.gather('y'), _range(self), "J",
        r"e \omega_n^2 / c", self.t, _xt, _yt, lines, density, **kwargs)

Current.gather, Current.save, Current.plot, Current.vplot = _cur_gather_s, _cur_save_s, _cur_plot, _cur_vplot

_sp = _core.Species
_sp_gather, _sp_getpha, _sp_savepha = _sp.gather, _sp.get_phasespace, _sp.save_phasespace

def _sp_gather_s(self, quant):
    """Gather a particle quantity ('x', 'y', 'ux', 'uy' or 'uz') into a new
    1D array. Positions are in simulation units, x in the lab frame"""
    return _sp_gather(self, _pquant(quant))

def _pha_args(quant0, range0, size0, quant1, range1, size1):
    if quant1 is None:
        return (_phquant(quant0), tuple(range0), size0)
    return (_phquant(quant0), tuple(range0), size0, _phquant(quant1), tuple(range1), size1)

def _window_range(self, quant, range_):
    """Phasespace x ranges are given in the lab frame in Python, and relative
    to the moving window ([0, box.x]) in the C++ code: convert them"""
    if range_ is not None and _phquant(quant).name == 'x':
        m = self.motion
        return (range_[0] - m, range_[1] - m)
    return range_

def _window_args(self, quant0, range0, size0, quant1, range1, size1):
    range0 = _window_range(self, quant0, range0)
    if quant1 is not None:
        range1 = _window_range(self, quant1, range1)
    return _pha_args(quant0, range0, size0, quant1, range1, size1)

def _sp_getpha_s(self, quant0, range0, size0, quant1 = None, range1 = None, size1 = None):
    """Deposit a 1D or 2D phasespace density into a new array. x ranges are
    in the lab frame (include the moving window motion)"""
    return _sp_getpha(self, *_window_args(self, quant0, range0, size0, quant1, range1, size1))

def _sp_savepha_s(self, quant0, range0, size0, quant1 = None, range1 = None, size1 = None):
    """Save a 1D or 2D phasespace density to disk (PHASESPACE/). x ranges are
    in the lab frame (include the moving window motion), as the file axes"""
    return _sp_savepha(self, *_window_args(self, quant0, range0, size0, quant1, range1, size1))

def _sp_plot(self, qx = 'x', qy = 'y', **kwargs):
    """Scatter plot of all particles (qx, qy: 'x', 'y', 'ux', 'uy' or 'uz').
    Additional arguments are passed on to visxd.plot1d()"""
    return _p.scatter(self, _pquant(qx).name, _pquant(qy).name, _qlabels, _qunits, **kwargs)

def _sp_plot_charge(self, **kwargs):
    """Plot the charge density of the species. Additional arguments are passed
    on to visxd.plot2d()"""
    return _p.grid2d(self.get_charge(), _range(self), r"\rho", r"e \, n_0",
        self.t, _xt, _yt, signed = False, **kwargs)

def _sp_plot_pha(self, quant0, range0, size0, quant1 = None, range1 = None, size1 = None, **kwargs):
    """Plot a 1D or 2D phasespace density. Quantities: 'x', 'y', 'ux', 'uy' or 'uz'.
    Additional arguments are passed on to visxd.plot1d() / plot2d()"""
    q1 = _phquant(quant1).name if quant1 is not None else None
    return _p.phasespace(self, _phquant(quant0).name, range0, size0, q1, range1, size1,
        _PH_ORDER, _qlabels, _qunits, **kwargs)

def _sp_plot_hist(self, quant, bins = 128, range = None, log = False, **kwargs):
    """Histogram (probability density) of a particle quantity. Additional
    arguments are passed on to matplotlib hist()"""
    return _p.hist(self, _pquant(quant).name, _qlabels, _qunits, bins, range, log, **kwargs)

_sp.gather, _sp.get_phasespace, _sp.save_phasespace = _sp_gather_s, _sp_getpha_s, _sp_savepha_s
_sp.plot, _sp.plot_charge, _sp.plot_phasespace, _sp.plot_hist = _sp_plot, _sp_plot_charge, _sp_plot_pha, _sp_plot_hist
del _sp
