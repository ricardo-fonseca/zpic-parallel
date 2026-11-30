"""ZPIC EM2DS - 2D electromagnetic PIC code, spectral (PSATD) solver (OpenMP version)

Example
-------

    from zpic import em2ds

    electrons = em2ds.Species("electrons", -1, (4,4),
        udist = em2ds.udist.ThermalCorr((0.1, 0.1, 0.1), (0, 0, +0.6)))
    positrons = em2ds.Species("positrons", +1, (4,4),
        udist = em2ds.udist.ThermalCorr((0.1, 0.1, 0.1), (0, 0, -0.6)))

    sim = em2ds.Simulation((16,16), (16,16), (25.6, 25.6), 0.07,
                           species = [electrons, positrons])
    sim.run(35.0)
    sim.current.plot('z')
    sim.emf.plot_k('B', 'z')
"""

from __future__ import annotations

import numpy as np

from . import _core
from .._shared import util as _u
from .._shared import plot as _p
from .._shared.simulation import SimulationMixin as _SimulationMixin

from . import density, udist, laser, filter

from ._core import EMF, Current, Charge, cart, fcomp, part, phasespace, courant, dk

__all__ = [
    "Simulation", "Species", "EMF", "Current", "Charge",
    "density", "udist", "laser", "filter",
    "cart", "fcomp", "part", "phasespace",
    "courant", "dk", "sys_info", "build_info",
]

def sys_info():
    """Print system information (SIMD, OpenMP)"""
    print(_core.sys_info(), end = "")

def build_info():
    """Print build information"""
    print(_core.build_info(), end = "")

# ---------------------------------------------------------------------------
# Argument conversion
# ---------------------------------------------------------------------------

_KFIELDS = { 'e': 'fe', 'et': 'fet', 'b': 'fb' }

def _field(f):
    return _u.enum(_core.EMF.field, f.lower() if isinstance(f, str) else f, "field")

def _kfield(f):
    if isinstance(f, str):
        f = _KFIELDS.get(f.lower(), f.lower())
    return _u.enum(_core.EMF.field, f, "k-space field")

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
_kxt, _kyt = _p.axis_title("k_x", r"\omega_n/c"), _p.axis_title("k_y", r"\omega_n/c")

def _range(obj):
    return [[0.0, float(obj.box[0])], [0.0, float(obj.box[1])]]

def _krange(obj, data):
    """k-space range (cell edges), see EMF.gather_k()"""
    dkx, dky = dk(obj.box)
    nky, nkx = data.shape
    return [[ -0.5 * dkx, (nkx - 0.5) * dkx ],
            [ (-(nky // 2) - 0.5) * dky, ((nky - 1) // 2 + 0.5) * dky ]]

def _kplot(obj, data, label, units, part, log, **kwargs):
    """Plot k-space data (|data| by default)"""
    if log and part == "abs":
        import matplotlib.colors as colors
        vmax = kwargs.pop("vmax", None) or np.max(np.abs(data))
        vmin = kwargs.pop("vmin", None) or vmax * 1e-6
        kwargs.setdefault("norm", colors.LogNorm(vmin = vmin, vmax = vmax))
    if part == "abs":
        kwargs.setdefault("cmap", "viridis")
    return _p.grid2d(data, _krange(obj, data), label, units, obj.t, _kxt, _kyt,
        part = part, signed = part in ("real", "imag"), **kwargs)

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
        Boundary conditions ('open', 'periodic' or 'reflecting'), see set_bc()
    """
    def __init__(self, name, m_q, ppc, *, udist = None, density = None, push = None, bc = None):
        super().__init__(name, m_q, tuple(ppc), udist = udist, density = density)
        if push is not None:
            self.push_type = _u.enum(_core.Species.pusher, push, "pusher")
        if bc is not None:
            self.set_bc(bc)

# ---------------------------------------------------------------------------
# Simulation
# ---------------------------------------------------------------------------

class Simulation(_SimulationMixin, _core.Simulation):
    """EM2DS simulation (spectral field solver, periodic boundaries)

    Parameters
    ----------
    ntiles : (int, int)
        Number of tiles along x and y
    nx : (int, int)
        Tile size (number of cells) along x and y
    box : (float, float)
        Simulation box size
    dt : float
        Time step, must be below the Courant limit (see em2ds.courant())
    species : list of Species, optional
        Species to add to the simulation
    """
    def __init__(self, ntiles, nx, box, dt, *, periodic = (True, True), species = None):
        periodic = _u.pair(periodic, "periodic")
        super().__init__(tuple(ntiles), tuple(nx), tuple(box), dt,
            (bool(periodic[0]), bool(periodic[1])))
        self._init_mixin(species)

    def set_moving_window(self):
        raise NotImplementedError("em2ds does not support moving windows")

# ---------------------------------------------------------------------------
# String arguments, boundary conditions and plotting
# ---------------------------------------------------------------------------

Current.set_bc        = _u.set_bc_method(_core.Current.bc_type)
Charge.set_bc         = _u.set_bc_method(_core.Charge.bc_type)
_core.Species.set_bc  = _u.set_bc_method(_core.Species.bc_type)

_emf_gather, _emf_gather_k, _emf_save = _core.EMF.gather, _core.EMF.gather_k, _core.EMF.save

def _emf_gather_s(self, fld, fc):
    """Gather a field component into a new 2D array, shape (ny, nx).
    fld: 'E' or 'B', fc: 'x', 'y' or 'z'"""
    return _emf_gather(self, _field(fld), _fc(fc))

def _emf_gather_k_s(self, fld, fc):
    """Gather a k-space field component into a new complex 2D array, shape
    (nky, nkx), ky monotonic. fld: 'E', 'Et' (transverse E) or 'B'"""
    return _emf_gather_k(self, _kfield(fld), _fc(fc))

def _emf_save_s(self, fld, fc):
    """Save a field component to disk (EMF/). fld: 'E', 'B' (real space) or
    'fE', 'fEt', 'fB' (k-space), fc: 'x', 'y' or 'z'"""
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

def _emf_plot_k(self, fld, fc, part = "abs", log = True, **kwargs):
    """Plot a k-space field component (fld: 'E', 'Et' or 'B')

    part selects 'abs' (default), 'real', 'imag' or 'phase'; log uses a
    logarithmic color scale for 'abs'. Additional arguments are passed on to
    visxd.plot2d()"""
    label = r"\tilde{{{}}}_{}".format(str(fld) if isinstance(fld, str) else fld.name, _fc(fc).name)
    return _kplot(self, self.gather_k(fld, fc), label, "a.u.", part, log, **kwargs)

EMF.gather, EMF.gather_k, EMF.save = _emf_gather_s, _emf_gather_k_s, _emf_save_s
EMF.plot, EMF.vplot, EMF.plot_k = _emf_plot, _emf_vplot, _emf_plot_k

_cur_gather, _cur_gather_k, _cur_save = _core.Current.gather, _core.Current.gather_k, _core.Current.save

def _cur_gather_s(self, fc):
    """Gather a current component ('x', 'y' or 'z') into a new 2D array"""
    return _cur_gather(self, _fc(fc))

def _cur_gather_k_s(self, fc):
    """Gather a k-space current component into a new complex 2D array"""
    return _cur_gather_k(self, _fc(fc))

def _cur_save_s(self, fc, kspace = False):
    """Save a current component ('x', 'y' or 'z') to disk (CURRENT/)"""
    q = _core.Current.quantity.fj if kspace else _core.Current.quantity.j
    return _cur_save(self, q, _fc(fc))

def _cur_plot(self, fc, **kwargs):
    """Plot a current density component ('x', 'y' or 'z')"""
    label = "J_{}".format(_fc(fc).name)
    return _p.grid2d(self.gather(fc), _range(self), label, r"e \omega_n^2 / c",
        self.t, _xt, _yt, **kwargs)

def _cur_vplot(self, lines = False, density = 1.0, **kwargs):
    """Plot the in-plane magnitude of the current density, optionally with
    current lines"""
    return _p.vplot(self.gather('x'), self.gather('y'), _range(self), "J",
        r"e \omega_n^2 / c", self.t, _xt, _yt, lines, density, **kwargs)

def _cur_plot_k(self, fc, part = "abs", log = True, **kwargs):
    """Plot a k-space current component, see EMF.plot_k()"""
    label = r"\tilde{{J}}_{}".format(_fc(fc).name)
    return _kplot(self, self.gather_k(fc), label, "a.u.", part, log, **kwargs)

Current.gather, Current.gather_k, Current.save = _cur_gather_s, _cur_gather_k_s, _cur_save_s
Current.plot, Current.vplot, Current.plot_k = _cur_plot, _cur_vplot, _cur_plot_k

_chg_save = _core.Charge.save

def _chg_save_s(self, kspace = False):
    """Save the charge density to disk (CHARGE/)"""
    q = _core.Charge.quantity.frho if kspace else _core.Charge.quantity.rho
    return _chg_save(self, q)

def _chg_plot(self, **kwargs):
    """Plot the (total) charge density"""
    return _p.grid2d(self.gather(), _range(self), r"\rho", r"e \, n_0",
        self.t, _xt, _yt, **kwargs)

def _chg_plot_k(self, part = "abs", log = True, **kwargs):
    """Plot the k-space charge density, see EMF.plot_k()"""
    return _kplot(self, self.gather_k(), r"\tilde{\rho}", "a.u.", part, log, **kwargs)

Charge.save, Charge.plot, Charge.plot_k = _chg_save_s, _chg_plot, _chg_plot_k

_sp = _core.Species
_sp_gather, _sp_getpha, _sp_savepha = _sp.gather, _sp.get_phasespace, _sp.save_phasespace

def _sp_gather_s(self, quant):
    """Gather a particle quantity ('x', 'y', 'ux', 'uy' or 'uz') into a new
    1D array. Positions are in simulation units"""
    return _sp_gather(self, _pquant(quant))

def _pha_args(quant0, range0, size0, quant1, range1, size1):
    if quant1 is None:
        return (_phquant(quant0), tuple(range0), size0)
    return (_phquant(quant0), tuple(range0), size0, _phquant(quant1), tuple(range1), size1)

def _sp_getpha_s(self, quant0, range0, size0, quant1 = None, range1 = None, size1 = None):
    """Deposit a 1D or 2D phasespace density into a new array"""
    return _sp_getpha(self, *_pha_args(quant0, range0, size0, quant1, range1, size1))

def _sp_savepha_s(self, quant0, range0, size0, quant1 = None, range1 = None, size1 = None):
    """Save a 1D or 2D phasespace density to disk (PHASESPACE/)"""
    return _sp_savepha(self, *_pha_args(quant0, range0, size0, quant1, range1, size1))

def _sp_plot(self, qx = 'x', qy = 'y', **kwargs):
    """Scatter plot of all particles (qx, qy: 'x', 'y', 'ux', 'uy' or 'uz')"""
    return _p.scatter(self, _pquant(qx).name, _pquant(qy).name, _qlabels, _qunits, **kwargs)

def _sp_plot_charge(self, **kwargs):
    """Plot the charge density of the species"""
    return _p.grid2d(self.get_charge(), _range(self), r"\rho", r"e \, n_0",
        self.t, _xt, _yt, signed = False, **kwargs)

def _sp_plot_pha(self, quant0, range0, size0, quant1 = None, range1 = None, size1 = None, **kwargs):
    """Plot a 1D or 2D phasespace density. Quantities: 'x', 'y', 'ux', 'uy' or 'uz'"""
    q1 = _phquant(quant1).name if quant1 is not None else None
    return _p.phasespace(self, _phquant(quant0).name, range0, size0, q1, range1, size1,
        _PH_ORDER, _qlabels, _qunits, **kwargs)

def _sp_plot_hist(self, quant, bins = 128, range = None, log = False, **kwargs):
    """Histogram (probability density) of a particle quantity"""
    return _p.hist(self, _pquant(quant).name, _qlabels, _qunits, bins, range, log, **kwargs)

_sp.gather, _sp.get_phasespace, _sp.save_phasespace = _sp_gather_s, _sp_getpha_s, _sp_savepha_s
_sp.plot, _sp.plot_charge, _sp.plot_phasespace, _sp.plot_hist = _sp_plot, _sp_plot_charge, _sp_plot_pha, _sp_plot_hist
del _sp
