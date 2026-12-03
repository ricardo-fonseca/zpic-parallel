"""ZPIC Q3D - quasi-3D electromagnetic PIC code, cylindrical modes

Grids are (z, r): grid x is the axial (z) direction and grid y the radial
(r) direction. Field / current mode m = 0 is real, modes m > 0 are complex;
the full field is F(z, r, θ) = F_0 + Σ_m Re[ F_m exp(i m θ) ].

Example
-------

    from zpic import q3d

    nmodes, ntiles, nx, box = 2, (32, 4), (32, 32), (20.48, 12.8)
    dt = 0.9 * q3d.courant(nmodes, ntiles, nx, box)

    electrons = q3d.Species("electrons", -1, (2, 2, 8),
        density = q3d.density.Step('z', 1.0, 20.0))
    sim = q3d.Simulation(nmodes, ntiles, nx, box, dt,
        species = [electrons], moving_window = True)

    q3d.laser.Gaussian(start = 17.0, fwhm = 2.0, a0 = 1.0, omega0 = 10.0,
        W0 = 4.0, focus = 20.0).add(sim.emf)

    sim.run(20.0)
    sim.emf.plot_slice('E', 'y')
"""

from __future__ import annotations

import numpy as np

from . import _core
from zpic._shared import util as _u
from zpic._shared import plot as _p
from zpic._shared.simulation import simulation_base as _simulation_base

from . import density, udist, laser, filter

from ._core import EMF, Current, cyl, fcomp, part, phasespace, courant

__all__ = [
    "Simulation", "Species", "EMF", "Current",
    "density", "udist", "laser", "filter",
    "cyl", "fcomp", "part", "phasespace",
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

_FC_ALIASES = { 'θ': 'th', 'theta': 'th' }

def _field(f):
    return _u.enum(_core.EMF.field, f.lower() if isinstance(f, str) else f, "field")

def _fc(fc):
    if isinstance(fc, str):
        fc = _FC_ALIASES.get(fc, fc)
    return _u.enum(_core.fcomp.cyl, fc, "field component")

def _pquant(q):
    return _u.enum(_core.part.quant, q, "particle quantity")

def _phquant(q):
    return _u.enum(_core.phasespace.quant, q, "phasespace quantity")

_PH_ORDER = [ "z", "r", "ux", "uy", "uz" ]
_qlabels  = { 'z':'z', 'r':'r', 'ux':'u_x', 'uy':'u_y', 'uz':'u_z',
              'cos_th':r'\cos \theta', 'sin_th':r'\sin \theta', 'q':'q' }
_qunits   = { 'z':r'c/\omega_n', 'r':r'c/\omega_n', 'ux':'c', 'uy':'c', 'uz':'c',
              'cos_th':'', 'sin_th':'', 'q':'e' }
_fclabels = { 'z':'z', 'r':'r', 'th':r'\theta', 'x':'x', 'y':'y' }
_zt, _rt  = _p.axis_title("z", r"c/\omega_n"), _p.axis_title("r", r"c/\omega_n")

def _dr(obj):
    """Radial cell size"""
    return obj.dx[1] if hasattr(obj, "dx") else obj.box[1] / obj.dims[1]

def _range(obj):
    """(z, r) grid range, z in the lab frame (includes the moving window motion)"""
    m = obj.motion
    dr = _dr(obj)
    return [[m, m + float(obj.box[0])], [-0.5 * dr, float(obj.box[1]) - 0.5 * dr]]

def _mode_label(label, m):
    return label + "^{{({})}}".format(m)

# ---------------------------------------------------------------------------
# Mode reconstruction
# ---------------------------------------------------------------------------

def _at_angle(gather, nmodes, fc, theta):
    """F(z, r, θ) = F_0 + Σ_m Re[ F_m exp(i m θ) ] for a cylindrical
    component ('z', 'r' or 'th') or a cartesian one ('x', 'y')"""
    if fc in ('x', 'y'):
        fr  = _at_angle(gather, nmodes, 'r', theta)
        fth = _at_angle(gather, nmodes, 'th', theta)
        c, s = np.cos(theta), np.sin(theta)
        return fr * c - fth * s if fc == 'x' else fr * s + fth * c
    f = np.array(gather(fc, 0), dtype = np.float64)
    for m in range(1, nmodes):
        f += np.real(gather(fc, m) * np.exp(1j * m * theta))
    return f.astype(np.float32)

def _slice(gather, nmodes, fc, theta):
    """Full plane slice: the θ half plane for r > 0 and the θ + π half plane
    (mirrored) for r < 0"""
    up = _at_angle(gather, nmodes, fc, theta)
    lo = _at_angle(gather, nmodes, fc, theta + np.pi)
    return np.concatenate([lo[::-1, :], up], axis = 0)

def _slice_range(obj):
    m = obj.motion
    dr = _dr(obj)
    R = float(obj.box[1]) - 0.5 * dr
    return [[m, m + float(obj.box[0])], [-R, R]]

def _check_fc(fc):
    if isinstance(fc, str):
        fc = _FC_ALIASES.get(fc, fc)
        if fc in ('x', 'y'):
            return fc
    return _fc(fc).name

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
    ppc : (int, int, int)
        Number of particles per cell along z, r and θ. ppc[1] must be >= 2,
        and ppc[2] >= 2 m_max + 1 (1 when using a single mode)
    udist : udist.Type, optional
        Initial velocity distribution (default: at rest)
    density : density.Profile, optional
        Density profile (default: uniform, n0 = 1)
    push : str, optional
        Particle pusher, 'boris' (default) or 'euler'
    bc : optional
        Boundary conditions, see set_bc(). Usually set through Simulation.set_bc()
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

# Physical boundary type -> (emf, current, species) boundary types
_PHYS_BC = {
    "periodic":  ("periodic", "periodic", "periodic"),
    "open":      ("none",     "none",     "open"),
    "pec":       ("pec",      "pec",      "reflecting"),
    "pmc":       ("pmc",      "pmc",      "reflecting"),
}

def _split_bc(v):
    lo, up = _u.pair(v, "boundary")
    for t in (lo, up):
        if t not in _PHYS_BC:
            raise ValueError(f"Invalid boundary type {t!r}; expected one of " +
                ", ".join(repr(k) for k in _PHYS_BC))
    return [ tuple(_PHYS_BC[t][i] for t in (lo, up)) for i in range(3) ]

class Simulation(_simulation_base(_core.Simulation)):
    """Q3D simulation

    Parameters
    ----------
    nmodes : int
        Number of cylindrical modes (including m = 0)
    ntiles : (int, int)
        Number of tiles along z and r
    nx : (int, int)
        Tile size (number of cells) along z and r
    box : (float, float)
        Simulation box size (z, r)
    dt : float
        Time step, must be below the Courant limit (see q3d.courant())
    periodic_z : bool, optional
        Periodic boundaries along z, defaults to False (open)
    species : list of Species, optional
        Species to add to the simulation
    moving_window : bool, optional
        Use a moving window along z (requires periodic_z = False)
    """
    def __init__(self, nmodes, ntiles, nx, box, dt, *, periodic_z = False,
                 species = None, moving_window = False):
        super().__init__(nmodes, tuple(ntiles), tuple(nx), tuple(box), dt, bool(periodic_z))
        self._init_base(species, moving_window)

    def _field_energy(self):
        E = B = 0.0
        for m in range(self.nmodes):
            ene_E, ene_B = self.emf.get_energy(m)
            E += sum(ene_E)
            B += sum(ene_B)
        return E, B

    def set_bc(self, z = None, r = None):
        """Set consistent boundary conditions on the fields, current and all
        species, e.g. `sim.set_bc(z = 'pec', r = 'pec')`. The lower r
        boundary is always the axis, so `r` sets only the upper r boundary

        Boundary types: 'periodic' (z only, must match periodic_z), 'open',
        'pec' or 'pmc'
        """
        sz = _split_bc(z) if z is not None else [None] * 3
        sr = [None] * 3
        if r is not None:
            if not isinstance(r, str):
                raise ValueError("r sets the upper r boundary only, give a single type")
            up = _split_bc(r)
            sr = [ ("axial", up[i][1]) for i in range(3) ]
        self.emf.set_bc(z = sz[0], r = sr[0])
        self.current.set_bc(z = sz[1], r = sr[1])
        for sp in self._species:
            sp.set_bc(z = sz[2], r = sr[2])

# ---------------------------------------------------------------------------
# String arguments, boundary conditions and plotting
# ---------------------------------------------------------------------------

EMF.set_bc            = _u.set_bc_method(_core.EMF.bc_type, "z", "r")
Current.set_bc        = _u.set_bc_method(_core.Current.bc_type, "z", "r")
_core.Species.set_bc  = _u.set_bc_method(_core.Species.bc_type, "z", "r")

_emf_gather, _emf_save = _core.EMF.gather, _core.EMF.save

def _emf_gather_s(self, fld, fc, m = 0):
    """Gather a field component of mode m into a new 2D array, shape (nr, nz).
    fld: 'E' or 'B', fc: 'z', 'r' or 'th'. Mode 0 is real, modes m > 0 complex"""
    return _emf_gather(self, _field(fld), _fc(fc), m)

def _emf_save_s(self, fld, fc, m = 0):
    """Save a field component of mode m to disk (EMF/)"""
    return _emf_save(self, _field(fld), _fc(fc), m)

def _emf_at_angle(self, fld, fc, theta = 0.0):
    """Field at angle θ summed over all modes, shape (nr, nz). fc: 'z', 'r',
    'th' (cylindrical) or 'x', 'y' (cartesian)"""
    return _at_angle(lambda c, m: self.gather(fld, c, m), self.nmodes, _check_fc(fc), theta)

def _emf_plot(self, fld, fc, m = 0, part = "real", **kwargs):
    """Plot an EM field component of mode m (fld: 'E' or 'B', fc: 'z', 'r'
    or 'th'). For m > 0, part selects 'real' (default), 'imag', 'abs' or
    'phase'. Additional arguments are passed on to visxd.plot2d()"""
    label = _mode_label("{}_{}".format(_field(fld).name.upper(), _fclabels[_fc(fc).name]), m)
    return _p.grid2d(self.gather(fld, fc, m), _range(self), label, r"m_e c \omega_n e^{-1}",
        self.t, _zt, _rt, part = part, **kwargs)

def _emf_plot_slice(self, fld, fc, theta = 0.0, **kwargs):
    """Plot the full (z, r) plane at angle θ (r < 0 is the θ + π half plane),
    summing all modes. fc: 'z', 'r', 'th' (cylindrical) or 'x', 'y'
    (cartesian, x along θ). Additional arguments are passed on to visxd.plot2d()"""
    c = _check_fc(fc)
    data = _slice(lambda cc, m: self.gather(fld, cc, m), self.nmodes, c, theta)
    label = "{}_{}".format(_field(fld).name.upper(), _fclabels[c])
    return _p.grid2d(data, _slice_range(self), label, r"m_e c \omega_n e^{-1}",
        self.t, _zt, _rt, **kwargs)

EMF.gather, EMF.save, EMF.at_angle = _emf_gather_s, _emf_save_s, _emf_at_angle
EMF.plot, EMF.plot_slice = _emf_plot, _emf_plot_slice

_cur_gather, _cur_save = _core.Current.gather, _core.Current.save

def _cur_gather_s(self, fc, m = 0):
    """Gather a current component ('z', 'r' or 'th') of mode m into a new 2D array"""
    return _cur_gather(self, _fc(fc), m)

def _cur_save_s(self, fc, m = 0):
    """Save a current component ('z', 'r' or 'th') of mode m to disk (CURRENT/)"""
    return _cur_save(self, _fc(fc), m)

def _cur_at_angle(self, fc, theta = 0.0):
    """Current density at angle θ summed over all modes, see EMF.at_angle()"""
    return _at_angle(lambda c, m: self.gather(c, m), self.nmodes, _check_fc(fc), theta)

def _cur_plot(self, fc, m = 0, part = "real", **kwargs):
    """Plot a current density component of mode m, see EMF.plot()"""
    label = _mode_label("J_{}".format(_fclabels[_fc(fc).name]), m)
    return _p.grid2d(self.gather(fc, m), _range(self), label, r"e \omega_n^2 / c",
        self.t, _zt, _rt, part = part, **kwargs)

def _cur_plot_slice(self, fc, theta = 0.0, **kwargs):
    """Plot the full (z, r) plane at angle θ, see EMF.plot_slice()"""
    c = _check_fc(fc)
    data = _slice(lambda cc, m: self.gather(cc, m), self.nmodes, c, theta)
    return _p.grid2d(data, _slice_range(self), "J_{}".format(_fclabels[c]), r"e \omega_n^2 / c",
        self.t, _zt, _rt, **kwargs)

Current.gather, Current.save, Current.at_angle = _cur_gather_s, _cur_save_s, _cur_at_angle
Current.plot, Current.plot_slice = _cur_plot, _cur_plot_slice

_sp = _core.Species
_sp_gather, _sp_getpha, _sp_savepha, _sp_getcharge = _sp.gather, _sp.get_phasespace, _sp.save_phasespace, _sp.get_charge

def _sp_gather_s(self, quant):
    """Gather a particle quantity ('z', 'r', 'cos_th', 'sin_th', 'q', 'ux',
    'uy' or 'uz') into a new 1D array. Positions are in simulation units, z
    in the lab frame"""
    return _sp_gather(self, _pquant(quant))

def _pha_args(quant0, range0, size0, quant1, range1, size1):
    if quant1 is None:
        return (_phquant(quant0), tuple(range0), size0)
    return (_phquant(quant0), tuple(range0), size0, _phquant(quant1), tuple(range1), size1)

def _window_range(self, quant, range_):
    """Phasespace z ranges are given in the lab frame in Python, and relative
    to the moving window ([0, box.x]) in the C++ code: convert them"""
    if range_ is not None and _phquant(quant).name == 'z':
        m = self.motion
        return (range_[0] - m, range_[1] - m)
    return range_

def _window_args(self, quant0, range0, size0, quant1, range1, size1):
    range0 = _window_range(self, quant0, range0)
    if quant1 is not None:
        range1 = _window_range(self, quant1, range1)
    return _pha_args(quant0, range0, size0, quant1, range1, size1)

def _sp_getpha_s(self, quant0, range0, size0, quant1 = None, range1 = None, size1 = None):
    """Deposit a 1D or 2D phasespace density into a new array. z ranges are
    in the lab frame (include the moving window motion)"""
    return _sp_getpha(self, *_window_args(self, quant0, range0, size0, quant1, range1, size1))

def _sp_savepha_s(self, quant0, range0, size0, quant1 = None, range1 = None, size1 = None):
    """Save a 1D or 2D phasespace density to disk (PHASESPACE/). z ranges are
    in the lab frame (include the moving window motion), as the file axes"""
    return _sp_savepha(self, *_window_args(self, quant0, range0, size0, quant1, range1, size1))

def _sp_charge_at_angle(self, theta = 0.0):
    """Charge density at angle θ summed over all modes, shape (nr, nz)"""
    return _at_angle(lambda c, m: _sp_getcharge(self, m), self.nmodes, 'z', theta)

def _sp_plot(self, qx = 'z', qy = 'r', **kwargs):
    """Scatter plot of all particles (quantities: 'z', 'r', 'ux', 'uy', 'uz', ...)"""
    return _p.scatter(self, _pquant(qx).name, _pquant(qy).name, _qlabels, _qunits, **kwargs)

def _sp_plot_charge(self, m = 0, part = "real", **kwargs):
    """Plot the charge density of mode m of the species. For m > 0, part
    selects 'real' (default), 'imag', 'abs' or 'phase'"""
    label = _mode_label(r"\rho", m)
    return _p.grid2d(self.get_charge(m), _range(self), label, r"e \, n_0",
        self.t, _zt, _rt, signed = ( m > 0 ), part = part, **kwargs)

def _sp_plot_charge_slice(self, theta = 0.0, **kwargs):
    """Plot the charge density in the full (z, r) plane at angle θ, summing all modes"""
    data = _slice(lambda c, m: _sp_getcharge(self, m), self.nmodes, 'z', theta)
    return _p.grid2d(data, _slice_range(self), r"\rho", r"e \, n_0",
        self.t, _zt, _rt, signed = False, **kwargs)

def _sp_plot_pha(self, quant0, range0, size0, quant1 = None, range1 = None, size1 = None, **kwargs):
    """Plot a 1D or 2D phasespace density. Quantities: 'z', 'r', 'ux', 'uy' or 'uz'"""
    q1 = _phquant(quant1).name if quant1 is not None else None
    return _p.phasespace(self, _phquant(quant0).name, range0, size0, q1, range1, size1,
        _PH_ORDER, _qlabels, _qunits, **kwargs)

def _sp_plot_hist(self, quant, bins = 128, range = None, log = False, **kwargs):
    """Histogram (probability density) of a particle quantity"""
    return _p.hist(self, _pquant(quant).name, _qlabels, _qunits, bins, range, log, **kwargs)

_sp.gather, _sp.get_phasespace, _sp.save_phasespace = _sp_gather_s, _sp_getpha_s, _sp_savepha_s
_sp.charge_at_angle = _sp_charge_at_angle
_sp.plot, _sp.plot_charge, _sp.plot_charge_slice = _sp_plot, _sp_plot_charge, _sp_plot_charge_slice
_sp.plot_phasespace, _sp.plot_hist = _sp_plot_pha, _sp_plot_hist
del _sp
