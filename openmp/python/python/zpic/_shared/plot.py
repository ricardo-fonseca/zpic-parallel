"""Plotting routines shared by all codes

All routines use the visxd package (from the zpic-parallel repository) and
accept its keyword arguments (e.g. cmap, vmin/vmax, vsym, xlim/ylim, ax,
show, save). They return what the underlying visxd / matplotlib function
returns.
"""

from __future__ import annotations

import numpy as np

# ---------------------------------------------------------------------------
# Optional visxd dependency
# ---------------------------------------------------------------------------

def visxd():
    try:
        import visxd as _visxd
    except ImportError as e:
        raise ImportError(
            "Plotting requires the 'visxd' and 'zdf' packages from the "
            "zpic-parallel repository. Install them with:\n"
            "    pip install <zpic-parallel>/zdf/python <zpic-parallel>/visxd\n"
            "(or `make deps` in openmp/python)"
        ) from e
    return _visxd

def title(label, t):
    return r"$\sf {}$""\n"r"$t = {:g} \;[\sf 1 / \omega_n]$".format(label, t)

def axis_title(label, units):
    return r"$\sf {} \;[{}]$".format(label, units)

# ---------------------------------------------------------------------------
# Complex data
# ---------------------------------------------------------------------------

_parts = {
    "real":  (np.real,  r"\Re({})"),
    "imag":  (np.imag,  r"\Im({})"),
    "abs":   (np.abs,   r"|{}|"),
    "phase": (np.angle, r"\arg({})"),
}

def complex_part(data, label, part):
    """Select part of complex data ('real', 'imag', 'abs' or 'phase')"""
    if not np.iscomplexobj(data):
        return data, label
    if part not in _parts:
        raise ValueError(f"Invalid part {part!r}; expected one of {', '.join(map(repr, _parts))}")
    f, fmt = _parts[part]
    return f(data), fmt.format(label)

# ---------------------------------------------------------------------------
# Log scale
# ---------------------------------------------------------------------------

def log_norm(data, kwargs, dynamic_range = 1e-6):
    """Replace norm = 'log' in kwargs with a LogNorm valid for data

    Zero (and negative) values are not plotted. vmin defaults to the
    smallest positive value, but no lower than dynamic_range * vmax
    """
    if not isinstance(kwargs.get("norm"), str) or kwargs["norm"] != "log":
        return
    import matplotlib.colors as colors
    pos = np.asarray(data)[np.asarray(data) > 0]
    vmax = kwargs.pop("vmax", None) or ( pos.max() if pos.size else 1.0 )
    vmin = kwargs.pop("vmin", None) or max( pos.min() if pos.size else vmax * dynamic_range,
                                             vmax * dynamic_range )
    kwargs["norm"] = colors.LogNorm(vmin = vmin, vmax = vmax)

# ---------------------------------------------------------------------------
# Grids
# ---------------------------------------------------------------------------

def grid2d(data, range, label, units, t, xtitle, ytitle, *, signed = True, part = "real", **kwargs):
    """2D grid plot (data[iy, ix]) with standard titles"""
    data, label = complex_part(data, label, part)
    log_norm(data, kwargs)
    if signed and part in ("real", "imag") and "norm" not in kwargs:
        kwargs.setdefault("vsym", True)
        kwargs.setdefault("cmap", "RdBu_r")
    return visxd().plot2d( data, range = range,
        title = title(label, t), xtitle = xtitle, ytitle = ytitle,
        vtitle = axis_title(label, units), **kwargs )

def vplot(fx, fy, range, label, units, t, xtitle, ytitle, lines = False, density = 1.0, **kwargs):
    """In-plane magnitude of a vector field, with optional field lines"""
    mag = np.sqrt(np.square(fx) + np.square(fy))
    kwargs.setdefault("cmap", "YlOrBr")
    show = kwargs.pop("show", None)
    user_ax = kwargs.get("ax", None)
    mlabel = r"|{}_\perp|".format(label)
    img = visxd().plot2d( mag, range = range,
        title = title(mlabel, t), xtitle = xtitle, ytitle = ytitle,
        vtitle = axis_title(mlabel, units), show = False, **kwargs )
    if lines:
        import matplotlib.pyplot as plt
        ax = user_ax if user_ax is not None else plt.gca()
        ny, nx = mag.shape
        x = range[0][0] + (np.arange(nx) + 0.5) * (range[0][1] - range[0][0]) / nx
        y = range[1][0] + (np.arange(ny) + 0.5) * (range[1][1] - range[1][0]) / ny
        ax.streamplot(x, y, fx, fy, density = density,
            color = "k", linewidth = 0.5, arrowsize = 0.5)
        ax.set_xlim(*range[0]); ax.set_ylim(*range[1])
    if show or (show is None and user_ax is None):
        import matplotlib.pyplot as plt
        plt.show()
    return img

# ---------------------------------------------------------------------------
# Particles
# ---------------------------------------------------------------------------

def scatter(sp, qx, qy, qlabels, qunits, marker = '.', ms = 0.1, alpha = 0.5, **kwargs):
    """Scatter plot of all particles of a species"""
    kwargs.setdefault("grid", True)
    return visxd().plot1d(
        sp.gather(qx), sp.gather(qy), marker, ms = ms, alpha = alpha,
        xtitle = axis_title(qlabels[qx], qunits[qx]),
        ytitle = axis_title(qlabels[qy], qunits[qy]),
        title  = title("{} - {}/{}".format(sp.name, qlabels[qy], qlabels[qx]), sp.t),
        **kwargs )

def phasespace(sp, quant0, range0, size0, quant1, range1, size1, order, qlabels, qunits,
               marker = '-', **kwargs):
    """1D or 2D phasespace density plot

    For 2D plots, norm = 'log' gives a logarithmic color scale

    order: list of the phasespace quantity names, in C++ enum order (the 2D
    deposit requires quant0 < quant1, the data is transposed if needed)
    """
    if quant1 is None:
        dx = (range0[1] - range0[0]) / size0
        x  = range0[0] + (np.arange(size0) + 0.5) * dx
        y  = sp.get_phasespace(quant0, range0, size0)
        return visxd().plot1d( x, y, marker,
            xtitle = axis_title(qlabels[quant0], qunits[quant0]),
            ytitle = r"$\sf density$",
            title  = title("{} - {}".format(sp.name, qlabels[quant0]), sp.t),
            **kwargs )

    if range1 is None or size1 is None:
        raise ValueError("range1 and size1 are required for 2D phasespaces")
    if quant0 == quant1:
        raise ValueError("Cannot plot a 2D phasespace with the same quantity on both axes")
    if order.index(quant0) > order.index(quant1):
        data = sp.get_phasespace(quant1, range1, size1, quant0, range0, size0).T
    else:
        data = sp.get_phasespace(quant0, range0, size0, quant1, range1, size1)
    log_norm(data, kwargs)
    return visxd().plot2d( data, [ list(range0), list(range1) ],
        xtitle = axis_title(qlabels[quant0], qunits[quant0]),
        ytitle = axis_title(qlabels[quant1], qunits[quant1]),
        title  = title("{} - {}/{}".format(sp.name, qlabels[quant1], qlabels[quant0]), sp.t),
        vtitle = r"$\sf density$",
        **kwargs )

def hist(sp, quant, qlabels, qunits, bins = 128, range = None, log = False, **kwargs):
    """Histogram (probability density) of a particle quantity"""
    import matplotlib.pyplot as plt
    ax = kwargs.pop("ax", None) or plt.gca()
    show = kwargs.pop("show", None)
    kwargs.setdefault("histtype", "step")
    h = ax.hist(sp.gather(quant), bins = bins, range = range, density = True, log = log, **kwargs)
    ax.set_xlabel(axis_title(qlabels[quant], qunits[quant]))
    ax.set_ylabel(r"$\sf f({})$".format(qlabels[quant]))
    ax.set_title(title("{} - {}".format(sp.name, qlabels[quant]), sp.t))
    if show or show is None:
        plt.show()
    return h

# ---------------------------------------------------------------------------
# Simulation
# ---------------------------------------------------------------------------

def plot_energy(self, log = False, **kwargs):
    """Plot the energy history recorded by Simulation.run(..., energy_every = n)

    Parameters
    ----------
    log : bool, optional
        Log scale for the vertical axis
    **kwargs
        Passed on to matplotlib plot()
    """
    import matplotlib.pyplot as plt
    hist = self.energy_history
    if not hist:
        raise ValueError("No energy history, use run( ..., energy_every = n )")
    t = np.array([ h["t"] for h in hist ])
    ax = kwargs.pop("ax", None) or plt.gca()
    show = kwargs.pop("show", None)
    keys = [ k for k in hist[0] if k not in ("t", "iter") ]
    for k in keys:
        ax.plot(t, [ h[k] for h in hist ], label = k, **kwargs)
    ax.set_xlabel(r"$\sf t \;[1/\omega_n]$")
    ax.set_ylabel(r"$\sf energy$")
    if log: ax.set_yscale("log")
    ax.legend(); ax.grid(True)
    if show or show is None:
        plt.show()
