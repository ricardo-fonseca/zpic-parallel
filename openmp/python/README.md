# ZPIC Python interface (OpenMP version)

Python bindings for the `openmp` ZPIC codes, built with
[nanobind](https://nanobind.readthedocs.io) and
[scikit-build-core](https://scikit-build-core.readthedocs.io):

| module | code |
|---|---|
| `zpic.em2d`  | 2D electromagnetic PIC, Yee (finite difference) solver |
| `zpic.em2ds` | 2D electromagnetic PIC, spectral (PSATD) solver, requires FFTW |
| `zpic.q3d`   | quasi-3D electromagnetic PIC, cylindrical modes |

The codes are compiled directly from `openmp/<code>`, `openmp/common` and
`zdf` (no copies or links are needed), using the CMake descriptions in
`openmp/<code>/<code>.cmake`. `import em2d` is kept as an alias of
`zpic.em2d` for existing scripts and notebooks.

## Installation

```shell
pip install nanobind scikit-build-core      # build requirements
make dev                                    # editable install (rebuilds on import)
make deps                                   # plotting support (zdf + visxd packages)
```

`make dev` runs `pip install --no-build-isolation -Ceditable.rebuild=true -ve .`;
use `pip install .` for a regular install, or `make build` to create a wheel.
`zpic.available()` lists the codes included in the build.

Plotting requires `matplotlib` and the `visxd` and `zdf` packages from this
repository (`make deps` installs both in editable mode).

### Build options

Options are passed to CMake, e.g. `pip install . -Ccmake.define.ZPIC_SIMD=AVX512`,
or set in `[tool.scikit-build.cmake.define]` in `pyproject.toml`:

| option | values | default |
|---|---|---|
| `ZPIC_CODES` | list of codes, e.g. `em2d;q3d` | `em2d;em2ds;q3d` |
| `ZPIC_SIMD` | `AUTO`, `AVX2`, `AVX512`, `NEON`, `SVE`, `NONE` | `AUTO` (NEON on ARM64, AVX2 on x86_64) |
| `ZPIC_NATIVE` | `ON` / `OFF`, adds `-march=native` | `OFF` |
| `ZPIC_FFTW_THREADS` | `ON` / `OFF`, multi-threaded FFTW (em2ds) | `OFF` |
| `FFTW_ROOT` | FFTW installation prefix | |

em2ds is skipped (with a warning) if FFTW is not found. On macOS OpenMP
requires `libomp` (`brew install libomp`); if CMake does not find it, set
`OpenMP_ROOT=$(brew --prefix libomp)` in the environment.

## Usage

```python
from zpic import em2d

electrons = em2d.Species("electrons", -1, (4,4),
    udist = em2d.udist.ThermalCorr((0.1, 0.1, 0.1), (0, 0, +0.6)))
positrons = em2d.Species("positrons", +1, (4,4),
    udist = em2d.udist.ThermalCorr((0.1, 0.1, 0.1), (0, 0, -0.6)))

sim = em2d.Simulation((16,16), (16,16), (25.6, 25.6), 0.07,
                      species = [electrons, positrons])

sim.run(35.0, energy_every = 10)

sim.current.plot('z')
sim.emf.vplot('B', lines = True)
electrons.plot_phasespace('x', (0, 25.6), 256, 'uz', (-1.5, 1.5), 128)
sim.plot_energy()
```

### Common interface

All codes share the same structure:

* `Simulation(...)`: `run(tmax, *, diag = None, every = None, energy_every = None, progress = False)`,
  `step()`, `species`, `get_species(name)`, `emf`, `current`, `iter`, `t`,
  `dt`, `box`, `ntiles`, `nx`, `dims`, `energy()`, `energy_info()`,
  `energy_history`, `plot_energy()`
* `Species(name, m_q, ppc, *, udist = None, density = None, push = None, bc = None)`:
  `np`, `energy`, `gather(quant)`, `get_charge()`, `get_phasespace(...)`,
  `save()`, `save_charge()`, `save_phasespace(...)`, `plot(qx, qy)`,
  `plot_charge()`, `plot_phasespace(...)`, `plot_hist(quant)`, `bc` / `set_bc()`
* `density`: `Uniform`, `Step`, `Slab`, `Sphere`, `None_`;
  `udist`: `Zero`, `Cold`, `Thermal`, `ThermalCorr`;
  `laser`: `PlaneWave(**params)`, `Gaussian(**params)`, use `.add(sim.emf)`

Quantities and components can be given as strings (`'x'`, `'ux'`, `'E'`, ...)
or as the corresponding enums. All arrays returned are new NumPy arrays
(copies); 2D grids are indexed as `data[iy, ix]`. Plotting routines accept
the `visxd` keyword arguments (`cmap`, `vmin`/`vmax`, `xlim`/`ylim`, `ax`,
`show`, `save`, ...).

With a moving window, grid plots, particle positions and phasespace ranges
are in the lab frame; the distance moved is available as `motion` (`emf`,
`current`, species). Files written by the `save*()` methods keep the
convention of the C++ code.

2D plots accept `norm = 'log'` for a logarithmic color scale (zero values
are not shown).

Fatal errors in the C++ code (invalid parameters, invalid boundary
conditions, etc.) raise a Python `RuntimeError` instead of terminating the
session, except for errors raised inside OpenMP parallel regions.

### em2d

* `Simulation(ntiles, nx, box, dt, *, periodic = (True, True), species = None, moving_window = False)`
* `Simulation.set_bc(x = ..., y = ...)` sets consistent boundary conditions on
  the fields, current and all species: `'periodic'`, `'open'`, `'pec'`,
  `'pmc'` or `'absorbing'`, per direction or as a `(lower, upper)` pair
* `EMF`: `gather(fld, fc)`, `save(fld, fc)`, `plot(fld, fc)`, `vplot(fld, lines = False)`
* `Current`: `gather(fc)`, `save(fc)`, `set_filter(...)`, `plot(fc)`, `vplot()`
* `Cathode(name, m_q, ppc, wall, ufl, **params)`, a species injected from an
  x wall (`'lower'` or `'upper'`)
* `filter`: `Binomial(axis, order)`, `Compensated(axis, order)` (axis `'x'`, `'y'`, `'xy'`)

### em2ds

* `Simulation(ntiles, nx, box, dt, *, species = None)` (periodic boundaries)
* `EMF`: `gather(fld, fc)` ('E', 'B'), `gather_k(fld, fc)` (k-space: 'E',
  'Et' transverse, 'B'), `plot()`, `vplot()`, `plot_k(fld, fc, part = 'abs', log = True)`
* `Current` / `Charge`: `gather()`, `gather_k()`, `plot()`, `plot_k()`, `save(..., kspace = False)`
* `filter.Lowpass(cutoff)`, spectral filter for `current` / `charge`
* k-space arrays have shape `(nky, nkx)`, with ky running from
  `-floor(ny/2) dk.y` to `floor((ny-1)/2) dk.y` and kx from `0` to
  `(nx/2) dk.x`, see `em2ds.dk(box)`

### q3d

* `Simulation(nmodes, ntiles, nx, box, dt, *, periodic_z = False, species = None, moving_window = False)`,
  `set_bc(z = ..., r = ...)` (`r` sets the upper boundary, the lower one is the axis)
* Grids are `(z, r)`, field components `'z'`, `'r'`, `'th'`. Mode `m = 0`
  is real, modes `m > 0` are complex, with
  `F(z, r, θ) = F_0 + Σ_m Re[ F_m exp(i m θ) ]`
* `EMF`: `gather(fld, fc, m = 0)`, `at_angle(fld, fc, theta)` (all modes
  summed; `fc` may also be `'x'` or `'y'`, cartesian with x along θ = 0),
  `plot(fld, fc, m = 0, part = 'real')`, `plot_slice(fld, fc, theta = 0)`
  (full plane, r < 0 is the θ + π half plane)
* `Current`: same as `EMF` without `fld`
* `Species(name, m_q, (ppc_z, ppc_r, ppc_θ), ...)`: `get_charge(m = 0)`,
  `charge_at_angle(theta)`, `plot_charge(m = 0)`, `plot_charge_slice(theta = 0)`;
  particle quantities `'z'`, `'r'`, `'cos_th'`, `'sin_th'`, `'q'`, `'ux'`, `'uy'`, `'uz'`
* `filter`: `Binomial(axis, order)`, `Compensated(axis, order)` (axis `'z'`, `'r'`, `'zr'`)

## Tests

```shell
make test
```
