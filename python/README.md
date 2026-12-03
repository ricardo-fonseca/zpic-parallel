# ZPIC Python interface

Python bindings for the ZPIC codes, built with
[nanobind](https://nanobind.readthedocs.io) and
[scikit-build-core](https://scikit-build-core.readthedocs.io):

| module | code |
|---|---|
| `zpic.em2d`  | 2D electromagnetic PIC, Yee (finite difference) solver |
| `zpic.em2ds` | 2D electromagnetic PIC, spectral (PSATD) solver, requires FFTW |
| `zpic.q3d`   | quasi-3D electromagnetic PIC, cylindrical modes |

Each code can be built for two backends:

| backend | version | |
|---|---|---|
| `openmp` | `openmp/`, CPU (OpenMP + SIMD) | always built |
| `cuda`   | `cuda/`, single GPU | built when a CUDA compiler is found |

The codes are compiled directly from `<backend>/<code>`, `<backend>/common`
and `zdf` (no copies or links are needed), using the CMake descriptions in
`<backend>/<code>/<code>.cmake`.

## Installation

```shell
pip install nanobind scikit-build-core      # build requirements
make dev                                    # editable install (rebuilds on import)
make deps                                   # plotting support (zdf + visxd packages)
```

`make dev` runs `pip install --no-build-isolation -Ceditable.rebuild=true -ve .`;
use `pip install .` for a regular install, or `make build` to create a wheel.
`zpic.available()` lists the codes included in the build, for each backend.

The `cuda` backend requires CMake 3.25.2 or later and CUDA 12.0 or later
(C++20 support in nvcc); without them, build the `openmp` backend only
(`-Ccmake.define.ZPIC_BACKENDS=openmp`).

The wrapper must be compiled with GCC or Clang. CMake uses the `CC` and `CXX`
environment variables when they are set, and the NVIDIA HPC SDK `nvhpc`
module sets them to `nvc` / `nvc++`, which is not supported: in that case use
e.g. `CC=gcc CXX=g++ pip install .` The compiler is cached on the first
configuration, so run `make clean` before changing it.

Plotting requires `matplotlib` and the `visxd` and `zdf` packages from this
repository (`make deps` installs both in editable mode).

### Build options

Options are passed to CMake, e.g. `pip install . -Ccmake.define.ZPIC_SIMD=AVX512`,
or set in `[tool.scikit-build.cmake.define]` in `pyproject.toml`:

| option | values | default |
|---|---|---|
| `ZPIC_BACKENDS` | list of backends, e.g. `openmp;cuda` | `openmp`, plus `cuda` if a CUDA compiler is found |
| `ZPIC_CODES` | list of codes, e.g. `em2d;q3d` | `em2d;em2ds;q3d` |
| `ZPIC_SIMD` | `AUTO`, `AVX2`, `AVX512`, `NEON`, `SVE`, `NONE` | `AUTO` (NEON on ARM64, AVX2 on x86_64) |
| `ZPIC_NATIVE` | `ON` / `OFF`, adds `-march=native` | `OFF` |
| `ZPIC_FFTW_THREADS` | `ON` / `OFF`, multi-threaded FFTW (em2ds) | `OFF` |
| `FFTW_ROOT` | FFTW installation prefix | |
| `ZPIC_CUDA_ARCH` | GPU architectures (`CMAKE_CUDA_ARCHITECTURES` syntax), e.g. `80`, `80;90`, `native` | `80` |
| `CUDAToolkit_ROOT` | CUDA toolkit prefix (for cuFFT), if not found from `nvcc` | |

The `ZPIC_SIMD`, `ZPIC_NATIVE` and `ZPIC_FFTW_THREADS` options apply to the
`openmp` backend, `ZPIC_CUDA_ARCH` to the `cuda` backend. em2ds is skipped (with a warning) if FFTW is not found. On macOS OpenMP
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

### Backends

`zpic.em2d`, `zpic.em2ds` and `zpic.q3d` are the code modules of the selected
backend, chosen the first time one of them is imported:

* `zpic.set_backend(name)`: `'openmp'`, `'cuda'` or `'auto'` (default: `cuda`
  if it was built and a GPU is visible, otherwise `openmp`). The
  `ZPIC_BACKEND` environment variable sets the same choice.
* `zpic.backend()`: the backend in use.
* `zpic.available()`: the codes built for each backend, e.g.
  `{'openmp': ('em2d', 'em2ds', 'q3d'), 'cuda': ()}`.

Once a code has been imported through `zpic.<code>`, the selection is fixed
and `set_backend()` with a different backend raises `RuntimeError`. The
backends can always be used explicitly, e.g. `from zpic.openmp import em2d`
or `from zpic.cuda import em2d`, also both in the same session; objects from
different backends cannot be mixed (doing so raises `TypeError`).

`zpic.cuda.device_count()`, `zpic.cuda.devices()` and `zpic.cuda.status()`
report the visible GPUs; they also work (reporting no devices) on machines
without a GPU or CUDA driver. CUDA errors, e.g. running a cuda code without a
GPU, raise `RuntimeError`. Some of them (e.g. an illegal memory access in a
kernel) leave the GPU unusable for the rest of the session: all later CUDA
calls fail too, and the Python session (Jupyter kernel) must be restarted.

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
make test                                # python3 -m pytest -q tests
python3 -m pytest tests --backend openmp # one backend only (also --backend cuda)
```

Requires `pytest`; the particle file tests also need the `zdf` package
(`make deps`), and are skipped without it.

The code tests (`test_em2d.py`, `test_em2ds.py`, `test_q3d.py`,
`test_particle_files.py`) run once per built backend; the cuda runs are skipped
when no GPU is visible. `test_cross_backend.py` runs the same short simulations
(thermal plasma, laser pulse, laser driven plasma with a moving window) on
both backends and compares them: the
initial particles must be identical (same injection order and Philox random
streams), and fields, charge, energies and particle distributions after the
run must agree to round-off, within tolerances calibrated as described in the
file. Without a GPU it only checks that two openmp runs agree within the same
tolerances (with more than one thread, openmp runs are only reproducible to
round-off).
