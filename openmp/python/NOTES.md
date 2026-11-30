# Developer notes

## Structure

* `CMakeLists.txt` builds one extension module per code (`ZPIC_CODES`):
  it includes `../<code>/<code>.cmake`, which creates the `zpic::<code>`
  static library from the original sources, and builds
  `src/<code>/bindings.cpp` into `zpic/<code>/_core`.
* Each module uses its own nanobind domain (`NB_DOMAIN zpic_<code>`): the
  codes share C++ types (e.g. `coord::cart`, `part::quantity`) that are
  bound separately in each module.
* `src/common/nb_common.hpp` holds the helpers shared by all bindings
  (NumPy arrays, output capture, boundary condition tuples) and the
  templated bindings of the classes that are the same in all codes
  (`udist`, `density`, laser pulse parameters).
* `src/<code>/bindings.cpp` binds the C++ classes with their C++ semantics
  (enums, tuples). `python/zpic/<code>/` adds the user facing layer: string
  arguments, `Simulation.run()`, `set_bc()`, energy history and plotting,
  using the code independent pieces in `python/zpic/_shared/`.
* `python/em2d` is a compatibility alias for `zpic.em2d`.
* The libraries are compiled with `ZPIC_FATAL_THROWS`, so that
  `util::fatal()` throws a `std::runtime_error` (translated to
  `RuntimeError`) instead of aborting, except inside OpenMP parallel regions.
* Output written by C++ to `std::cout` does not reach Jupyter notebooks, so
  `sys_info()`, `build_info()` and `energy_info()` capture it and return a
  string that the Python layer prints.
* `advance()` releases the GIL.

## C++ API used by the wrapper

The wrapper uses a few read-only accessors in the openmp codes:

* `emf`: `get_dt()`, `get_dx()`, `get_motion()` (em2d, q3d)
* `current` (and em2ds `charge`): `get_iter()`, `get_dt()`, `get_box()`, `get_motion()` (em2d, q3d)
* `species`: `get_dt()`, `get_box()`, `get_dx()`, `get_grid_ntiles()`,
  `get_tile_dims()`, `get_motion()` (em2d, q3d), and a public `dep_phasespace()`

If the codes are regenerated from `mpi/`, `tools/add_accessors.py` adds them
back (it skips accessors that already exist):

```shell
python3 tools/add_accessors.py ..
```

Adding them to the `mpi/` sources would make this unnecessary.

All codes share the same names for the values the wrapper reads directly:
`simulation::grid_ntiles` (number of tiles) and `species::total_np()`
(number of particles).
