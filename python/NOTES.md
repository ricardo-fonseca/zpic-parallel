# Developer notes

## Structure

* `CMakeLists.txt` builds one extension module per backend (`ZPIC_BACKENDS`,
  see `cmake/backends.cmake`) and code (`ZPIC_CODES`): for each pair it
  includes `../<backend>/<code>/<code>.cmake`, which creates the
  `zpic::<backend>::<code>` static library from the original sources, and
  builds `src/<code>/bindings.cpp` into `zpic/<backend>/<code>/_core`
  (`zpic_add_code_module()` in
  `cmake/zpic_module.cmake`). The `<code>.cmake` files must be included at
  directory scope, not from a function, since they and the files they
  include use `include_guard( GLOBAL )` and plain variables.
* The backend's `common.cmake` is included once per backend, at directory
  scope, before its codes: it provides the helpers used to check the codes'
  dependencies (e.g. `zpic_cuda_find_cufft()`), and the cuda one enables the
  CUDA language.
* cuFFT: `zpic_cuda_find_cufft()` uses `CUDA::cufft` from FindCUDAToolkit when
  available, otherwise (e.g. the NVIDIA pip wheels, which only ship
  `libcufft.so.<N>`) it locates the library next to `nvcc` and adds its
  directory to the runtime search path.
* All names defined by the `<backend>/*.cmake` files carry the backend
  (`zpic_openmp_em2d`, `zpic_openmp_target_defaults()`,
  `ZPIC_OPENMP_COMMON_*`, ...), so that both backends can be configured in
  the same CMake project.
* Each module uses its own nanobind domain (`NB_DOMAIN zpic_<backend>_<code>`):
  the codes and backends share C++ types (e.g. `coord::cart2d`,
  `part2d::quantity`) that are bound separately in each module, and objects of
  one module cannot be passed to another.
* `src/common/nb_common.hpp` holds the helpers shared by all bindings
  (NumPy arrays, output capture, boundary condition tuples) and the
  templated bindings of the classes that are the same in all codes
  (`udist`, `density`, laser pulse parameters). Bindings include it through
  `src/<backend>/nb_backend.hpp`, which provides the backend vector types
  and memory routines and the helpers that depend on where the grid data
  lives (`gather_component()`, `gather_scalar()`, ...).
* `src/<code>/bindings.cpp` binds the C++ classes with their C++ semantics
  (enums, tuples), and is shared by all backends: the codes have the same
  class APIs, and everything that depends on where the data lives is in
  `src/<backend>/nb_backend.hpp` (e.g. data written by the codes into a
  caller supplied buffer, particle gathers and phasespaces, goes through
  `fill_array1d()` / `fill_array2d()`, which pass a host (openmp) or device
  (cuda) pointer). For cuda it is compiled by nvcc, since the code headers
  hold CUDA kernels, through a `bindings.cu` generated in the build
  directory that includes it. Backend specific text (e.g. the module doc
  string) uses `ZPIC_BACKEND` from `build_info.h`.
* `src/cuda/runtime.cu` is `zpic.cuda._runtime`: device count and properties,
  used by the 'auto' backend selection. It never raises and links the CUDA
  runtime statically, so it works without a GPU, driver or CUDA toolkit.
* `python/codes/<code>/` adds the user facing layer: string arguments,
  `Simulation.run()`, `set_bc()`, energy history and plotting, using the
  code independent pieces in `python/zpic/_shared/`. It is backend
  independent and not part of the `zpic` package sources: CMake installs a
  copy next to each backend's extension, giving the packages
  `zpic.<backend>.<code>`. It must import shared code absolutely
  (`from zpic._shared import ...`).
* `python/zpic/` is the package itself: backend selection (`_backend.py`),
  the backend packages (`openmp/`, `cuda/`) and the `zpic.<code>` aliases
  (`em2d.py`, ...), which replace themselves in `sys.modules` by the code
  module of the selected backend.
* In an editable install (`make dev`) the per-code Python layer runs from
  the copy under `build/`: edits are picked up by the rebuild on import, but
  tracebacks point to the copy.
* The libraries are compiled with `ZPIC_FATAL_THROWS`, so that
  `util::fatal()` throws a `std::runtime_error` (translated to
  `RuntimeError`) instead of aborting, except inside OpenMP parallel regions.
  In the cuda codes the CUDA checks in `core/gpu.cuh` (`gpu::check_err()`,
  `gpu::abort()`, `gpu::device::check_launch()` / `check()`) throw
  `gpu::error` (a `std::runtime_error` holding the `cudaError_t`) instead of
  resetting the device and exiting; the device is not reset, since that would
  invalidate the memory held by live objects. Paths that run in destructors
  (freeing memory) use `gpu::check_err_noexcept()`, which reports the error
  on stderr and continues: an exception leaving a destructor would terminate
  the process.
* Output written by C++ to `std::cout` does not reach Jupyter notebooks, so
  `sys_info()`, `build_info()` and `energy_info()` capture it and return a
  string that the Python layer prints.
* Moving window coordinates: positions from `gather()`, particle files and
  all grid file axes (fields, current, charge, phasespaces) are in the lab
  frame (include the window motion). Phasespace ranges are relative to the
  moving window (`[0, box.x]`) in the C++ codes, so that a diagnostic set
  up once covers the window at any time; the Python layer takes lab frame
  ranges and converts them once (`_window_range()` in em2d and q3d).
* `advance()` releases the GIL.
* The extensions keep the location of external libraries (e.g. FFTW) in their
  RPATH (`CMAKE_INSTALL_RPATH_USE_LINK_PATH`).

## C++ API used by the wrapper

The wrapper uses a few read-only accessors in the codes:

* `emf`: `get_dt()`, `get_dx()`, `get_motion()` (em2d, q3d)
* `current` (and em2ds `charge`): `get_iter()`, `get_dt()`, `get_box()`, `get_motion()` (em2d, q3d)
* `species`: `get_dt()`, `get_box()`, `get_dx()`, `get_grid_ntiles()`,
  `get_tile_dims()`, `get_motion()` (em2d, q3d), and a public `dep_phasespace()`

All codes share the same names for the values the wrapper reads directly:
`simulation::grid_ntiles` (number of tiles) and `species::total_np()`
(number of particles).
