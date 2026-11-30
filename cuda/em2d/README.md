# ZPIC CUDA

This version implements a CUDA optimized version of the ZPIC algorithm for a single NVIDIA GPU. If you need to run on multiple GPUs, you should use the [CUDA-MPI](../../cuda-mpi/em2d) version instead.

## CUDA

The code uses the same type of micro-spatial domain decomposition (tiling) used in all the other versions of the code, assigning 1 CUDA thread block per tile. Particles are stored per tile, and are sorted over tiles at every time step.

Inside each thread block, the routines make use of the GPU fast (shared) memory, namely:

+ The field solver loads the E and B tiles (including guard cells) into shared memory before advancing the fields.
+ The particle push loads the E and B tiles (including guard cells) into shared memory before interpolating the fields.
+ Current and charge are first deposited on a shared memory tile buffer, which is then added to the global grid.

Random numbers (used for setting particle velocity distributions and for cathode injection) are generated using a counter based PRNG (Philox4x32-10), so results do not depend on thread scheduling. The random number streams are the same as the ones used by the CPU (OpenMP and MPI) versions.

### Compiling

Compiling the code requires the NVIDIA CUDA toolkit with C++20 support (CUDA 12 or later). The supplied `Makefile` uses `nvcc` for all source files, and also compiles the shared code from the [common](../common) and [zdf](../../zdf) folders.

By default, code is generated for compute capability 8.0 (e.g. NVIDIA A100) GPUs. To use a different GPU, change the `-arch=sm_80` options in the `Makefile` to the appropriate value. The thread block sizes used by the main kernels (`opt_*` constants in the source files) were tuned experimentally using an NVIDIA A100 80GB PCIe board, and may need to be adjusted for other GPUs.

### Running

The `zpic` executable runs the tests selected in the `main()` function of `main.cu`. Simulation output is saved in ZDF format in the current directory, and can be visualized using the [visxd](../../visxd) Python module, see the `Debug.ipynb` and `Weibel.ipynb` notebooks for examples.