# em3ds - 3D spectral (PSATD) PIC code, multi-GPU (CUDA + MPI)

3D version of `cuda-mpi/em2ds`, under development. Field solver in k-space
(PSATD), periodic boundaries only, with distributed 3D FFTs using cuFFTMp.

## Status

- [x] Step 1: FFT layer
  - `grid::flat3d`, `grid::flat3d_xyz` (contiguous 3D grids, e.g. k-space data)
  - `grid::fft::r2c_plan3d`, `grid::fft::c2r_plan3d` (`common/grid/fft3d.cuh`),
    scalar and vec3 transforms of `tiled3d` / `tiled3d_vec3` grids
  - `mpi::cart3d( src, mpi::cart3d::swap_yz_t{} )`, k-space partition
  - Shared cuFFTMp / NVSHMEM setup moved from `fft2d.cuh` to `common/grid/fft.cuh`
- [x] Step 2: charge and current
  - `em3ds::charge` (`rho`, `frho`, neutralizing background) and
    `em3ds::current` (`J`, `fJ`): periodic guard cell accumulation, FFT and
    k-space filtering (`rho` / `J` are kept unfiltered)
  - `em3ds::filter::lowpass` (`filter.cuh`): sharp spectral cutoff along kx,
    |ky| and |kz|, default 0.5 of the Nyquist mode in each direction
  - Only periodic boundaries; the parallel partition must be periodic along
    all directions
  - Charge / current deposition is part of the species class (step 4)
- [x] Step 3: fields and lasers
  - `em3ds::emf`: 3D PSATD solver (field state `fEt`, `fB` in k-space),
    longitudinal E from the charge density (`fE`), field energy (collective)
    and real space field output
  - `em3ds::laser::plane_wave`, `em3ds::laser::gaussian` (3D beam, W0/W
    amplitude and full Gouy phase), added in k-space with the lowpass filter
  - The PSATD kernels assume `fEt` and `fB` are purely transverse; the
    laser `lon_x()` makes the laser fields divergence free on all modes,
    including the kx = 0 plane
  - The k = 0 (uniform) current mode is ignored, as in em2ds
- [ ] Step 4: species, simulation class and driver (Weibel benchmark)
- [ ] Step 5: diagnostics, k-space data output (`frho`, `fJ`, `fE`, `fEt`, `fB`)

## Data distribution

The FFTs use the cuFFTMp built-in slab distributions
(`CUFFT_XT_FORMAT_INPLACE` / `CUFFT_XT_FORMAT_INPLACE_SHUFFLED`):

- Real space is split along z, parallel partition `(1, 1, P)`.
- k-space is split along ky, with local data stored as `[kz][ky_local][kx]`
  (kx fastest), with `kx = 0 ... nx/2` and ky, kz in standard FFT order. The
  k-space partition is `(1, P, 1)`, built from the real space one with
  `swap_yz_t`.
- In both cases the first `n % P` processes get one extra slab.

For tiled grids the z slabs only match the cuFFTMp distribution if the number
of z tiles is divisible by the number of processes (tiles must be at least as
large as the guard cells, so tiles with z size 1 are not an option). The global
`ny` and `nz` must also be at least `P`. The FFT plans check this and abort with
an error message otherwise.

The `[kz][ky_local][kx]` layout is checked by `test_fft_modes()` in `test.cu`
against analytic values; if it fails it prints where the peak of each test
mode was found.

## Building and running the tests

Requires cuFFTMp and NVSHMEM (`-lcufftMp -lnvshmem_host -lnvshmem_device`).

```bash
make test
./mpgrun 4 ./zpic_test
```

`mpgrun` runs several processes on a single GPU using MPS (see the script for
options). The test configurations used depend on the number of processes, with
`P = 1, 2, 3, 4, 5, 6, 12` all covering at least one configuration.

If NVSHMEM reports that the symmetric heap is too small, increase
`NVSHMEM_SYMMETRIC_SIZE` (e.g. `export NVSHMEM_SYMMETRIC_SIZE=2G`).
