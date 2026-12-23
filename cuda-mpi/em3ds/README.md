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
- [x] Step 4: species, simulation class and driver
  - `em3ds::species`: node centered field interpolation, Boris /
    Euler-Rodrigues pushers, current deposited at the time centered
    position and charge at the new position (linear weights at the cell
    nodes, as in em2ds; no charge conserving deposit is needed since the
    longitudinal field comes from the charge density). Periodic boundaries
    only. Uses the em3d 3D particle classes (`part3d`, `common/part`), density
    profiles and velocity distributions
  - `em3ds::simulation` (`em3ds.hpp`): partition (1, 1, P) from the number of
    MPI processes, energy diagnostics (`get_energy()`, `energy_info()`). The
    particle energy is computed in the push, time centered at t^n (from
    u^- = u^(n-1/2) + q E^n dt / 2m), so the field energy must be computed
    from E^n, B^n: `advance( true )` computes the field energy before the
    particle advance, and `get_energy()` / `energy_info()` then report both
    energies at n = iter - 1 (they require the last iteration to be advanced
    with the energy flag). The field energy kernel adds up the values inside
    each block before the global atomics
  - `main.cu`: Weibel benchmark, same parameters as em3d
  - The move / deposit kernel accumulates current and charge in shared memory
    as 64 bit fixed point values (`species::deposit::fixed64`, default), in
    units of 2^-50 |q|, added with two native 32 bit atomics (low order word,
    then the high order word plus the carry). Contributions >= ~1.5e-8 |q|
    are summed exactly, and the result does not depend on the order of the
    atomic operations. Tiles with more than `species::deposit_fixed_max_np`
    particles are processed in several sets to avoid overflow. Float
    accumulation is available as an option (`species::deposit::fp32`, driver
    option `-m float`), but float shared memory atomics are compare-and-swap
    loops on sm_80, so it is slower (Weibel benchmark: 3.93 vs 4.83 GPart/s)
  - Particles are advanced with a single push / move / deposit kernel
    (`species::push_move()`), reading / writing the particle data only once
    (Weibel benchmark: 4.99 -> 5.26 GPart/s vs. separate push and move /
    deposit kernels). It keeps the E / B tiles and the current / charge
    accumulators in shared memory (74.5 kB per block for fixed64 and 8^3
    tiles), so it uses 512 thread blocks (`opt_fused_block`, 2 blocks / SM,
    64 registers). `species::move( current, charge )` (move / deposit only)
    is used by `advance( current, charge )`
  - This limits the tile size: on an A100 (163 kB of shared memory per block)
    16 x 8 x 8 tiles fit (126 kB), but 16 x 16 x 8 tiles only fit with float
    accumulation (156 kB, vs. 218 kB for fixed64), and 16^3 tiles do not fit.
    The code stops with an error message in the first iteration if the tiles
    are too large
  - The push / move / deposit kernel also tracks the particles leaving their
    tiles (`part3d::tile_exit`, `common/part/tile_exit3d.cuh`), so the
    following `tile_sort( ..., bnd_checked = true )` skips `bnd_check()`
    (which reads the cell index of all particles again)
- [x] Step 5: diagnostics
  - Species: particle data, charge density, 1D / 2D phasespaces (from em3d,
    without the moving window)
  - k-space output: `charge::quantity::frho`, `current::quantity::fj`,
    `emf::quantity::fe`, `fet`, `fb`, saved with `grid::fft::kspace_save()`
    (`common/grid/fft3d.cuh`). ky and kz are rotated so that the k axes are
    monotonic (from -floor(n/2) to floor((n-1)/2) modes); since k-space is
    split along ky, the rotated ky rows are exchanged between processes
    (`grid::fft::kspace_rotate()`)
  - `main.cu`: `-d ndump` diagnostic output for the Weibel test, and the
    energy diagnostic on the first and last iterations (energies at n = 0 and
    n = imax - 1)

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

## Setting the EM fields

`em3ds::field::electric` and `em3ds::field::magnetic` (`field.cuh`) add
arbitrary values to the E or B field, usually for setting the initial fields.
The field is defined by a functor taking the position and returning the 3 field
components, both in double precision, as in em3d. The functor and the calls must
be in a file compiled with `nvcc`:

```cpp
// Double Harris sheet
struct harris {
    double B0, L, w;
    __device__ double3 operator()( double3 x ) const {
        return { B0 * ( tanh( ( x.y - 0.25 * L ) / w ) - tanh( ( x.y - 0.75 * L ) / w ) - 1 ), 0, 0 };
    }
};

em3ds::field::magnetic( harris{ 0.5, 12.8, 0.4 } ).add( sim.emf );
em3ds::field::magnetic( em3ds::field::uniform{ 0, 0, 0.1 } ).add( sim.emf );
```

- All field components are defined at the cell nodes, and the functor is
  evaluated once per cell. E and B are defined at the same time.
- The field must be periodic.
- Only the transverse and the uniform parts of the field are added. The
  longitudinal part of E is always calculated from the charge density, so an
  electrostatic field cannot be set this way. For B this ensures that div B = 0,
  so `em3d::field::vector_potential` has no equivalent here.
- Modes at the Nyquist wave number are also removed, since the solver cannot
  advance them properly.
- A warning is printed if more than 0.1% (rms) of the field is removed.
- All values must be finite, the code stops with an error message otherwise.

## Initialization

`simulation::init()` must be called once, after setting all the parameters and
adding all species, and before the first `advance()`, as in em3d:

```cpp
em3ds::simulation sim( ntiles, tile_dims, box, dt );
// ... filters, species, lasers
sim.init();
while ( sim.get_t() < tmax ) sim.advance();
```

It initializes the species, in the order they were added, creating their
particles. `add_species()` only registers the species, so its parameters can
still be changed until `init()`. The code stops with an error if `advance()` or
any method that uses the particles (`global_np()`, `save_charge()`, etc.) is
called before `init()`. It also stops if a species is added after `init()`, or
if any density (`set_density()`) or momentum distribution (`set_udist()`) is
changed after it.

## Running simulations / benchmarks

`main.cu` is the simulation driver (`make` builds `zpic`), with the em3ds
`simulation` class in `em3ds.hpp`. The parallel partition is always
(1, 1, P), with P the number of MPI processes, so the number of z tiles must
be divisible by P:

```bash
make
./zpic -t weibel                    # 1 process
./mpgrun 4 ./zpic -t weibel         # 4 processes sharing 1 GPU
./zpic -t weibel -g 16,16,32 -n 200 # 128 x 128 x 256 cells, 200 iterations
./zpic -t weibel -d 50              # with diagnostics every 50 iterations
```

The Weibel benchmark uses the em3d parameters: 128^3 cells (16^3 tiles of
8^3 cells), 2^3 particles per cell per species, 500 iterations.

## Building and running the tests

Requires cuFFTMp and NVSHMEM (`-lcufftMp -lnvshmem_host -lnvshmem_device`).

```bash
make test
./mpgrun 4 ./zpic_test
./test_errors             # calls that must stop the code with an error
```

`mpgrun` runs several processes on a single GPU using MPS (see the script for
options). The test configurations used depend on the number of processes, with
`P = 1, 2, 3, 4, 5, 6, 12` all covering at least one configuration.

If NVSHMEM reports that the symmetric heap is too small, increase
`NVSHMEM_SYMMETRIC_SIZE` (e.g. `export NVSHMEM_SYMMETRIC_SIZE=2G`).

`test_relmax()` tests the boosted relativistic Maxwellian (Maxwell-Juttner)
momentum distributions `udist::relmax` (uniform temperature and boost) and
`udist::relmax_custom` (spatially resolved, using a functor). These are the same
as in em3d, and the algorithm is described in `../em3d/udist/relmax.ipynb`. The
hash printed by the test must be the same as in the em3d test.

`test_field()` adds E and B fields defined by functors to existing fields
(`field::electric`, `field::magnetic`), and compares the real space (guard cells
included) and k-space fields with analytic values, right after adding them and
after advancing the fields. It also checks that the longitudinal part and the
modes at the Nyquist wave number are removed, with the correct warnings, and
that current sheets and uniform fields are kept.

`test_save()` writes charge, current, field (real and k-space) and species
diagnostic files; check them with (requires numpy):

```bash
./mpgrun 4 ./zpic_test && ./check_save.py
```

## Running on a single node without `mpgrun`

When running directly (e.g. `./zpic` or `mpirun -np 1 ./zpic`) NVSHMEM tries
to initialize the InfiniBand transport and NCCL, which prints
`ibrc.cpp ... Device enumeration failed` and adds ~1.5 s to startup and
shutdown. On a single node these can be disabled (this is what `mpgrun`
does):

```bash
export NVSHMEM_REMOTE_TRANSPORT=none
export NVSHMEM_DISABLE_NCCL=1
```
