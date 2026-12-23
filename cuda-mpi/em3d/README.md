# em3d - 3D finite difference (Yee) PIC code, multi-GPU (CUDA + MPI)

3D version of `cuda-mpi/em2d`, under development.

## Status

- [x] Step 1: 3D parallel partition (`mpi::cart3d`) and tiled grids
      (`grid::tiled3d`, `grid::tiled3d_vec3`), with tests
- [x] Step 2: particles (`part3d`), tile sort and particle exchange
  - [x] 2a: edge tiles (27 directions), `bnd_check()`, tile counts and
        `update_tile_info()` (device-wide scan)
  - [x] 2b: tile sort, local only (`copy_out` / `copy_in` and `copy_sorted`)
  - [x] 2c: particle exchange with up to 26 neighbors
  - [x] 2d: generic version in `common/part` (`particles3d_impl.cuh`)
- [x] Step 3: fields (3D Yee), boundaries, filters, plane wave laser
  - [x] 3a: 3D Yee solver (`em3d::emf`), periodic boundaries only
  - [x] 3b: PEC / PMC / open (`none`) boundaries on all 6 faces
  - [x] `emf::update_gc()` (guard cells after direct field changes)
  - [x] 3c: digital filters (`em3d::filter`, binomial / compensated, along
        any combination of x, y, z)
  - [x] 3d: plane wave laser (`em3d::laser::plane_wave`)
- [x] Step 4: species (push, current deposition), current, charge
  - [x] 4a: charge conserving current deposition (`em3d::dep` in `species.cu`)
  - [x] 4b: current class (guard cells, walls, filter), `emf::advance( current )`
  - [x] 4c: species (push, move / deposit, boundaries), density profiles and
    momentum distributions
- [x] Step 5: moving window, focused Gaussian laser, cathode
  - [x] Gaussian laser (`em3d::laser::gaussian`)
  - [x] Moving window along x (`axis_type::moving_window`)
  - [x] Cathode (`em3d::cathode`)
- [x] Step 6: diagnostics (species charge density, particle data, 1D / 2D
  phasespaces)

## Writing a simulation

A simulation is defined in a single C++ file, with its own `main()`, that can be
in any folder. Use the `zpicc` script (in `cuda-mpi/`) to build it:

```bash
cd cuda-mpi/examples/em3d
../../zpicc em3d lwfa.cpp       # builds ./lwfa, use -o to choose another name
./lwfa -h                       # list the parameters
./lwfa a0=3 tmax=40
mpirun -np 4 ./lwfa -p 1,2,2    # parallel partition, optional
```

See `examples/em3d/lwfa.cpp` for a complete simulation. The file must include
`em3d.hpp` and `zpic.hpp`, and also `laser.hpp` or `cathode.hpp` if they are
used. Parameters are added with `zpic::param.add( name, default, description )`
before calling `zpic::init( argc, argv )`, and read with
`zpic::param.get( name )` after it. The type of the default value sets the type
of the parameter, so use e.g. `2.0` for real parameters.

`zpicc` accepts `.cpp` and `.cu` files, both are compiled with nvcc. It builds
the code when required, using the options in the em3d `Makefile`. The
`cuda-mpi/runs/` folder is ignored by git, and can be used for your own
simulations.

On a workstation, `zpicrun` builds the simulation, if it (or the code) was
changed, and runs it in a single step:

```bash
../../zpicrun em3d lwfa a0=3
../../zpicrun em3d lwfa -n 2 a0=3    # 2 MPI processes
```

On systems with a job queue build the program with `zpicc`, and launch it from
the job script.

## Running simulations / benchmarks

`main.cu` is the simulation driver (`make` builds `zpic`), with the em3d
`simulation` class in `em3d.hpp`. The test is selected on the command line:

```bash
make
./zpic -h                                   # options
./zpic -t weibel                            # 1 GPU, 128^3 cells
mpirun -np 8 ./zpic -t weibel -p 2,2,2      # 8 GPUs, 2x2x2 partition
./zpic -t weibel -g 8,8,8 -n 100            # 64^3 cells, 100 iterations
./zpic -t lwfa                              # LWFA, moving window
./zpic -t lwfa -g 16,8,8 -n 400 -d 0        # smaller box, no diagnostics
./zpic -t gc                                # guard cell update benchmark
./benchmark -t weibel                       # 1 warm up + average of 10 runs
LAUNCH="mpirun -np 8" ./benchmark -p 2,2,2  # same, with MPI
```

`-p` sets the parallel partition (must match the number of processes), `-g`
the global number of tiles and `-n` the number of iterations (the defaults
depend on the test). `-d` sets the diagnostic output interval (`lwfa`, 0
disables diagnostics). `-c` prints the average number of trajectory segments
per particle push (1 + number of cell crossings). `-m` sets the current
accumulation in the move / deposit kernel (`fixed64`, default, or `float`, see
below). `-w` sets how E and B are shifted when the window moves (`lwfa`, `yee`,
default, or `shift`, see "Moving window").

Current deposition (`em3d::dep::dep_current()` in `species.cu`): the
trajectory is split at the cell crossing times, in increasing order, and
each segment is deposited as soon as it is found. Several alternatives were
benchmarked on the Weibel test (24^3 tiles, 1 A100, `move_deposit` time per
call): the time ordered split with the segment loop fully unrolled (4.85 ms)
was faster than a direct port of the OSIRIS `vsplit3D` switch based split
(4.93 ms) and than the same time ordered split without unrolling (6.02 ms);
splitting into a segment buffer first, or testing for no crossings first,
did not help.

Particles are advanced with a single push / move / deposit kernel
(`species::push_move()`, used by `advance( emf, current )` and
`cathode::advance( emf, current )`), reading / writing the particle data only
once. It keeps the E / B tiles and the current
accumulator in shared memory (63.9 kB per block for fixed64 and 8^3 tiles),
so only 2 blocks fit in an SM; it uses 384 thread blocks (`opt_fused_block`,
~80 registers, no register spills), slightly faster than 512 thread blocks
(64 registers, with spills). Weibel benchmark (24^3 tiles, 1 A100): 5.97
GPart/s, vs. 5.66 GPart/s with separate push and move / deposit kernels
(6.02 vs 3.91 + 2.62 ms). The pusher (`dispatch_pusher()`) and the accumulator type
(`acc::dispatch()`) are compile time template parameters of the kernel.
`species::move( current )` (move / deposit only) is kept for
`advance( current )`.

The fused kernel also tracks the particles leaving their tiles
(`part3d::tile_exit`, `common/part/tile_exit3d.cuh`, as in em3ds), so the
following `tile_sort()` skips `bnd_check()`. This is not possible with
reflecting boundaries (`process_bc()` changes the cells of the reflected
particles after the kernel), so species with any reflecting boundary use the
regular sort (`species::track_exit()`); `push_move()` returns whether the
particles were tracked, and the moving window and cathode sorts use the same
flag.

Energy diagnostic: the particle energy is computed in the push, time centered
at t^n (from u^- = u^(n-1/2) + q E^n dt / 2m), so the field energy must be
computed from E^n, B^n, i.e. before the field advance. `simulation::advance(
true )` computes the field energy before the particle advance; `simulation::get_energy()` / `energy_info()` then report
both energies at n = iter - 1 (they require the last iteration to be advanced
with the energy flag). The field energy kernel (`emf::get_energy()`) adds up
the values inside each block before the global atomics.

The move / deposit kernel accumulates the current in shared memory as 64 bit
fixed point values (`species::deposit::fixed64`, default), in units of
2^-50 |q|, added with two native 32 bit atomics (low order word, then the high
order word plus the carry), using the accumulators shared with em3ds
(`common/part/deposit_acc.cuh`). Contributions >= ~1.5e-8 |q| are summed
exactly, and the result does not depend on the order of the atomic
operations. A particle adds less than |q| to any node / component (the
segment currents are q Δx_i / Δt times time averaged weights <= 1, and the
segment displacements add up to the particle displacement), so tiles with
more than `species::deposit_fixed_max_np` (8160) particles are processed in
several sets to avoid overflow. Float accumulation is available as an option
(`species::deposit::fp32`, driver option `-m float`). Weibel benchmark (24^3
tiles, 1 A100): 5.22 GPart/s with the previous (float only) kernel, 5.66
GPart/s with fixed64 (`move_deposit` 4.86 -> 3.91 ms) and 5.12 GPart/s with
float accumulation, using 256 thread blocks limited to 64 registers
(`opt_move_sm_blocks` = 4, small register spills).

- `weibel`: 3D version of the em2d Weibel instability test, counter-streaming
  electron / positron beams (u_fl = ±0.6 along z, u_th = 0.1, `thermal_corr`),
  Euler-Rodrigues pusher, periodic boundaries. 8^3 tiles, cells of 0.1 on
  each side, 2^3 particles per cell per species (16^3 tiles: 128^3 cells,
  2^24 particles per species). Uses dt = 0.05, since the 2D value (0.07) is
  above the 3D Courant limit (0.1 / sqrt(3) ~ 0.0577). Prints the energies
  at the first and last iterations (energy diagnostic, see below) and the
  performance (particle pushes per second).
- `lwfa`: 3D version of the em2d laser wakefield test, using a moving window.
  Gaussian laser (a0 = 2, omega0 = 10, W0 = 4, fwhm = 2, z polarization)
  focused at the right edge of the box, entering a cold electron plasma
  (n = 1, step profile starting at the right edge of the initial window).
  Open x boundaries (moving window), periodic y and z. 16 x 8 x 8 tiles,
  0.04 x 0.2 x 0.2 cells, 2^3 particles per cell; with the default 32 x 16
  x 16 tiles the box is 20.48 x 25.6 x 25.6 (512 x 128 x 128 cells, 2^26
  particles when the plasma fills the window). Runs until t = 3 box.x by
  default, saving Ex, Ez, Jx, the electron charge density and the electron
  x-ux phasespace every 200 iterations. The 2D test uses a 30.72 x 25.6 box
  with 0.02 x 0.1 cells; the 3D values were chosen to fit a single GPU.

- `gc`: guard cell update benchmark. Times `copy_to_gc()` and `add_from_gc()`
  on a float3 tiled grid with the field / current layout of the Weibel test
  (8^3 tiles, 1 lower / 2 upper guard cells, periodic), 24^3 tiles and 1000
  iterations by default. Use a profiler for the time of each kernel, e.g.
  `nsys profile --stats=true ./zpic -t gc`.

### Diagnostics

Fields and current: `emf::save( quantity, fcomp )` and
`current::save( fcomp )`. Species (ports of the em2d diagnostics):

- `save_charge()`: charge density (`CHARGE/<name>/`)
- `save()`: particle positions and generalized velocities, and the individual
  particle charges for `species_q` (`PARTICLES/<name>/`)
- `save_phasespace( q, range, size )` / `save_phasespace( q0, range0, size0,
  q1, range1, size1 )`: 1D / 2D phasespace densities of x, y, z, ux, uy, uz
  (`PHASESPACE/<name>/`); for 2D phasespaces q1 must be indexed higher than
  q0.

All x axes (and particle x positions) are in the lab frame, i.e. they include
the moving window motion; phasespace spatial ranges are given relative to the
window ([0, box]).

### Individual particle charges and custom density profiles

There are two species types, that only differ in the particle data:

- `em3d::species`: all particles have the same charge
- `em3d::species_q`: each particle has its own charge, q_i = q f with f in
  [0,1], q being the reference particle charge (n0 / number of particles per
  cell, with the sign of `m_q`)

Both can be used in the same simulation. With `species_q` the current and
charge deposits, the phasespaces and the particle energy are weighted by
q_i / q.

`species_q` allows arbitrary density profiles, n(x) = n0 f(x), using
`density::custom`. The profile is a functor taking the particle position in
simulation units:

```cpp
struct ramp {
    float x0, len;
    __device__ float operator()( float3 x ) const {
        float const s = ( x.x - x0 ) / len;
        return ( s < 0 ) ? 0 : (( s < 1 ) ? s : 1 );
    }
};

em3d::species_q electrons( "electrons", -1.0f, make_uint3( 2, 2, 2 ) );
electrons.set_density( em3d::density::custom( 1.0f, ramp{ 10, 20 } ) );
sim.add_species( electrons );
```

- Particles are injected at the same positions as for the `uniform` profile,
  and no particles are injected where f is below a threshold (third parameter,
  a fraction of n0, default 1e-3).
- f must be in [0,1]: this is checked after each injection, and the code stops
  if any value is outside this range.
- With a moving window the position includes the window motion.
- The code also stops if `density::custom` is used with `em3d::species`. The
  other density profiles work with both types.

### Setting the EM fields

`em3d::field::electric` and `em3d::field::magnetic` (`field.cuh`) add arbitrary
values to the E or B field, usually for setting the initial fields. The values
are defined by a functor taking the position and returning the 3 field
components, both in double precision and in simulation units:

```cpp
struct harris {
    double B0, y0, L;
    __device__ double3 operator()( double3 x ) const {
        return { B0 * tanh( ( x.y - y0 ) / L ), 0, 0 };
    }
};

em3d::field::magnetic( harris{ 0.5, 12.8, 1.0 } ).add( sim.emf );
em3d::field::electric( em3d::field::uniform{ 0, 0, 0.1 } ).add( sim.emf );
```

- Each component is evaluated at its own position in the Yee cell. E and B are
  defined at the same time.
- The functor is evaluated inside the simulation box, and in the guard cells of
  open boundaries (so a uniform field does not change at an open boundary). The
  code stops if any value is not finite.
- The boundary conditions must be set before adding the fields.
- The values are not modified: div E must match the charge density, and with
  `field::magnetic` div B is only 0 to second order in the cell size, unless each
  B component does not depend on the position along its own direction (see
  below). The solver preserves any difference. The fields must also satisfy the
  boundary conditions.
- With a moving window the position includes the window motion, and the field is
  only added to the cells inside the window at the time of the call, not to the
  ones that enter it later.

`em3d::field::vector_potential` sets B from its vector potential, returned by the
functor. B = ∇ × A is calculated with the finite differences of the Yee grid, so
the discrete div B is 0 (to single precision round off). With periodic
boundaries only B needs to be periodic, not A:

```cpp
struct flux_rope {
    double A0, y0, z0, w;
    __device__ double3 operator()( double3 x ) const {
        double const r2 = ( x.y - y0 ) * ( x.y - y0 ) + ( x.z - z0 ) * ( x.z - z0 );
        return { A0 * exp( - r2 / ( w * w ) ), 0, 0 };
    }
};

em3d::field::vector_potential( flux_rope{ 1.0, 12.8, 12.8, 2.0 } ).add( sim.emf );
```

### Initialization

`simulation::init()` must be called once, after setting all the parameters and
adding all species, and before the first `advance()`:

```cpp
em3d::simulation sim( ntiles, tile_dims, box, dt, partition );
// ... boundary conditions, current filter, species, lasers
sim.init();
while ( sim.get_t() < tmax ) sim.advance();
```

It checks the boundary conditions (`validate_bc()`) and then initializes the
species, in the order they were added, creating their particles.
`add_species()` only registers the species, so its parameters can still be
changed until `init()`. The code stops with an error if `advance()` or any
method that uses the particles (`global_np()`, `save_charge()`, etc.) is called
before `init()`. It also stops if a species is added after `init()`, or if any
boundary condition (`set_bc()`), density (`set_density()`) or momentum
distribution (`set_udist()`) is changed after it.

### Moving window

The window moves along x at the speed of light. It is chosen when creating the
simulation, using the axis types (the default is periodic along all axes):

```cpp
em3d::simulation sim( ntiles, tile_dims, box, dt, partition,
    { .x = axis_type::moving_window, .y = axis_type::periodic, .z = axis_type::periodic } );
```

The x boundaries are then `emf::bc::none`, `current::bc::none` and
`species::bc::open`, and cannot be changed. The simulation is advanced with
`simulation::advance()`, as without a moving window. The window moves 1 cell
when t > dx (n_move + 1), checked independently (with the same result) by each
object:

- `species::advance( emf, current )` checks at (iter+1) dt, before its
  iteration counter is incremented. On a move the particles are shifted 1
  cell left after the push (the current is deposited with the unshifted
  indices), and the upper x edge ranks inject the new rightmost cell layer
  (`np_inject()`, `tile_sort()` with room for the new particles, `inject()`).
  Density profiles are injected using the window position.
- `emf::advance( current )` shifts E and B 1 cell left, by default in the Yee
  kernel, which writes the new values already shifted. With `emf::yee_shift`
  set to `false` (`-w shift`) this is done separately, after the field
  advance (`x_shift_left(1)`); the results are identical. Both need 3 upper
  guard cells along x (instead of 2).
- `current::advance()` only updates the window position (the current is
  zeroed every iteration).

The x axis of the field and current diagnostics is offset by the window
motion.

Particles must be initially at rest, or a cold beam moving forward (`udist::none`,
or `udist::cold` with ufl.x > 0): `species::initialize()` stops the code if a
species with a temperature, or with a backward or transverse fluid velocity, is
used with a moving window. The particles injected by the window are always at
rest, and setting their momentum would not be enough, since the plasma flowing in
through the upper x edge between window moves would also be required to get the
correct density. For the same reason the density of a beam must be 0 ahead of the
window (this is not checked).

### Cathode

`em3d::cathode` (`cathode.hpp` / `cathode.cu`) is a port of the em2d cathode:
a species continuously injected from the lower or upper x wall, with fluid
generalized velocity `ufl` into the box and an optional temperature `uth`,
for `start` <= t < `end` (`start` < 0 preloads the region the flow would have
filled by t = 0). The cathode is a uniform stream of particles (`ppc.x` per
cell) moving behind the wall; the number of particles that have crossed the
wall is computed on the host from the iteration number, and each stream
particle is replicated on the `ppc.y` x `ppc.z` lattice of every cell next to
the wall. The current of the segment each new particle travels inside the
box (from the wall to its injection position, along x) is deposited
(`inj_current`, default true), so that the continuity equation also holds for
injected particles. The injection wall must use an open species boundary,
with emf / current `none` (open) or `pec` / `pec_absorbing` (conducting
cathode). Cathodes cannot be used with a moving window.

## Building and running the tests

The unit tests are in `test.cu` (`make test` builds `zpic_test`):

```bash
make test
./mpgrun 8 ./zpic_test    # 8 processes sharing one GPU
./test_errors             # calls that must stop the code with an error
python3 check_save.py     # checks the files written by test_save()
```

The tests in `test.cu` run on every 3D partition of the number of processes
(e.g. with 8 processes: 8x1x1, 2x2x2, 1x4x2, ...), for all combinations of
periodic boundaries and several tile / guard cell layouts.

`test_cart3d()` checks the parallel partition: rank coordinates, the 26
neighbors, edges, and how the grid is split between ranks.

`test_part_counts()` fills a particle buffer with deterministic test data
(particles leaving their tile in all 27 directions) and checks the first
stage of the tile sort (`bnd_check()`, `particle_sort::exchange_np()` and
`update_tile_info()`) against a host calculation done on the global tile
grid, also with non-periodic particle boundaries on a periodic partition.

`test_tile_sort()` runs several tile sorts, moving all particles to a new
cell before each one, alternating between the two sort paths (`copy_out()` /
`copy_in()`, and `copy_sorted()` when the buffer must grow), and checks every
local and edge tile against a host model of all particles. Particles
leaving a node must arrive, with all their data, at the correct tile of the
destination node (up to 26 neighbors), and the global number of particles is
checked after every sort.

The 3D particle code is the generic version in `common/part`
(`particles3d_common.hpp` / `particles3d_impl.cuh`, with the shared helpers
`part_tiles3d.cuh`, `comms3d.hpp`, `message3d.hpp` and `sort3d.hpp`). em3d
defines its particle quantities (`x`, `u`; the cell index `ix` is always
present) in `part3d/particles.hpp`.

`test_yee()` initializes an exact plane wave eigenmode of the 3D Yee scheme
(using the numerical dispersion relation and the staggered field positions)
on a periodic box, advances it 20 iterations and compares all E and B values
with the analytic solution (only floating point round-off is expected), checks
the field energy, and checks that the final fields are bit-identical for all
partitions and tile sizes. The fields of the first configuration are saved to
`EMF/Ez-000020.zdf` and `EMF/By-000020.zdf`.

`test_yee_bc()` does the same with exact standing wave (cavity) modes for
PEC, PMC, mixed PEC / PMC, periodic and open boundaries on all faces, and
also checks the guard cells (which must hold the image values outside the
walls). The initial fields are set inside the tiles only (plus the free
values on upper PMC wall nodes), all other guard cells start with an invalid
value and are set by `emf::update_gc()`. For open boundaries only the cells that the boundary
cannot have reached are compared.

`test_filter()` sets the fields to an exact cavity mode and applies binomial
and compensated filters along every combination of directions (single
direction passes use `kernel3_x / y / z()`, 2 and 3 direction passes the
separable `kernel3_xy / xz / yz / xyz()`, with a single kernel launch and
guard cell update), with periodic, PEC, PMC, mixed and open boundaries. The
filters are applied with the upper guard cell extension and, with conducting
walls, `emf::update_gc()` after every pass; all values, guard cells included,
are compared with the mode times the exact transfer function, and the
results must be bit-identical for all partitions and tile sizes.
`test_tiled3d()` also checks the separable kernels against 1D passes (exact
integer arithmetic, asymmetric kernel).

`test_filter_x()` compares the current filter along x (a single fused kernel,
or one kernel per pass when this is not possible) with applying one pass at a
time and updating all guard cells after each one: the results must be
identical, guard cells included.

`test_laser()` adds a plane wave laser (propagating along x) and compares all
E and B values, guard cells included, with a host model in double precision
(a plane wave uniform in y and z reduces the 3D Yee scheme to the 1D scheme),
right after `laser::pulse::add()` and after advancing the fields. It covers
periodic boundaries (the pulse wraps around), PEC / PMC walls along y and z
(with a compatible polarization), PEC / PMC walls along x (the pulse
overlaps the upper wall when added and reflects from it) and open x
boundaries, filter levels 0 to 2, and must give bit-identical results for
all partitions and tile sizes.

`test_current()` deposits the current of random particles (many crossing the
domain boundaries) on the tiled grid, with periodic, PEC, PMC,
`pec_absorbing` and open boundaries, and checks after `current::advance()`:
the discrete continuity equation on every node (real plus image charges, with
the final positions reflected / removed / wrapped), the image currents in the
guard cells beyond the walls, Gauss's law (div E = Δρ) after one
`emf::advance( current )` from zero fields, and the filtered current against
a host model of the filter passes with image refresh. The current is
deposited with fixed point accumulation; a final float accumulation deposit
must give the same current up to roundoff.

`test_inject()` injects all density profiles (uniform, step / slab along x,
y and z, sphere) in the full box, in a partial range and in a single cell
layer (as a moving window would), and compares the number of particles per
tile (`np_inject()`) and every particle (cell, position, order inside the
tile) with a host model. It also checks the momentum distributions (`cold`,
`thermal` moments, `thermal_corr` cell fluid velocity) and that the initial
particle data does not depend on the partition (the thermal distributions use
the global tile id in the Philox counter). Positions and `thermal` momenta
must be bit-identical; the hash is printed so it can also be compared between
runs with different numbers of processes. `thermal_corr` momenta are compared
with a tolerance, since the cell averages are accumulated with shared memory
atomics (summation order is not deterministic on the GPU).

`test_relmax()` tests the boosted relativistic Maxwellian (Maxwell-Juttner)
momentum distributions `udist::relmax` (uniform temperature and boost) and
`udist::relmax_custom` (spatially resolved, using a functor). The algorithm is
described in `udist/relmax.ipynb`, and the test compares momenta with values
from the notebook, and the distributions with the exact ones. `relmax_custom`
is compared, particle by particle, with the sampler evaluated on the host at
the particle position. The momenta must be bit-identical for all partitions.

`test_push()` sets E and B, on all cells including the guard cells, to linear
functions of the position of each Yee component (reproduced exactly by the
linear interpolation), randomizes the particle positions by free streaming a
thermal distribution, and compares the momenta after one `push_move()` (Boris and
Euler-Rodrigues pushers, E only, B only, E and B) with a double precision host
pusher using the analytic fields at the particle positions. The time centered
kinetic energy is also checked.

`test_species()` advances a 2 species (electrons / ions) thermal plasma, with
both species injected at the same positions (zero initial charge density and
fields), for periodic, PEC / PMC (reflecting particles) and open boundaries,
and checks: Gauss's law (div E = ρ, with image charges on the wall nodes;
nodes near open boundaries are skipped), the device charge deposit
(`deposit_charge()`) against a host deposit, that all particles are inside the
box, and the number of particles. It also runs the same check with a moving
window (open x boundaries; small temperature and a negative x drift, so that
the particles injected in the rightmost cell, neutral electron / ion pairs,
cannot leave through the upper x edge before the next move): Gauss's law must
hold everywhere except the open edge margins, which checks that the field
shift, the particle shift and the current deposit are in sync, and all
objects must have moved the window the same (host computed) number of times.
Besides the default fixed point current accumulation, some configurations use
float accumulation or fixed point accumulation in sets of 7 particles
(`species::deposit_max_np`). After every iteration all particles must also be
inside their tile (the tile sort uses the particles leaving their tiles
tracked by the advance kernel, except with reflecting boundaries).

The individual particle charges have 3 tests. `test_species_q()` runs the
`test_species()` checks with `species_q` and a non uniform `density::custom`
profile. `test_species_q_equiv()` checks that `species_q` with a uniform
density gives the same results as `species`. `test_species_q_inject()` compares
the injected particles and their charges with a host model, also with a moving
window, and checks the charge deposit and the particle energy.

`test_mov_window_emf()` launches a Gaussian laser in a moving window box and
in a static box extending past the final window position (open x
boundaries, y PEC, z periodic), and compares all field values at several
times: the window field at cell i must match the static field at cell
i + n_move, except for a margin near the x edges (the lower edge drops a low
amplitude trailing field, and the resulting error propagates into the
window at (1 - dt/dx) cells per iteration). Outside the margins the fields
are bit-identical on the emulator; the tolerance (1e-5) allows for the round
off differences between the two boxes.

`test_cathode_inj()` runs two cathodes with no fields: from the lower wall,
starting inside a time step, with a y / z temperature (particles move across
tiles and ranks), and from the upper wall, cold, preloaded (start < 0) and
stopping inside a time step. After every iteration the number of particles
of each cathode must match the host value, the tile buffer regions must not
overlap, all particles must be inside the box and in the correct tile, and
the injected particles of the cold cathode must be at the stream positions
and on the y / z lattice.

`test_cathode_emf()` injects a cold, low density beam uniform along y and z
from either wall, with open (`none`) and conducting (`pec_absorbing`) walls,
and compares E_x with the exact solution (a linear ramp from the wall to the
beam front, E_x = ± n0 max(0, vel t - d)) all the way to the wall, and checks
that there are no transverse fields. As a control, the same run without the
injection current must fail the check.

`test_cathode_gauss()` runs thermal cathodes from both walls (lower open,
upper conducting) and checks Gauss's law on all nodes except the 2 wall
nodes, after every few iterations; this checks the current of the injected
particles node by node. As a control, the check must fail without the
injection current.

`test_gather()`, `test_phasespace()` and `test_diag_save()` use a thermal
plasma with a moving window, advanced with zero fields. `test_gather()`
compares the gathered values of all particle quantities (positions scaled as
in `save()`, lab frame) with the host particle data, and checks that the
particle buffer is compact (required by `save()`). `test_phasespace()`
compares 1D and 2D phasespaces (spatial, momentum and mixed, with ranges
covering and cutting the distribution) with a host deposit, summed over all
ranks. `test_diag_save()` writes the charge, particle and phasespace files
and checks that they exist; their contents can be checked with the zdf
Python module.

`test_mov_window_inj()` moves a window through a step and a slab density
profile (along x, edges inside cells) with cold particles and zero fields,
and checks after every iteration: all particles on their lattice positions,
inside the profile (lab frame), in the correct tile, no duplicates, and the
total number of particles (lattice positions inside the profile and the
window); particles leaving through the lower x edge are removed, new
particles are injected in the rightmost cell layer.

`test_window_shift()` compares simulations with the window shift of E and B in
the Yee kernel and with `x_shift_left()`: the results must be identical with
fields only, and agree to roundoff with particles.

`test_seg_count()` checks the trajectory segment counter (`-c`) with a
lattice of particles moving so that exactly half cross a cell face along x
and half along y.

`test_reflect()` free streams particles (no fields) in a box with reflecting
walls on all faces, with and without current deposition, and compares the
position and velocity of every particle after each iteration with the host
solution (unfolded trajectory folded back into the box, velocity sign flipped
on every reflection).

`test_plasma_osc()` runs a cold plasma (Langmuir) oscillation along x, y and
z (anisotropic cells, heavy ions) and checks the plasma frequency measured
from the kinetic energy.

`test_energy()` runs the same oscillation (along x) with the energy diagnostic
on every iteration: the total energy must be conserved to second order in
ω_p Δt (variation ~1e-3 over a plasma period), ~100 times better than with the
field energy taken after the field advance (1 time step after the particle
energy).

`test_dep_current()` deposits the current of ~20000 random and special case
trajectories (all cell crossing combinations, simultaneous crossings,
trajectories starting / ending on cell faces), each on its own local grid,
and checks the discrete continuity equation on every node against the linear
(CIC) charge density of the initial and final positions, and the deposited
current against a double precision host reference using the OSIRIS
`vsplit3D` trajectory split (through `em3d::dep::test_deposit()`), for both
shared memory accumulator types (fixed64 and float).

`test_gaussian()` adds a Gaussian laser and compares the fields with a host
model of `laser::gaussian::add()` in double precision (fields from the vector
potential, longitudinal E from `lon_x()`, filter): all values inside the
tiles and on the PEC / PMC wall nodes (including the free values on upper
PMC walls). It also checks that the discrete div E and div B are 0 after the
laser is added and after advancing the fields, and that all fields are 0
behind the pulse (no static tail), with open, periodic and PEC / PMC
boundaries (the beam close to the upper walls). Unlike the other tests, the
results are not required to be bit-identical for all partitions and tile
sizes, since the order of the sums in `lon_x()` (warp scan, `MPI_Exscan`)
depends on these.

The laser fields are obtained from the transverse vector potential A of the
pulse, E⊥ = ∂A/∂x and B = ∇ × A (discrete derivatives on the Yee grid), so
that div B = 0 by construction and the transverse E fields have no DC
component along x: the longitudinal E (`lon_x()`) is 0 behind the pulse.

`test_field()` adds E and B fields defined by functors to existing fields
(`field::electric`, `field::magnetic`, `field::vector_potential`), and compares
all values, guard cells included, with a host calculation, for periodic, open,
PEC and PMC boundaries. Adding E must not change B (and vice versa), and the
results must be bit-identical for all partitions and tile sizes. It also checks
that a cavity mode set in this way follows the exact solution, that uniform
fields do not change with open boundaries, and the positions with a moving
window.

`test_vector_potential()` checks that with `field::vector_potential` the
discrete div B is 0 to round off, also after advancing the fields (as a control,
this must not happen with `field::magnetic`), the second order convergence to
the analytic B field, and uniform fields with a non periodic vector potential.

`test_tiled_grid()` (3D version of em2ds `test_tiled_grid()`) sets every tile
to its global index, exchanges guard cells, shifts the grid left by 10 cells
and applies a [1,2,1] filter along x, y and z, saving the result to
`test_tiled_grid.zdf`. The result does not depend on the number of
processes, and can be viewed with:

```python
import visxd as vis
vis.grid3d( "test_tiled_grid.zdf", axis = 'z' )   # also axis = 'x' / 'y', index = ..., pos = ...
```

## Choosing the tile size and the parallel partition

There are no defaults: the tile size and the parallel partition are always
set explicitly. These are starting points, not rules.

### Tile size

The field solver loads the E and B fields of a tile (guard cells included)
into shared memory. The fused push / move / deposit kernel also needs the
current accumulator, which takes as much memory as E and B together with
fixed64 (half with float). In 3D, guard cells take up a much larger fraction of
a tile than in 2D, which limits the useful tile sizes. With 1 lower and 2 upper
guard cells per direction, on an A100 (163 KB of shared memory per block, 164
KB per SM):

| Tile     | Stored / useful cells | E + B (Yee) | Particles, fixed64 | Particles, float |
|----------|----------------------:|------------:|-------------------:|-----------------:|
| 8³       | 2.60                  | 31 KB       | 62 KB              | 47 KB            |
| 16×8×8   | 2.25                  | 54 KB       | 108 KB             | 81 KB            |
| 16×16×8  | 1.94                  | 93 KB       | 186 KB (too large) | 140 KB           |
| 16³      | 1.67                  | 161 KB      | 322 KB (too large) | 241 KB (too large) |

- 8³ is a good starting point: 2 blocks of the particle kernel fit in an SM.
- 16×8×8 and 8×8×16 cost the same shared memory, with 1 block per SM.
- Larger tiles do not fit in the particle kernel with fixed64, the default: the
  code stops with an error message in the first iteration.
- A moving window needs 1 more guard cell along x (e.g. 68 KB for 8³ and
  113 KB for 16×8×8, with fixed64).
- The total number of guard cells (lower + upper) must not exceed the tile
  size along each direction.

### Parallel partition

- `mpi::cart3d` splits the grid along all three directions; 1D and 2D
  partitions of the 3D grid are the cases where some of the partition
  dimensions are 1.
- With a moving window (along x), `dims.x = 1` is usually best: the plasma
  enters the box at the upper x edge, so a partition along x is load
  imbalanced. This is not always the case, e.g. when the plasma fills the
  box along x, or when the transverse size cannot be split over enough
  processes, a partition along x as well may balance the load better.
- Each process must have at least one tile along each direction.
