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
- [ ] Step 5: moving window, focused Gaussian laser, cathode
  - [x] Gaussian laser (`em3d::laser::gaussian`)
- [ ] Step 6: diagnostics

## Running simulations / benchmarks

`main.cu` is the simulation driver (`make` builds `zpic`), with the em3d
`simulation` class in `em3d.hpp`. The test is selected on the command line:

```bash
make
./zpic -h                                   # options
./zpic -t weibel                            # 1 GPU, 128^3 cells
mpirun -np 8 ./zpic -t weibel -p 2,2,2      # 8 GPUs, 2x2x2 partition
./zpic -t weibel -g 8,8,8 -n 100            # 64^3 cells, 100 iterations
./benchmark -t weibel                       # 1 warm up + average of 10 runs
LAUNCH="mpirun -np 8" ./benchmark -p 2,2,2  # same, with MPI
```

`-p` sets the parallel partition (must match the number of processes), `-g`
the global number of tiles and `-n` the number of iterations. `-c` prints
the average number of trajectory segments per particle push (1 + number of
cell crossings).

Current deposition (`em3d::dep::dep_current()` in `species.cu`): the
trajectory is split at the cell crossing times, in increasing order, and
each segment is deposited as soon as it is found. Several alternatives were
benchmarked on the Weibel test (24^3 tiles, 1 A100, `move_deposit` time per
call): the time ordered split with the segment loop fully unrolled (4.85 ms)
was faster than a direct port of the OSIRIS `vsplit3D` switch based split
(4.93 ms) and than the same time ordered split without unrolling (6.02 ms);
splitting into a segment buffer first, or testing for no crossings first,
did not help.

- `weibel`: 3D version of the em2d Weibel instability test, counter-streaming
  electron / positron beams (u_fl = ±0.6 along z, u_th = 0.1, `thermal_corr`),
  Euler-Rodrigues pusher, periodic boundaries. 8^3 tiles, cells of 0.1 on
  each side, 2^3 particles per cell per species (16^3 tiles: 128^3 cells,
  2^24 particles per species). Uses dt = 0.05, since the 2D value (0.07) is
  above the 3D Courant limit (0.1 / sqrt(3) ~ 0.0577). Prints the energies
  at the start and end of the run and the performance (particle pushes per
  second).

## Building and running the tests

The unit tests are in `test.cu` (`make test` builds `zpic_test`):

```bash
make test
./mpgrun 8 ./zpic_test    # 8 processes sharing one GPU
python3 check_save.py     # checks the files written by test_save()
```

The tests in `test.cu` run on every 3D partition of the number of processes
(e.g. with 8 processes: 8x1x1, 2x2x2, 1x4x2, ...), for all combinations of
periodic boundaries and several tile / guard cell layouts.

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
a host model of the filter passes with image refresh.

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

`test_push()` sets E and B, on all cells including the guard cells, to linear
functions of the position of each Yee component (reproduced exactly by the
linear interpolation), randomizes the particle positions by free streaming a
thermal distribution, and compares the result of one `push()` (Boris and
Euler-Rodrigues pushers, E only, B only, E and B) with a double precision host
pusher using the analytic fields at the particle positions. The time centered
kinetic energy is also checked.

`test_species()` advances a 2 species (electrons / ions) thermal plasma, with
both species injected at the same positions (zero initial charge density and
fields), for periodic, PEC / PMC (reflecting particles) and open boundaries,
and checks: Gauss's law (div E = ρ, with image charges on the wall nodes;
nodes near open boundaries are skipped), the device charge deposit
(`deposit_charge()`) against a host deposit, that all particles are inside the
box, and the number of particles.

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

`test_dep_current()` deposits the current of ~20000 random and special case
trajectories (all cell crossing combinations, simultaneous crossings,
trajectories starting / ending on cell faces), each on its own local grid,
and checks the discrete continuity equation on every node against the linear
(CIC) charge density of the initial and final positions, and the deposited
current against a double precision host reference using the OSIRIS
`vsplit3D` trajectory split (through `em3d::dep::test_deposit()`).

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

The field solver and the particle push load the E and B fields of a tile
(guard cells included) into shared memory, and the current deposition does
the same for J. In 3D, guard cells take up a much larger fraction of a tile
than in 2D, which limits the useful tile sizes. With 1 lower and 2 upper
guard cells per direction (as in em2d), on an A100 (163 KB of shared memory
per block, 164 KB per SM):

| Tile     | Stored / useful cells | E + B (push, Yee) | J (deposit) |
|----------|----------------------:|------------------:|------------:|
| 8³       | 2.60                  | 31 KB             | 16 KB       |
| 16×8×8   | 2.25                  | 54 KB             | 27 KB       |
| 16×16×8  | 1.94                  | 93 KB             | 47 KB       |
| 16³      | 1.67                  | 161 KB            | 80 KB       |

- 8³ is a good starting point; benchmark 16×8×8 and 8×8×16, which cost the
  same shared memory.
- The push uses 1024 threads per block, so at most 2 blocks run per SM
  anyway: up to ~80 KB for E + B does not reduce occupancy.
- 16³ only just fits, with 1 block per SM.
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
