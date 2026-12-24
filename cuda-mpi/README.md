# ZPIC for NVIDIA GPUs: user guide

Particle-in-cell codes for one or more NVIDIA GPUs (CUDA + MPI). You define each
simulation in a single C++ file, that can be in any folder, so there is no need
to change the codes themselves.

- [Choosing a code](#choosing-a-code)
- [Requirements](#requirements)
- [First run](#first-run)
- [Writing your own simulation](#writing-your-own-simulation)
- [Common changes](#common-changes)
- [Reading the output](#reading-the-output)
- [Several GPUs and clusters](#several-gpus-and-clusters)
- [Known issues](#known-issues)

## Choosing a code

| Code    | Geometry                      | Field solver              | Boundaries            | Moving window | Example |
|---------|-------------------------------|---------------------------|-----------------------|---------------|---------|
| `em2d`  | 2D (x,y)                      | finite difference (Yee)   | periodic, open, walls | along x       | [lwfa](examples/em2d/lwfa.cpp) |
| `em3d`  | 3D (x,y,z)                    | finite difference (Yee)   | periodic, open, walls | along x       | [lwfa](examples/em3d/lwfa.cpp) |
| `q3d`   | cylindrical (z,r), with azimuthal modes | finite difference (Yee) | z: periodic, open, walls; r: open, walls | along z | [lwfa](examples/q3d/lwfa.cpp) |
| `em2ds` | 2D (x,y)                      | spectral (PSATD)          | periodic              | no            | [weibel](examples/em2ds/weibel.cpp) |
| `em3ds` | 3D (x,y,z)                    | spectral (PSATD)          | periodic              | no            | [weibel](examples/em3ds/weibel.cpp) |

All codes include the 3 components of the fields and particle velocities. Start
with `em2d`, which is the fastest to run. The examples are laser wakefield
acceleration (lwfa) and the Weibel instability (weibel).

## Requirements

- An NVIDIA GPU, Ampere (e.g. A100) or newer. For older GPUs change `-arch=sm_80`
  in the `Makefile` of the code; this is not tested.
- The CUDA compiler (`nvcc`), and a CUDA-aware MPI library.
- For `em2ds` and `em3ds`, also cuFFTMp and NVSHMEM.
- For reading the output, Python 3.8 or newer.

The [NVIDIA HPC SDK](https://developer.nvidia.com/hpc-sdk) includes everything
except Python, and is what we use. If it was installed with its environment
modules, load the one that includes MPI (HPC-X) before building or running, e.g.
for version 26.9:

```bash
module load nvhpc-hpcx-cuda13/26.9
```

If a program stops with `error while loading shared libraries`, this step is
missing.

## First run

Add the folder with the scripts to your path, changing it to where you have the
code:

```bash
export PATH=$PATH:$HOME/zpic-parallel/cuda-mpi
```

Copy an example to a new folder and run it. The `cuda-mpi/runs/` folder is
ignored by git, so you can use it for your simulations:

```bash
mkdir -p ~/zpic-parallel/cuda-mpi/runs/lwfa
cd ~/zpic-parallel/cuda-mpi/runs/lwfa
cp ../../examples/em2d/lwfa.cpp .
zpicrun em2d lwfa
```

`zpicrun` builds the simulation and runs it. The first time it also builds the
em2d code, which takes longer. After that, only what you change is built again.

Set the parameters of the simulation on the command line as `name=value`, with
no need to build it again:

```bash
zpicrun em2d lwfa -h                # list the parameters
zpicrun em2d lwfa a0=3 tmax=40
```

The output files are saved in the current folder, replacing any from a previous
run, so use a separate folder for each run you want to keep.

You can also build and run in two steps. `zpicc` creates a normal program:

```bash
zpicc em2d lwfa.cpp                 # builds ./lwfa
./lwfa a0=3 tmax=40
```

All simulations also accept `-s`, which hides the information about MPI and the
GPU.

## Writing your own simulation

This complete simulation sends a laser pulse through a slab of plasma. Save it
as `slab.cpp` and run it with `zpicrun em2d slab`:

```cpp
#include <iostream>

#include "em2d.hpp"
#include "zpic.hpp"

int main( int argc, char * argv[] ) {

    // 1. Parameters: name, default value, description
    zpic::param.add( "a0",    1.0, "Laser normalized peak vector potential" );
    zpic::param.add( "n0",    2.0, "Plasma density" );
    zpic::param.add( "tmax", 20.0, "Simulation time" );
    zpic::param.add( "ndump", 100, "Iterations between diagnostics" );

    // 2. Start MPI and the GPU, and read the command line
    zpic::init( argc, argv );

    // 3. Grid: 16 x 8 tiles of 32 x 32 cells, and the time step
    uint2  const ntiles    = make_uint2( 16, 8 );
    uint2  const tile_dims = make_uint2( 32, 32 );
    float2 const box       = make_float2( 25.6, 25.6 );
    double const dt        = 0.95 * em2d::simulation::courant( ntiles, tile_dims, box );

    em2d::simulation sim( ntiles, tile_dims, box, dt, zpic::partition(),
        { .x = axis_type::bounded, .y = axis_type::periodic } );

    // 4. Plasma between x = 12 and x = 20, with 4 x 4 particles per cell
    float const n0 = zpic::param.get( "n0" );
    em2d::species electrons( "electrons", -1.0f, make_uint2( 4, 4 ) );
    electrons.set_density( em2d::density::slab( coord::cart2d::x, n0, 12, 20 ) );
    sim.add_species( electrons );

    // 5. Laser pulse, moving along x
    em2d::laser::gaussian laser;
    laser.start   = 11;             // front of the pulse
    laser.fwhm    = 3;
    laser.a0      = zpic::param.get( "a0" );
    laser.omega0  = 6;
    laser.W0      = 4;              // spot size at the focus
    laser.focus   = 16;             // x position of the focus
    laser.axis    = box.y / 2;      // y position of the laser axis
    laser.sin_pol = 1;              // E field along z
    laser.cos_pol = 0;
    laser.add( sim.emf );

    // 6. Create the particles
    sim.init();

    // 7. Main loop
    double const tmax  = zpic::param.get( "tmax" );
    int    const ndump = zpic::param.get( "ndump" );
    while ( sim.get_t() < tmax ) {
        if ( sim.get_iter() % ndump == 0 ) {
            sim.emf.save( em2d::emf::quantity::e, fcomp::z );
            electrons.save_charge();
            if ( mpi::root() ) std::cout << "t = " << sim.get_t() << '\n';
        }
        sim.advance();
    }

    return 0;
}
```

**Units.** The codes use normalized units, set by a reference density n0 that you
choose, with plasma frequency w_p. Times are in 1/w_p, lengths in c/w_p,
densities in n0, and the particle velocities are u = γv/c.

**Parameters.** The type of the default value sets the type of the parameter, so
use `2.0` and not `2` for real values. A mistake on the command line, such as an
unknown name, stops the program with a message.

**Grid.** The box is divided into tiles, that are processed in parallel by the
GPU, so the number of cells is always the number of tiles times the tile size.
Start from the tile size in the example for each code. The time step must be
below the limit given by `courant()`.

**Species.** The second argument is the mass to charge ratio in units of the
electron: -1 for electrons, +1 for positrons, +1836 for protons. You only need
to add the particles that move. If you add only electrons, they start with an
immobile neutralizing background.

**Initialization.** Call `sim.init()` after setting everything, and before the
first `sim.advance()`. It checks that the boundaries are consistent, and creates
the particles.

**Printing.** With several processes every one of them runs `main()`, so print
only from one, using `mpi::root()`. All the other calls above, including the
ones that save files, must be made by all processes.

**The other codes** are used in the same way, with these differences:

- `em3d` uses `uint3` / `float3`, and has a third axis.
- `q3d` also needs the number of azimuthal modes. Its axes are (z,r), and it only
  needs the type of the z axis.
- `em2ds` and `em3ds` are always periodic and divide the box between processes
  themselves, so they have no axis types and don't use `zpic::partition()`.

## Common changes

These examples are for `em2d`, unless noted, and go before `sim.init()`.

**Density.** The available profiles are `uniform`, `step`, `slab`, `sphere` and
`none`:

```cpp
electrons.set_density( em2d::density::sphere( 1.0, make_float2( 12.8, 12.8 ), 4.0 ) );
```

`em3d` and `em3ds` also accept any function of the position, with values between
0 and 1. This needs a `species_q`, where each particle has its own charge:

```cpp
// (before main)
struct ramp {
    float x0, length;
    __device__ float operator()( float3 x ) const {
        float const s = ( x.x - x0 ) / length;
        return ( s < 0 ) ? 0 : ( ( s < 1 ) ? s : 1 );
    }
};

// (in main)
em3d::species_q electrons( "electrons", -1.0f, make_uint3( 2, 2, 2 ) );
electrons.set_density( em3d::density::custom( 1.0f, ramp{ 5, 10 } ) );
```

**Velocity and temperature.** Particles start at rest by default. Use `cold` for
a beam, and `thermal` or `thermal_corr` for a temperature. `thermal_corr` also
corrects the average velocity in each cell, to reduce noise. The arguments are
the thermal and fluid velocities:

```cpp
electrons.set_udist( em2d::udist::thermal( make_float3( 0.1, 0.1, 0.1 ), make_float3( 0.5, 0, 0 ) ) );
```

For relativistic temperatures, `em3d` and `em3ds` have `udist::relmax`.

**Boundaries.** The last argument of the simulation sets the type of each axis:
`periodic` (default), `bounded` or `moving_window`. Bounded axes are open, unless
you choose something else. For example, for conducting walls that reflect the
particles at both ends of x:

```cpp
auto emf_bc = sim.emf.get_bc();
emf_bc.x.lower = emf_bc.x.upper = em2d::emf::bc::pec;
sim.emf.set_bc( emf_bc );

auto current_bc = sim.current.get_bc();
current_bc.x.lower = current_bc.x.upper = em2d::current::bc::pec;
sim.current.set_bc( current_bc );

auto species_bc = electrons.get_bc();
species_bc.x.lower = species_bc.x.upper = em2d::species::bc::reflecting;
electrons.set_bc( species_bc );
```

Set the fields, the current and every species, as `sim.init()` stops with an
error if they don't match:

| Boundary                      | `emf::bc` | `current::bc`   | `species::bc` |
|-------------------------------|-----------|-----------------|---------------|
| Open                          | `none`    | `none`          | `open`        |
| Conducting wall, reflecting   | `pec`     | `pec`           | `reflecting`  |
| Conducting wall, absorbing (`em2d`, `em3d`) | `pec` | `pec_absorbing` | `open` |
| Magnetic wall, reflecting     | `pmc`     | `pmc`           | `reflecting`  |

**Current filter.** Reduces the noise at short wavelengths:

```cpp
sim.current.set_filter( em2d::filter::compensated( em2d::filter::axis::x, 4 ) );
```

`em2ds` and `em3ds` have a different one, `filter::lowpass`.

**Initial fields.** `em3d` and `em3ds` can add any E or B field to the simulation,
using `field::electric` and `field::magnetic`. For example, for a uniform
magnetic field along z:

```cpp
em3d::field::magnetic( em3d::field::uniform{ 0, 0, 0.1 } ).add( sim.emf );
```

**Particle beams from a wall.** `em2d` and `em3d` have a `cathode`, a species that
is continuously injected from one of the x walls.

**More options.** The headers in each code's folder document all of these:
`density.hpp`, `udist.hpp`, `filter.hpp`, `laser.hpp`, `cathode.hpp` and
`field.cuh`. In `em3d` and `em3ds` the first two are in the `density/` and
`udist/` folders, and in `em2ds` and `em3ds` the filters are in `filter.cuh`.

### Common errors

| Message | What to do |
|---------|------------|
| `simulation::init() must be called before the first iteration`, or `called before the species was initialized` | Call `sim.init()` before the main loop and any diagnostics. |
| `set_density() called after the species was initialized` | Set everything about a species before `sim.init()`. The same applies to `set_udist()` and `set_bc()`. |
| `a temperature or a backward / transverse fluid velocity cannot be used with a moving window` | With a moving window the plasma must be at rest, or a cold beam moving forward. |
| `Invalid timestep, courant condition violation` | Use a smaller time step, see `courant()`. |
| `emf (...) and current (...) boundary types do not match` | See the table of boundaries above. |
| `unknown parameter` | Check the parameter names with `-h`. |

## Reading the output

| Call | File, e.g. at iteration 100 |
|------|------|
| `sim.emf.save( em2d::emf::quantity::e, fcomp::z )` | `EMF/Ez-000100.zdf` |
| `sim.current.save( fcomp::x )` | `CURRENT/Jx-000100.zdf` |
| `electrons.save_charge()` | `CHARGE/electrons/electrons-charge-000100.zdf` |
| `electrons.save_phasespace( ... )`, for x and ux | `PHASESPACE/electrons/electrons-xux-000100.zdf` |
| `electrons.save()`, all the particles | `PARTICLES/electrons/particles-electrons-000100.zdf` |

`q3d` saves each azimuthal mode in a separate file, e.g. `EMF/E1r-000100.zdf` for
mode 1 of Er.

The files are in the ZDF format. The Python packages to read and plot them are
included in the repository. Install them in a new virtual environment:

```bash
cd ~/zpic-parallel
python3 -m venv ~/zpic-python
source ~/zpic-python/bin/activate
pip install ./zdf/python ./visxd
```

This also installs numpy and matplotlib. Run the `source` line again whenever you
open a new terminal to analyze results.

Then plot any grid file with `visxd`:

```python
import visxd as vis

vis.grid( "EMF/Ez-000100.zdf" )
vis.grid( "EMF/Ez-000100.zdf", save = "Ez.png" )    # save the plot
```

For 3D files this shows a slice, see the [visxd documentation](../visxd/README.md).
To get the data as a numpy array use `zdf`:

```python
import zdf

data, info = zdf.read( "EMF/Ez-000100.zdf" )
print( data.shape, "t =", info.iteration.t )        # data[ iy, ix ]
```

## Several GPUs and clusters

Use one MPI process for each GPU. On a workstation set the number of processes
with `-n`:

```bash
zpicrun em2d lwfa -n 2 a0=3
```

The processes on each computer are distributed over its GPUs. If there are more
processes than GPUs they share them, which is useful for testing, but slower.

The box is divided between the processes automatically. To choose how, use `-p`
with the number of divisions along each axis, e.g. `-p 2,1`, or `-p 1,2,2` in
`em3d`. `em2ds` and `em3ds` don't have this option, as they always divide the last
axis: the number of tiles along that axis must be a multiple of the number of
processes.

On a cluster, build the program with `zpicc` and launch it from a job script. This
is a template for SLURM with 4 GPUs. We have not tested it, and the options
depend on the system, so check its documentation:

```bash
#!/bin/bash
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=4
#SBATCH --gpus-per-node=4
#SBATCH --time=01:00:00

module load nvhpc-hpcx-cuda13/26.9

mpirun ./lwfa a0=3 -p 2,2
```

## Known issues

**Identical runs give slightly different results.** The order of the particles in
memory changes from run to run, and with it the rounding errors, which grow in
time in unstable or turbulent regions. Compare quantities such as the total
energy, not individual values. These are the largest differences we found between
two identical runs of each example, on 1 to 4 processes, relative to the peak
value in each file:

| Code    | Largest difference |
|---------|--------------------|
| `em2ds` | 0.1%  |
| `em3ds` | 0.04% |
| `em3d`  | 2%    |
| `em2d`  | 6%    |
| `q3d`   | 28%   |

**`em2ds` and `em3ds` jobs hang, or fail with `mapping of buffer object failed`.**
This happens when several of these jobs run at the same time on one GPU, each with
more than one process. They share a resource in NVSHMEM and disturb each other. Run
them one after the other.

**`cuIpcOpenMemHandle() failed: resource already mapped`.** This message from the
MPI library may appear when several processes share a GPU. It does not affect the
results.

**`Device enumeration failed` in `em2ds` and `em3ds`.** NVSHMEM is looking for an
InfiniBand network. This is harmless, but makes the program take a few seconds
longer to start and end. `zpicrun` avoids it. If you run the program yourself on a
single computer, set these first:

```bash
export NVSHMEM_REMOTE_TRANSPORT=none
export NVSHMEM_DISABLE_NCCL=1
```
