/**
 * @file main.cu
 * @brief em3d simulation driver
 *
 * @details Runs a simulation test / benchmark, selected on the command line.
 *          The unit tests are in test.cu (`make test`).
 *
 *          Example: 3D Weibel instability on 8 GPUs, 2x2x2 partition
 *
 *              mpirun -np 8 ./zpic -t weibel -p 2,2,2
 *
 *          Example: 3D laser wakefield (moving window) on 1 GPU
 *
 *              ./zpic -t lwfa
 *
 *          See `./zpic -h` for all options.
 */

#include <unistd.h> // For getopt
#include <iostream>
#include <cstdio>
#include <string>
#include <sstream>

#include "core/gpu.cuh"
#include "core/vec_types.cuh"
#include "parallel/mpi.hpp"
#include "util/term.hpp"
#include "util/timer.hpp"

#include "em3d.hpp"
#include "laser.hpp"
#include "grid/tiled3d_vec3.cuh"

/**
 * @brief Name of a current deposit mode (-m option)
 */
char const * deposit_name( em3d::species::deposit const d ) {
    switch( d ) {
        case em3d::species::deposit::fp32: return "float";
        case em3d::species::deposit::fixed64: return "fixed64";
    }
    return "unknown";
}

/**
 * @brief Simulation parameters from the command line
 *
 */
struct run_options {
    /// @brief Parallel partition
    uint3 partition = make_uint3( 1, 1, 1 );
    /// @brief Global number of tiles (0,0,0 - test default)
    uint3 ntiles = make_uint3( 0, 0, 0 );
    /// @brief Number of iterations (0 - test default)
    int imax = 0;
    /// @brief Diagnostic output interval (-1 - test default, 0 - none)
    int ndump = -1;
    /// @brief Count trajectory segments
    bool count_seg = false;
    /// @brief Current accumulation in the move / deposit kernel
    em3d::species::deposit deposit = em3d::species::deposit::fixed64;
    /// @brief Moving window shift in the Yee kernel (true) or with x_shift_left() (false)
    bool yee_shift = true;

    /// @brief Global number of tiles, using `def` if not set
    uint3 get_ntiles( uint3 const def ) const { return ( ntiles.x > 0 ) ? ntiles : def; }
    /// @brief Number of iterations, using `def` if not set
    int get_imax( int const def ) const { return ( imax > 0 ) ? imax : def; }
    /// @brief Diagnostic output interval, using `def` if not set
    int get_ndump( int const def ) const { return ( ndump >= 0 ) ? ndump : def; }
};

/**
 * @brief Prints the run time and performance (root only)
 *
 * @param sim       Simulation
 * @param opt       Run options
 * @param timer     Timer (stopped)
 * @param nmove0    (optional) Particle pushes before the timer was started,
 *                  not included in the performance
 * @param info      (optional) Timing information, printed after the
 *                  iteration count
 */
void report( em3d::simulation & sim, run_options const & opt, timer::clock & timer,
    uint64_t const nmove0 = 0, std::string const & info = "" ) {
    auto const nmove = sim.get_nmove();
    auto const nseg  = ( opt.count_seg ) ? sim.get_nseg() : 0;
    if ( sim.parallel.root() ) {
        if ( opt.count_seg ) {
            std::cout << "Segments / particle push: " << static_cast<double>( nseg ) / nmove << '\n';
        }
        std::cout << "Simulation complete at i = " << sim.get_iter() << '\n';
        if ( ! info.empty() ) std::cout << info << '\n';
        auto const time = timer.elapsed( timer::units::s );
        std::cout << "Elapsed time: " << time << " s\n";
        // The benchmark script reads the value after "Performance:"
        std::cout << "Performance: " << ( nmove - nmove0 ) / time / 1.e9 << " GPart/s\n";
    }
}

/**
 * @brief 3D Weibel instability (benchmark)
 *
 * @details 3D version of the em2d Weibel test: counter-streaming electron /
 *          positron beams (u_fl = ±0.6 along z, u_th = 0.1, thermal_corr),
 *          Euler-Rodrigues pusher, periodic boundaries. Cells are 0.1 on
 *          each side; the tile size is 8^3 and there are 2^3 particles per
 *          cell per species. With the default 16^3 tiles the grid is 128^3
 *          cells (2^24 particles per species), and the default number of
 *          iterations is 500.
 *
 * @note dt = 0.05: the 2D test uses dt = 0.07, which is above the 3D Courant
 *       limit for these cells (0.1 / sqrt(3) ~ 0.0577)
 *
 * @param opt   Run options
 */
void test_weibel( run_options const & opt ) {

    // Create simulation box
    uint3 const ntiles    = opt.get_ntiles( make_uint3( 16, 16, 16 ) );
    uint3 const tile_dims = make_uint3( 8, 8, 8 );
    int   const imax      = opt.get_imax( 500 );
    uint3 const gnx       = ntiles * tile_dims;

    float3 const box = make_float3( gnx.x * 0.1f, gnx.y * 0.1f, gnx.z * 0.1f );
    double const dt  = 0.05;

    em3d::simulation sim( ntiles, tile_dims, box, dt, opt.partition );

    uint3 const ppc = make_uint3( 2, 2, 2 );

    em3d::species electrons( "electrons", -1.0f, ppc );
    electrons.set_udist(
        em3d::udist::thermal_corr(
            make_float3( 0.1, 0.1, 0.1 ),
            make_float3( 0, 0, 0.6 )
        )
    );
    electrons.push_type = em3d::species::pusher::euler;
    electrons.count_seg = opt.count_seg;
    electrons.deposit_type = opt.deposit;

    sim.add_species( electrons );

    em3d::species positrons( "positrons", +1.0f, ppc );
    positrons.set_udist(
        em3d::udist::thermal_corr(
            make_float3( 0.1, 0.1, 0.1 ),
            make_float3( 0, 0, -0.6 )
        )
    );
    positrons.push_type = em3d::species::pusher::euler;
    positrons.count_seg = opt.count_seg;
    positrons.deposit_type = opt.deposit;

    sim.add_species( positrons );

    sim.validate_bc();

    uint64_t const np = electrons.global_np() + positrons.global_np();

    if ( sim.parallel.root() ) {
        std::cout << ansi::bold << "Running 3D Weibel test" << ansi::reset << '\n';
        std::cout << "MPI partition    : " << opt.partition << '\n';
        std::cout << "Global tiles     : " << ntiles << '\n';
        std::cout << "Tile size        : " << tile_dims << '\n';
        std::cout << "Global grid      : " << gnx << '\n';
        std::cout << "Particles / cell : " << ppc << " (per species)\n";
        std::cout << "Total particles  : " << np << '\n';
        std::cout << "dt               : " << dt << '\n';
        std::cout << "Iterations       : " << imax << '\n';
        std::cout << "Deposit          : " << deposit_name( opt.deposit ) << '\n';
    }

    // Run simulation
    timer::clock timer;
    timer.start();

    // The energy diagnostic is computed on the first and last iterations
    while ( sim.get_iter() < static_cast<unsigned int>( imax ) ) {
        unsigned int const n = sim.get_iter();
        bool const energy = ( n == 0 || n + 1 == static_cast<unsigned int>( imax ) );
        sim.advance( energy );
        if ( n == 0 ) sim.energy_info();
    }

    timer.stop();

    sim.energy_info();

    report( sim, opt, timer );
}

/**
 * @brief 3D laser wakefield acceleration (moving window)
 *
 * @details 3D version of the em2d LWFA test: a Gaussian laser pulse
 *          (a0 = 2, omega0 = 10, W0 = 4, fwhm = 2, z polarization) focused
 *          at the right edge of the box enters a cold electron plasma
 *          (n = 1, step profile starting at the right edge of the initial
 *          window), using a moving window. Open boundaries along x (moving
 *          window), periodic along y and z. The current is smoothed with a
 *          compensated binomial filter along x (4 binomial passes plus the
 *          compensator), the same filter as the em2d and q3d LWFA tests
 *          (all passes in a single kernel, see current::apply_filter()).
 *
 *          The tile size is 16 x 8 x 8, the cells are 0.04 x 0.2 x 0.2 and
 *          there are 2^3 particles per cell. With the default 32 x 16 x 16
 *          tiles the box is 20.48 x 25.6 x 25.6 (512 x 128 x 128 cells,
 *          2^26 particles once the plasma fills the window). The default
 *          run is until t = 3 box.x (box.x / 0.25 time steps fill the window
 *          with plasma).
 *
 *          As in the em2d and q3d LWFA tests, the performance is measured
 *          once the plasma fills the box: the window (moving at c from
 *          t = 0) is full of plasma at t = x_p = box.x - 0.25 (1/3 of the
 *          default run). The timer starts, and the particle push counter is
 *          sampled, at the first iteration with t >= x_p; diagnostics after
 *          that point are included in the timing. If the run ends before x_p
 *          the whole run is timed.
 *
 * @note The em2d test uses a 30.72 x 25.6 box with 0.02 x 0.1 cells; the
 *       3D values were chosen to fit a single GPU.
 *
 * @note Diagnostics (Ex, Ez, Jx, the electron charge density and the
 *       electron x-ux phasespace) are saved every 200 iterations by default
 *       (-d option, 0 disables them). The em2d test does not save the
 *       phasespace.
 *
 * @param opt   Run options
 */
void test_lwfa( run_options const & opt ) {

    // Create simulation box
    uint3  const ntiles    = opt.get_ntiles( make_uint3( 32, 16, 16 ) );
    uint3  const tile_dims = make_uint3( 16, 8, 8 );
    uint3  const gnx       = ntiles * tile_dims;
    float3 const dx        = make_float3( 0.04f, 0.2f, 0.2f );
    float3 const box       = make_float3( gnx.x * dx.x, gnx.y * dx.y, gnx.z * dx.z );
    double const dt        = 0.99 * em3d::emf::courant( dx );

    int const imax  = opt.get_imax( 3 * box.x / dt );
    int const ndump = opt.get_ndump( 200 );

    // Moving window along x, periodic along y and z
    em3d::simulation sim( ntiles, tile_dims, box, dt, opt.partition,
        { .x = axis_type::moving_window, .y = axis_type::periodic, .z = axis_type::periodic } );

    // Current filtering (same as the em2d and q3d LWFA tests)
    sim.current.set_filter( em3d::filter::compensated( em3d::filter::axis::x, 4 ) );

    // Background plasma
    uint3 const ppc = make_uint3( 2, 2, 2 );
    em3d::species electrons( "electrons", -1.0f, ppc );
    electrons.set_density( em3d::density::step( coord::cart3d::x, 1.0, box.x - 0.25 ) );
    electrons.count_seg = opt.count_seg;
    electrons.deposit_type = opt.deposit;
    sim.add_species( electrons );

    // Laser pulse
    em3d::laser::gaussian laser;
    laser.start   = box.x - 0.25;
    laser.fwhm    = 2.0;
    laser.a0      = 2.0;
    laser.omega0  = 10.0;
    laser.W0      = 4.0;
    laser.focus   = box.x;
    laser.axis    = make_float2( box.y / 2, box.z / 2 );
    laser.sin_pol = 1;
    laser.cos_pol = 0;
    laser.add( sim.emf );

    // Moving window shift implementation
    sim.emf.yee_shift = opt.yee_shift;

    sim.validate_bc();

    if ( sim.parallel.root() ) {
        std::cout << ansi::bold << "Running 3D LWFA test" << ansi::reset << '\n';
        std::cout << "MPI partition    : " << opt.partition << '\n';
        std::cout << "Global tiles     : " << ntiles << '\n';
        std::cout << "Tile size        : " << tile_dims << '\n';
        std::cout << "Global grid      : " << gnx << '\n';
        std::cout << "Box              : " << box << '\n';
        std::cout << "Particles / cell : " << ppc << '\n';
        std::cout << "dt               : " << dt << '\n';
        std::cout << "Iterations       : " << imax << '\n';
        std::cout << "Deposit          : " << deposit_name( opt.deposit ) << '\n';
        std::cout << "Diagnostics      : ";
        if ( ndump > 0 ) std::cout << "every " << ndump << " iterations\n";
        else std::cout << "none\n";
        std::cout << "Current filter   : x, compensated binomial (4 passes + compensator), ";
        if ( sim.current.filter_fused() ) std::cout << "fused kernel\n";
        else std::cout << "one kernel per pass (x guard cells only)\n";
        std::cout << "Window shift     : " << ( opt.yee_shift ? "in the Yee kernel\n" : "x_shift_left()\n" );
        std::cout << "Laser            : " << laser << '\n';
    }

    auto diag = [ & sim, & electrons, box, gnx ]( ) {
        sim.emf.save( em3d::emf::quantity::e, fcomp::x );
        sim.emf.save( em3d::emf::quantity::e, fcomp::z );
        sim.current.save( fcomp::x );
        electrons.save_charge();
        electrons.save_phasespace(
            em3d::phasespace::quantity::x,  make_float2( 0, box.x ), gnx.x,
            em3d::phasespace::quantity::ux, make_float2( -2, 10 ), 256
        );
    };

    // Run simulation
    timer::clock timer;
    timer.start();

    // The plasma fills the box at t = x_p, timing starts there
    double const t_fill = box.x - 0.25;
    uint64_t nmove0 = 0;
    unsigned int n0 = 0;
    bool timing = false;

    // The energy diagnostic is computed on the first and last iterations
    while ( sim.get_iter() < static_cast<unsigned int>( imax ) ) {
        unsigned int const n = sim.get_iter();
        if ( ! timing && sim.get_t() >= t_fill ) {
            // Particle pushes so far (collective)
            nmove0 = sim.get_nmove( true );
            n0 = n;
            timing = true;
            timer.start();
        }
        if ( ndump > 0 && n % ndump == 0 ) diag();
        bool const energy = ( n == 0 || n + 1 == static_cast<unsigned int>( imax ) );
        sim.advance( energy );
        if ( n == 0 ) sim.energy_info();
    }

    timer.stop();

    if ( ndump > 0 ) diag();

    sim.energy_info();

    // global_np() is a collective operation
    uint64_t const np = electrons.global_np();
    if ( sim.parallel.root() ) {
        std::cout << "Window motion    : " << sim.emf.get_moving_window().motion() << '\n';
        std::cout << "Particles        : " << np << '\n';
    }

    std::ostringstream info;
    if ( timing ) {
        info << "Timing from i = " << n0 << " (t = " << n0 * dt << " >= " << t_fill
             << ", plasma fills the box), " << imax - n0 << " iterations";
    } else {
        info << "(*warning*) The run ends before t = " << t_fill
             << " (plasma fills the box), timing the whole run";
    }
    report( sim, opt, timer, nmove0, info.str() );
}

/**
 * @brief Guard cell update benchmark
 *
 * @details Times copy_to_gc() and add_from_gc() on a float3 tiled grid with
 *          the same layout as the em3d fields / current in the Weibel test
 *          (8^3 tiles, 1 lower / 2 upper guard cells, periodic boundaries).
 *          The default 24^3 tiles match the Weibel benchmark grid used for the
 *          guard cell profiles; the default number of iterations is 1000. For
 *          the time of each kernel use a profiler, e.g.
 *
 *              nsys profile --stats=true ./zpic -t gc
 *
 * @param opt   Run options
 */
void test_gc( run_options const & opt ) {

    uint3 const ntiles    = opt.get_ntiles( make_uint3( 24, 24, 24 ) );
    uint3 const tile_dims = make_uint3( 8, 8, 8 );
    int   const imax      = opt.get_imax( 1000 );

    bounds_3d<unsigned int> gc;
    gc.x = {1,2};
    gc.y = {1,2};
    gc.z = {1,2};

    mpi::cart3d parallel( opt.partition, make_int3( 1, 1, 1 ) );
    grid::tiled3d_vec3<float> grid( ntiles, tile_dims, gc, parallel );
    grid.zero();

    if ( parallel.root() ) {
        std::cout << ansi::bold << "Running guard cell benchmark" << ansi::reset << '\n';
        std::cout << "MPI partition    : " << opt.partition << '\n';
        std::cout << "Global tiles     : " << ntiles << '\n';
        std::cout << "Tile size        : " << tile_dims << '\n';
        std::cout << "Guard cells      : " << gc << '\n';
        std::cout << "Iterations       : " << imax << '\n';
    }

    // Warm up
    grid.copy_to_gc();
    grid.add_from_gc();

    timer::clock t_copy( "copy_to_gc" ), t_add( "add_from_gc" );

    t_copy.start();
    for( int i = 0; i < imax; i++ ) grid.copy_to_gc();
    t_copy.stop();

    t_add.start();
    for( int i = 0; i < imax; i++ ) grid.add_from_gc();
    t_add.stop();

    double const copy = t_copy.elapsed( timer::units::ms ) / imax;
    double const add  = t_add.elapsed( timer::units::ms ) / imax;

    if ( parallel.root() ) {
        std::cout << "copy_to_gc()     : " << copy << " ms\n";
        std::cout << "add_from_gc()    : " << add << " ms\n";
    }
}

/**
 * @brief Print command line help
 *
 * @param argv0     Program name (from argv[0])
 */
void cli_help( char * argv0 ) {
    std::cerr << "Usage: " << argv0 << " [-h] [-s] [-t name] [-p px,py,pz] [-g nx,ny,nz] [-n iter]\n";
    std::cerr << "       [-d ndump] [-c] [-m mode] [-w mode]\n";
    std::cerr << '\n';
    std::cerr << "Options:\n";
    std::cerr << "  -h              Display this message and exit\n";
    std::cerr << "  -s              Silence information about MPI / CUDA device\n";
    std::cerr << "  -t <name>       Name of the test to run. Defaults to 'weibel'\n";
    std::cerr << "  -p <px,py,pz>   Parallel partition, must match the number of MPI\n";
    std::cerr << "                  processes. Defaults to '1,1,1'\n";
    std::cerr << "  -g <nx,ny,nz>   Global number of tiles. Defaults to '16,16,16' (weibel),\n";
    std::cerr << "                  '32,16,16' (lwfa), '24,24,24' (gc)\n";
    std::cerr << "  -n <iter>       Number of iterations. Defaults to 500 (weibel), until\n";
    std::cerr << "                  t = 3 box.x (lwfa), 1000 (gc)\n";
    std::cerr << "  -d <ndump>      Diagnostic output interval (lwfa), 0 disables\n";
    std::cerr << "                  diagnostics. Defaults to 200\n";
    std::cerr << "  -c              Count trajectory segments (prints the average number\n";
    std::cerr << "                  of segments per particle push)\n";
    std::cerr << "  -m <mode>       Current accumulation in the move / deposit kernel:\n";
    std::cerr << "                  'fixed64' (default, 64 bit fixed point with 2 x 32 bit atomics\n";
    std::cerr << "                  and carry, contributions >= 1.5e-8 |q| are summed exactly) or\n";
    std::cerr << "                  'float' (float atomics), see species::deposit\n";
    std::cerr << "  -w <mode>       Moving window shift of E and B (lwfa): 'yee' (default, in\n";
    std::cerr << "                  the Yee kernel) or 'shift' (x_shift_left() and guard\n";
    std::cerr << "                  cell update), see emf::yee_shift\n";
    std::cerr << '\n';
    std::cerr << "Available tests: weibel, lwfa, gc\n";
}

/**
 * @brief Parses a "x,y,z" triplet of positive integers
 *
 * @return true on success
 */
bool parse_uint3( char const * str, uint3 & v ) {
    unsigned int x, y, z;
    char extra;
    if ( std::sscanf( str, " %u , %u , %u %c", &x, &y, &z, &extra ) != 3 ) return false;
    if ( x == 0 || y == 0 || z == 0 ) return false;
    v = make_uint3( x, y, z );
    return true;
}

int main( int argc, char *argv[] ) {

    // Initialize the MPI environment
    mpi::init( & argc, & argv );

    // Initialize the gpu device
    gpu::parallel_init( MPI_COMM_WORLD );

    // Process command line arguments
    run_options opt;
    std::string test = "weibel";
    int silent = 0;
    int c;
    while ( ( c = getopt( argc, argv, "hst:p:g:n:d:cm:w:" ) ) != -1 ) {
        bool ok = true;
        switch ( c ) {
        case 't':
            test = optarg;
            break;
        case 'p':
            ok = parse_uint3( optarg, opt.partition );
            break;
        case 'g':
            ok = parse_uint3( optarg, opt.ntiles );
            break;
        case 'n':
            opt.imax = std::atoi( optarg );
            ok = opt.imax > 0;
            break;
        case 'd':
            opt.ndump = std::atoi( optarg );
            ok = opt.ndump >= 0;
            break;
        case 'm':
            if ( std::string( optarg ) == "float" ) opt.deposit = em3d::species::deposit::fp32;
            else if ( std::string( optarg ) == "fixed64" ) opt.deposit = em3d::species::deposit::fixed64;
            else ok = false;
            break;
        case 'c':
            opt.count_seg = true;
            break;
        case 'w':
            if ( std::string( optarg ) == "yee" ) opt.yee_shift = true;
            else if ( std::string( optarg ) == "shift" ) opt.yee_shift = false;
            else ok = false;
            break;
        case 's':
            silent = 1;
            break;
        case 'h':
            if ( mpi::root() ) cli_help( argv[0] );
            mpi::finalize();
            return 0;
        default:
            ok = false;
        }
        if ( ! ok ) {
            if ( mpi::root() ) {
                std::cerr << "Invalid command line option";
                if ( optarg ) std::cerr << " '" << optarg << "'";
                std::cerr << "\n\n";
                cli_help( argv[0] );
            }
            mpi::abort( 1 );
        }
    }

    // The partition must match the number of processes
    if ( static_cast<int>( opt.partition.x * opt.partition.y * opt.partition.z ) != mpi::size() ) {
        if ( mpi::root() ) {
            std::cerr << "Parallel partition " << opt.partition << " does not match the number of MPI processes ("
                      << mpi::size() << "), use -p px,py,pz\n";
        }
        mpi::abort( 1 );
    }

    // Print information about the environment
    if ( ! silent ) em3d::sys_info();

    if ( test == "weibel" ) {
        test_weibel( opt );
    } else if ( test == "lwfa" ) {
        test_lwfa( opt );
    } else if ( test == "gc" ) {
        test_gc( opt );
    } else {
        if ( mpi::root() )
            std::cerr << "Unknown test '" << test << "', aborting...\n";
        mpi::abort( 1 );
    }

    // Finalize the MPI environment
    mpi::finalize();

    return 0;
}
