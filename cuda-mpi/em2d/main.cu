/**
 * @file main.cu
 * @brief em2d simulation driver
 *
 * @details Runs a simulation test / benchmark, selected on the command line.
 *          The unit tests are in test.cu (`make test`).
 *
 *          Example: 2D Weibel instability on 4 GPUs, 2x2 partition
 *
 *              mpirun -np 4 ./zpic -t weibel -p 2,2
 *
 *          Example: 2D laser wakefield (moving window) on 1 GPU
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

#include "em2d.hpp"
#include "laser.hpp"
#include "grid/tiled2d_vec3.cuh"

/**
 * @brief Name of a trajectory splitter (-x option)
 */
char const * splitter_name( em2d::species::splitter const s ) {
    switch( s ) {
        case em2d::species::splitter::cases:   return "cases";
        case em2d::species::splitter::ordered: return "ordered";
    }
    return "unknown";
}

/**
 * @brief Description of the move / deposit blocks per SM setting (-b option)
 */
std::string blocks_name( int const min_blocks ) {
    if ( min_blocks < 0 ) return std::to_string( em2d::species::opt_move_sm_blocks ) + " (default)";
    if ( min_blocks == 0 ) return "compiler default";
    return std::to_string( min_blocks );
}

/**
 * @brief Description of the fused push / move / deposit block size (-k option)
 */
std::string push_block_name( int const push_block, em2d::species::deposit const d ) {
    if ( push_block <= 0 ) return std::to_string( em2d::species::opt_push_block( d ) ) + " (default)";
    return std::to_string( push_block );
}

/**
 * @brief Name of a current deposit mode (-m option)
 */
char const * deposit_name( em2d::species::deposit const d ) {
    switch( d ) {
        case em2d::species::deposit::fp32: return "float";
        case em2d::species::deposit::fixed64: return "fixed64";
    }
    return "unknown";
}

/**
 * @brief Simulation parameters from the command line
 *
 */
struct run_options {
    /// @brief Parallel partition
    uint2 partition = make_uint2( 1, 1 );
    /// @brief Global number of tiles (0,0 - test default)
    uint2 ntiles = make_uint2( 0, 0 );
    /// @brief Tile size (0,0 - test default)
    uint2 tile_dims = make_uint2( 0, 0 );
    /// @brief Number of iterations (0 - test default)
    int imax = 0;
    /// @brief Diagnostic output interval (-1 - test default, 0 - none)
    int ndump = -1;
    /// @brief Trajectory splitter used by the current deposit
    em2d::species::splitter split = em2d::species::splitter::cases;
    /// @brief Current accumulation in the move / deposit kernel
    em2d::species::deposit deposit = em2d::species::deposit::fixed64;
    /// @brief Count trajectory segments
    bool count_seg = false;
    /// @brief Minimum number of move / deposit blocks per SM (0 - compiler default)
    int min_blocks = -1;
    /// @brief Block size of the fused push / move / deposit kernel (0 - species default)
    int push_block = 0;
    /// @brief Moving window shift in the Yee kernels (true) or with x_shift_left() (false)
    bool yee_shift = true;
    /// @brief Implementation of the current filter along x
    em2d::current::filter_impl filter = em2d::current::filter_impl::x_fused;

    /// @brief Sets the current deposit options of a species
    void set_deposit( em2d::species & sp ) const {
        sp.split_type      = split;
        sp.deposit_type    = deposit;
        sp.count_seg       = count_seg;
        if ( min_blocks >= 0 ) sp.move_min_blocks = min_blocks;
        if ( push_block > 0 ) sp.push_block = push_block;
    }

    /// @brief Global number of tiles, using `def` if not set
    uint2 get_ntiles( uint2 const def ) const { return ( ntiles.x > 0 ) ? ntiles : def; }
    /// @brief Tile size, using `def` if not set
    uint2 get_tile_dims( uint2 const def ) const { return ( tile_dims.x > 0 ) ? tile_dims : def; }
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
void report( em2d::simulation & sim, run_options const & opt, timer::clock & timer,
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
 * @brief 2D Weibel instability (benchmark)
 *
 * @details Counter-streaming electron / positron beams (u_fl = ±0.6 along z,
 *          u_th = 0.1, thermal_corr), Euler-Rodrigues pusher, periodic
 *          boundaries. Cells are 0.1 on each side, dt = 0.07; the tile size
 *          is 32 x 32 and there are 8 x 8 particles per cell per species
 *          (the parameters of the previous em2d Weibel benchmark). With the
 *          default 16 x 16 tiles the grid is 512 x 512 cells (2^24 particles
 *          per species, the same as the em3d benchmark), and the default
 *          number of iterations is 500.
 *
 * @note Diagnostics (B, the charge densities and the electron ux-uy
 *       phasespace) are only saved with the -d option.
 *
 * @param opt   Run options
 */
void test_weibel( run_options const & opt ) {

    // Create simulation box
    uint2 const ntiles    = opt.get_ntiles( make_uint2( 16, 16 ) );
    uint2 const tile_dims = opt.get_tile_dims( make_uint2( 32, 32 ) );
    int   const imax      = opt.get_imax( 500 );
    int   const ndump     = opt.get_ndump( 0 );
    uint2 const gnx       = ntiles * tile_dims;

    float2 const box = make_float2( gnx.x * 0.1f, gnx.y * 0.1f );
    double const dt  = 0.07;

    em2d::simulation sim( ntiles, tile_dims, box, dt, opt.partition );

    uint2 const ppc = make_uint2( 8, 8 );

    em2d::species electrons( "electrons", -1.0f, ppc );
    electrons.set_udist(
        em2d::udist::thermal_corr(
            make_float3( 0.1, 0.1, 0.1 ),
            make_float3( 0, 0, 0.6 )
        )
    );
    electrons.push_type  = em2d::species::pusher::euler;
    opt.set_deposit( electrons );

    sim.add_species( electrons );

    em2d::species positrons( "positrons", +1.0f, ppc );
    positrons.set_udist(
        em2d::udist::thermal_corr(
            make_float3( 0.1, 0.1, 0.1 ),
            make_float3( 0, 0, -0.6 )
        )
    );
    positrons.push_type  = em2d::species::pusher::euler;
    opt.set_deposit( positrons );

    sim.add_species( positrons );

    sim.validate_bc();

    // global_np() is a collective operation
    uint64_t const np = electrons.global_np() + positrons.global_np();

    if ( sim.parallel.root() ) {
        std::cout << ansi::bold << "Running 2D Weibel test" << ansi::reset << '\n';
        std::cout << "MPI partition    : " << opt.partition << '\n';
        std::cout << "Global tiles     : " << ntiles << '\n';
        std::cout << "Tile size        : " << tile_dims << '\n';
        std::cout << "Global grid      : " << gnx << '\n';
        std::cout << "Particles / cell : " << ppc << " (per species)\n";
        std::cout << "Total particles  : " << np << '\n';
        std::cout << "dt               : " << dt << '\n';
        std::cout << "Iterations       : " << imax << '\n';
        std::cout << "Splitter         : " << splitter_name( opt.split ) << '\n';
        std::cout << "Deposit          : " << deposit_name( opt.deposit ) << '\n';
        std::cout << "Push block size  : " << push_block_name( opt.push_block, opt.deposit ) << '\n';
        std::cout << "Deposit blocks/SM: " << blocks_name( opt.min_blocks ) << '\n';
        std::cout << "Diagnostics      : ";
        if ( ndump > 0 ) std::cout << "every " << ndump << " iterations\n";
        else std::cout << "none\n";
    }

    auto diag = [ & sim, & electrons, & positrons ]( ) {
        sim.emf.save( em2d::emf::quantity::b, fcomp::x );
        sim.emf.save( em2d::emf::quantity::b, fcomp::y );
        sim.emf.save( em2d::emf::quantity::b, fcomp::z );
        electrons.save_charge();
        positrons.save_charge();
        electrons.save_phasespace(
            em2d::phasespace::quantity::ux, make_float2( -2, 2 ), 256,
            em2d::phasespace::quantity::uy, make_float2( -2, 2 ), 256
        );
    };

    // Run simulation
    timer::clock timer;
    timer.start();

    // The energy diagnostic is computed on the first and last iterations
    while ( sim.get_iter() < static_cast<unsigned int>( imax ) ) {
        unsigned int const n = sim.get_iter();
        if ( ndump > 0 && n % ndump == 0 ) diag();
        bool const energy = ( n == 0 || n + 1 == static_cast<unsigned int>( imax ) );
        sim.advance( energy );
        if ( n == 0 ) sim.energy_info();
    }

    timer.stop();

    if ( ndump > 0 ) diag();

    sim.energy_info();

    report( sim, opt, timer );
}

/**
 * @brief 2D laser wakefield acceleration (moving window)
 *
 * @details A Gaussian laser pulse (a0 = 2, omega0 = 10, W0 = 4, fwhm = 2,
 *          z polarization) focused at the right edge of the box enters a cold
 *          electron plasma (n = 1, step profile starting at the right edge of
 *          the initial window), using a moving window. Open boundaries along
 *          x (moving window), periodic along y. The current is smoothed
 *          with a compensated binomial filter along x (4 binomial passes
 *          plus the compensator), the same filter as the q3d LWFA test.
 *
 *          The tile size is 32 x 32, the cells are 0.02 x 0.1 and there are
 *          4 x 4 particles per cell. With the default 48 x 8 tiles the box is
 *          30.72 x 25.6 (1536 x 256 cells, 6.3 M particles once the plasma
 *          fills the window). The default run is until t = 3 box.x (box.x /
 *          0.25 time steps fill the window with plasma). These are the
 *          parameters of the previous em2d LWFA test.
 *
 *          As in the q3d LWFA test, the performance is measured once the
 *          plasma fills the box: the window (moving at c from t = 0) is full
 *          of plasma at t = x_p = box.x - 0.25 (1/3 of the default run). The
 *          timer starts, and the particle push counter is sampled, at the
 *          first iteration with t >= x_p; diagnostics after that point are
 *          included in the timing. If the run ends before x_p the whole run
 *          is timed.
 *
 * @note Diagnostics (E, J, the electron charge density and the electron
 *       x-ux phasespace) are saved every 100 iterations by default (-d
 *       option, 0 disables them). The previous em2d test did not save the
 *       phasespace.
 *
 * @param opt   Run options
 */
void test_lwfa( run_options const & opt ) {

    // Create simulation box
    uint2  const ntiles    = opt.get_ntiles( make_uint2( 48, 8 ) );
    uint2  const tile_dims = opt.get_tile_dims( make_uint2( 32, 32 ) );
    uint2  const gnx       = ntiles * tile_dims;
    float2 const dx        = make_float2( 0.02f, 0.1f );
    float2 const box       = make_float2( gnx.x * dx.x, gnx.y * dx.y );
    double const dt        = 0.99 * em2d::emf::courant( dx );

    int const imax  = opt.get_imax( 3 * box.x / dt );
    int const ndump = opt.get_ndump( 100 );

    // Moving window along x, periodic along y
    em2d::simulation sim( ntiles, tile_dims, box, dt, opt.partition,
        { .x = axis_type::moving_window, .y = axis_type::periodic } );

    // Moving window shift implementation
    sim.emf.yee_shift = opt.yee_shift;

    // Current filtering (same as the q3d LWFA test)
    sim.current.set_filter( em2d::filter::compensated( em2d::filter::axis::x, 4 ) );
    sim.current.filter_mode = opt.filter;

    // Background plasma
    uint2 const ppc = make_uint2( 4, 4 );
    em2d::species electrons( "electrons", -1.0f, ppc );
    electrons.set_density( em2d::density::step( coord::cart2d::x, 1.0, box.x - 0.25 ) );
    opt.set_deposit( electrons );
    sim.add_species( electrons );

    // Laser pulse
    em2d::laser::gaussian laser;
    laser.start   = box.x - 0.25;
    laser.fwhm    = 2.0;
    laser.a0      = 2.0;
    laser.omega0  = 10.0;
    laser.W0      = 4.0;
    laser.focus   = box.x;
    laser.axis    = box.y / 2;
    laser.sin_pol = 1;
    laser.cos_pol = 0;
    laser.add( sim.emf );

    sim.validate_bc();

    if ( sim.parallel.root() ) {
        std::cout << ansi::bold << "Running 2D LWFA test" << ansi::reset << '\n';
        std::cout << "MPI partition    : " << opt.partition << '\n';
        std::cout << "Global tiles     : " << ntiles << '\n';
        std::cout << "Tile size        : " << tile_dims << '\n';
        std::cout << "Global grid      : " << gnx << '\n';
        std::cout << "Box              : " << box << '\n';
        std::cout << "Particles / cell : " << ppc << '\n';
        std::cout << "dt               : " << dt << '\n';
        std::cout << "Iterations       : " << imax << '\n';
        std::cout << "Splitter         : " << splitter_name( opt.split ) << '\n';
        std::cout << "Deposit          : " << deposit_name( opt.deposit ) << '\n';
        std::cout << "Push block size  : " << push_block_name( opt.push_block, opt.deposit ) << '\n';
        std::cout << "Deposit blocks/SM: " << blocks_name( opt.min_blocks ) << '\n';
        std::cout << "Diagnostics      : ";
        if ( ndump > 0 ) std::cout << "every " << ndump << " iterations\n";
        else std::cout << "none\n";
        std::cout << "Current filter   : x, compensated binomial (4 passes + compensator), ";
        if ( sim.current.filter_fused() ) std::cout << "fused kernel\n";
        else std::cout << "one kernel per pass"
            << ( ( opt.filter == em2d::current::filter_impl::pass ) ? "\n" : " (x guard cells only)\n" );
        std::cout << "Window shift     : " << ( opt.yee_shift ? "in the Yee kernels\n" : "x_shift_left()\n" );
        std::cout << "Laser            : " << laser << '\n';
    }

    auto diag = [ & sim, & electrons, box, gnx ]( ) {
        sim.emf.save( em2d::emf::quantity::e, fcomp::x );
        sim.emf.save( em2d::emf::quantity::e, fcomp::y );
        sim.emf.save( em2d::emf::quantity::e, fcomp::z );
        sim.current.save( fcomp::x );
        sim.current.save( fcomp::y );
        sim.current.save( fcomp::z );
        electrons.save_charge();
        electrons.save_phasespace(
            em2d::phasespace::quantity::x,  make_float2( 0, box.x ), gnx.x,
            em2d::phasespace::quantity::ux, make_float2( -2, 10 ), 256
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
 *          the same layout as the em2d fields / current in the Weibel test
 *          (32 x 32 tiles, 1 lower / 2 upper guard cells, periodic
 *          boundaries). The default 64 x 64 tiles (2048 x 2048 cells) make
 *          the kernels long enough to time; the default number of iterations
 *          is 1000. For the time of each kernel use a profiler, e.g.
 *
 *              nsys profile --stats=true ./zpic -t gc
 *
 * @param opt   Run options
 */
void test_gc( run_options const & opt ) {

    uint2 const ntiles    = opt.get_ntiles( make_uint2( 64, 64 ) );
    uint2 const tile_dims = opt.get_tile_dims( make_uint2( 32, 32 ) );
    int   const imax      = opt.get_imax( 1000 );

    bounds_2d<unsigned int> gc;
    gc.x = {1,2};
    gc.y = {1,2};

    mpi::cart2d parallel( opt.partition, make_int2( 1, 1 ) );
    grid::tiled2d_vec3<float> grid( ntiles, tile_dims, gc, parallel );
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
    std::cerr << "Usage: " << argv0 << " [-h] [-s] [-t name] [-p px,py] [-g nx,ny] [-T tx,ty]\n";
    std::cerr << "       [-n iter] [-d ndump] [-x splitter] [-m mode] [-c] [-b blocks]\n";
    std::cerr << "       [-k threads] [-w mode] [-f mode]\n";
    std::cerr << '\n';
    std::cerr << "Options:\n";
    std::cerr << "  -h              Display this message and exit\n";
    std::cerr << "  -s              Silence information about MPI / CUDA device\n";
    std::cerr << "  -t <name>       Name of the test to run. Defaults to 'weibel'\n";
    std::cerr << "  -p <px,py>      Parallel partition, must match the number of MPI\n";
    std::cerr << "                  processes. Defaults to '1,1'\n";
    std::cerr << "  -g <nx,ny>      Global number of tiles. Defaults to '16,16' (weibel),\n";
    std::cerr << "                  '48,8' (lwfa), '64,64' (gc)\n";
    std::cerr << "  -T <tx,ty>      Tile size (cells). Defaults to '32,32'\n";
    std::cerr << "  -n <iter>       Number of iterations. Defaults to 500 (weibel), until\n";
    std::cerr << "                  t = 3 box.x (lwfa), 1000 (gc)\n";
    std::cerr << "  -d <ndump>      Diagnostic output interval (weibel, lwfa), 0 disables\n";
    std::cerr << "                  diagnostics. Defaults to 0 (weibel), 100 (lwfa)\n";
    std::cerr << "  -x <splitter>   Trajectory splitter used by the current deposit:\n";
    std::cerr << "                  'cases' (default, case by case split) or 'ordered'\n";
    std::cerr << "                  (crossings in time order, unrolled loop), see\n";
    std::cerr << "                  species::splitter\n";
    std::cerr << "  -m <mode>       Current accumulation in the push / move / deposit kernels:\n";
    std::cerr << "                  'fixed64' (default, 64 bit fixed point with 2 x 32 bit atomics\n";
    std::cerr << "                  and carry, contributions >= 1.5e-8 |q| are summed exactly) or\n";
    std::cerr << "                  'float' (float atomics), see species::deposit\n";
    std::cerr << "  -c              Count trajectory segments (prints the average number\n";
    std::cerr << "                  of segments per particle push)\n";
    std::cerr << "  -b <blocks>     Minimum number of move / deposit blocks per SM requested\n";
    std::cerr << "                  from the compiler (__launch_bounds__): 0 (compiler\n";
    std::cerr << "                  choice), 4, 5 or 6. Defaults to 5, see\n";
    std::cerr << "                  species::opt_move_sm_blocks. Only used by the move only\n";
    std::cerr << "                  kernel (no field push), not by weibel or lwfa\n";
    std::cerr << "  -k <threads>    Block size of the fused push / move / deposit kernel:\n";
    std::cerr << "                  256, 384 or 512. Defaults to 512 (fixed64) or 384\n";
    std::cerr << "                  (float), see species::opt_push_block()\n";
    std::cerr << "  -w <mode>       Moving window shift of E and B (lwfa): 'yee' (default, in\n";
    std::cerr << "                  the Yee kernels) or 'shift' (x_shift_left() and guard\n";
    std::cerr << "                  cell update), see emf::yee_shift\n";
    std::cerr << "  -f <mode>       Current filter along x (lwfa): 'fused' (default, all passes\n";
    std::cerr << "                  in one kernel, if possible), 'xgc' (one kernel per pass,\n";
    std::cerr << "                  only the x guard cells updated between passes) or 'pass'\n";
    std::cerr << "                  (one kernel per pass, all guard cells updated), see\n";
    std::cerr << "                  current::filter_mode\n";
    std::cerr << '\n';
    std::cerr << "Available tests: weibel, lwfa, gc\n";
}

/**
 * @brief Parses a "x,y" pair of positive integers
 *
 * @return true on success
 */
bool parse_uint2( char const * str, uint2 & v ) {
    unsigned int x, y;
    char extra;
    if ( std::sscanf( str, " %u , %u %c", &x, &y, &extra ) != 2 ) return false;
    if ( x == 0 || y == 0 ) return false;
    v = make_uint2( x, y );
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
    while ( ( c = getopt( argc, argv, "hst:p:g:T:n:d:x:m:cb:k:w:f:" ) ) != -1 ) {
        bool ok = true;
        switch ( c ) {
        case 't':
            test = optarg;
            break;
        case 'p':
            ok = parse_uint2( optarg, opt.partition );
            break;
        case 'g':
            ok = parse_uint2( optarg, opt.ntiles );
            break;
        case 'T':
            ok = parse_uint2( optarg, opt.tile_dims );
            break;
        case 'n':
            opt.imax = std::atoi( optarg );
            ok = opt.imax > 0;
            break;
        case 'd':
            opt.ndump = std::atoi( optarg );
            ok = opt.ndump >= 0;
            break;
        case 'x':
            if ( std::string( optarg ) == "cases" ) opt.split = em2d::species::splitter::cases;
            else if ( std::string( optarg ) == "ordered" ) opt.split = em2d::species::splitter::ordered;
            else ok = false;
            break;
        case 'm':
            if ( std::string( optarg ) == "float" ) opt.deposit = em2d::species::deposit::fp32;
            else if ( std::string( optarg ) == "fixed64" ) opt.deposit = em2d::species::deposit::fixed64;
            else ok = false;
            break;
        case 'c':
            opt.count_seg = true;
            break;
        case 'b':
            opt.min_blocks = std::atoi( optarg );
            ok = opt.min_blocks == 0 || ( opt.min_blocks >= 4 && opt.min_blocks <= 6 );
            break;
        case 'k':
            opt.push_block = std::atoi( optarg );
            ok = opt.push_block == 256 || opt.push_block == 384 || opt.push_block == 512;
            break;
        case 'w':
            if ( std::string( optarg ) == "yee" ) opt.yee_shift = true;
            else if ( std::string( optarg ) == "shift" ) opt.yee_shift = false;
            else ok = false;
            break;
        case 'f':
            if ( std::string( optarg ) == "fused" ) opt.filter = em2d::current::filter_impl::x_fused;
            else if ( std::string( optarg ) == "xgc" ) opt.filter = em2d::current::filter_impl::x_gc;
            else if ( std::string( optarg ) == "pass" ) opt.filter = em2d::current::filter_impl::pass;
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
    if ( static_cast<int>( opt.partition.x * opt.partition.y ) != mpi::size() ) {
        if ( mpi::root() ) {
            std::cerr << "Parallel partition " << opt.partition << " does not match the number of MPI processes ("
                      << mpi::size() << "), use -p px,py\n";
        }
        mpi::abort( 1 );
    }

    // Print information about the environment
    if ( ! silent ) em2d::sys_info();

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
