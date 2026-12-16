/**
 * @file main.cu
 * @brief em2ds simulation driver
 *
 * @details Runs a simulation test / benchmark, selected on the command line.
 *          The unit tests are in test.cu (`make test`). The parallel
 *          partition is always (1, P), where P is the number of MPI
 *          processes (cuFFTMp slab distribution along y).
 *
 *          Example: 2D Weibel instability on 1 GPU
 *
 *              ./zpic -t weibel
 *
 *          Example: 2D Weibel instability, 4 processes sharing 1 GPU
 *
 *              ./mpgrun 4 ./zpic -t weibel
 *
 *          See `./zpic -h` for all options.
 */

#include <unistd.h> // For getopt
#include <iostream>
#include <cstdio>
#include <string>

#include "core/gpu.cuh"
#include "core/vec_types.cuh"
#include "parallel/mpi.hpp"
#include "util/term.hpp"
#include "util/timer.hpp"

#include "em2ds.hpp"
#include "grid/fft.cuh"

/**
 * @brief Name of a current / charge deposit mode (-m option)
 */
char const * deposit_name( em2ds::species::deposit const d ) {
    switch( d ) {
        case em2ds::species::deposit::fp32: return "float";
        case em2ds::species::deposit::fixed64: return "fixed64";
    }
    return "unknown";
}

/**
 * @brief Description of the fused push / move / deposit block size (-k option)
 */
std::string push_block_name( int const push_block, em2ds::species::deposit const d ) {
    if ( push_block <= 0 ) return std::to_string( em2ds::species::opt_push_block( d ) ) + " (default)";
    return std::to_string( push_block );
}

/**
 * @brief Simulation parameters from the command line
 *
 */
struct run_options {
    /// @brief Global number of tiles (0,0 - test default)
    uint2 ntiles = make_uint2( 0, 0 );
    /// @brief Tile size (0,0 - test default)
    uint2 tile_dims = make_uint2( 0, 0 );
    /// @brief Number of iterations (0 - test default)
    int imax = 0;
    /// @brief Diagnostic output interval (-1 - test default, 0 - none)
    int ndump = -1;
    /// @brief Current / charge accumulation in the move / deposit kernel
    em2ds::species::deposit deposit = em2ds::species::deposit::fixed64;
    /// @brief Block size of the fused push / move / deposit kernel (0 - species default)
    int push_block = 0;

    /// @brief Sets the current / charge deposit options of a species
    void set_deposit( em2ds::species & sp ) const {
        sp.deposit_type = deposit;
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
 * @param timer     Timer
 */
void report( em2ds::simulation & sim, timer::clock & timer ) {
    auto const nmove = sim.get_nmove();
    if ( sim.parallel.root() ) {
        std::cout << "Simulation complete at i = " << sim.get_iter() << '\n';
        auto const time = timer.elapsed( timer::units::s );
        std::cout << "Elapsed time: " << time << " s\n";
        // The benchmark script reads the value after "Performance:"
        std::cout << "Performance: " << nmove / time / 1.e9 << " GPart/s\n";
    }
}

/**
 * @brief 2D spectral Weibel instability (benchmark)
 *
 * @details Same parameters as the em2d Weibel test: counter-streaming
 *          electron / positron beams (u_fl = ±0.6 along z, u_th = 0.1,
 *          thermal_corr), Euler-Rodrigues pusher, periodic boundaries.
 *          Cells are 0.1 on each side, dt = 0.07; the tile size is 32 x 32
 *          and there are 8 x 8 particles per cell per species. With the
 *          default 16 x 16 tiles the grid is 512 x 512 cells (2^24
 *          particles per species), and the default number of iterations is
 *          500.
 *
 * @note The energy diagnostic is computed on the first and last iterations
 *       (see simulation::advance()), and printed after them.
 *
 * @note Diagnostics (B field, species charge and the electron ux-uy
 *       phasespace) are saved every `-d ndump` iterations (default 0, i.e.
 *       none, for benchmarking). When enabled, the diagnostic output is
 *       included in the timing.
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
    float  const dt  = 0.07;

    if ( ntiles.y % mpi::size() != 0 ) {
        if ( mpi::root() )
            std::cerr << "The number of y tiles (" << ntiles.y << ") must be divisible by the number of"
                         " MPI processes (" << mpi::size() << "), aborting...\n";
        mpi::abort( 1 );
    }

    // The FFTs require a (1, P) partition
    uint2 const partition = make_uint2( 1, mpi::size() );
    em2ds::simulation sim( ntiles, tile_dims, box, dt, partition );

    uint2 const ppc = make_uint2( 8, 8 );

    em2ds::species electrons( "electrons", -1.0f, ppc );
    electrons.set_udist(
        em2ds::udist::thermal_corr(
            make_float3( 0.1, 0.1, 0.1 ),
            make_float3( 0, 0, 0.6 )
        )
    );
    electrons.push_type = em2ds::species::pusher::euler;
    opt.set_deposit( electrons );

    sim.add_species( electrons );

    em2ds::species positrons( "positrons", +1.0f, ppc );
    positrons.set_udist(
        em2ds::udist::thermal_corr(
            make_float3( 0.1, 0.1, 0.1 ),
            make_float3( 0, 0, -0.6 )
        )
    );
    positrons.push_type = em2ds::species::pusher::euler;
    opt.set_deposit( positrons );

    sim.add_species( positrons );

    // global_np() is a collective operation
    uint64_t const np = electrons.global_np() + positrons.global_np();

    if ( sim.parallel.root() ) {
        std::cout << ansi::bold << "Running 2D spectral Weibel test" << ansi::reset << '\n';
        std::cout << "MPI partition    : " << partition << '\n';
        std::cout << "Global tiles     : " << ntiles << '\n';
        std::cout << "Tile size        : " << tile_dims << '\n';
        std::cout << "Global grid      : " << gnx << '\n';
        std::cout << "Particles / cell : " << ppc << " (per species)\n";
        std::cout << "Total particles  : " << np << '\n';
        std::cout << "dt               : " << dt << '\n';
        std::cout << "Iterations       : " << imax << '\n';
        std::cout << "Deposit          : " << deposit_name( opt.deposit ) << '\n';
        std::cout << "Push block size  : " << push_block_name( opt.push_block, opt.deposit ) << '\n';
        std::cout << "Diagnostics      : ";
        if ( ndump > 0 ) std::cout << "every " << ndump << " iterations\n";
        else std::cout << "none\n";
    }

    auto diag = [ & sim, & electrons, & positrons ]( ) {
        sim.emf.save( em2ds::emf::quantity::b, fcomp::x );
        sim.emf.save( em2ds::emf::quantity::b, fcomp::y );
        sim.emf.save( em2ds::emf::quantity::b, fcomp::z );
        electrons.save_charge();
        positrons.save_charge();
        electrons.save_phasespace(
            em2ds::phasespace::quantity::ux, make_float2( -2, 2 ), 256,
            em2ds::phasespace::quantity::uy, make_float2( -2, 2 ), 256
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

    report( sim, timer );
}

/**
 * @brief Print command line help
 *
 * @param argv0     Program name (from argv[0])
 */
void cli_help( char * argv0 ) {
    std::cerr << "Usage: " << argv0 << " [-h] [-s] [-t name] [-g nx,ny] [-T tx,ty] [-n iter]\n";
    std::cerr << "       [-d ndump] [-m fixed64|float] [-k threads]\n";
    std::cerr << '\n';
    std::cerr << "Options:\n";
    std::cerr << "  -h              Display this message and exit\n";
    std::cerr << "  -s              Silence information about MPI / CUDA device\n";
    std::cerr << "  -t <name>       Name of the test to run. Defaults to 'weibel'\n";
    std::cerr << "  -g <nx,ny>      Global number of tiles. Defaults to '16,16' (weibel).\n";
    std::cerr << "                  ny must be divisible by the number of MPI processes\n";
    std::cerr << "  -T <tx,ty>      Tile size (cells). Defaults to '32,32'\n";
    std::cerr << "  -n <iter>       Number of iterations. Defaults to 500 (weibel)\n";
    std::cerr << "  -d <ndump>      Diagnostic output interval, 0 disables diagnostics.\n";
    std::cerr << "                  Defaults to 0 (weibel)\n";
    std::cerr << "  -m <mode>       Current / charge accumulation in the push / move / deposit kernels:\n";
    std::cerr << "                  'fixed64' (default, 64 bit fixed point with 2 x 32 bit atomics\n";
    std::cerr << "                  and carry, contributions >= 1.5e-8 |q| are summed exactly) or\n";
    std::cerr << "                  'float' (float atomics), see species::deposit\n";
    std::cerr << "  -k <threads>    Block size of the fused push / move / deposit kernel:\n";
    std::cerr << "                  256, 384 or 512. Defaults to 512 (fixed64) or 384\n";
    std::cerr << "                  (float), see species::opt_push_block()\n";
    std::cerr << '\n';
    std::cerr << "The parallel partition is always (1, P), with P the number of MPI\n";
    std::cerr << "processes.\n";
    std::cerr << '\n';
    std::cerr << "Available tests: weibel\n";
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
    while ( ( c = getopt( argc, argv, "hst:g:T:n:d:m:k:" ) ) != -1 ) {
        bool ok = true;
        switch ( c ) {
        case 't':
            test = optarg;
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
        case 'm':
            if ( std::string( optarg ) == "float" ) opt.deposit = em2ds::species::deposit::fp32;
            else if ( std::string( optarg ) == "fixed64" ) opt.deposit = em2ds::species::deposit::fixed64;
            else ok = false;
            break;
        case 'k':
            opt.push_block = std::atoi( optarg );
            ok = opt.push_block == 256 || opt.push_block == 384 || opt.push_block == 512;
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

    // Print information about the environment
    if ( ! silent ) em2ds::sys_info();

    // Initialize NVSHMEM (required by cuFFTMp)
    grid::fft::init();

    if ( test == "weibel" ) {
        test_weibel( opt );
    } else {
        if ( mpi::root() )
            std::cerr << "Unknown test '" << test << "', aborting...\n";
        mpi::abort( 1 );
    }

    // All simulation objects (symmetric allocations) are out of scope
    grid::fft::cleanup();

    // Finalize the MPI environment
    mpi::finalize();

    return 0;
}
