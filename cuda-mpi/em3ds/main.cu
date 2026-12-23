/**
 * @file main.cu
 * @brief em3ds simulation driver
 *
 * @details Runs a simulation test / benchmark, selected on the command line.
 *          The unit tests are in test.cu (`make test`). The parallel
 *          partition is always (1, 1, P), where P is the number of MPI
 *          processes (cuFFTMp slab distribution).
 *
 *          Example: 3D Weibel instability on 1 GPU
 *
 *              ./zpic -t weibel
 *
 *          Example: 3D Weibel instability, 4 processes sharing 1 GPU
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

#include "em3ds.hpp"
#include "grid/fft3d.cuh"

/**
 * @brief Name of a current / charge deposit mode (-m option)
 */
char const * deposit_name( em3ds::species::deposit const d ) {
    switch( d ) {
        case em3ds::species::deposit::fp32: return "float";
        case em3ds::species::deposit::fixed64: return "fixed64";
    }
    return "unknown";
}

/**
 * @brief Simulation parameters from the command line
 *
 */
struct run_options {
    /// @brief Global number of tiles (0,0,0 - test default)
    uint3 ntiles = make_uint3( 0, 0, 0 );
    /// @brief Number of iterations (0 - test default)
    int imax = 0;
    /// @brief Diagnostic output interval (-1 - test default, 0 - none)
    int ndump = -1;
    /// @brief Current / charge accumulation in the move / deposit kernel
    em3ds::species::deposit deposit = em3ds::species::deposit::fixed64;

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
 * @param timer     Timer (timed iterations only)
 * @param nmove0    Number of particles moved before the timer was started
 */
void report( em3ds::simulation & sim, timer::clock & timer, uint64_t const nmove0 ) {
    auto const nmove = sim.get_nmove() - nmove0;
    if ( sim.parallel.root() ) {
        std::cout << "Simulation complete at i = " << sim.get_iter() << '\n';
        auto const time = timer.elapsed( timer::units::s );
        std::cout << "Elapsed time: " << time << " s\n";
        // The benchmark script reads the value after "Performance:"
        std::cout << "Performance: " << nmove / time / 1.e9 << " GPart/s\n";
    }
}

/**
 * @brief 3D Weibel instability (benchmark)
 *
 * @details Same parameters as the em3d Weibel test: counter-streaming
 *          electron / positron beams (u_fl = ±0.6 along z, u_th = 0.1,
 *          thermal_corr), Euler-Rodrigues pusher, periodic boundaries.
 *          Cells are 0.1 on each side; the tile size is 8^3 and there are 2^3
 *          particles per cell per species. With the default 16^3 tiles the
 *          grid is 128^3 cells (2^24 particles per species), and the default
 *          number of iterations is 500.
 *
 * @note dt = 0.05: the em2ds test uses dt = 0.07, which is above the 3D
 *       Courant limit for these cells (0.1 / sqrt(3) ~ 0.0577)
 *
 * @note The first energy diagnostic is printed after 1 iteration: the
 *       particle kinetic energy is computed in the push, so it is only
 *       available after the first iteration. Comparing it with the final
 *       value checks energy conservation. The first iteration is not timed.
 *
 * @note Diagnostics (B field, fB, species charge and the electron uy-uz
 *       phasespace) are saved every `-d ndump` iterations (default 0, i.e.
 *       none, for benchmarking). When enabled, the diagnostic output is
 *       included in the timing.
 *
 * @param opt   Run options
 */
void test_weibel( run_options const & opt ) {

    // Create simulation box
    uint3 const ntiles    = opt.get_ntiles( make_uint3( 16, 16, 16 ) );
    uint3 const tile_dims = make_uint3( 8, 8, 8 );
    int   const imax      = opt.get_imax( 500 );
    int   const ndump     = opt.get_ndump( 0 );
    uint3 const gnx       = ntiles * tile_dims;

    float3 const box = make_float3( gnx.x * 0.1f, gnx.y * 0.1f, gnx.z * 0.1f );
    double const dt  = 0.05;

    if ( ntiles.z % mpi::size() != 0 ) {
        if ( mpi::root() )
            std::cerr << "The number of z tiles (" << ntiles.z << ") must be divisible by the number of"
                         " MPI processes (" << mpi::size() << "), aborting...\n";
        mpi::abort( 1 );
    }

    em3ds::simulation sim( ntiles, tile_dims, box, dt );

    uint3 const ppc = make_uint3( 2, 2, 2 );

    em3ds::species electrons( "electrons", -1.0f, ppc );
    electrons.set_udist(
        em3ds::udist::thermal_corr(
            make_float3( 0.1, 0.1, 0.1 ),
            make_float3( 0, 0, 0.6 )
        )
    );
    electrons.push_type = em3ds::species::pusher::euler;
    electrons.deposit_type = opt.deposit;

    sim.add_species( electrons );

    em3ds::species positrons( "positrons", +1.0f, ppc );
    positrons.set_udist(
        em3ds::udist::thermal_corr(
            make_float3( 0.1, 0.1, 0.1 ),
            make_float3( 0, 0, -0.6 )
        )
    );
    positrons.push_type = em3ds::species::pusher::euler;
    positrons.deposit_type = opt.deposit;

    sim.add_species( positrons );

    sim.init();

    uint64_t const np = electrons.global_np() + positrons.global_np();

    if ( sim.parallel.root() ) {
        std::cout << ansi::bold << "Running 3D spectral Weibel test" << ansi::reset << '\n';
        std::cout << "MPI partition    : " << sim.parallel.dims << '\n';
        std::cout << "Global tiles     : " << ntiles << '\n';
        std::cout << "Tile size        : " << tile_dims << '\n';
        std::cout << "Global grid      : " << gnx << '\n';
        std::cout << "Particles / cell : " << ppc << " (per species)\n";
        std::cout << "Total particles  : " << np << '\n';
        std::cout << "dt               : " << dt << '\n';
        std::cout << "Iterations       : " << imax << '\n';
        std::cout << "Deposit          : " << deposit_name( opt.deposit ) << '\n';
        if ( ndump > 0 ) std::cout << "Diagnostics every: " << ndump << " iterations\n";
    }

    // Diagnostic output
    auto diag = [ & ]( ) {
        sim.emf.save( em3ds::emf::quantity::b, fcomp::x );
        sim.emf.save( em3ds::emf::quantity::b, fcomp::y );
        sim.emf.save( em3ds::emf::quantity::b, fcomp::z );
        sim.emf.save( em3ds::emf::quantity::fb, fcomp::x );

        electrons.save_charge();
        positrons.save_charge();

        electrons.save_phasespace(
            em3ds::phasespace::quantity::uy, make_float2( -1.5, 1.5 ), 256,
            em3ds::phasespace::quantity::uz, make_float2( -1.5, 1.5 ), 256
        );
    };

    if ( ndump > 0 ) diag();

    // First iteration (not timed), with the energy diagnostic (energies at
    // n = 0)
    sim.advance( true );
    sim.energy_info();
    uint64_t const nmove0 = sim.get_nmove();

    // Run simulation
    timer::clock timer;
    timer.start();

    // The energy diagnostic is also computed on the last iteration
    while ( sim.get_iter() < static_cast<unsigned int>( imax ) ) {
        sim.advance( sim.get_iter() + 1 == static_cast<unsigned int>( imax ) );
        if ( ndump > 0 && sim.get_iter() % ndump == 0 ) diag();
    }

    timer.stop();

    sim.energy_info();

    report( sim, timer, nmove0 );
}

/**
 * @brief Print command line help
 *
 * @param argv0     Program name (from argv[0])
 */
void cli_help( char * argv0 ) {
    std::cerr << "Usage: " << argv0 << " [-h] [-s] [-t name] [-g nx,ny,nz] [-n iter] [-d ndump]\n";
    std::cerr << "       [-m fixed64|float]\n";
    std::cerr << '\n';
    std::cerr << "Options:\n";
    std::cerr << "  -h              Display this message and exit\n";
    std::cerr << "  -s              Silence information about MPI / CUDA device\n";
    std::cerr << "  -t <name>       Name of the test to run. Defaults to 'weibel'\n";
    std::cerr << "  -g <nx,ny,nz>   Global number of tiles. Defaults to '16,16,16' (weibel).\n";
    std::cerr << "                  nz must be divisible by the number of MPI processes\n";
    std::cerr << "  -n <iter>       Number of iterations. Defaults to 500 (weibel)\n";
    std::cerr << "  -d <ndump>      Diagnostic output interval, 0 disables diagnostics.\n";
    std::cerr << "                  Defaults to 0 (weibel)\n";
    std::cerr << "  -m <mode>       Current / charge accumulation in the move / deposit kernel:\n";
    std::cerr << "                  'fixed64' (default, 64 bit fixed point with 2 x 32 bit atomics\n";
    std::cerr << "                  and carry, contributions >= 1.5e-8 |q| are summed exactly) or\n";
    std::cerr << "                  'float' (float atomics, slower), see species::deposit\n";
    std::cerr << '\n';
    std::cerr << "The parallel partition is always (1, 1, P), with P the number of MPI\n";
    std::cerr << "processes.\n";
    std::cerr << '\n';
    std::cerr << "Available tests: weibel\n";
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
    while ( ( c = getopt( argc, argv, "hst:g:n:d:m:" ) ) != -1 ) {
        bool ok = true;
        switch ( c ) {
        case 't':
            test = optarg;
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
            if ( std::string( optarg ) == "float" ) opt.deposit = em3ds::species::deposit::fp32;
            else if ( std::string( optarg ) == "fixed64" ) opt.deposit = em3ds::species::deposit::fixed64;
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

    // Print information about the environment
    if ( ! silent ) em3ds::sys_info();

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
