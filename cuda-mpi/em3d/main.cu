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

#include "em3d.hpp"

/**
 * @brief Simulation parameters from the command line
 *
 */
struct run_options {
    /// @brief Parallel partition
    uint3 partition = make_uint3( 1, 1, 1 );
    /// @brief Global number of tiles
    uint3 ntiles = make_uint3( 16, 16, 16 );
    /// @brief Number of iterations
    int imax = 500;
    /// @brief Count trajectory segments
    bool count_seg = false;
};

/**
 * @brief 3D Weibel instability (benchmark)
 *
 * @details 3D version of the em2d Weibel test: counter-streaming electron /
 *          positron beams (u_fl = ±0.6 along z, u_th = 0.1, thermal_corr),
 *          Euler-Rodrigues pusher, periodic boundaries. Cells are 0.1 on
 *          each side; the tile size is 8^3 and there are 2^3 particles per
 *          cell per species. With the default 16^3 tiles the grid is 128^3
 *          cells (2^24 particles per species).
 *
 * @note dt = 0.05: the 2D test uses dt = 0.07, which is above the 3D Courant
 *       limit for these cells (0.1 / sqrt(3) ~ 0.0577)
 *
 * @param opt   Run options
 */
void test_weibel( run_options const & opt ) {

    // Create simulation box
    uint3 const ntiles    = opt.ntiles;
    uint3 const tile_dims = make_uint3( 8, 8, 8 );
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
        std::cout << "Iterations       : " << opt.imax << '\n';
    }

    sim.energy_info();

    // Run simulation
    timer::clock timer;
    timer.start();

    while ( sim.get_iter() < static_cast<unsigned int>( opt.imax ) ) {
        sim.advance();
    }

    timer.stop();

    sim.energy_info();

    auto const nmove = sim.get_nmove();
    auto const nseg  = ( opt.count_seg ) ? sim.get_nseg() : 0;
    if ( sim.parallel.root() ) {
        if ( opt.count_seg ) {
            std::cout << "Segments / particle push: " << static_cast<double>( nseg ) / nmove << '\n';
        }
        std::cout << "Simulation complete at i = " << sim.get_iter() << '\n';
        auto const time = timer.elapsed( timer::units::s );
        std::cout << "Elapsed time: " << time << " s\n";
        // The benchmark script reads the value after "Performance:"
        std::cout << "Performance: " << nmove / time / 1.e9 << " GPart/s\n";
    }
}

/**
 * @brief Print command line help
 *
 * @param argv0     Program name (from argv[0])
 */
void cli_help( char * argv0 ) {
    std::cerr << "Usage: " << argv0 << " [-h] [-s] [-t name] [-p px,py,pz] [-g nx,ny,nz] [-n iter]\n";
    std::cerr << "       [-c]\n";
    std::cerr << '\n';
    std::cerr << "Options:\n";
    std::cerr << "  -h              Display this message and exit\n";
    std::cerr << "  -s              Silence information about MPI / CUDA device\n";
    std::cerr << "  -t <name>       Name of the test to run. Defaults to 'weibel'\n";
    std::cerr << "  -p <px,py,pz>   Parallel partition, must match the number of MPI\n";
    std::cerr << "                  processes. Defaults to '1,1,1'\n";
    std::cerr << "  -g <nx,ny,nz>   Global number of tiles. Defaults to '16,16,16'\n";
    std::cerr << "  -n <iter>       Number of iterations. Defaults to 500\n";
    std::cerr << "  -c              Count trajectory segments (prints the average number\n";
    std::cerr << "                  of segments per particle push)\n";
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
    while ( ( c = getopt( argc, argv, "hst:p:g:n:c" ) ) != -1 ) {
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
        case 'c':
            opt.count_seg = true;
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
    } else {
        if ( mpi::root() )
            std::cerr << "Unknown test '" << test << "', aborting...\n";
        mpi::abort( 1 );
    }

    // Finalize the MPI environment
    mpi::finalize();

    return 0;
}
