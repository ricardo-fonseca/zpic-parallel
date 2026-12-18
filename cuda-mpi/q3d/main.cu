/**
 * @file main.cu
 * @brief q3d simulation driver
 *
 * @details Runs a simulation test / benchmark, selected on the command line.
 *          The unit tests are in test.cu (`make test`).
 *
 *          Example: LWFA (2 modes, laser, moving window) on 1 GPU
 *
 *              ./zpic -t lwfa
 *
 *          Example: PWFA (1 mode, beam driver), 4 processes sharing 1 GPU
 *
 *              ./mpgrun 4 ./zpic -t pwfa -p 2,2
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

#include "q3d.hpp"
#include "laser.hpp"

/**
 * @brief Simulation parameters from the command line
 *
 */
struct run_options {
    /// @brief Parallel partition (0,0 - automatic, see get_partition())
    uint2 partition = make_uint2( 0, 0 );
    /// @brief Global number of tiles (0,0 - test default)
    uint2 ntiles = make_uint2( 0, 0 );
    /// @brief Tile size (0,0 - test default)
    uint2 tile_dims = make_uint2( 0, 0 );
    /// @brief Number of iterations (0 - test default)
    int imax = 0;
    /// @brief Diagnostic output interval (-1 - test default, 0 - none)
    int ndump = -1;
    /// @brief Current accumulation in the move / deposit kernels
    q3d::species::deposit deposit = q3d::species::deposit::fixed64;

    /// @brief Fused push / move / deposit kernel block size (0 - default)
    int push_block = 0;
    /// @brief Use the fused push / move / deposit kernel (if possible)
    bool fused = true;
    /// @brief Tracking of the particles leaving their tiles in the move kernels
    q3d::species::exit_track track = q3d::species::default_exit_track;
    /// @brief Trajectory splitter used by the current deposit
    q3d::species::splitter split = q3d::species::default_splitter;
    /// @brief Implementation of the current filter along z
    q3d::current::filter_impl filter = q3d::current::filter_impl::z_fused;
    /// @brief Moving window field shift in the Yee kernels (see emf::yee_shift)
    bool yee_shift = true;

    /// @brief Sets the current deposit and push options of a species
    void set_deposit( q3d::species & sp ) const {
        sp.deposit_type = deposit;
        sp.push_block   = push_block;
        sp.fused_push   = fused;
        sp.tile_exit_mode = track;
        sp.split_type = split;
    }

    /// @brief Global number of tiles, using `def` if not set
    uint2 get_ntiles( uint2 const def ) const { return ( ntiles.x > 0 ) ? ntiles : def; }
    /// @brief Tile size, using `def` if not set
    uint2 get_tile_dims( uint2 const def ) const { return ( tile_dims.x > 0 ) ? tile_dims : def; }
    /// @brief Number of iterations, using `def` if not set
    int get_imax( int const def ) const { return ( imax > 0 ) ? imax : def; }
    /// @brief Diagnostic output interval, using `def` if not set
    int get_ndump( int const def ) const { return ( ndump >= 0 ) ? ndump : def; }

    /**
     * @brief Parallel partition: the -p value, or (MPI_Dims_create) a 2D
     *        partition of all MPI processes
     *
     * @note Aborts if the partition does not match the number of MPI
     *       processes, or has more nodes than tiles along a direction
     */
    uint2 get_partition( uint2 const ntiles ) const {
        uint2 p = partition;
        if ( p.x == 0 ) {
            int dims[2] = { 0, 0 };
            MPI_Dims_create( mpi::size(), 2, dims );
            p = make_uint2( dims[0], dims[1] );
        }
        if ( static_cast<int>( p.x * p.y ) != mpi::size() ) {
            if ( mpi::root() )
                std::cerr << "Partition " << p << " does not match the number of MPI processes ("
                          << mpi::size() << "), aborting...\n";
            mpi::abort( 1 );
        }
        if ( p.x > ntiles.x || p.y > ntiles.y ) {
            if ( mpi::root() )
                std::cerr << "Partition " << p << " has more nodes than tiles " << ntiles
                          << " along a direction, aborting...\n";
            mpi::abort( 1 );
        }
        return p;
    }
};

/**
 * @brief Runs the simulation loop (moving window), with the energy
 *        diagnostic on the first and last iterations, and diagnostics every
 *        `ndump` iterations
 *
 * @details The plasma enters the box through the moving window, so the
 *          performance is only measured once the plasma has filled the box:
 *          the timer starts (and the particle push counter is sampled) at the
 *          first iteration with t >= `t_fill`, and the pushes before it are
 *          discounted. For a plasma starting at z_p, the window (moving at c
 *          from t = 0) is full of plasma at t = z_p. Diagnostics after that point are included in
 *          the timing. If the run ends before t_fill the whole run is timed.
 *
 * @param sim       Simulation
 * @param imax      Number of iterations
 * @param ndump     Diagnostic interval (0 - none)
 * @param t_fill    Simulation time at which the plasma fills the box (z_p)
 * @param diag      Diagnostic function
 */
template< class F >
void run( q3d::simulation & sim, int const imax, int const ndump, double const t_fill, F diag ) {

    timer::clock timer;
    timer.start();

    // Particle pushes and iteration at the start of the timing
    uint64_t nmove0 = 0;
    unsigned int n0 = 0;
    bool timing = false;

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

    // The timer uses CUDA events (GPU timeline)
    timer.stop();
    uint64_t const nmove = sim.get_nmove( true );

    if ( ndump > 0 ) diag();

    sim.energy_info();

    if ( sim.parallel.root() ) {
        std::cout << "Simulation complete at i = " << sim.get_iter()
                  << ", t = " << sim.get_t() << '\n';
        if ( timing ) {
            std::cout << "Timing from i = " << n0 << " (t = " << n0 * ( sim.get_t() / sim.get_iter() )
                      << " >= " << t_fill << ", plasma fills the box), "
                      << sim.get_iter() - n0 << " iterations\n";
        } else {
            std::cout << "(*warning*) The run ends before t = " << t_fill
                      << " (plasma fills the box), timing the whole run\n";
        }
        auto const time = timer.elapsed( timer::units::s );
        std::cout << "Elapsed time: " << time << " s\n";
        // The benchmark script reads the value after "Performance:"
        std::cout << "Performance: " << ( nmove - nmove0 ) / time / 1.e9 << " GPart/s\n";
    }
}

/**
 * @brief Name of a current deposit mode (-m option)
 */
std::string deposit_name( q3d::species::deposit const d ) {
    switch( d ) {
        case q3d::species::deposit::fp32: return "float";
        case q3d::species::deposit::fixed64:
            return "fixed64 (" + std::to_string( q3d::species::deposit_fixed64_bits ) + " bits)";
    }
    return "unknown";
}

/**
 * @brief Prints the common run information (root only)
 */
void print_info( char const * name, q3d::simulation & sim, int const nmodes, uint2 const partition,
    uint2 const ntiles, uint2 const tile_dims, uint3 const ppc, uint64_t const np, float const dt,
    int const imax, int const ndump, run_options const & opt ) {

    if ( ! sim.parallel.root() ) return;
    std::cout << ansi::bold << "Running q3d " << name << " test" << ansi::reset << '\n';
    std::cout << "Modes            : " << nmodes << '\n';
    std::cout << "MPI partition    : " << partition << '\n';
    std::cout << "Global tiles     : " << ntiles << '\n';
    std::cout << "Tile size        : " << tile_dims << '\n';
    std::cout << "Global grid      : " << ntiles * tile_dims << '\n';
    std::cout << "Particles / cell : " << ppc << " (z, r, θ, per species)\n";
    std::cout << "Total particles  : " << np << '\n';
    std::cout << "dt               : " << dt << '\n';
    std::cout << "Deposit          : " << deposit_name( opt.deposit ) << '\n';
    std::cout << "Push / move      : ";
    if ( ! opt.fused ) std::cout << "push + move kernels\n";
    else if ( nmodes > 2 ) std::cout << "push + move kernels (nmodes > 2)\n";
    else std::cout << "fused kernel, block " << ( ( opt.push_block > 0 ) ? opt.push_block :
        q3d::species::opt_push_block( opt.deposit ) ) << " (if it fits in shared memory)\n";
    std::cout << "Splitter         : ";
    switch( opt.split ) {
        case q3d::species::splitter::ordered:      std::cout << "ordered (unrolled)\n"; break;
        case q3d::species::splitter::ordered_loop: std::cout << "ordered (loop)\n"; break;
        default: std::cout << "cases\n";
    }
    std::cout << "Tile exit        : ";
    switch( opt.track ) {
        case q3d::species::exit_track::loop:  std::cout << "tracked in the particle loop"; break;
        case q3d::species::exit_track::after: std::cout << "tracked after the particle loop"; break;
        default: std::cout << "not tracked (bnd_check() in the sort)";
    }
    std::cout << " (always bnd_check() with reflecting boundaries)\n";
    std::cout << "Current filter   : ";
    if ( sim.current.get_filter().empty() ) std::cout << "none\n";
    else if ( sim.current.get_filter().get_dirs() != q3d::filter::axis::z ) std::cout << "one kernel per pass\n";
    else if ( sim.current.filter_fused() ) std::cout << "z, " << sim.current.get_filter().get_passes().size()
        << " passes, fused kernel\n";
    else std::cout << "z, " << sim.current.get_filter().get_passes().size() << " passes, one kernel per pass"
        << ( ( opt.filter == q3d::current::filter_impl::pass ) ? "\n" : " (z guard cells only)\n" );
    std::cout << "Window shift     : " << ( opt.yee_shift ? "in the Yee kernels\n" : "x_shift_left()\n" );
    std::cout << "Iterations       : " << imax << " (t = " << imax * double( dt ) << ")\n";
    std::cout << "Diagnostics      : ";
    if ( ndump > 0 ) std::cout << "every " << ndump << " iterations\n";
    else std::cout << "none\n";
}

/**
 * @brief Laser wakefield acceleration (2 modes, benchmark)
 *
 * @details Gaussian laser (a0 = 2, ω0 = 10, W0 = 4, linear polarization at
 *          45°) launched into a uniform plasma (step profile at z = 20.48),
 *          with a moving window and the compensated current filter along z.
 *          The default grid is 1024 x 128 cells (64 x 8 tiles of 16 x 16),
 *          box 20.48 x 12.8, 2 x 2 x 8 particles per cell, dt = 0.9 of the
 *          Courant limit, and the run goes up to t = 4 box.z. The
 *          performance is measured after the plasma fills the box, t = 20.48
 *          (= box.z for the default grid, see run()).
 *
 * @note Diagnostics (E and J, modes 0 and 1, and the electron charge) are
 *       saved every `-d ndump` iterations (default none).
 *
 * @param opt   Run options
 */
void test_lwfa( run_options const & opt ) {

    int const nmodes = 2;
    uint2  const tile_dims = opt.get_tile_dims( make_uint2( 16, 16 ) );
    uint2  const ntiles    = opt.get_ntiles( make_uint2( 1024 / tile_dims.x, 128 / tile_dims.y ) );
    uint2  const dims      = ntiles * tile_dims;
    // Cell size 0.02 x 0.1
    float2 const box       = make_float2( dims.x * 0.02f, dims.y * 0.1f );

    auto const dt = q3d::simulation::courant( nmodes, dims, box ) * 0.9f;
    int const imax  = opt.get_imax( static_cast<int>( 4 * box.x / dt ) );
    int const ndump = opt.get_ndump( 0 );

    uint2 const partition = opt.get_partition( ntiles );

    // Create simulation
    q3d::simulation sim( nmodes, ntiles, tile_dims, box, dt, partition, axis_type::moving_window );

    // Add electrons
    uint3 const ppc = make_uint3( 2, 2, 8 );
    q3d::species electrons( "electrons", -1.0f, ppc );
    // Plasma starts at z_p, it fills the (moving) box at t = z_p
    float const z_p = 20.48;
    electrons.set_density( q3d::density::step( coord::cyl::z, 1.0, z_p ) );
    electrons.push_type = q3d::species::pusher::euler;
    opt.set_deposit( electrons );
    sim.add_species( electrons );

    // Add Laser
    q3d::laser::gaussian laser;
    laser.start   = 20.0;
    laser.fwhm    = 2.0;
    laser.a0      = 2.0;
    laser.omega0  = 10.0;
    laser.W0      = 4.0;
    laser.focus   = 20.48;
    laser.sin_pol = std::sqrt(2.0)/2; laser.cos_pol = std::sqrt(2.0)/2;
    laser.add( sim.emf );

    // Set moving window and current filtering
    sim.emf.yee_shift = opt.yee_shift;
    sim.current.set_filter( q3d::filter::compensated( q3d::filter::axis::z, 4 ) );
    sim.current.filter_mode = opt.filter;

    uint64_t const np = electrons.global_np();
    print_info( "LWFA", sim, nmodes, partition, ntiles, tile_dims, ppc, np, dt, imax, ndump, opt );

    auto diag = [ & sim, & electrons ]( ) {
        for( int m = 0; m < 2; m++ ) {
            sim.emf.save(q3d::emf::quantity::e, fcomp::cyl::z, m);
            sim.emf.save(q3d::emf::quantity::e, fcomp::cyl::r, m);
            sim.emf.save(q3d::emf::quantity::e, fcomp::cyl::th, m);

            sim.current.save( fcomp::cyl::z, m );
            sim.current.save( fcomp::cyl::r, m );
            sim.current.save( fcomp::cyl::th, m );

            electrons.save_charge( m );
        }
    };

    run( sim, imax, ndump, z_p, diag );
}

/**
 * @brief Plasma wakefield acceleration (1 mode, beam driver, benchmark)
 *
 * @details Cold, ultra-relativistic (u_z = 1e6) electron beam (uniform
 *          sphere of radius 1.6 at z = 23) driving a wake in a uniform plasma
 *          (step profile at z = 40.96), with a moving window. The default grid
 *          is 256 x 256 cells (8 x 8 tiles of 32 x 32), box 25.6 x 25.6, 4 x 4
 *          x 1 particles per cell, dt = 0.9 of the Courant limit, and the run
 *          goes up to t = 5 box.z. The performance is measured after the
 *          plasma fills the box, t = 40.96 (1.6 box.z for the default grid,
 *          see run()).
 *
 * @note The initialization is not physically correct (the driver should
 *       have a Gaussian density profile and its initial self fields should be
 *       set), but it is good enough as a performance benchmark.
 * @note Diagnostics (mode 0 E, B and J, and the beam / plasma charge) are
 *       saved every `-d ndump` iterations (default none).
 *
 * @param opt   Run options
 */
void test_pwfa( run_options const & opt ) {

    // Purely cylindrical simulation
    int const nmodes = 1;

    uint2  const tile_dims = opt.get_tile_dims( make_uint2( 32, 32 ) );
    uint2  const ntiles    = opt.get_ntiles( make_uint2( 256 / tile_dims.x, 256 / tile_dims.y ) );
    uint2  const dims      = ntiles * tile_dims;
    // Cell size 0.1 x 0.1
    float2 const box       = make_float2( dims.x * 0.1f, dims.y * 0.1f );

    auto const dt = q3d::simulation::courant( nmodes, dims, box ) * 0.9f;
    int const imax  = opt.get_imax( static_cast<int>( 5 * box.x / dt ) );
    int const ndump = opt.get_ndump( 0 );

    uint2 const partition = opt.get_partition( ntiles );

    // Create simulation
    q3d::simulation sim( nmodes, ntiles, tile_dims, box, dt, partition, axis_type::moving_window );

    uint3 const ppc = make_uint3( 4, 4, 1 );

    q3d::species beam( "beam", -1.0f, ppc );
    beam.set_density( q3d::density::sphere( 1.0, float2{ 23.0, 0.0 }, 1.6 ) );
    beam.set_udist( q3d::udist::cold( float3{ 0, 0, 1e6 } ) );
    opt.set_deposit( beam );
    sim.add_species( beam );

    q3d::species plasma( "plasma", -1.0f, ppc );
    // Plasma starts at z_p, it fills the (moving) box at t = z_p
    float const z_p = 40.96;
    plasma.set_density( q3d::density::step( coord::cyl::z, 1.0, z_p ) );
    opt.set_deposit( plasma );
    sim.add_species( plasma );

    sim.emf.yee_shift = opt.yee_shift;

    // global_np() is a collective operation
    uint64_t const np = beam.global_np() + plasma.global_np();
    print_info( "PWFA", sim, nmodes, partition, ntiles, tile_dims, ppc, np, dt, imax, ndump, opt );

    auto diag = [ & sim, & beam, & plasma ]( ) {
        beam.save_charge(0);
        plasma.save_charge(0);

        sim.emf.save(q3d::emf::quantity::e, fcomp::cyl::z, 0);
        sim.emf.save(q3d::emf::quantity::e, fcomp::cyl::r, 0);
        sim.emf.save(q3d::emf::quantity::e, fcomp::cyl::th, 0);

        sim.emf.save(q3d::emf::quantity::b, fcomp::cyl::z, 0);
        sim.emf.save(q3d::emf::quantity::b, fcomp::cyl::r, 0);
        sim.emf.save(q3d::emf::quantity::b, fcomp::cyl::th, 0);

        sim.current.save( fcomp::cyl::z, 0 );
        sim.current.save( fcomp::cyl::r, 0 );
        sim.current.save( fcomp::cyl::th, 0 );
    };

    run( sim, imax, ndump, z_p, diag );
}

/**
 * @brief Print command line help
 *
 * @param argv0     Program name (from argv[0])
 */
void cli_help( char * argv0 ) {
    std::cerr << "Usage: " << argv0 << " [-h] [-s] [-t name] [-p px,py] [-g nx,ny] [-T tx,ty]\n";
    std::cerr << "       [-n iter] [-d ndump] [-m mode] [-k block] [-x mode] [-f mode] [-w mode]\n";
    std::cerr << "       [-l splitter]\n";
    std::cerr << '\n';
    std::cerr << "Options:\n";
    std::cerr << "  -h              Display this message and exit\n";
    std::cerr << "  -s              Silence information about MPI / CUDA device\n";
    std::cerr << "  -t <name>       Name of the test to run. Defaults to 'lwfa'\n";
    std::cerr << "  -p <px,py>      Parallel partition (z, r). Must match the number of MPI\n";
    std::cerr << "                  processes. Defaults to MPI_Dims_create( P, 2 )\n";
    std::cerr << "  -g <nx,ny>      Global number of tiles (z, r). Defaults to '64,8' (lwfa)\n";
    std::cerr << "                  or '8,8' (pwfa)\n";
    std::cerr << "  -T <tx,ty>      Tile size (cells). Defaults to '16,16' (lwfa) or '32,32'\n";
    std::cerr << "                  (pwfa); the default number of tiles keeps the default grid\n";
    std::cerr << "  -n <iter>       Number of iterations. Defaults to t = 4 box.z (lwfa) or\n";
    std::cerr << "                  t = 5 box.z (pwfa). The performance is measured once the\n";
    std::cerr << "                  plasma fills the box: t = 20.48 (lwfa) or 40.96 (pwfa)\n";
    std::cerr << "  -d <ndump>      Diagnostic output interval, 0 disables diagnostics.\n";
    std::cerr << "                  Defaults to 0\n";
    std::cerr << "  -m <mode>       Current accumulation in the move / deposit kernels:\n";
    std::cerr << "                  'fixed64' (default, 64 bit fixed point with 2 x 32 bit atomics\n";
    std::cerr << "                  and carry, 46 fractional bits in units of the maximum particle\n";
    std::cerr << "                  charge q_max, contributions >= 2.4e-7 q_max are summed exactly)\n";
    std::cerr << "                  or 'float' (float atomics), see species::deposit\n";
    std::cerr << "  -k <block>      Fused push / move / deposit kernel (1 or 2 modes) block size:\n";
    std::cerr << "                  128, 256, 384 or 512 (default " << q3d::species::opt_push_block( q3d::species::deposit::fixed64 )
              << " for fixed64, " << q3d::species::opt_push_block( q3d::species::deposit::fp32 ) << " for float), or 'split'\n";
    std::cerr << "                  to use separate push and move kernels\n";
    std::cerr << "  -x <mode>       Tracking of the particles leaving their tiles in the move\n";
    std::cerr << "                  kernels: 'off' (default, the sort uses bnd_check()), 'loop' (inside the\n";
    std::cerr << "                  particle loop) or 'after' (after the particle loop)\n";
    std::cerr << "  -f <mode>       Current filter along z (lwfa): 'fused' (default, all passes in\n";
    std::cerr << "                  one kernel when possible), 'zgc' (one kernel per pass, z guard\n";
    std::cerr << "                  cells updated between passes) or 'pass' (one kernel per pass,\n";
    std::cerr << "                  all guard cells and images updated between passes)\n";
    std::cerr << "  -l <splitter>   Trajectory splitter of the current deposit: 'ordered' (default,\n";
    std::cerr << "                  time ordered, unrolled loop), 'loop' (time ordered, loop not\n";
    std::cerr << "                  unrolled) or 'cases' (case by case), see species::splitter\n";
    std::cerr << "  -w <mode>       Moving window shift of E and B: 'yee' (default, in the Yee\n";
    std::cerr << "                  kernels) or 'shift' (separate shift kernel)\n";
    std::cerr << '\n';
    std::cerr << "Available tests: lwfa, pwfa\n";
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
    std::string test = "lwfa";
    int silent = 0;
    int c;
    while ( ( c = getopt( argc, argv, "hst:p:g:T:n:d:m:k:x:f:w:l:" ) ) != -1 ) {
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
            if ( std::string( optarg ) == "off" ) opt.track = q3d::species::exit_track::off;
            else if ( std::string( optarg ) == "loop" ) opt.track = q3d::species::exit_track::loop;
            else if ( std::string( optarg ) == "after" ) opt.track = q3d::species::exit_track::after;
            else ok = false;
            break;
        case 'l':
            if ( std::string( optarg ) == "cases" ) opt.split = q3d::species::splitter::cases;
            else if ( std::string( optarg ) == "ordered" ) opt.split = q3d::species::splitter::ordered;
            else if ( std::string( optarg ) == "loop" ) opt.split = q3d::species::splitter::ordered_loop;
            else ok = false;
            break;
        case 'w':
            if ( std::string( optarg ) == "yee" ) opt.yee_shift = true;
            else if ( std::string( optarg ) == "shift" ) opt.yee_shift = false;
            else ok = false;
            break;
        case 'f':
            if ( std::string( optarg ) == "fused" ) opt.filter = q3d::current::filter_impl::z_fused;
            else if ( std::string( optarg ) == "zgc" ) opt.filter = q3d::current::filter_impl::z_gc;
            else if ( std::string( optarg ) == "pass" ) opt.filter = q3d::current::filter_impl::pass;
            else ok = false;
            break;
        case 'k':
            if ( std::string( optarg ) == "split" ) opt.fused = false;
            else {
                opt.push_block = std::atoi( optarg );
                if ( opt.push_block != 128 && opt.push_block != 256 &&
                     opt.push_block != 384 && opt.push_block != 512 ) ok = false;
            }
            break;
        case 'm':
            if ( std::string( optarg ) == "float" ) opt.deposit = q3d::species::deposit::fp32;
            else if ( std::string( optarg ) == "fixed64" ) opt.deposit = q3d::species::deposit::fixed64;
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
    if ( ! silent ) q3d::sys_info();

    if ( test == "lwfa" ) {
        test_lwfa( opt );
    } else if ( test == "pwfa" ) {
        test_pwfa( opt );
    } else {
        if ( mpi::root() )
            std::cerr << "Unknown test '" << test << "', aborting...\n";
        mpi::abort( 1 );
    }

    // Finalize the MPI environment
    mpi::finalize();

    return 0;
}
