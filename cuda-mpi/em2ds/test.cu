/**
 * @file test.cu
 * @brief em2ds unit tests (built with `make test`)
 *
 * @note em2ds (cuFFTMp) only supports partitions along y: each test runs on
 *       the 1 x P partition of the number of MPI processes. Run with e.g.
 *
 *          ./mpgrun 2 ./zpic_test
 *
 * @note Modelled on cuda-mpi/em2d/test.cu; this is a starter set (energy
 *       diagnostic and current / charge deposit), the remaining tests will
 *       be added later.
 */

#include <iostream>
#include <cstdio>
#include <cstdint>
#include <vector>
#include <string>
#include <algorithm>
#include <cmath>

#include "core/gpu.cuh"
#include "parallel/mpi.hpp"
#include "parallel/partition.hpp"
#include "util/term.hpp"

#include "core/vec_types.cuh"
#include "grid/tiled2d.cuh"
#include "grid/tiled2d_vec3.cuh"
#include "grid/fft.cuh"

#include "em2ds.hpp"

/// @brief Number of failed checks on the local process
static int nerr = 0;

/// @brief Checks a condition, printing the first few failures
#define CHECK( cond, ... ) do { if ( !(cond) ) { nerr++; if ( nerr < 10 ) { \
    printf( "[%d] FAIL %s:%d: ", mpi::rank(), __FILE__, __LINE__ ); \
    printf( __VA_ARGS__ ); printf("\n"); } } } while(0)

/**
 * @brief Prints test name (root only)
 */
void test_header( std::string const & name ) {
    if ( mpi::root() ) {
        std::cout << ansi::bold << "Running " << name << "()..." << ansi::reset << std::endl;
    }
}

/**
 * @brief Reports test result (collective), returns number of errors
 */
int test_result( std::string const & name, int const nconfig ) {
    int total;
    MPI_Allreduce( &nerr, &total, 1, MPI_INT, MPI_SUM, MPI_COMM_WORLD );
    if ( mpi::root() ) {
        std::cout << "  " << name << ": " << nconfig << " configurations, "
                  << ( total ? ansi::red + "FAILED" : ansi::green + "OK" ) << ansi::reset
                  << " (" << total << " errors)\n";
    }
    nerr = 0;
    return total;
}

/**
 * @brief Partition used by the tests: 1 x P (em2ds only supports partitions
 *        along y)
 */
uint2 test_partition() {
    return make_uint2( 1, mpi::size() );
}

// -----------------------------------------------------------------------------
// Particles
// -----------------------------------------------------------------------------

/**
 * @brief Host copy of a single particle
 */
struct host_part {
    int gtile;          // Global tile id
    int idx;            // Index inside the tile
    int cell[2];        // Global cell
    float2 x;           // Position inside cell
    float3 u;           // Generalized velocity
    /// @brief Global position (cell units, node i at i)
    double X( int a ) const {
        float const xa = ( a == 0 ) ? x.x : x.y;
        return cell[a] + 0.5 + (double) xa;
    }
};

/**
 * @brief Copies the local particles to the host
 */
std::vector<host_part> host_particles( part2d::particles & p ) {
    auto v = p.view();
    uint2 const nt = p.get_local_ntiles();
    int const nlt  = nt.x * nt.y;
    std::vector<int> np( nlt ), off( nlt );
    gpu::device::memcpy_tohost( np.data(), v.tile_np, nlt );
    gpu::device::memcpy_tohost( off.data(), v.tile_offset, nlt );
    size_t size = 0;
    for( int t = 0; t < nlt; t++ ) size = std::max<size_t>( size, off[t] + np[t] );
    std::vector<int2> ix( size ); std::vector<float2> x( size ); std::vector<float3> u( size );
    if ( size ) {
        gpu::device::memcpy_tohost( ix.data(), v.ix, size );
        gpu::device::memcpy_tohost( x.data(), v.x, size );
        gpu::device::memcpy_tohost( u.data(), v.u, size );
    }
    uint2 const ts = p.get_local_tile_start();
    uint2 const td = p.get_tile_dims();
    uint2 const gn = p.get_global_ntiles();
    std::vector<host_part> out;
    for( int t = 0; t < nlt; t++ ) {
        int const g[2] = { (int) ts.x + t % (int) nt.x, (int) ts.y + t / (int) nt.x };
        for( int i = 0; i < np[t]; i++ ) {
            host_part h;
            h.gtile = g[1] * (int) gn.x + g[0];
            h.idx = i;
            int2 const q = ix[ off[t] + i ];
            h.cell[0] = g[0] * (int) td.x + q.x;
            h.cell[1] = g[1] * (int) td.y + q.y;
            h.x = x[ off[t] + i ];
            h.u = u[ off[t] + i ];
            out.push_back( h );
        }
    }
    return out;
}

/**
 * @brief Sets the velocity of all local particles, u = f( particle )
 */
template< class F >
void set_u( part2d::particles & p, F f ) {
    auto v = p.view();
    uint2 const nt = p.get_local_ntiles();
    int const nlt  = nt.x * nt.y;
    std::vector<int> np( nlt ), off( nlt );
    gpu::device::memcpy_tohost( np.data(), v.tile_np, nlt );
    gpu::device::memcpy_tohost( off.data(), v.tile_offset, nlt );
    auto hp = host_particles( p );
    size_t size = 0;
    for( int t = 0; t < nlt; t++ ) size = std::max<size_t>( size, off[t] + np[t] );
    std::vector<float3> u( size, make_float3( 0, 0, 0 ) );
    if ( size ) gpu::device::memcpy_tohost( u.data(), v.u, size );
    size_t k = 0;
    for( int t = 0; t < nlt; t++ ) for( int i = 0; i < np[t]; i++, k++ ) u[ off[t] + i ] = f( hp[k] );
    if ( size ) gpu::device::memcpy_todevice( v.u, u.data(), size );
}

/**
 * @brief Gathers the interior values of a tiled vector grid (all ranks) into
 *        a global array (3 components per cell, x fastest), on all ranks
 */
std::vector<double> gather_global( grid::tiled2d_vec3<float> & g, MPI_Comm comm ) {
    uint2 const G  = g.get_global_dims();
    uint2 const L  = g.get_local_dims();
    uint2 const l0 = g.get_local_tile_start() * g.view().tile_dims;
    size_t const n = (size_t) L.x * L.y;
    float * d[3];
    for( auto & p : d ) p = gpu::device::malloc<float>( n );
    g.gather( d[0], d[1], d[2] );
    std::vector<double> out( 3 * (size_t) G.x * G.y, 0. );
    std::vector<float> h( n );
    for( int c = 0; c < 3; c++ ) {
        gpu::device::memcpy_tohost( h.data(), d[c], n );
        for( unsigned j = 0; j < L.y; j++ ) for( unsigned i = 0; i < L.x; i++ )
            out[ 3 * ( (size_t) ( l0.y + j ) * G.x + l0.x + i ) + c ] = h[ j * L.x + i ];
    }
    for( auto & p : d ) gpu::device::free( p );
    MPI_Allreduce( MPI_IN_PLACE, out.data(), out.size(), MPI_DOUBLE, MPI_SUM, comm );
    return out;
}

/**
 * @brief Gathers the interior values of a tiled scalar grid (all ranks) into
 *        a global array, on all ranks
 */
std::vector<double> gather_global( grid::tiled2d<float> & g, MPI_Comm comm ) {
    uint2 const G  = g.get_global_dims();
    uint2 const L  = g.get_local_dims();
    uint2 const l0 = g.get_local_tile_start() * g.view().tile_dims;
    size_t const n = (size_t) L.x * L.y;
    float * d = gpu::device::malloc<float>( n );
    g.gather( d );
    std::vector<double> out( (size_t) G.x * G.y, 0. );
    std::vector<float> h( n );
    gpu::device::memcpy_tohost( h.data(), d, n );
    for( unsigned j = 0; j < L.y; j++ ) for( unsigned i = 0; i < L.x; i++ )
        out[ (size_t) ( l0.y + j ) * G.x + l0.x + i ] = h[ j * L.x + i ];
    gpu::device::free( d );
    MPI_Allreduce( MPI_IN_PLACE, out.data(), out.size(), MPI_DOUBLE, MPI_SUM, comm );
    return out;
}

// -----------------------------------------------------------------------------
// Tests
// -----------------------------------------------------------------------------

/**
 * @brief Tests the current / charge deposit of the move / deposit kernel
 *        for different numbers of blocks per tile
 *
 * @details The same particles (1 per cell, velocities set from the particle
 *          position) are moved and deposited (species::advance( current,
 *          charge )) on the same global grid with 2 tile layouts: 4 x 4
 *          tiles, with at least 2048 tiles per rank, so that the kernel uses
 *          a single block per tile (non-atomic store of the shared memory
 *          buffers), and 32 x 32 tiles (several blocks per tile, atomic
 *          store). After adding the guard cell values, the current and the
 *          charge density must be the same, and the total current must match
 *          the sum of q v over all particles (the current is deposited
 *          directly on the nodes, with weights adding up to 1).
 *
 * @note With the single block store limited to the first third of the
 *       current buffer (float view of the float3 grid), most of Jy / Jz and
 *       part of Jx were lost.
 */
int test_deposit_blocks() {
    test_header( __func__ );

    uint2 const pdims = test_partition();
    // 256 x (128 P) cells: 2048 local 4 x 4 tiles
    uint2 const gdims = make_uint2( 256, 128 * pdims.y );
    float2 const dx   = make_float2( 0.1f, 0.1f );
    float2 const box  = make_float2( gdims.x * dx.x, gdims.y * dx.y );
    float const dt    = 0.05f;

    struct layout { uint2 tile_dims; char const * name; };
    layout const layouts[] = {
        { make_uint2( 4, 4 ),   "4 x 4 tiles (1 block / tile)" },
        { make_uint2( 32, 32 ), "32 x 32 tiles (multiple blocks / tile)" },
    };

    std::vector<double> J[2], rho[2];
    double qv[3] = { 0, 0, 0 };

    for( int l = 0; l < 2; l++ ) {
        uint2 const td = layouts[l].tile_dims;
        uint2 const ntiles = make_uint2( gdims.x / td.x, gdims.y / td.y );
        mpi::cart2d parallel( pdims );

        em2ds::current cur( ntiles, td, box, dt, parallel );
        em2ds::charge  chr( ntiles, td, box, dt, parallel );
        cur.zero();
        chr.zero();

        em2ds::species s( "electrons", -1.0f, make_uint2( 1, 1 ) );
        s.initialize( box, ntiles, td, dt, 0, parallel );

        // Velocities depending only on the particle position (same
        // particles for both layouts), with cell crossings along x and y
        auto uf = [&]( double X, double Y ) {
            return make_float3(
                 0.9f * std::sin( 2 * M_PI * X / gdims.x + 0.3 ),
                 1.2f * std::cos( 2 * M_PI * Y / gdims.y ) + 0.2f,
                -0.7f * std::sin( 2 * M_PI * ( X / gdims.x + Y / gdims.y ) ) );
        };
        set_u( s.get_particles(), [&]( host_part const & h ) { return uf( h.X(0), h.X(1) ); } );

        if ( l == 0 ) {
            // Total q v (only depends on the particles)
            for( auto const & h : host_particles( s.get_particles() ) ) {
                double const rg = 1 / std::sqrt( 1 + (double) h.u.x * h.u.x + (double) h.u.y * h.u.y + (double) h.u.z * h.u.z );
                qv[0] += h.u.x * rg; qv[1] += h.u.y * rg; qv[2] += h.u.z * rg;
            }
            MPI_Allreduce( MPI_IN_PLACE, qv, 3, MPI_DOUBLE, MPI_SUM, parallel.get_comm() );
        }

        s.advance( cur, chr );
        cur.J -> add_from_gc();
        chr.rho -> add_from_gc();

        J[l]   = gather_global( * cur.J, parallel.get_comm() );
        rho[l] = gather_global( * chr.rho, parallel.get_comm() );
    }

    double jmax = 1e-30, rmax = 1e-30, dj = 0, dr = 0;
    for( size_t i = 0; i < J[0].size(); i++ ) { jmax = std::max( jmax, std::abs( J[1][i] ) ); dj = std::max( dj, std::abs( J[0][i] - J[1][i] ) ); }
    for( size_t i = 0; i < rho[0].size(); i++ ) { rmax = std::max( rmax, std::abs( rho[1][i] ) ); dr = std::max( dr, std::abs( rho[0][i] - rho[1][i] ) ); }

    // Total current vs. sum of q v (per component, normalized to the number
    // of particles: q / particle is the same for all particles)
    double jsum[2][3] = {{0}};
    for( int l = 0; l < 2; l++ )
        for( size_t i = 0; i < J[l].size(); i++ ) jsum[l][ i % 3 ] += J[l][i];
    double const np = (double) gdims.x * gdims.y;
    double q_part = 0;
    {
        // Charge per particle from the charge density of layout 1
        double rsum = 0; for( double r : rho[1] ) rsum += r;
        q_part = rsum / np;
    }
    double sum_err = 0;
    for( int l = 0; l < 2; l++ ) for( int c = 0; c < 3; c++ )
        sum_err = std::max( sum_err, std::abs( jsum[l][c] - q_part * qv[c] ) / ( std::abs( q_part ) * np ) );

    if ( mpi::root() ) {
        printf( "  %s vs %s: max. J difference %.2e, max. rho difference %.2e (relative)\n",
                layouts[0].name, layouts[1].name, dj / jmax, dr / rmax );
        printf( "  total current vs. sum of q v: max. difference %.2e (relative to |q| N)\n", sum_err );
    }

    CHECK( dj / jmax < 1e-5, "current differs between tile layouts by %g", dj / jmax );
    CHECK( dr / rmax < 1e-5, "charge density differs between tile layouts by %g", dr / rmax );
    CHECK( sum_err < 1e-5, "total current differs from the sum of q v by %g", sum_err );

    return test_result( __func__, 1 );
}

/**
 * @brief Tests the energy diagnostic (simulation::advance( true ),
 *        simulation::get_energy())
 *
 * @details Cold plasma (Langmuir) oscillation along x (1 particle per cell
 *          along x, heavy ions), advanced with the energy diagnostic on every
 *          iteration. Checks:
 *          - the field energy reported by simulation::get_energy() is the
 *            (global) field energy before the particle advance, as returned
 *            by emf::get_energy(), and the latter matches the energy computed
 *            on the host from the gathered fields (catches the field energy
 *            being reduced over the parallel nodes twice)
 *          - the total energy is conserved to second order in ω_p Δt, and
 *            much better than with the field energy taken after the field
 *            advance (1 time step after the particle energy)
 *          - the energy data is only available after advance( true )
 */
int test_energy() {
    test_header( __func__ );

    uint2 const pdims     = test_partition();
    uint2 const tile_dims = make_uint2( 8, 4 );
    uint2 const gdims     = make_uint2( 32, 4 * pdims.y );
    uint2 const ntiles    = make_uint2( gdims.x / tile_dims.x, gdims.y / tile_dims.y );

    double const dxv[2] = { 0.3, 0.25 };
    float2 const box = make_float2( dxv[0] * gdims.x, dxv[1] * gdims.y );
    float const dt = 0.05;

    em2ds::simulation sim( ntiles, tile_dims, box, dt, pdims );

    em2ds::species elec( "electrons", -1.0f, make_uint2( 1, 2 ) );
    sim.add_species( elec );
    em2ds::species ions( "ions", 1000.0f, make_uint2( 1, 2 ) );
    sim.add_species( ions );

    float const A = 1e-2;
    set_u( elec.get_particles(), [&]( host_part const & h ) {
        return make_float3( A * std::sin( 2 * M_PI * h.X( 0 ) / gdims.x ), 0, 0 );
    } );

    CHECK( ! sim.has_energy(), "energy data available before the first iteration" );

    // Field energy on the host, from the gathered fields
    auto host_fld_energy = [&]() {
        auto const E = gather_global( * sim.emf.E, sim.parallel.get_comm() );
        auto const B = gather_global( * sim.emf.B, sim.parallel.get_comm() );
        double e = 0;
        for( double v : E ) e += v * v;
        for( double v : B ) e += v * v;
        return 0.5 * dxv[0] * dxv[1] * e;
    };

    // About 1 plasma period (energy exchanged twice between the particles
    // and the field)
    int const niter = 130;
    std::vector<double> tot( niter ), lag( niter );
    bool iter_ok = true;
    double max_fld_diff = 0, max_host_diff = 0;
    for( int it = 0; it < niter; it++ ) {
        // Field energy before the advance (global values)
        double3 bE, bB;
        sim.emf.get_energy( bE, bB );
        double const fbefore = bE.x + bE.y + bE.z + bB.x + bB.y + bB.z;
        if ( it % 20 == 10 ) {
            double const h = host_fld_energy();
            max_host_diff = std::max( max_host_diff, std::abs( fbefore - h ) / h );
        }

        sim.advance( true );
        iter_ok = iter_ok && ( sim.get_energy_iter() == it );

        std::vector<double> pe; double3 eE, eB;
        sim.get_energy( pe, eE, eB );
        double const kin = pe[0] + pe[1];
        double const fld = eE.x + eE.y + eE.z + eB.x + eB.y + eB.z;
        tot[it] = kin + fld;
        if ( fbefore > 0 ) max_fld_diff = std::max( max_fld_diff, std::abs( fld - fbefore ) / fbefore );

        // Field energy after the field advance (1 time step later)
        double3 fE, fB;
        sim.emf.get_energy( fE, fB );
        lag[it] = kin + fE.x + fE.y + fE.z + fB.x + fB.y + fB.z;
    }
    CHECK( iter_ok, "wrong energy data iteration" );
    CHECK( max_fld_diff < 1e-12, "stored field energy differs from emf::get_energy() before the advance by %g", max_fld_diff );
    CHECK( max_host_diff < 1e-6, "emf::get_energy() differs from the host field energy by %g", max_host_diff );

    // Energy data is not available after advance( false )
    sim.advance();
    CHECK( ! sim.has_energy() && sim.get_energy_iter() == -1, "energy data available after advance( false )" );

    auto variation = []( std::vector<double> const & v ) {
        double const vmin = *std::min_element( v.begin(), v.end() );
        double const vmax = *std::max_element( v.begin(), v.end() );
        double mean = 0; for( double x : v ) mean += x;
        mean /= v.size();
        return ( vmax - vmin ) / mean;
    };
    double const var = variation( tot ), var_lag = variation( lag );
    if ( mpi::root() ) {
        printf( "  pdims %u,%u: total energy variation %.2e (field energy 1 step later: %.2e)\n",
                pdims.x, pdims.y, var, var_lag );
        printf( "  field energy vs. emf::get_energy() %.1e, vs. host %.1e\n", max_fld_diff, max_host_diff );
    }

    // The variation is dominated by a finite grid error that does not
    // depend on Δt (3.3e-3 for Δt -> 0, 1.4e-3 / 0.8e-3 with 64 / 128 cells
    // along x), plus a small leapfrog term ~ ( ω_p Δt )^2. With the lagged
    // field energy the error is first order, ~ ω_p Δt = 0.05 (em3ds uses a
    // 1% limit for the same test)
    CHECK( var < 6e-3, "total energy variation %g (pdims %u,%u)", var, pdims.x, pdims.y );
    CHECK( var_lag > 10 * var, "energy variation %g not much smaller than with the lagged field energy %g", var, var_lag );

    return test_result( __func__, 1 );
}

int main( int argc, char *argv[] ) {

    // Initialize the MPI environment
    mpi::init( & argc, & argv );

    // Initialize the gpu device
    gpu::parallel_init( MPI_COMM_WORLD );

    // Initialize the FFT library (NVSHMEM)
    grid::fft::init();

    int errors = 0;
    errors += test_deposit_blocks();
    errors += test_energy();

    if ( mpi::root() ) {
        std::cout << ansi::bold << ( errors ? ansi::red + "Some tests failed" : ansi::green + "All tests passed" )
                  << ansi::reset << std::endl;
    }

    grid::fft::cleanup();

    // Finalize the MPI environment
    mpi::finalize();

    return errors != 0;
}
