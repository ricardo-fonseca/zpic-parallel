/**
 * @file test.cu
 * @brief q3d unit tests (built with `make test`)
 *
 * @note Run with e.g. ./mpgrun 2 ./zpic_test; each test runs on all the 2D
 *       partitions of the number of MPI processes that fit the test grid.
 *
 * @note Modelled on cuda-mpi/em2d/test.cu; this is a starter set (energy
 *       diagnostic), the remaining tests will be added later.
 */

#include <iostream>
#include <cstdio>
#include <cstdint>
#include <vector>
#include <string>
#include <algorithm>
#include <cmath>
#include <functional>

#include "core/gpu.cuh"
#include "parallel/mpi.hpp"
#include "parallel/partition.hpp"
#include "util/term.hpp"

#include "q3d.hpp"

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
 * @brief Runs f( partition ) for all 2D partitions (dx, P/dx) of the number
 *        of MPI processes that fit the global number of tiles
 */
int for_all_partitions( uint2 const ntiles, std::function< void( uint2 ) > f ) {
    unsigned const P = mpi::size();
    int n = 0;
    for( unsigned dx = 1; dx <= P; dx++ ) {
        if ( P % dx ) continue;
        uint2 const p = make_uint2( dx, P / dx );
        if ( p.x > ntiles.x || p.y > ntiles.y ) continue;
        f( p );
        n++;
    }
    return n;
}

// -----------------------------------------------------------------------------
// Particles
// -----------------------------------------------------------------------------

/**
 * @brief Host copy of a single particle
 */
struct host_part {
    int cell[2];        // Global cell (z, r)
    float2 x;           // Position inside cell [-0.5, 0.5)
    float3 u;           // Generalized velocity (u_x, u_y, u_z)
    float2 th;          // { cos θ, sin θ }
    /// @brief Global z position (cell units)
    double Z() const { return cell[0] + 0.5 + (double) x.x; }
    /// @brief Global r position (cell units), as used in the particle push
    double R() const { return cell[1] + (double) x.y; }
};

/**
 * @brief Copies the local particles to the host (in device buffer order,
 *        tile by tile)
 */
std::vector<host_part> host_particles( cyl_part::particles & p, std::vector<int> & np, std::vector<int> & off ) {
    auto v = p.view();
    uint2 const nt = p.get_local_ntiles();
    int const nlt  = nt.x * nt.y;
    np.resize( nlt ); off.resize( nlt );
    gpu::device::memcpy_tohost( np.data(), v.tile_np, nlt );
    gpu::device::memcpy_tohost( off.data(), v.tile_offset, nlt );
    size_t size = 0;
    for( int t = 0; t < nlt; t++ ) size = std::max<size_t>( size, off[t] + np[t] );
    std::vector<int2> ix( size ); std::vector<float2> x( size ), th( size ); std::vector<float3> u( size );
    if ( size ) {
        gpu::device::memcpy_tohost( ix.data(), v.ix, size );
        gpu::device::memcpy_tohost( x.data(), v.x, size );
        gpu::device::memcpy_tohost( u.data(), v.u, size );
        gpu::device::memcpy_tohost( th.data(), v.th, size );
    }
    uint2 const ts = p.get_local_tile_start();
    uint2 const td = p.get_tile_dims();
    std::vector<host_part> out;
    for( int t = 0; t < nlt; t++ ) {
        int const g[2] = { (int) ts.x + t % (int) nt.x, (int) ts.y + t / (int) nt.x };
        for( int i = 0; i < np[t]; i++ ) {
            host_part h;
            int2 const q = ix[ off[t] + i ];
            h.cell[0] = g[0] * (int) td.x + q.x;
            h.cell[1] = g[1] * (int) td.y + q.y;
            h.x  = x[ off[t] + i ];
            h.u  = u[ off[t] + i ];
            h.th = th[ off[t] + i ];
            out.push_back( h );
        }
    }
    return out;
}

/**
 * @brief Sets the velocity of all local particles, u = f( particle )
 */
template< class F >
void set_u( cyl_part::particles & p, F f ) {
    std::vector<int> np, off;
    auto hp = host_particles( p, np, off );
    size_t size = 0;
    for( size_t t = 0; t < np.size(); t++ ) size = std::max<size_t>( size, off[t] + np[t] );
    std::vector<float3> u( size, make_float3( 0, 0, 0 ) );
    auto v = p.view();
    if ( size ) gpu::device::memcpy_tohost( u.data(), v.u, size );
    size_t k = 0;
    for( size_t t = 0; t < np.size(); t++ ) for( int i = 0; i < np[t]; i++, k++ ) u[ off[t] + i ] = f( hp[k] );
    if ( size ) gpu::device::memcpy_todevice( v.u, u.data(), size );
}

// -----------------------------------------------------------------------------
// Fields
// -----------------------------------------------------------------------------

/// @brief |v|^2 (real values)
inline double sq( float const v ) { return (double) v * v; }
/// @brief |v|^2 (complex values)
inline double sq( util::complex<float> const v ) { return (double) v.real() * v.real() + (double) v.imag() * v.imag(); }

/**
 * @brief Host field energy of one mode (local values) from the gathered
 *        fields, using the same staggering / volume weights as
 *        emf::get_energy()
 *
 * @note E_z, E_θ and B_r are at r = ( j - 1/2 ) Δr, E_r, B_θ and B_z at
 *       r = j Δr (j global row); row j = 0 is not included
 */
template< class T, class V >
double host_mode_energy( V const & Eg, V const & Bg, int const m, float2 const dx ) {
    uint2 const L  = Eg.get_local_dims();
    uint2 const l0 = Eg.get_local_tile_start() * Eg.tile_dims;
    size_t const n = (size_t) L.x * L.y;
    T * dE = gpu::device::malloc<T>( n );
    T * dB = gpu::device::malloc<T>( n );
    Eg.gather( dE );
    Bg.gather( dB );
    std::vector<T> E( n ), B( n );
    gpu::device::memcpy_tohost( E.data(), dE, n );
    gpu::device::memcpy_tohost( B.data(), dB, n );
    gpu::device::free( dE ); gpu::device::free( dB );

    double ene = 0;
    for( unsigned j = 0; j < L.y; j++ ) {
        int const J = l0.y + j;
        if ( J == 0 ) continue;
        double const rc = J * (double) dx.y, rm = ( J - 0.5 ) * dx.y;
        for( unsigned i = 0; i < L.x; i++ ) {
            auto const & e = E[ j * L.x + i ];
            auto const & b = B[ j * L.x + i ];
            ene += rc * sq( e.r ) + rm * sq( e.th ) + rm * sq( e.z ) +
                   rm * sq( b.r ) + rc * sq( b.th ) + rc * sq( b.z );
        }
    }
    return ene * dx.x * dx.y * M_PI * ( ( m == 0 ) ? 1.0 : 0.5 );
}

// -----------------------------------------------------------------------------
// Tests
// -----------------------------------------------------------------------------

/**
 * @brief Tests the energy diagnostic (simulation::advance( true ),
 *        simulation::get_energy())
 *
 * @details Cold electron plasma oscillation along z (periodic z, pec wall /
 *          reflecting particles at the upper r boundary), 2 cylindrical
 *          modes, with an initial velocity perturbation
 *
 *              u_z = A sin( 2 π z / L_z ) ( 1 + 0.5 ( r / R ) cos θ )
 *
 *          so that both modes 0 and 1 have field energy. The energy
 *          diagnostic is computed on every iteration. Checks:
 *          - the field energy reported by simulation::get_energy() (per mode)
 *            is the global field energy before the advance, as returned by
 *            emf::get_energy(), and the latter matches the energy computed
 *            on the host from the gathered fields
 *          - the total energy is conserved, and much better than with the
 *            field energy taken after the field advance (1 time step after
 *            the particle energy)
 *          - the energy data is only available after advance( true )
 *
 * @note The upper r wall is pec: emf::get_energy() only includes the
 *       interior rows, and the E_z, E_θ and B_r values on the upper r wall
 *       row (r = R, the half cell R - Δr/2 < r < R) are not included. These
 *       are zero on a pec wall (E) or small, but with a pmc wall (or open
 *       boundaries) the missing E_z energy for this setup is ~3% of the
 *       total (energy variation 3.2e-2, independent of Δt).
 */
int test_energy() {
    test_header( __func__ );

    int const nmodes = 2;
    // 16 x 16 tiles (256 cells, all warps of the energy kernel hold data)
    uint2 const tile_dims = make_uint2( 16, 16 );
    uint2 const ntiles    = make_uint2( 2, 2 );
    uint2 const gdims     = make_uint2( ntiles.x * tile_dims.x, ntiles.y * tile_dims.y );
    float2 const dx       = make_float2( 0.3f, 0.25f );
    float2 const box      = make_float2( dx.x * gdims.x, dx.y * gdims.y );
    float const dt        = 0.05;

    auto nconfig = for_all_partitions( ntiles, [&]( uint2 const partition ) {

        q3d::simulation sim( nmodes, ntiles, tile_dims, box, dt, partition, 1 );

        auto ebc = sim.emf.get_bc(); ebc.y.upper = q3d::emf::bc::pec; sim.emf.set_bc( ebc );
        auto cbc = sim.current.get_bc(); cbc.y.upper = q3d::current::bc::pec; sim.current.set_bc( cbc );

        // No neutralizing background is required: the charge conserving
        // deposit / Yee solver do not use the charge density
        q3d::species elec( "electrons", -1.0f, make_uint3( 1, 2, 4 ) );
        auto sbc = elec.get_bc(); sbc.y.upper = q3d::species::bc::reflecting; elec.set_bc( sbc );
        sim.add_species( elec );

        float const A = 1e-2;
        set_u( elec.get_particles(), [&]( host_part const & h ) {
            double const uz = A * std::sin( 2 * M_PI * h.Z() / gdims.x ) * ( 1 + 0.5 * h.R() / gdims.y * h.th.x );
            return make_float3( 0, 0, uz );
        } );

        CHECK( ! sim.has_energy(), "energy data available before the first iteration" );

        // Global field energy of each mode from emf::get_energy()
        auto emf_energy = [&]( std::vector<double> & e ) {
            e.resize( nmodes );
            for( int m = 0; m < nmodes; m++ ) {
                cyl_double3 eE, eB;
                sim.emf.get_energy( eE, eB, m );
                e[m] = eE.z + eE.r + eE.th + eB.z + eB.r + eB.th;
            }
            sim.parallel.allreduce( e.data(), nmodes, mpi::sum );
        };

        // About 1 plasma period
        int const niter = 130;
        std::vector<double> tot( niter ), lag( niter );
        bool iter_ok = true;
        double max_fld_diff = 0, max_host_diff = 0, max_m1 = 0, max_fld = 0;
        for( int it = 0; it < niter; it++ ) {
            std::vector<double> before;
            emf_energy( before );

            if ( it % 20 == 10 ) {
                double h[2] = {
                    host_mode_energy<cyl_float3>( sim.emf.E -> mode0(), sim.emf.B -> mode0(), 0, dx ),
                    host_mode_energy<cyl_cfloat3>( sim.emf.E -> mode(1), sim.emf.B -> mode(1), 1, dx )
                };
                sim.parallel.allreduce( h, 2, mpi::sum );
                for( int m = 0; m < nmodes; m++ )
                    max_host_diff = std::max( max_host_diff, std::abs( before[m] - h[m] ) / h[m] );
            }

            sim.advance( true );
            iter_ok = iter_ok && ( sim.get_energy_iter() == it );

            std::vector<double> pe;
            std::vector< cyl_double3 > eE, eB;
            sim.get_energy( pe, eE, eB );

            double fld = 0;
            for( int m = 0; m < nmodes; m++ ) {
                double const e = eE[m].z + eE[m].r + eE[m].th + eB[m].z + eB[m].r + eB[m].th;
                if ( before[m] > 0 ) max_fld_diff = std::max( max_fld_diff, std::abs( e - before[m] ) / before[m] );
                fld += e;
            }
            max_m1  = std::max( max_m1, before[1] );
            max_fld = std::max( max_fld, before[0] + before[1] );
            tot[it] = pe[0] + fld;

            // Field energy after the field advance (1 time step later)
            std::vector<double> after;
            emf_energy( after );
            lag[it] = pe[0] + after[0] + after[1];
        }
        CHECK( iter_ok, "wrong energy data iteration" );
        CHECK( max_fld_diff < 1e-12, "stored field energy differs from emf::get_energy() before the advance by %g", max_fld_diff );
        CHECK( max_host_diff < 1e-6, "emf::get_energy() differs from the host field energy by %g", max_host_diff );
        CHECK( max_m1 > 0.01 * max_fld, "mode 1 field energy too small (%g, total %g)", max_m1, max_fld );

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
            printf( "  partition %u,%u: total energy variation %.2e (field energy 1 step later: %.2e), mode 1 / total field energy %.2f\n",
                    partition.x, partition.y, var, var_lag, max_m1 / max_fld );
            printf( "  field energy vs. emf::get_energy() %.1e, vs. host %.1e\n", max_fld_diff, max_host_diff );
        }

        // Measured 1.3e-3 (second order in ω_p Δt plus finite grid error);
        // with the lagged field energy the error is first order, ~ ω_p Δt
        CHECK( var < 3e-3, "total energy variation %g (partition %u,%u)", var, partition.x, partition.y );
        CHECK( var_lag > 10 * var, "energy variation %g not much smaller than with the lagged field energy %g", var, var_lag );
    });

    return test_result( __func__, nconfig );
}

int main( int argc, char *argv[] ) {

    // Initialize the MPI environment
    mpi::init( & argc, & argv );

    // Initialize the gpu device
    gpu::parallel_init( MPI_COMM_WORLD );

    int errors = 0;
    errors += test_energy();

    if ( mpi::root() ) {
        std::cout << ansi::bold << ( errors ? ansi::red + "Some tests failed" : ansi::green + "All tests passed" )
                  << ansi::reset << std::endl;
    }

    // Finalize the MPI environment
    mpi::finalize();

    return errors != 0;
}
