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
#include <array>
#include <cstring>
#include <string>
#include <algorithm>
#include <cmath>
#include <complex>

#include "core/gpu.cuh"
#include "parallel/mpi.hpp"
#include "parallel/partition.hpp"
#include "util/term.hpp"

#include "core/vec_types.cuh"
#include "grid/tiled2d.cuh"
#include "grid/tiled2d_vec3.cuh"
#include "grid/fft.cuh"

#include "em2ds.hpp"
#include "laser.hpp"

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
 * @brief Sets all values of a tiled vector grid, including guard cells
 *
 * @param g     Tiled grid
 * @param f     Function f( c, i, j ) returning component c at global node
 *              (i,j)
 */
template< class F >
void fill_all( grid::tiled2d_vec3<float> & g, F f ) {
    auto v = g.view();
    std::vector<float3> h( v.buffer_size(), make_float3( 0, 0, 0 ) );
    uint2 const ext = v.tile_ext_dims;
    for( unsigned ty = 0; ty < v.local_ntiles.y; ty++ )
    for( unsigned tx = 0; tx < v.local_ntiles.x; tx++ ) {
        size_t const t0 = ( static_cast<size_t>( ty ) * v.local_ntiles.x + tx ) * v.tile_vol;
        int const ox = ( v.local_tile_start.x + tx ) * v.tile_dims.x - v.gc.x.lower;
        int const oy = ( v.local_tile_start.y + ty ) * v.tile_dims.y - v.gc.y.lower;
        for( unsigned j = 0; j < ext.y; j++ ) for( unsigned i = 0; i < ext.x; i++ ) {
            float3 & val = h[ t0 + j * ext.x + i ];
            int const gi = ox + (int) i, gj = oy + (int) j;
            val.x = f( 0, gi, gj );
            val.y = f( 1, gi, gj );
            val.z = f( 2, gi, gj );
        }
    }
    gpu::host::memcpy_todevice( v.d_buffer, h.data(), h.size() );
}

/**
 * @brief Tests the current / charge deposit of the move / deposit kernel and
 *        of the fused push / move / deposit kernel, for all accumulator types
 *        and different numbers of blocks per tile
 *
 * @details The same particles (1 per cell, velocities set from the particle
 *          position, with cell crossings along x and y) are moved and
 *          deposited on the same global grid with 2 tile layouts: 4 x 4
 *          tiles, with at least 2048 tiles per rank, so that the kernels use
 *          a single block per tile (non-atomic store of the shared memory
 *          buffers), and 32 x 32 tiles (several blocks per tile, atomic
 *          store). Each layout is run with:
 *          - the move / deposit kernel (species::advance( current, charge )),
 *            with the fixed64 accumulators (also in sets of 7 particles, see
 *            species::deposit_max_np) and the float accumulators
 *          - the fused push / move / deposit kernel (species::push_move(),
 *            no sort, uniform E and B fields), with fixed64 for all block
 *            sizes (species::push_block), fixed64 in sets of 7 and float
 *
 *          After adding the guard cell values:
 *          - the current and the charge density must match a host reference
 *            deposit (double precision) of the particles: the current q v at
 *            the time centered position, the charge at the new position,
 *            with linear node weights, using the momenta after the push
 *          - the move / deposit results with fixed64 and float must agree to
 *            float round-off
 *          - the total current must match the sum of q v over all particles
 *            (the weights add up to 1)
 *          - the particle push counter (species::get_nmove()) must equal the
 *            number of particles
 *
 * @note With the single block store limited to the first third of the
 *       current buffer (float view of the float3 grid), most of Jy / Jz and
 *       part of Jx were lost.
 */
int test_deposit() {
    test_header( __func__ );
    int nconfig = 0;

    uint2 const pdims = test_partition();
    // 256 x (128 P) cells: 2048 local 4 x 4 tiles
    uint2 const gdims = make_uint2( 256, 128 * pdims.y );
    int const n[2]    = { (int) gdims.x, (int) gdims.y };
    float2 const dx   = make_float2( 0.1f, 0.1f );
    float2 const box  = make_float2( gdims.x * dx.x, gdims.y * dx.y );
    float const dt    = 0.05f;

    struct layout { uint2 tile_dims; char const * name; };
    layout const layouts[] = {
        { make_uint2( 4, 4 ),   "4 x 4 tiles" },
        { make_uint2( 32, 32 ), "32 x 32 tiles" },
    };

    // kernel: 0 - move / deposit, 1 - fused push / move / deposit
    struct mode { int kernel; em2ds::species::deposit d; int max_np; int block; char const * name; };
    mode const modes[] = {
        { 0, em2ds::species::deposit::fixed64, 0, 0,   "move, fixed64" },
        { 0, em2ds::species::deposit::fixed64, 7, 0,   "move, fixed64, sets of 7" },
        { 0, em2ds::species::deposit::fp32,    0, 0,   "move, float" },
        { 1, em2ds::species::deposit::fixed64, 0, 256, "fused, fixed64, 256 threads" },
        { 1, em2ds::species::deposit::fixed64, 0, 384, "fused, fixed64, 384 threads" },
        { 1, em2ds::species::deposit::fixed64, 0, 512, "fused, fixed64, 512 threads" },
        { 1, em2ds::species::deposit::fixed64, 7, 0,   "fused, fixed64, sets of 7" },
        { 1, em2ds::species::deposit::fp32,    0, 0,   "fused, float" },
    };
    int constexpr nmodes = sizeof( modes ) / sizeof( modes[0] );

    // Velocities depending only on the particle position (same particles for
    // all layouts), with cell crossings along x and y
    auto uf = [&]( double X, double Y ) {
        return make_float3(
             0.9f * std::sin( 2 * M_PI * X / gdims.x + 0.3 ),
             1.2f * std::cos( 2 * M_PI * Y / gdims.y ) + 0.2f,
            -0.7f * std::sin( 2 * M_PI * ( X / gdims.x + Y / gdims.y ) ) );
    };

    // Linear node deposit of nc values at global position P (periodic)
    auto deposit = [&]( double const P[2], double const * val, int nc, std::vector<double> & g ) {
        int i0[2]; double w[2];
        for( int a = 0; a < 2; a++ ) { i0[a] = (int) std::floor( P[a] ); w[a] = P[a] - i0[a]; }
        for( int jj = 0; jj < 2; jj++ ) for( int ii = 0; ii < 2; ii++ ) {
            double const wt = ( ii ? w[0] : 1 - w[0] ) * ( jj ? w[1] : 1 - w[1] );
            int const gi = ( ( i0[0] + ii ) % n[0] + n[0] ) % n[0];
            int const gj = ( ( i0[1] + jj ) % n[1] + n[1] ) % n[1];
            for( int c = 0; c < nc; c++ ) g[ nc * ( (size_t) gj * n[0] + gi ) + c ] += wt * val[c];
        }
    };

    // move / deposit results (fixed64 vs float comparison) [layout][mode]
    std::vector<double> Jm[2][3], rm[2][3];
    double max_ref = 0, max_fd = 0, max_sum = 0;

    for( int l = 0; l < 2; l++ ) for( int m = 0; m < nmodes; m++ ) {
        uint2 const td = layouts[l].tile_dims;
        uint2 const ntiles = make_uint2( gdims.x / td.x, gdims.y / td.y );
        mpi::cart2d parallel( pdims );

        em2ds::current cur( ntiles, td, box, dt, parallel );
        em2ds::charge  chr( ntiles, td, box, dt, parallel );
        cur.zero();
        chr.zero();

        em2ds::species s( "electrons", -1.0f, make_uint2( 1, 1 ) );
        s.deposit_type = modes[m].d;
        if ( modes[m].max_np > 0 ) s.deposit_max_np = modes[m].max_np;
        s.push_block = modes[m].block;
        s.initialize( box, ntiles, td, dt, 0, parallel );
        set_u( s.get_particles(), [&]( host_part const & h ) { return uf( h.X(0), h.X(1) ); } );

        auto const before = host_particles( s.get_particles() );
        std::vector<host_part> after;

        if ( modes[m].kernel == 0 ) {
            s.advance( cur, chr );
        } else {
            // Uniform fields (pushed momenta differ from the initial ones)
            em2ds::emf emf( ntiles, td, box, dt, parallel );
            fill_all( * emf.E, []( int c, int, int ) { return 0.2f - 0.1f * c; } );
            fill_all( * emf.B, []( int c, int, int ) { return 0.3f + 0.2f * c; } );
            s.push_move( * emf.E, * emf.B, * cur.J, * chr.rho );
            after = host_particles( s.get_particles() );
            CHECK( after.size() == before.size(), "%s, %s: number of particles changed", layouts[l].name, modes[m].name );
        }
        bool const fused = modes[m].kernel == 1 && after.size() == before.size();

        // Particle push counter (species::get_nmove()) vs. number of particles
        {
            unsigned long long cnt[2] = { before.size(), s.get_nmove() };
            MPI_Allreduce( MPI_IN_PLACE, cnt, 2, MPI_UNSIGNED_LONG_LONG, MPI_SUM, parallel.get_comm() );
            CHECK( cnt[1] == cnt[0], "%s, %s: %llu particle pushes counted, expected %llu",
                layouts[l].name, modes[m].name, cnt[1], cnt[0] );
        }

        cur.J -> add_from_gc();
        chr.rho -> add_from_gc();
        auto const J   = gather_global( * cur.J, parallel.get_comm() );
        auto const rho = gather_global( * chr.rho, parallel.get_comm() );

        // Host reference deposit (momenta after the push) and total q v
        std::vector<double> Jref( 3 * (size_t) n[0] * n[1], 0. ), rref( (size_t) n[0] * n[1], 0. );
        double qv[3] = { 0, 0, 0 };
        double const q = s.get_q();
        {
            double const dt_dx[2] = { dt / dx.x, dt / dx.y };
            for( size_t i = 0; i < before.size(); i++ ) {
                float3 const pu = fused ? after[i].u : before[i].u;
                double const u[3] = { pu.x, pu.y, pu.z };
                double const rg = 1 / std::sqrt( 1 + u[0]*u[0] + u[1]*u[1] + u[2]*u[2] );
                for( int c = 0; c < 3; c++ ) qv[c] += u[c] * rg;
                double Ph[2], P1[2];
                for( int a = 0; a < 2; a++ ) {
                    // Float precision displacement, as the kernel
                    float const delta = (float) dt_dx[a] * (float) rg * (float) u[a];
                    Ph[a] = before[i].X(a) + 0.5 * delta;
                    P1[a] = before[i].X(a) + delta;
                }
                double const j[3] = { q * u[0] * rg, q * u[1] * rg, q * u[2] * rg };
                deposit( Ph, j, 3, Jref );
                deposit( P1, &q, 1, rref );
            }
            MPI_Allreduce( MPI_IN_PLACE, qv, 3, MPI_DOUBLE, MPI_SUM, parallel.get_comm() );
            MPI_Allreduce( MPI_IN_PLACE, Jref.data(), Jref.size(), MPI_DOUBLE, MPI_SUM, parallel.get_comm() );
            MPI_Allreduce( MPI_IN_PLACE, rref.data(), rref.size(), MPI_DOUBLE, MPI_SUM, parallel.get_comm() );
        }

        double jmax = 1e-30, rmax = 1e-30, dj = 0, dr = 0;
        for( size_t i = 0; i < Jref.size(); i++ ) {
            jmax = std::max( jmax, std::abs( Jref[i] ) );
            dj = std::max( dj, std::abs( J[i] - Jref[i] ) );
        }
        for( size_t i = 0; i < rref.size(); i++ ) {
            rmax = std::max( rmax, std::abs( rref[i] ) );
            dr = std::max( dr, std::abs( rho[i] - rref[i] ) );
        }

        // Total current (per component, normalized to |q| N)
        double const np = (double) n[0] * n[1];
        double jsum[3] = { 0, 0, 0 };
        for( size_t i = 0; i < J.size(); i++ ) jsum[ i % 3 ] += J[i];
        double sum_err = 0;
        for( int c = 0; c < 3; c++ )
            sum_err = std::max( sum_err, std::abs( jsum[c] - q * qv[c] ) / ( std::abs( q ) * np ) );

        CHECK( dj / jmax < 1e-5, "%s, %s: current differs from the host reference by %g (relative)",
            layouts[l].name, modes[m].name, dj / jmax );
        CHECK( dr / rmax < 1e-5, "%s, %s: charge density differs from the host reference by %g (relative)",
            layouts[l].name, modes[m].name, dr / rmax );
        CHECK( sum_err < 1e-5, "%s, %s: total current differs from the sum of q v by %g",
            layouts[l].name, modes[m].name, sum_err );

        max_ref = std::max( max_ref, std::max( dj / jmax, dr / rmax ) );
        max_sum = std::max( max_sum, sum_err );

        if ( m < 3 ) {
            Jm[l][m] = J; rm[l][m] = rho;
            if ( m > 0 ) {
                double fd = 0;
                for( size_t i = 0; i < J.size(); i++ )   fd = std::max( fd, std::abs( J[i] - Jm[l][0][i] ) / jmax );
                for( size_t i = 0; i < rho.size(); i++ ) fd = std::max( fd, std::abs( rho[i] - rm[l][0][i] ) / rmax );
                CHECK( fd < 1e-6, "%s, %s: differs from fixed64 by %g (relative)", layouts[l].name, modes[m].name, fd );
                max_fd = std::max( max_fd, fd );
            }
        }
        nconfig++;
    }

    if ( mpi::root() ) {
        printf( "  max. difference vs. host reference %.2e, float / sets of 7 vs. fixed64 %.2e (relative)\n", max_ref, max_fd );
        printf( "  total current vs. sum of q v: max. difference %.2e (relative to |q| N)\n", max_sum );
    }

    return test_result( __func__, nconfig );
}

/**
 * @brief Host version of the Boris / Euler-Rodrigues pushers (double precision)
 */
void host_push( bool const euler, double const alpha, double const e[3], double const b[3], double u[3], double & energy ) {
    double ut[3] = { u[0] + alpha * e[0], u[1] + alpha * e[1], u[2] + alpha * e[2] };
    double const utsq = ut[0]*ut[0] + ut[1]*ut[1] + ut[2]*ut[2];
    double const gamma = std::sqrt( 1 + utsq );
    energy += utsq / ( gamma + 1 );
    if ( ! euler ) {
        double bb[3] = { b[0] * alpha / gamma, b[1] * alpha / gamma, b[2] * alpha / gamma };
        double const v[3] = {
            ut[0] + ut[1] * bb[2] - ut[2] * bb[1],
            ut[1] + ut[2] * bb[0] - ut[0] * bb[2],
            ut[2] + ut[0] * bb[1] - ut[1] * bb[0] };
        double const otsq = 2 / ( 1 + bb[0]*bb[0] + bb[1]*bb[1] + bb[2]*bb[2] );
        for( int a = 0; a < 3; a++ ) bb[a] *= otsq;
        double const w[3] = {
            ut[0] + v[1] * bb[2] - v[2] * bb[1],
            ut[1] + v[2] * bb[0] - v[0] * bb[2],
            ut[2] + v[0] * bb[1] - v[1] * bb[0] };
        for( int a = 0; a < 3; a++ ) u[a] = w[a] + alpha * e[a];
    } else {
        // Rotation of ut about b by angle phi = 2 alpha |b| / gamma
        double const bb[3] = { 2 * b[0] * alpha / gamma, 2 * b[1] * alpha / gamma, 2 * b[2] * alpha / gamma };
        double const phi = std::sqrt( bb[0]*bb[0] + bb[1]*bb[1] + bb[2]*bb[2] );
        double nn[3] = { 0, 0, 0 };
        if ( phi > 0 ) for( int a = 0; a < 3; a++ ) nn[a] = bb[a] / phi;
        double const c = std::cos( phi ), sn = std::sin( phi );
        double const ndu = nn[0]*ut[0] + nn[1]*ut[1] + nn[2]*ut[2];
        double const uxn[3] = { ut[1]*nn[2] - ut[2]*nn[1], ut[2]*nn[0] - ut[0]*nn[2], ut[0]*nn[1] - ut[1]*nn[0] };
        for( int a = 0; a < 3; a++ ) u[a] = ut[a] * c + uxn[a] * sn + nn[a] * ndu * ( 1 - c ) + alpha * e[a];
    }
}

/**
 * @brief Tests field interpolation and the particle pushers
 *
 * @details E and B are set (on all nodes, including guard cells) to linear
 *          functions of the node position (all field components are defined
 *          at the grid nodes, as produced by the spectral solver), which
 *          bilinear interpolation reproduces exactly. Particle positions are
 *          randomized by free streaming a thermal distribution. The momenta
 *          after a single push_move() (fused push / move / deposit, no tile
 *          sort, so the particle order is unchanged) are compared with a host
 *          (double precision) version of the pushers, using the analytic
 *          field values at the particle positions. The time centered energy
 *          is also checked, and the particles must have moved with the new
 *          momenta.
 */
int test_push() {
    test_header( __func__ );
    int nconfig = 0;

    uint2 const pdims     = test_partition();
    uint2 const tile_dims = make_uint2( 4, 4 );
    uint2 const ntiles    = make_uint2( 4, 3 * pdims.y );
    uint2 const gdims     = make_uint2( ntiles.x * tile_dims.x, ntiles.y * tile_dims.y );
    float2 const box      = make_float2( 0.5 * gdims.x, 0.4 * gdims.y );
    float const dt        = 0.1;

    // Linear fields F_c = f0 + sum_a g[a] X_a (node positions)
    double const Ef0[3] = { 0.3, -0.2, 0.15 };
    double const Eg[3][2] = { { 0.11, -0.07 }, { -0.04, 0.09 }, { 0.06, 0.03 } };
    double const Bf0[3] = { -0.5, 0.8, 0.35 };
    double const Bg[3][2] = { { 0.08, 0.05 }, { -0.03, 0.07 }, { 0.10, -0.09 } };
    auto field = []( double const f0[3], double const g[3][2], int c, double const X[2] ) {
        return f0[c] + g[c][0] * X[0] + g[c][1] * X[1];
    };

    double max_err = 0, max_eerr = 0, max_xerr = 0;
    mpi::cart2d parallel( pdims );

    // case: 0 - E only (boris), 1 - B only (boris), 2 - E and B (boris), 3 - E and B (euler)
    for( int cs = 0; cs < 4; cs++ ) {
        bool const useE = ( cs != 1 ), useB = ( cs != 0 );
        bool const euler = ( cs == 3 );

        em2ds::species s( "electrons", -1.0, make_uint2( 2, 2 ) );
        s.set_udist( em2ds::udist::thermal( make_float3( 0.4, 0.4, 0.4 ) ) );
        s.push_type = euler ? em2ds::species::pusher::euler : em2ds::species::pusher::boris;
        s.initialize( box, ntiles, tile_dims, dt, 0, parallel );

        // Randomize positions
        for( int i = 0; i < 3; i++ ) s.advance();

        // Set initial velocity
        float3 const u0 = make_float3( 0.3, -0.5, 0.7 );
        set_u( s.get_particles(), [&]( host_part const & h ) {
            // Small variation with position
            return make_float3( u0.x + 0.01f * ( h.cell[0] % 3 ), u0.y, u0.z - 0.02f * ( h.cell[1] % 2 ) );
        } );
        auto hp0 = host_particles( s.get_particles() );

        em2ds::emf emf( ntiles, tile_dims, box, dt, parallel );
        fill_all( * emf.E, [&]( int c, int i, int j ) {
            double const X[2] = { (double) i, (double) j };
            return useE ? (float) field( Ef0, Eg, c, X ) : 0.0f;
        } );
        fill_all( * emf.B, [&]( int c, int i, int j ) {
            double const X[2] = { (double) i, (double) j };
            return useB ? (float) field( Bf0, Bg, c, X ) : 0.0f;
        } );

        // Fused push / move / deposit (no tile sort, so the particle order
        // is unchanged)
        em2ds::current cur( ntiles, tile_dims, box, dt, parallel );
        em2ds::charge  chr( ntiles, tile_dims, box, dt, parallel );
        cur.zero();
        chr.zero();
        s.push_move( * emf.E, * emf.B, * cur.J, * chr.rho );
        auto hp1 = host_particles( s.get_particles() );

        double const alpha = 0.5 * dt / s.m_q;
        double const dt_dx[2] = { dt * gdims.x / box.x, dt * gdims.y / box.y };
        double err = 0, xerr = 0, energy = 0;
        CHECK( hp0.size() == hp1.size(), "push changed the number of particles" );
        for( size_t i = 0; i < hp0.size() && i < hp1.size(); i++ ) {
            // Move with the new momenta (global position, cell units)
            {
                double const u1[3] = { hp1[i].u.x, hp1[i].u.y, hp1[i].u.z };
                double const rg = 1 / std::sqrt( 1 + u1[0]*u1[0] + u1[1]*u1[1] + u1[2]*u1[2] );
                for( int a = 0; a < 2; a++ ) {
                    double const X1 = hp0[i].X(a) + dt_dx[a] * rg * u1[a];
                    xerr = std::max( xerr, std::abs( hp1[i].X(a) - X1 ) );
                }
            }
            double X[2] = { hp0[i].X(0), hp0[i].X(1) };
            double e[3], b[3];
            for( int c = 0; c < 3; c++ ) {
                e[c] = useE ? field( Ef0, Eg, c, X ) : 0;
                b[c] = useB ? field( Bf0, Bg, c, X ) : 0;
            }
            double u[3] = { hp0[i].u.x, hp0[i].u.y, hp0[i].u.z };
            host_push( euler, alpha, e, b, u, energy );
            double const d = std::abs( u[0] - hp1[i].u.x ) + std::abs( u[1] - hp1[i].u.y ) + std::abs( u[2] - hp1[i].u.z );
            err = std::max( err, d );
        }

        // Energy: device value is normalized by q m_q dA
        double ene[2] = { s.get_energy(), energy };
        MPI_Allreduce( MPI_IN_PLACE, ene, 2, MPI_DOUBLE, MPI_SUM, parallel.get_comm() );
        float2 const dxv = make_float2( box.x / gdims.x, box.y / gdims.y );
        double const norm = s.get_q() * s.m_q * dxv.x * dxv.y;
        double const eerr = std::abs( ene[0] / ( norm * ene[1] ) - 1 );

        CHECK( err < 1e-5, "case %d: max velocity error %g", cs, err );
        CHECK( eerr < 1e-5, "case %d: energy relative error %g", cs, eerr );
        CHECK( xerr < 1e-5, "case %d: max position error %g", cs, xerr );
        max_err = std::max( max_err, err );
        max_eerr = std::max( max_eerr, eerr );
        max_xerr = std::max( max_xerr, xerr );
        nconfig++;
    }

    if ( mpi::rank() == 0 ) printf( "  max velocity error %.1e, max energy error %.1e, max position error %.1e\n",
        max_err, max_eerr, max_xerr );

    return test_result( __func__, nconfig );
}

/**
 * @brief Test kernel: tracks all particles with part2d::tile_exit, as a
 *        particle advance kernel would (without moving them)
 *
 * @note Launch with grid( local tiles, blocks per tile )
 */
__global__ void tile_exit_test_kernel( part2d::particles_view const part, part2d::tile_exit_view const exit ) {
    const int tile_id  = blockIdx.x;
    const int np       = part.tile_np[ tile_id ];
    const int set_size = ( ( ( np + gridDim.y - 1 ) / gridDim.y + 31 ) / 32 ) * 32;
    const int begin    = blockIdx.y * set_size;
    if ( begin >= np ) return;
    const int end      = ( begin + set_size < np ) ? begin + set_size : np;

    int2 const * __restrict__ ix = & part.ix[ part.tile_offset[ tile_id ] ];

    part2d::tile_exit tracker( exit, tile_id );
    for( int i = begin + gpu::block::thread_rank(); i < end; i += gpu::block::num_threads() )
        tracker.check( i, ix[i] );
    tracker.finish( end - begin );
}

/**
 * @brief Particles of each local tile (all quantities, bit patterns), sorted,
 *        for comparing two particle buffers independently of the order
 *        inside each tile
 *
 * @param p         Particles
 * @param nbad      (in/out) Incremented for each particle outside its tile
 * @return          One sorted list per local tile, {ix.x, ix.y, x (2), u (3)}
 */
std::vector< std::vector< std::array< uint32_t, 7 > > > tile_particles( part2d::particles & p, int & nbad ) {
    auto v = p.view();
    uint2 const nt = p.get_local_ntiles();
    int const nlt  = nt.x * nt.y;
    uint2 const td = p.get_tile_dims();
    std::vector<int> np( nlt ), off( nlt );
    gpu::device::memcpy_tohost( np.data(), v.tile_np, nlt );
    gpu::device::memcpy_tohost( off.data(), v.tile_offset, nlt );
    std::vector< std::vector< std::array< uint32_t, 7 > > > out( nlt );
    for( int t = 0; t < nlt; t++ ) {
        if ( np[t] == 0 ) continue;
        std::vector<int2> ix( np[t] ); std::vector<float2> x( np[t] ); std::vector<float3> u( np[t] );
        gpu::device::memcpy_tohost( ix.data(), &v.ix[ off[t] ], np[t] );
        gpu::device::memcpy_tohost( x.data(),  &v.x[ off[t] ],  np[t] );
        gpu::device::memcpy_tohost( u.data(),  &v.u[ off[t] ],  np[t] );
        for( int i = 0; i < np[t]; i++ ) {
            nbad += ( ix[i].x < 0 || ix[i].x >= (int) td.x || ix[i].y < 0 || ix[i].y >= (int) td.y );
            std::array< uint32_t, 7 > k;
            k[0] = ix[i].x; k[1] = ix[i].y;
            std::memcpy( &k[2], &x[i], sizeof( float2 ) );
            std::memcpy( &k[4], &u[i], sizeof( float3 ) );
            out[t].push_back( k );
        }
        std::sort( out[t].begin(), out[t].end() );
    }
    return out;
}

/**
 * @brief Checks that the tile buffer regions of a particle buffer do not
 *        overlap
 */
bool tiles_disjoint( part2d::particles & p ) {
    auto v = p.view();
    uint2 const nt = p.get_local_ntiles();
    int const nlt  = nt.x * nt.y;
    std::vector<int> np( nlt ), off( nlt );
    gpu::device::memcpy_tohost( np.data(), v.tile_np, nlt );
    gpu::device::memcpy_tohost( off.data(), v.tile_offset, nlt );
    std::vector< std::pair<int,int> > r;
    for( int t = 0; t < nlt; t++ ) if ( np[t] > 0 ) r.push_back( { off[t], off[t] + np[t] } );
    std::sort( r.begin(), r.end() );
    for( size_t i = 1; i < r.size(); i++ ) if ( r[i].first < r[i-1].second ) return false;
    return true;
}

/**
 * @brief Tests the tracking of particles leaving their tiles inside a kernel
 *        (part2d::tile_exit, particles::tile_exit() and
 *        tile_sort( ..., bnd_checked = true ))
 *
 * @details Two identical particle sets; the cell of every particle is shifted
 *          by -1, 0 or +1 along each direction (deterministic pattern), so
 *          that particles leave their tile in all directions (and node, for
 *          P > 1), or the box through open boundaries. The first set is
 *          tracked with tile_exit_test_kernel() and sorted with bnd_checked
 *          = true, the second is sorted normally (bnd_check()). Both must
 *          give the same particles in each tile, all inside their tile, and
 *          the same global number of particles. Repeated for the 4
 *          combinations of x / y periodic boundaries (open otherwise) and 1
 *          and 2 blocks per tile (block size 96).
 */
int test_tile_exit() {
    test_header( __func__ );
    int nconfig = 0;

    uint2  const pdims     = test_partition();
    uint2  const tile_dims = make_uint2( 3, 4 );
    uint2  const ntiles    = make_uint2( 4, 2 * pdims.y );
    float2 const box       = make_float2( 0.5f * ntiles.x * tile_dims.x, 0.4f * ntiles.y * tile_dims.y );
    float  const dt        = 0.1;

    // Shift the cell of all particles by -1, 0, +1 (pattern from the tile and index)
    auto shift_cells = []( part2d::particles & p ) {
        auto v = p.view();
        uint2 const nt = p.get_local_ntiles();
        int const nlt  = nt.x * nt.y;
        std::vector<int> np( nlt ), off( nlt );
        gpu::device::memcpy_tohost( np.data(), v.tile_np, nlt );
        gpu::device::memcpy_tohost( off.data(), v.tile_offset, nlt );
        size_t size = 0;
        for( int t = 0; t < nlt; t++ ) size = std::max<size_t>( size, off[t] + np[t] );
        if ( size == 0 ) return;
        std::vector<int2> ix( size );
        gpu::device::memcpy_tohost( ix.data(), v.ix, size );
        for( int t = 0; t < nlt; t++ )
            for( int i = 0; i < np[t]; i++ ) {
                int2 & c = ix[ off[t] + i ];
                unsigned const h = 2654435761u * ( 7u * t + 13u * i + 1u );
                c.x += int( ( h >> 7 ) % 3 ) - 1;
                c.y += int( ( h >> 13 ) % 3 ) - 1;
            }
        gpu::host::memcpy_todevice( v.ix, ix.data(), size );
    };

    for( int per = 0; per < 4; per++ )
    for( unsigned const blocks : { 1u, 2u } ) {
        int2 const periodic = make_int2( per & 1, ( per >> 1 ) & 1 );
        mpi::cart2d parallel( pdims, periodic );

        em2ds::species::bc_type bc;
        bc.x.lower = bc.x.upper = periodic.x ? em2ds::species::bc::periodic : em2ds::species::bc::open;
        bc.y.lower = bc.y.upper = periodic.y ? em2ds::species::bc::periodic : em2ds::species::bc::open;

        // Two identical particle sets
        em2ds::species sa( "a", -1.0f, make_uint2( 2, 3 ) ), sb( "b", -1.0f, make_uint2( 2, 3 ) );
        for( auto * sp : { &sa, &sb } ) {
            sp -> set_bc( bc );
            sp -> set_udist( em2ds::udist::thermal( make_float3( 0.1, 0.2, 0.3 ) ) );
            sp -> initialize( box, ntiles, tile_dims, dt, 1, parallel );
        }
        part2d::particles & pa = sa.get_particles();
        part2d::particles & pb = sb.get_particles();
        shift_cells( pa );
        shift_cells( pb );

        part2d::particles tmp( pa.get_global_ntiles(), pa.get_tile_dims(), pa.get_max_part(), parallel, pa.get_periodic() );
        part2d::particle_sort sort( pa.get_local_ntiles(), pa.get_max_part(), parallel, pa.get_periodic() );

        // Tracked in a kernel
        auto const exit = pa.tile_exit( sort );
        dim3 const grid( pa.get_local_ntiles().x * pa.get_local_ntiles().y, blocks );
        tile_exit_test_kernel <<< grid, 96 >>> ( pa.view(), exit );
        pa.tile_sort( tmp, sort, nullptr, true );

        // Reference: bnd_check()
        pb.tile_sort( tmp, sort );

        int nbad = 0;
        auto const ra = tile_particles( pa, nbad );
        auto const rb = tile_particles( pb, nbad );
        uint64_t np[2] = { pa.local_np(), pb.local_np() };
        MPI_Allreduce( MPI_IN_PLACE, np, 2, MPI_UINT64_T, MPI_SUM, parallel.get_comm() );

        CHECK( ra == rb, "particles differ from reference (per %d, blocks %u)", per, blocks );
        CHECK( nbad == 0, "%d particles outside their tile (per %d, blocks %u)", nbad, per, blocks );
        CHECK( np[0] == np[1], "%llu particles, reference %llu (per %d, blocks %u)",
            (unsigned long long) np[0], (unsigned long long) np[1], per, blocks );
        if ( mpi::rank() == 0 && nconfig == 0 )
            printf( "  %llu particles after the sort\n", (unsigned long long) np[0] );
        nconfig++;
    }

    return test_result( __func__, nconfig );
}

/**
 * @brief Tests the tile sort after the particle advance with fields
 *        (species::advance( emf, current, charge ))
 *
 * @details Thermal electron / ion plasma, advanced with the full simulation
 *          loop for several iterations. After each iteration all particles
 *          must be inside the box and inside their tile, the tile buffer
 *          regions must not overlap and the global number of particles must
 *          not change. Run with periodic species boundaries (particles
 *          leaving their tiles tracked by the fused kernel, see
 *          species::track_exit()) and with reflecting y boundaries (regular
 *          tile sort).
 */
int test_species_tiles() {
    test_header( __func__ );
    int nconfig = 0;

    uint2  const pdims     = test_partition();
    uint2  const tile_dims = make_uint2( 4, 4 );
    uint2  const ntiles    = make_uint2( 4, 2 * pdims.y );
    uint2  const gdims     = make_uint2( ntiles.x * tile_dims.x, ntiles.y * tile_dims.y );
    float2 const dx        = make_float2( 0.2f, 0.25f );
    float2 const box       = make_float2( gdims.x * dx.x, gdims.y * dx.y );
    float  const dt        = 0.9f * em2ds::courant( dx );
    int    const n[2]      = { (int) gdims.x, (int) gdims.y };

    for( bool const refl : { false, true } ) {
        em2ds::simulation sim( ntiles, tile_dims, box, dt, pdims );

        em2ds::species elec( "electrons", -1.0f, make_uint2( 2, 2 ) );
        em2ds::species ions( "ions", 100.0f, make_uint2( 2, 2 ) );
        elec.set_udist( em2ds::udist::thermal( make_float3( 0.4, 0.4, 0.4 ) ) );
        ions.set_udist( em2ds::udist::thermal( make_float3( 0.04, 0.04, 0.04 ) ) );
        if ( refl ) {
            em2ds::species::bc_type bc( em2ds::species::bc::periodic );
            bc.y.lower = bc.y.upper = em2ds::species::bc::reflecting;
            elec.set_bc( bc );
            ions.set_bc( bc );
        }
        sim.add_species( elec );
        sim.add_species( ions );

        CHECK( elec.track_exit() == ! refl, "track_exit() is %d with reflecting boundaries %d", elec.track_exit(), refl );

        uint64_t const np0 = elec.global_np( true ) + ions.global_np( true );

        size_t bad = 0, bad_tile = 0, bad_overlap = 0, bad_np = 0;
        for( int it = 0; it < 12; it++ ) {
            sim.advance();
            int const gt = (int) ntiles.x;
            int const td[2] = { (int) tile_dims.x, (int) tile_dims.y };
            for( auto * sp : { &elec, &ions } ) {
                bad_overlap += ! tiles_disjoint( sp -> get_particles() );
                for( auto const & h : host_particles( sp -> get_particles() ) ) {
                    int const t[2] = { h.gtile % gt, h.gtile / gt };
                    float const xv[2] = { h.x.x, h.x.y };
                    for( int a = 0; a < 2; a++ ) {
                        bad += ( h.cell[a] < 0 || h.cell[a] >= n[a] || xv[a] < -0.5f || xv[a] >= 0.5f );
                        int const ix = h.cell[a] - t[a] * td[a];
                        bad_tile += ( ix < 0 || ix >= td[a] );
                    }
                }
            }
            bad_np += ( elec.global_np( true ) + ions.global_np( true ) != np0 );
        }

        CHECK( bad == 0, "reflecting %d: %zu invalid particle positions", refl, bad );
        CHECK( bad_tile == 0, "reflecting %d: %zu particles outside their tile", refl, bad_tile );
        CHECK( bad_overlap == 0, "reflecting %d: %zu overlapping tile buffers", refl, bad_overlap );
        CHECK( bad_np == 0, "reflecting %d: number of particles changed in %zu iterations", refl, bad_np );
        if ( mpi::rank() == 0 && nconfig == 0 )
            printf( "  %llu particles, 12 iterations\n", (unsigned long long) np0 );
        nconfig++;
    }

    return test_result( __func__, nconfig );
}

/**
 * @brief Checks that every cell of every tile buffer of a vector grid (guard
 *        cells included) holds the value of the (periodic) global cell it
 *        maps to
 *
 * @return Number of mismatched values (local)
 */
size_t check_gc( grid::tiled2d_vec3<float> & g, MPI_Comm comm ) {
    auto const glob = gather_global( g, comm );
    uint2 const G = g.get_global_dims();
    auto v = g.view();
    std::vector<float3> h( v.buffer_size() );
    gpu::device::memcpy_tohost( h.data(), v.d_buffer, h.size() );
    uint2 const ext = v.tile_ext_dims;
    size_t bad = 0;
    for( unsigned ty = 0; ty < v.local_ntiles.y; ty++ )
    for( unsigned tx = 0; tx < v.local_ntiles.x; tx++ ) {
        size_t const t0 = ( static_cast<size_t>( ty ) * v.local_ntiles.x + tx ) * v.tile_vol;
        int const ox = ( v.local_tile_start.x + tx ) * v.tile_dims.x - v.gc.x.lower;
        int const oy = ( v.local_tile_start.y + ty ) * v.tile_dims.y - v.gc.y.lower;
        for( unsigned j = 0; j < ext.y; j++ ) for( unsigned i = 0; i < ext.x; i++ ) {
            int const gi = ( ( ox + (int) i ) % (int) G.x + (int) G.x ) % (int) G.x;
            int const gj = ( ( oy + (int) j ) % (int) G.y + (int) G.y ) % (int) G.y;
            float3 const val = h[ t0 + j * ext.x + i ];
            size_t const k = 3 * ( (size_t) gj * G.x + gi );
            bad += ( val.x != (float) glob[k] ) + ( val.y != (float) glob[k+1] ) + ( val.z != (float) glob[k+2] );
        }
    }
    return bad;
}

/**
 * @brief Tests the guard cells of the E and B fields after the field advance
 *
 * @details The fields are set by the inverse FFT, which scatters the values
 *          into the tile buffers, guard cells included (tiled2d_vec3::
 *          scatter(), guard cells along y set with messages for P > 1). After
 *          each of a few iterations of a thermal plasma (non-zero fields
 *          everywhere), every cell of every tile buffer of E and B must hold
 *          the value of the (periodic) global cell it maps to.
 */
int test_field_gc() {
    test_header( __func__ );
    int nconfig = 0;

    uint2  const pdims     = test_partition();
    uint2  const tile_dims = make_uint2( 4, 4 );
    uint2  const ntiles    = make_uint2( 4, 2 * pdims.y );
    uint2  const gdims     = make_uint2( ntiles.x * tile_dims.x, ntiles.y * tile_dims.y );
    float2 const dx        = make_float2( 0.2f, 0.25f );
    float2 const box       = make_float2( gdims.x * dx.x, gdims.y * dx.y );
    float  const dt        = 0.9f * em2ds::courant( dx );

    em2ds::simulation sim( ntiles, tile_dims, box, dt, pdims );
    em2ds::species elec( "electrons", -1.0f, make_uint2( 2, 2 ) );
    elec.set_udist( em2ds::udist::thermal( make_float3( 0.3, 0.3, 0.3 ) ) );
    sim.add_species( elec );

    size_t bad[2] = { 0, 0 };
    for( int it = 0; it < 4; it++ ) {
        sim.advance();
        bad[0] += check_gc( * sim.emf.E, sim.parallel.get_comm() );
        bad[1] += check_gc( * sim.emf.B, sim.parallel.get_comm() );
        nconfig++;
    }
    CHECK( bad[0] == 0, "%zu E values in the tile buffers differ from the global field", bad[0] );
    CHECK( bad[1] == 0, "%zu B values in the tile buffers differ from the global field", bad[1] );

    return test_result( __func__, nconfig );
}

/**
 * @brief Tests the Gaussian laser (em2ds::laser::gaussian)
 *
 * @details A short (few wavelengths) Gaussian pulse, with noticeable kx = 0
 *          content, is added with the filter disabled. Then:
 *          - the z components (E_z, B_z, not changed by lon_x()) must match
 *            the real space fields set by laser::gaussian::launch(), and the
 *            y components may only differ by the kx = 0 correction of
 *            lon_x(), i.e. by an amount that does not depend on x
 *          - the k-space fields fEt / fB must be divergence free for all
 *            modes, purely transverse on the kx = 0 column (F_x = 0, and
 *            F_y = 0 for ky != 0)
 *          - the field energy must be conserved over 60 iterations (the
 *            PSATD solver assumes purely transverse fEt / fB; a
 *            longitudinal part oscillates instead of staying constant)
 */
int test_laser_gaussian() {
    test_header( __func__ );
    int nconfig = 0;

    uint2  const pdims     = test_partition();
    uint2  const tile_dims = make_uint2( 16, 16 );
    uint2  const ntiles    = make_uint2( 4, 2 * pdims.y );
    uint2  const gdims     = make_uint2( ntiles.x * tile_dims.x, ntiles.y * tile_dims.y );
    float2 const dx        = make_float2( 0.1f, 0.2f );
    float2 const box       = make_float2( gdims.x * dx.x, gdims.y * dx.y );
    float  const dt        = 0.05f;

    mpi::cart2d parallel( pdims );
    em2ds::emf emf( ntiles, tile_dims, box, dt, parallel );

    em2ds::laser::gaussian laser;
    laser.start = 4.0;
    laser.fwhm = 1.5;
    laser.a0 = 0.1;
    laser.omega0 = 2 * M_PI;
    laser.polarization = M_PI / 4;
    laser.W0 = 0.6;
    laser.focus = 3.0;
    laser.axis = box.y / 2;
    laser.filter = make_float2( 1, 1 );
    CHECK( laser.add( emf ) == 0, "laser::add() failed" );
    double const amp = laser.omega0 * laser.a0;

    // Real space fields set by launch() (before lon_x())
    grid::tiled2d_vec3<float> lE( ntiles, tile_dims, emf.E -> gc, parallel );
    grid::tiled2d_vec3<float> lB( ntiles, tile_dims, emf.B -> gc, parallel );
    lE.zero(); lB.zero();
    laser.launch( lE, lB, box );

    auto const gE = gather_global( * emf.E, parallel.get_comm() );
    auto const gB = gather_global( * emf.B, parallel.get_comm() );
    auto const rE = gather_global( lE, parallel.get_comm() );
    auto const rB = gather_global( lB, parallel.get_comm() );

    // z: unchanged; y: x independent difference (kx = 0 correction)
    double errz = 0, erry = 0, corr = 0;
    for( unsigned j = 0; j < gdims.y; j++ ) {
        double d0[2] = { 0, 0 };
        for( unsigned i = 0; i < gdims.x; i++ ) {
            size_t const k = 3 * ( (size_t) j * gdims.x + i );
            errz = std::max( { errz, std::abs( gE[k+2] - rE[k+2] ), std::abs( gB[k+2] - rB[k+2] ) } );
            double const d[2] = { gE[k+1] - rE[k+1], gB[k+1] - rB[k+1] };
            for( int c = 0; c < 2; c++ ) {
                if ( i == 0 ) d0[c] = d[c];
                erry = std::max( erry, std::abs( d[c] - d0[c] ) );
                corr = std::max( corr, std::abs( d[c] ) );
            }
        }
    }
    CHECK( errz < 1e-5 * amp, "z components differ from the launched fields by %g (amplitude %g)", errz, amp );
    CHECK( erry < 1e-5 * amp, "y components differ from the launched fields by an x dependent amount %g (amplitude %g)", erry, amp );
    CHECK( corr < 5e-3 * amp, "kx = 0 correction too large (%g, amplitude %g)", corr, amp );

    // Spectral divergence and the kx = 0 column
    float2 const dk = grid::fft::dk( box );
    double div = 0, ref = 0, f0 = 0;
    for( auto * f : { emf.fEt, emf.fB } ) {
        uint2 const kd = f -> get_local_dims(), ks = f -> get_local_start(), gk = f -> get_global_dims();
        size_t const n = f -> buffer_size();
        std::vector< em2ds::emf::complex_t > hx( n ), hy( n ), hz( n );
        gpu::device::memcpy_tohost( hx.data(), f -> x(), n );
        gpu::device::memcpy_tohost( hy.data(), f -> y(), n );
        gpu::device::memcpy_tohost( hz.data(), f -> z(), n );
        for( unsigned j = 0; j < kd.y; j++ ) for( unsigned i = 0; i < kd.x; i++ ) {
            size_t const idx = (size_t) j * kd.x + i;
            float2 const kv = grid::fft::k( make_int2( ks.x + i, ks.y + j ), gk, dk );
            std::complex<double> const fx( hx[idx].real(), hx[idx].imag() );
            std::complex<double> const fy( hy[idx].real(), hy[idx].imag() );
            std::complex<double> const fz( hz[idx].real(), hz[idx].imag() );
            if ( ks.x + i == 0 ) {
                f0 = std::max( f0, std::abs( fx ) );
                if ( ks.y + j != 0 ) f0 = std::max( f0, std::abs( fy ) );
            }
            div = std::max( div, std::abs( (double) kv.x * fx + (double) kv.y * fy ) );
            ref = std::max( ref, std::sqrt( (double) kv.x * kv.x + (double) kv.y * kv.y ) *
                                 std::sqrt( std::norm( fx ) + std::norm( fy ) + std::norm( fz ) ) );
        }
    }
    double gref;
    MPI_Allreduce( &ref, &gref, 1, MPI_DOUBLE, MPI_MAX, parallel.get_comm() );
    CHECK( div < 1e-5 * gref, "spectral divergence %g (reference %g)", div, gref );
    CHECK( f0 == 0, "kx = 0 column not purely transverse (%g)", f0 );

    // Energy conservation
    double3 eE0, eB0, eE1, eB1;
    emf.get_energy( eE0, eB0 );
    for( int n = 0; n < 60; n++ ) emf.advance();
    emf.get_energy( eE1, eB1 );
    double const e0 = eE0.x + eE0.y + eE0.z + eB0.x + eB0.y + eB0.z;
    double const e1 = eE1.x + eE1.y + eE1.z + eB1.x + eB1.y + eB1.z;
    // Without the kx = 0 correction the relative change is ~1e-5 (emulator)
    CHECK( std::abs( e1 - e0 ) < 2e-6 * e0, "energy %g -> %g (relative change %g)", e0, e1, ( e1 - e0 ) / e0 );
    CHECK( eE0.x > 0, "no longitudinal field" );

    if ( mpi::root() )
        printf( "  kx = 0 correction %.2e, divergence %.1e, energy change %.1e (relative)\n",
            corr / amp, div / gref, std::abs( e1 - e0 ) / e0 );
    nconfig++;

    return test_result( __func__, nconfig );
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

    // Report kernel launch failures where they happen (see
    // gpu::device::check_launch_if_enabled())
    gpu::device::launch_checks = true;

    // Initialize the FFT library (NVSHMEM)
    grid::fft::init();

    int errors = 0;
    errors += test_deposit();
    errors += test_push();
    errors += test_tile_exit();
    errors += test_species_tiles();
    errors += test_field_gc();
    errors += test_laser_gaussian();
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
