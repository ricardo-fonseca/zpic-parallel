/**
 * @file test.cu
 * @brief em3ds unit tests (built with `make test`)
 *
 * @note Steps 1 (3D FFTs), 2 (charge, current, lowpass filter), 3
 *       (PSATD field solver, laser pulses), 4 (species, simulation) and 5
 *       (diagnostics, k-space output).
 *       The FFTs use the cuFFTMp built-in slab
 *       distributions, so the parallel partition must be (1, 1, P): the
 *       tests run on that partition for the number of MPI processes. Run
 *       with e.g.
 *
 *          ./mpgrun 4 ./zpic_test
 */

#include <iostream>
#include <sstream>
#include <cstdio>
#include <cstdint>
#include <cstring>
#include <vector>
#include <string>
#include <algorithm>
#include <limits>
#include <memory>
#include <array>
#include <map>
#include <cmath>
#include <complex>

#include "core/gpu.cuh"
#include "parallel/mpi.hpp"
#include "parallel/partition.hpp"
#include "util/term.hpp"

#include "core/vec_types.cuh"
#include "grid/tiled3d.cuh"
#include "grid/tiled3d_vec3.cuh"
#include "grid/flat3d.cuh"
#include "grid/flat3d_xyz.cuh"
#include "grid/fft3d.cuh"

#include "filter.cuh"
#include "charge.hpp"
#include "current.hpp"
#include "emf.hpp"
#include "laser.hpp"
#include "species.hpp"
#include "em3ds.hpp"
#include "zpic.hpp"

#include <type_traits>
#include <functional>

using complex_t = grid::fft::complex_t;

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
 * @brief Grid configurations used by the FFT tests
 *
 * @note The real space z slabs of the tiled grid must match the cuFFTMp slab
 *       distribution. Since tiles must be at least as large as the guard cells
 *       (tile z size >= 3), this requires global_ntiles.z to be divisible by
 *       the number of processes
 */
struct fft_config {
    uint3 ntiles;
    uint3 tile_dims;

    uint3 gdims() const { return ntiles * tile_dims; }

    /// @brief Checks if the configuration can be used with P processes
    bool valid( unsigned const P ) const {
        uint3 const g = gdims();
        if ( g.z < P || g.y < P ) return false;
        return ntiles.z % P == 0;
    }
};

/// @brief FFT test configurations: even / odd sizes, non-cubic
static const fft_config fft_configs[] = {
    { make_uint3( 4, 3, 12 ), make_uint3( 4, 4, 3 ) },   // 16 x 12 x 36, P = 1,2,3,4,6,12
    { make_uint3( 3, 2, 5 ),  make_uint3( 5, 7, 3 ) },   // 15 x 14 x 15, P = 1,5 (uneven ky split)
    { make_uint3( 3, 5, 4 ),  make_uint3( 4, 3, 3 ) },   // 12 x 15 x 12, P = 1,2,4 (uneven ky split)
    { make_uint3( 2, 4, 4 ),  make_uint3( 8, 4, 4 ) },   // 16 x 16 x 16, P = 1,2,4
};

/**
 * @brief Deterministic test value for global cell (i,j,k), component c
 */
float test_value( int i, int j, int k, int c = 0 ) {
    uint32_t h = ( ( i * 73856093u ) ^ ( j * 19349663u ) ^ ( k * 83492791u ) ^ ( c * 2654435761u ) );
    h ^= h >> 13; h *= 0x5bd1e995u; h ^= h >> 15;
    return ( h & 0xffff ) / 65536.0f - 0.5f;
}

/**
 * @brief Fills the local part of a tiled grid from a function of the global
 *        cell index
 *
 * @note Collective (scatter updates guard cells)
 */
template< class F >
void fill( grid::tiled3d<float> & g, F f ) {
    uint3 const ld = g.get_local_dims();
    uint3 const ls = g.get_local_tile_start() * g.tile_dims;
    std::size_t const n = (std::size_t) ld.x * ld.y * ld.z;
    std::vector<float> h( n );
    for( unsigned k = 0; k < ld.z; k++ ) for( unsigned j = 0; j < ld.y; j++ ) for( unsigned i = 0; i < ld.x; i++ )
        h[ ( k * ld.y + j ) * ld.x + i ] = f( ls.x + i, ls.y + j, ls.z + k );
    float * d = gpu::device::malloc<float>( n );
    gpu::host::memcpy_todevice( d, h.data(), n );
    g.scatter( d, 1.0f );
    gpu::device::free( d );
}

/**
 * @brief Copies the local part of a tiled grid to host memory
 *        (x varying fastest)
 */
std::vector<float> to_host( grid::tiled3d<float> const & g ) {
    uint3 const ld = g.get_local_dims();
    std::size_t const n = (std::size_t) ld.x * ld.y * ld.z;
    float * d = gpu::device::malloc<float>( n );
    g.gather( d );
    std::vector<float> h( n );
    gpu::device::memcpy_tohost( h.data(), d, n );
    gpu::device::free( d );
    return h;
}

/**
 * @brief Copies the local part of a k-space grid to host memory
 */
std::vector<complex_t> to_host( complex_t const * d_data, std::size_t const n ) {
    std::vector<complex_t> h( n );
    gpu::device::memcpy_tohost( h.data(), d_data, n );
    return h;
}

/**
 * @brief Tests mpi::cart3d::swap_yz_t
 *
 * @details For the (1,1,P) and (1,P,1) partitions the swapped partition must
 *          keep the rank, swap the y / z coordinates, dimensions and
 *          periodicity.
 */
int test_swap_yz() {
    test_header( __func__ );
    int nconfig = 0;
    unsigned const P = mpi::size();

    for( uint3 const dims : { make_uint3( 1, 1, P ), make_uint3( 1, P, 1 ) } ) {
        for( int per = 0; per < 4; per++ ) {
            int3 const periodic = make_int3( 1, per & 1, ( per >> 1 ) & 1 );
            mpi::cart3d part( dims, periodic );
            mpi::cart3d swp( part, mpi::cart3d::swap_yz_t{} );
            int3 const c = part.get_coords(), s = swp.get_coords();
            CHECK( swp.get_rank() == part.get_rank(), "rank" );
            CHECK( s.x == c.x && s.y == c.z && s.z == c.y, "coords (%d,%d,%d) vs (%d,%d,%d)", s.x, s.y, s.z, c.x, c.y, c.z );
            CHECK( swp.dims.x == dims.x && swp.dims.y == dims.z && swp.dims.z == dims.y, "dims" );
            CHECK( swp.periodic.x == periodic.x && swp.periodic.y == periodic.z && swp.periodic.z == periodic.y, "periodic" );
            nconfig++;
        }
    }
    return test_result( __func__, nconfig );
}

/**
 * @brief Tests grid::flat3d / flat3d_xyz
 *
 * @details Local grids must cover the global grid exactly once (with and
 *          without granularity); zero(), set(), add() and the
 *          pre-allocated buffer constructor are checked on the device data.
 */
int test_flat3d() {
    test_header( __func__ );
    int nconfig = 0;
    unsigned const P = mpi::size();

    for( uint3 const dims : { make_uint3( 1, 1, P ), make_uint3( 1, P, 1 ), make_uint3( P, 1, 1 ) } ) {
        mpi::cart3d part( dims );
        uint3 const gdims = make_uint3( 6, 2 * P + 1, 2 * P + 3 );

        grid::flat3d<float> a( gdims, part );
        grid::flat3d<float> b( gdims, part );

        // Coverage
        uint3 const ld = a.get_local_dims(), ls = a.get_local_start();
        std::vector<int> cover( gdims.x * gdims.y * gdims.z, 0 );
        for( unsigned k = 0; k < ld.z; k++ ) for( unsigned j = 0; j < ld.y; j++ ) for( unsigned i = 0; i < ld.x; i++ )
            cover[ ( ( ls.z + k ) * gdims.y + ls.y + j ) * gdims.x + ls.x + i ]++;
        MPI_Allreduce( MPI_IN_PLACE, cover.data(), cover.size(), MPI_INT, MPI_SUM, MPI_COMM_WORLD );
        bool ok = true;
        for( auto c : cover ) ok = ok && ( c == 1 );
        CHECK( ok, "flat3d local grids do not cover the global grid exactly once" );
        CHECK( a.buffer_size() == (std::size_t) ld.x * ld.y * ld.z, "buffer_size" );

        // zero / set / add
        a.set( 1.5f ); b.set( 2.0f ); a.add( b );
        std::vector<float> ha( a.buffer_size() );
        gpu::device::memcpy_tohost( ha.data(), a.data(), ha.size() );
        bool okv = true;
        for( auto v : ha ) okv = okv && ( v == 3.5f );
        CHECK( okv, "set / add" );
        a.zero();
        gpu::device::memcpy_tohost( ha.data(), a.data(), ha.size() );
        okv = true;
        for( auto v : ha ) okv = okv && ( v == 0 );
        CHECK( okv, "zero" );
        nconfig++;

        // Granularity
        uint3 const gran = make_uint3( 2, 1, 1 );
        grid::flat3d_xyz<float> c( make_uint3( 4 * P, 3, 5 ), part, gran );
        CHECK( c.get_local_dims().x % gran.x == 0, "granularity" );
        c.set( 1, 2, 3 );
        grid::flat3d_xyz<float> e( make_uint3( 4 * P, 3, 5 ), part, gran );
        e.set( 10, 20, 30 );
        c.add( e );
        std::vector<float> hx( c.buffer_size() ), hy( c.buffer_size() ), hz( c.buffer_size() );
        gpu::device::memcpy_tohost( hx.data(), c.x(), hx.size() );
        gpu::device::memcpy_tohost( hy.data(), c.y(), hy.size() );
        gpu::device::memcpy_tohost( hz.data(), c.z(), hz.size() );
        okv = true;
        for( size_t i = 0; i < hx.size(); i++ ) okv = okv && hx[i] == 11 && hy[i] == 22 && hz[i] == 33;
        CHECK( okv, "flat3d_xyz set / add" );
        nconfig++;
    }
    return test_result( __func__, nconfig );
}

/**
 * @brief Tests grid::fft::k() and global_kdims()
 */
int test_fft_k() {
    test_header( __func__ );
    int nconfig = 0;

    float3 const dk = grid::fft::dk( make_float3( 1, 2, 4 ) );
    CHECK( std::abs( dk.x - 2 * M_PI ) < 1e-5 && std::abs( dk.y - M_PI ) < 1e-5 && std::abs( dk.z - M_PI / 2 ) < 1e-5, "dk" );

    for( uint3 const g : { make_uint3( 8, 8, 8 ), make_uint3( 7, 5, 9 ) } ) {
        uint3 const gk = grid::fft::global_kdims( g );
        CHECK( gk.x == g.x / 2 + 1 && gk.y == g.y && gk.z == g.z, "global_kdims" );
        for( int j = 0; j < (int) g.y; j++ ) for( int k = 0; k < (int) g.z; k++ ) {
            float3 const kv = grid::fft::k( make_int3( 1, j, k ), gk, make_float3( 1, 1, 1 ) );
            int const my = ( 2 * j < (int) g.y ) ? j : j - (int) g.y;
            int const mz = ( 2 * k < (int) g.z ) ? k : k - (int) g.z;
            CHECK( kv.x == 1 && kv.y == my && kv.z == mz, "k(1,%d,%d) = (%g,%g,%g)", j, k, kv.x, kv.y, kv.z );
        }
        nconfig++;
    }
    return test_result( __func__, nconfig );
}

/**
 * @brief A real space Fourier mode, a cos( 2 pi ( mx x/nx + my y/ny + mz z/nz ) + phi )
 */
struct mode {
    int mx, my, mz;
    double a, phi;
};

/**
 * @brief Expected (unnormalized) r2c transform of a sum of modes, at global
 *        k-space index (i,j,k)
 */
std::complex<double> expected_fft( std::vector<mode> const & modes, uint3 const g, int i, int j, int k ) {
    std::complex<double> v = 0;
    double const N = (double) g.x * g.y * g.z;
    for( auto const & m : modes ) {
        // e^{+i phi} at +m, e^{-i phi} at -m (cuFFT forward transform uses e^{-ikr})
        for( int s : { +1, -1 } ) {
            int const ix = ( ( s * m.mx ) % (int) g.x + (int) g.x ) % (int) g.x;
            int const iy = ( ( s * m.my ) % (int) g.y + (int) g.y ) % (int) g.y;
            int const iz = ( ( s * m.mz ) % (int) g.z + (int) g.z ) % (int) g.z;
            if ( ix == i && iy == j && iz == k ) v += 0.5 * m.a * N * std::polar( 1.0, s * m.phi );
        }
    }
    return v;
}

/// @brief Modes used by the FFT tests (kx = 0 plane, negative ky / kz, Nyquist)
static std::vector<mode> test_modes( uint3 const g ) {
    return {
        { 1,  2, -3, 1.0, 0.3 },
        { 0,  1,  2, 0.5, -1.1 },
        { 3, -1,  0, 0.7, 2.0 },
        { 2,  0, -1, 0.3, 0.0 },
        { (int) g.x / 2 - 1, (int) g.y / 2 - 1, 1, 0.2, 0.7 },
    };
}

/**
 * @brief Tests the r2c / c2r 3D FFTs: k-space layout and normalization
 *
 * @details A sum of cosine modes (including the kx = 0 plane, negative ky /
 *          kz and modes near Nyquist) is transformed with r2c_plan3d; every
 *          local k-space value (global index from the k-space grid local
 *          start, natural [kz][ky][kx] order, split along ky) must match the
 *          analytic result. The c2r transform of the analytic k-space data
 *          must give back the real space modes (normalized), and must not
 *          modify its input. On failure, the root process prints where the
 *          first mode was found, to help diagnose layout problems.
 */
int test_fft_modes() {
    test_header( __func__ );
    int nconfig = 0;
    unsigned const P = mpi::size();

    for( auto const & cfg : fft_configs ) {
        if ( ! cfg.valid( P ) ) continue;
        mpi::cart3d part( make_uint3( 1, 1, P ) );

        bounds_3d<unsigned int> gc;
        gc.x = {1,2}; gc.y = {1,2}; gc.z = {1,2};
        grid::tiled3d<float> real( cfg.ntiles, cfg.tile_dims, gc, part );

        uint3 const g = cfg.gdims();
        auto const modes = test_modes( g );
        auto f = [&]( int i, int j, int k ) {
            double v = 0;
            for( auto const & m : modes )
                v += m.a * std::cos( 2 * M_PI * ( double( m.mx ) * i / g.x + double( m.my ) * j / g.y + double( m.mz ) * k / g.z ) + m.phi );
            return (float) v;
        };
        fill( real, f );

        grid::fft::r2c_plan3d fwd( real );
        grid::fft::c2r_plan3d bwd( real );

        // r2c
        {
            auto fk = fwd.kspace_grid();
            fwd.transform( fk, real );

            uint3 const kd = fk.get_local_dims(), ks = fk.get_local_start();
            uint3 const gk = fk.get_global_dims();
            CHECK( gk.x == g.x / 2 + 1 && gk.y == g.y && gk.z == g.z, "k-space global dims" );
            CHECK( kd.x == gk.x && kd.z == gk.z && ks.x == 0 && ks.z == 0, "k-space split along ky only" );

            auto h = to_host( fk.data(), fk.buffer_size() );
            double const tol = 1e-4 * g.x * g.y * g.z;
            double err = 0;
            for( unsigned k = 0; k < kd.z; k++ ) for( unsigned j = 0; j < kd.y; j++ ) for( unsigned i = 0; i < kd.x; i++ ) {
                complex_t const v = h[ ( k * kd.y + j ) * kd.x + i ];
                auto const ex = expected_fft( modes, g, ks.x + i, ks.y + j, ks.z + k );
                err = std::max( err, std::abs( std::complex<double>( v.real(), v.imag() ) - ex ) );
            }
            CHECK( err < tol, "r2c: max. error %g (tolerance %g), dims %u,%u,%u", err, tol, g.x, g.y, g.z );

            // Diagnostics: where is the first mode?
            int found = 0;
            if ( err >= tol ) {
                double const amp = 0.5 * modes[0].a * g.x * g.y * g.z;
                for( size_t n = 0; n < h.size(); n++ ) {
                    if ( std::abs( std::complex<double>( h[n].real(), h[n].imag() ) ) > 0.9 * amp ) {
                        unsigned const i = n % kd.x, j = ( n / kd.x ) % kd.y, k = n / ( kd.x * kd.y );
                        if ( found++ < 4 )
                            printf( "[%d] |F| = %g at local (%u,%u,%u), buffer offset %zu (local kdims %u,%u,%u, kstart %u,%u,%u)\n",
                                mpi::rank(), amp, i, j, k, n, kd.x, kd.y, kd.z, ks.x, ks.y, ks.z );
                    }
                }
            }

            // c2r of the transformed data (round trip)
            grid::tiled3d<float> back( cfg.ntiles, cfg.tile_dims, gc, part );
            bwd.transform( back, fk );
            auto const r0 = to_host( real ), r1 = to_host( back );
            double rerr = 0;
            for( size_t n = 0; n < r0.size(); n++ ) rerr = std::max( rerr, (double) std::abs( r0[n] - r1[n] ) );
            CHECK( rerr < 1e-5, "round trip: max. error %g", rerr );

            // c2r must not modify its input
            auto const h2 = to_host( fk.data(), fk.buffer_size() );
            bool same = true;
            for( size_t n = 0; n < h.size(); n++ ) same = same && h[n].real() == h2[n].real() && h[n].imag() == h2[n].imag();
            CHECK( same, "c2r modified its input" );
        }

        // c2r of the analytic k-space data
        {
            auto fk = bwd.kspace_grid();
            uint3 const kd = fk.get_local_dims(), ks = fk.get_local_start();
            std::vector<complex_t> h( fk.buffer_size() );
            for( unsigned k = 0; k < kd.z; k++ ) for( unsigned j = 0; j < kd.y; j++ ) for( unsigned i = 0; i < kd.x; i++ ) {
                auto const ex = expected_fft( modes, g, ks.x + i, ks.y + j, ks.z + k );
                h[ ( k * kd.y + j ) * kd.x + i ] = complex_t( ex.real(), ex.imag() );
            }
            gpu::host::memcpy_todevice( fk.data(), h.data(), h.size() );

            grid::tiled3d<float> out( cfg.ntiles, cfg.tile_dims, gc, part );
            bwd.transform( out, fk );
            auto const r = to_host( out );
            uint3 const ld = out.get_local_dims(), ls = out.get_local_tile_start() * out.tile_dims;
            double err = 0;
            for( unsigned k = 0; k < ld.z; k++ ) for( unsigned j = 0; j < ld.y; j++ ) for( unsigned i = 0; i < ld.x; i++ )
                err = std::max( err, (double) std::abs( r[ ( k * ld.y + j ) * ld.x + i ] - f( ls.x + i, ls.y + j, ls.z + k ) ) );
            CHECK( err < 1e-5, "c2r: max. error %g, dims %u,%u,%u", err, g.x, g.y, g.z );
        }
        nconfig++;
    }

    return test_result( __func__, nconfig );
}

/**
 * @brief Tests the vector (tiled3d_vec3 / flat3d_xyz) r2c / c2r 3D FFTs
 *
 * @details Each component holds different values; the r2c transform of each
 *          component must match the scalar transform of the same values,
 *          and the c2r transform must give back the original values.
 */
int test_fft_vec3() {
    test_header( __func__ );
    int nconfig = 0;
    unsigned const P = mpi::size();

    for( auto const & cfg : fft_configs ) {
        if ( ! cfg.valid( P ) ) continue;
        mpi::cart3d part( make_uint3( 1, 1, P ) );

        bounds_3d<unsigned int> gc;
        gc.x = {1,2}; gc.y = {1,2}; gc.z = {1,2};
        grid::tiled3d_vec3<float> v( cfg.ntiles, cfg.tile_dims, gc, part );
        grid::tiled3d<float> s( cfg.ntiles, cfg.tile_dims, gc, part );

        // Fill vector grid from 3 scalar fills
        uint3 const ld = v.get_local_dims();
        std::size_t const n = (std::size_t) ld.x * ld.y * ld.z;
        float * dx = gpu::device::malloc<float>( n );
        float * dy = gpu::device::malloc<float>( n );
        float * dz = gpu::device::malloc<float>( n );
        for( int c = 0; c < 3; c++ ) {
            fill( s, [c]( int i, int j, int k ) { return test_value( i, j, k, c ); } );
            s.gather( c == 0 ? dx : ( c == 1 ? dy : dz ) );
        }
        v.scatter( dx, dy, dz, 1.0f );

        grid::fft::r2c_plan3d fwd( v );
        grid::fft::c2r_plan3d bwd( v );

        auto fv = fwd.kspace_grid3();
        fwd.transform( fv, v );

        auto fs = fwd.kspace_grid();
        double err = 0;
        for( int c = 0; c < 3; c++ ) {
            fill( s, [c]( int i, int j, int k ) { return test_value( i, j, k, c ); } );
            fwd.transform( fs, s );
            auto const hs = to_host( fs.data(), fs.buffer_size() );
            auto const hv = to_host( c == 0 ? fv.x() : ( c == 1 ? fv.y() : fv.z() ), fv.buffer_size() );
            for( size_t m = 0; m < hs.size(); m++ )
                err = std::max( err, (double) std::abs( std::complex<float>( hs[m].real() - hv[m].real(), hs[m].imag() - hv[m].imag() ) ) );
        }
        CHECK( err < 1e-6, "vector r2c differs from scalar r2c by %g", err );

        // Round trip
        grid::tiled3d_vec3<float> back( cfg.ntiles, cfg.tile_dims, gc, part );
        bwd.transform( back, fv );
        float * bx = gpu::device::malloc<float>( n );
        float * by = gpu::device::malloc<float>( n );
        float * bz = gpu::device::malloc<float>( n );
        back.gather( bx, by, bz );
        double rerr = 0;
        for( int c = 0; c < 3; c++ ) {
            std::vector<float> a( n ), b( n );
            gpu::device::memcpy_tohost( a.data(), c == 0 ? dx : ( c == 1 ? dy : dz ), n );
            gpu::device::memcpy_tohost( b.data(), c == 0 ? bx : ( c == 1 ? by : bz ), n );
            for( size_t m = 0; m < n; m++ ) rerr = std::max( rerr, (double) std::abs( a[m] - b[m] ) );
        }
        CHECK( rerr < 1e-5, "vector round trip: max. error %g", rerr );

        for( float * p : { dx, dy, dz, bx, by, bz } ) gpu::device::free( p );
        nconfig++;
    }

    return test_result( __func__, nconfig );
}

/**
 * @brief Sets all values of a tiled grid, including guard cells
 *
 * @param g     Tiled grid (tiled3d or tiled3d_vec3)
 * @param f     Function f( i, j, k, inner ) returning the value at global
 *              cell (i,j,k) (not wrapped); `inner` is true for cells inside
 *              the tile (not guard cells)
 */
template< class G, class F >
void fill_all( G & g, F f ) {
    auto v = g.view();
    using V = std::remove_cv_t< std::remove_reference_t< decltype( v.d_buffer[0] ) > >;
    std::vector<V> h( v.buffer_size() );
    uint3 const ext = v.tile_ext_dims;
    for( unsigned tz = 0; tz < v.local_ntiles.z; tz++ )
    for( unsigned ty = 0; ty < v.local_ntiles.y; ty++ )
    for( unsigned tx = 0; tx < v.local_ntiles.x; tx++ ) {
        size_t const t0 = static_cast<size_t>( v.tile_id( tx, ty, tz ) ) * v.tile_vol;
        int const ox = ( v.local_tile_start.x + tx ) * v.tile_dims.x - v.gc.x.lower;
        int const oy = ( v.local_tile_start.y + ty ) * v.tile_dims.y - v.gc.y.lower;
        int const oz = ( v.local_tile_start.z + tz ) * v.tile_dims.z - v.gc.z.lower;
        for( unsigned k = 0; k < ext.z; k++ ) for( unsigned j = 0; j < ext.y; j++ ) for( unsigned i = 0; i < ext.x; i++ ) {
            bool const inner = ( i >= v.gc.x.lower && i < v.gc.x.lower + v.tile_dims.x ) &&
                               ( j >= v.gc.y.lower && j < v.gc.y.lower + v.tile_dims.y ) &&
                               ( k >= v.gc.z.lower && k < v.gc.z.lower + v.tile_dims.z );
            h[ t0 + ( k * ext.y + j ) * ext.x + i ] = f( ox + (int) i, oy + (int) j, oz + (int) k, inner );
        }
    }
    gpu::host::memcpy_todevice( v.d_buffer, h.data(), h.size() );
}

/**
 * @brief Visits all interior (non guard cell) values of a tiled grid
 *
 * @param g     Tiled grid (tiled3d or tiled3d_vec3)
 * @param f     Function f( val, i, j, k ) called with the value at global
 *              cell (i,j,k)
 */
template< class G, class F >
void visit_inner( G & g, F f ) {
    auto v = g.view();
    using V = std::remove_cv_t< std::remove_reference_t< decltype( v.d_buffer[0] ) > >;
    std::vector<V> h( v.buffer_size() );
    gpu::device::memcpy_tohost( h.data(), v.d_buffer, h.size() );
    uint3 const ext = v.tile_ext_dims;
    for( unsigned tz = 0; tz < v.local_ntiles.z; tz++ )
    for( unsigned ty = 0; ty < v.local_ntiles.y; ty++ )
    for( unsigned tx = 0; tx < v.local_ntiles.x; tx++ ) {
        size_t const t0 = static_cast<size_t>( v.tile_id( tx, ty, tz ) ) * v.tile_vol;
        int const ox = ( v.local_tile_start.x + tx ) * v.tile_dims.x;
        int const oy = ( v.local_tile_start.y + ty ) * v.tile_dims.y;
        int const oz = ( v.local_tile_start.z + tz ) * v.tile_dims.z;
        for( unsigned k = 0; k < v.tile_dims.z; k++ ) for( unsigned j = 0; j < v.tile_dims.y; j++ ) for( unsigned i = 0; i < v.tile_dims.x; i++ ) {
            size_t const idx = t0 + ( ( k + v.gc.z.lower ) * ext.y + j + v.gc.y.lower ) * ext.x + i + v.gc.x.lower;
            f( h[ idx ], ox + (int) i, oy + (int) j, oz + (int) k );
        }
    }
}

/**
 * @brief Number of times a cell is covered by tiles (including guard cells)
 *        along one direction, for guard cells {1,2} and periodic boundaries
 *
 * @note A cell receives the upper guard cells (2) of the lower tile if it is
 *       one of the first 2 cells of its tile, and the lower guard cell (1)
 *       of the upper tile if it is the last cell of its tile
 */
int gc_count( int const i, unsigned const tile ) {
    int const l = i % (int) tile;
    return 1 + ( l < 2 ) + ( l == (int) tile - 1 );
}

/**
 * @brief Expected lowpass mask value for global k-space index (kx,ky,kz)
 */
bool lowpass_keep( float3 const c, uint3 const gk, int const kx, int const ky, int const kz ) {
    auto amode = []( int ki, int n ) { return std::abs( ( 2 * ki < n ) ? ki : ki - n ); };
    int const kcx = c.x * float( gk.x - 1 );
    int const kcy = c.y * float( gk.y / 2 );
    int const kcz = c.z * float( gk.z / 2 );
    return kx <= kcx && amode( ky, gk.y ) <= kcy && amode( kz, gk.z ) <= kcz;
}

/**
 * @brief Tests the k-space lowpass filter (em3ds::filter::lowpass)
 *
 * @details Local k-space grids (scalar and vector) are set to constant
 *          values and filtered; every local value must be either unchanged
 *          or zero, according to the cutoff along each direction (kx, |ky|,
 *          |kz|), for several cutoff values including 0 and 1.
 */
int test_lowpass() {
    test_header( __func__ );
    int nconfig = 0;
    unsigned const P = mpi::size();

    float3 const cutoffs[] = {
        make_float3( 0.5f, 0.5f, 0.5f ),
        make_float3( 0.5f, 0.75f, 0.3f ),
        make_float3( 0.2f, 1.0f, 0.6f ),
        make_float3( 1.0f, 1.0f, 1.0f ),
        make_float3( 0.0f, 0.0f, 0.0f ),
    };

    for( auto const & cfg : fft_configs ) {
        if ( ! cfg.valid( P ) ) continue;
        mpi::cart3d part( make_uint3( 1, 1, P ) );

        bounds_3d<unsigned int> gc;
        gc.x = {1,2}; gc.y = {1,2}; gc.z = {1,2};
        grid::tiled3d<float> real( cfg.ntiles, cfg.tile_dims, gc, part );
        grid::fft::r2c_plan3d fwd( real );

        auto fs = fwd.kspace_grid();
        auto fv = fwd.kspace_grid3();
        uint3 const kd = fs.get_local_dims(), ks = fs.get_local_start(), gk = fs.get_global_dims();

        for( auto const c : cutoffs ) {
            em3ds::filter::lowpass filter( c );

            fs.set( complex_t( 1.0f, -1.0f ) );
            filter.apply( fs );
            fv.set( complex_t( 1.0f, 0.0f ), complex_t( 0.0f, 2.0f ), complex_t( 3.0f, 3.0f ) );
            filter.apply( fv );

            auto const hs = to_host( fs.data(), fs.buffer_size() );
            auto const hx = to_host( fv.x(), fv.buffer_size() );
            auto const hy = to_host( fv.y(), fv.buffer_size() );
            auto const hz = to_host( fv.z(), fv.buffer_size() );

            int bad = 0, kept = 0;
            for( unsigned k = 0; k < kd.z; k++ ) for( unsigned j = 0; j < kd.y; j++ ) for( unsigned i = 0; i < kd.x; i++ ) {
                size_t const idx = ( k * kd.y + j ) * kd.x + i;
                bool const keep = lowpass_keep( c, gk, ks.x + i, ks.y + j, ks.z + k );
                float const m = keep ? 1.0f : 0.0f;
                kept += keep;
                if ( hs[idx].real() != m || hs[idx].imag() != -m ) bad++;
                if ( hx[idx].real() != m || hx[idx].imag() != 0 ) bad++;
                if ( hy[idx].real() != 0 || hy[idx].imag() != 2*m ) bad++;
                if ( hz[idx].real() != 3*m || hz[idx].imag() != 3*m ) bad++;
            }
            CHECK( bad == 0, "lowpass cutoff (%g,%g,%g): %d wrong values, dims %u,%u,%u",
                c.x, c.y, c.z, bad, 2 * ( gk.x - 1 ), gk.y, gk.z );

            // Sanity check on the number of kept modes (global)
            long lkept = kept, gkept;
            MPI_Allreduce( &lkept, &gkept, 1, MPI_LONG, MPI_SUM, MPI_COMM_WORLD );
            long ex = 0;
            for( unsigned k = 0; k < gk.z; k++ ) for( unsigned j = 0; j < gk.y; j++ ) for( unsigned i = 0; i < gk.x; i++ )
                ex += lowpass_keep( c, gk, i, j, k );
            CHECK( gkept == ex, "lowpass: global number of kept modes %ld, expected %ld", gkept, ex );
            if ( c.x == 1.0f && c.y == 1.0f && c.z == 1.0f )
                CHECK( ex == (long) gk.x * gk.y * gk.z, "lowpass: cutoff 1 must keep all modes" );
            if ( c.x == 0.0f && c.y == 0.0f && c.z == 0.0f )
                CHECK( ex == 1, "lowpass: cutoff 0 must keep only the k = 0 mode" );
        }

        nconfig++;
    }

    return test_result( __func__, nconfig );
}

/// @brief Cosine mode used in the charge / current filter tests
struct cos_mode {
    int mx, my, mz;
    double a, phi;
    double operator()( int i, int j, int k, uint3 const g ) const {
        return a * std::cos( 2 * M_PI * ( double( mx ) * i / g.x + double( my ) * j / g.y + double( mz ) * k / g.z ) + phi );
    }
};

/**
 * @brief Modes above the default (0.5) lowpass cutoff, each above the
 *        cutoff along a single direction
 */
std::vector<cos_mode> high_modes( uint3 const g ) {
    return {
        { (int) g.x / 2, 1, 0, 0.7, 0.3 },
        { 1, (int) g.y / 2, -1, 0.4, -0.2 },
        { 0, 1, (int) g.z / 2, 0.3, 0.0 },
    };
}

/**
 * @brief Tests the em3ds::charge class
 *
 * @details
 * 1. Guard cell accumulation and neutralizing background: every cell
 *    (including guard cells) is set to 1 and the background to -0.5; after
 *    advance() each interior value must be the number of tiles covering the
 *    cell minus 0.5, and (no filter) the c2r transform of `frho` must give
 *    back `rho`.
 * 2. Default lowpass filter: `rho` (interior only) is set to a low mode plus
 *    3 modes above the cutoff; after advance() `rho` must be unchanged and
 *    the c2r transform of `frho` must hold only the low mode.
 */
int test_charge() {
    test_header( __func__ );
    int nconfig = 0;
    unsigned const P = mpi::size();

    for( auto const & cfg : fft_configs ) {
        if ( ! cfg.valid( P ) ) continue;
        mpi::cart3d part( make_uint3( 1, 1, P ) );
        uint3 const g = cfg.gdims();
        uint3 const t = cfg.tile_dims;
        float3 const box = make_float3( 0.1f * g.x, 0.1f * g.y, 0.1f * g.z );

        // 1. Guard cells and neutralizing background
        {
            em3ds::charge charge( cfg.ntiles, t, box, 0.05f, part );
            charge.set_filter( em3ds::filter::none() );

            fill_all( *charge.rho, []( int, int, int, bool ) { return 1.0f; } );
            charge.neutral = new grid::tiled3d<float>( cfg.ntiles, t, charge.rho -> gc, part );
            fill_all( *charge.neutral, []( int, int, int, bool ) { return -0.5f; } );

            charge.advance();
            CHECK( charge.get_iter() == 1, "iteration number" );

            int bad = 0;
            visit_inner( *charge.rho, [&]( float v, int i, int j, int k ) {
                float const ex = gc_count( i, t.x ) * gc_count( j, t.y ) * gc_count( k, t.z ) - 0.5f;
                if ( v != ex ) { if ( bad++ < 3 ) printf( "[%d] rho(%d,%d,%d) = %g, expected %g\n", mpi::rank(), i, j, k, v, ex ); }
            });
            CHECK( bad == 0, "charge guard cell accumulation: %d wrong values", bad );

            grid::fft::c2r_plan3d bwd( *charge.rho );
            grid::tiled3d<float> out( cfg.ntiles, t, charge.rho -> gc, part );
            bwd.transform( out, *charge.frho );
            auto const r0 = to_host( *charge.rho ), r1 = to_host( out );
            double err = 0;
            for( size_t n = 0; n < r0.size(); n++ ) err = std::max( err, (double) std::abs( r0[n] - r1[n] ) );
            CHECK( err < 1e-4, "charge: c2r( frho ) differs from rho by %g", err );
        }

        // 2. Default lowpass filter
        {
            em3ds::charge charge( cfg.ntiles, t, box, 0.05f, part );

            cos_mode const lo = { 1, 1, -1, 1.0, 0.4 };
            auto const hi = high_modes( g );
            auto f = [&]( int i, int j, int k ) {
                double v = lo( i, j, k, g );
                for( auto const & m : hi ) v += m( i, j, k, g );
                return v;
            };

            fill_all( *charge.rho, [&]( int i, int j, int k, bool inner ) {
                return inner ? (float) f( i, j, k ) : 0.0f;
            });
            charge.advance();

            double err = 0;
            visit_inner( *charge.rho, [&]( float v, int i, int j, int k ) {
                err = std::max( err, std::abs( v - f( i, j, k ) ) );
            });
            CHECK( err < 1e-6, "charge: rho modified by advance(), max. error %g", err );

            grid::fft::c2r_plan3d bwd( *charge.rho );
            grid::tiled3d<float> out( cfg.ntiles, t, charge.rho -> gc, part );
            bwd.transform( out, *charge.frho );
            err = 0;
            visit_inner( out, [&]( float v, int i, int j, int k ) {
                err = std::max( err, std::abs( v - lo( i, j, k, g ) ) );
            });
            CHECK( err < 1e-5, "charge: filtered frho differs from low mode by %g, dims %u,%u,%u", err, g.x, g.y, g.z );
        }

        nconfig++;
    }

    return test_result( __func__, nconfig );
}

/**
 * @brief Tests the em3ds::current class
 *
 * @details Same as test_charge() (without the neutralizing background),
 *          with different values / modes for each current component.
 */
int test_current() {
    test_header( __func__ );
    int nconfig = 0;
    unsigned const P = mpi::size();

    for( auto const & cfg : fft_configs ) {
        if ( ! cfg.valid( P ) ) continue;
        mpi::cart3d part( make_uint3( 1, 1, P ) );
        uint3 const g = cfg.gdims();
        uint3 const t = cfg.tile_dims;
        float3 const box = make_float3( 0.1f * g.x, 0.1f * g.y, 0.1f * g.z );

        // 1. Guard cells
        {
            em3ds::current current( cfg.ntiles, t, box, 0.05f, part );
            current.set_filter( em3ds::filter::none() );

            fill_all( *current.J, []( int, int, int, bool ) { return make_float3( 1, 2, -3 ); } );
            current.advance();
            CHECK( current.get_iter() == 1, "iteration number" );

            int bad = 0;
            visit_inner( *current.J, [&]( float3 v, int i, int j, int k ) {
                float const n = gc_count( i, t.x ) * gc_count( j, t.y ) * gc_count( k, t.z );
                if ( v.x != n || v.y != 2 * n || v.z != -3 * n ) {
                    if ( bad++ < 3 ) printf( "[%d] J(%d,%d,%d) = (%g,%g,%g), expected %g x (1,2,-3)\n",
                        mpi::rank(), i, j, k, v.x, v.y, v.z, n );
                }
            });
            CHECK( bad == 0, "current guard cell accumulation: %d wrong values", bad );

            grid::fft::c2r_plan3d bwd( *current.J );
            grid::tiled3d_vec3<float> out( cfg.ntiles, t, current.J -> gc, part );
            bwd.transform( out, *current.fJ );
            double err = 0;
            visit_inner( out, [&]( float3 v, int i, int j, int k ) {
                float const n = gc_count( i, t.x ) * gc_count( j, t.y ) * gc_count( k, t.z );
                err = std::max( { err, (double) std::abs( v.x - n ), (double) std::abs( v.y - 2 * n ), (double) std::abs( v.z + 3 * n ) } );
            });
            CHECK( err < 1e-4, "current: c2r( fJ ) differs from J by %g", err );
        }

        // 2. Default lowpass filter
        {
            em3ds::current current( cfg.ntiles, t, box, 0.05f, part );

            cos_mode const lo[3] = {
                { 1, 1, -1, 1.0, 0.4 },
                { 0, -1, 1, 0.5, 0.0 },
                { 1, 0, 0, 0.8, -1.0 }
            };
            auto const hi = high_modes( g );
            auto f = [&]( int c, int i, int j, int k ) {
                double v = lo[c]( i, j, k, g );
                for( auto const & m : hi ) v += ( c + 1 ) * m( i, j, k, g );
                return v;
            };

            fill_all( *current.J, [&]( int i, int j, int k, bool inner ) {
                return inner ? make_float3( f( 0, i, j, k ), f( 1, i, j, k ), f( 2, i, j, k ) ) : make_float3( 0, 0, 0 );
            });
            current.advance();

            double err = 0;
            visit_inner( *current.J, [&]( float3 v, int i, int j, int k ) {
                err = std::max( { err, std::abs( v.x - f( 0, i, j, k ) ), std::abs( v.y - f( 1, i, j, k ) ), std::abs( v.z - f( 2, i, j, k ) ) } );
            });
            CHECK( err < 1e-6, "current: J modified by advance(), max. error %g", err );

            grid::fft::c2r_plan3d bwd( *current.J );
            grid::tiled3d_vec3<float> out( cfg.ntiles, t, current.J -> gc, part );
            bwd.transform( out, *current.fJ );
            err = 0;
            visit_inner( out, [&]( float3 v, int i, int j, int k ) {
                err = std::max( { err, std::abs( v.x - lo[0]( i, j, k, g ) ), std::abs( v.y - lo[1]( i, j, k, g ) ), std::abs( v.z - lo[2]( i, j, k, g ) ) } );
            });
            CHECK( err < 1e-5, "current: filtered fJ differs from low modes by %g, dims %u,%u,%u", err, g.x, g.y, g.z );
        }

        nconfig++;
    }

    return test_result( __func__, nconfig );
}

/// @brief Simple double precision 3D vector for analytic field values
struct dvec3 {
    double x, y, z;
    dvec3 operator+( dvec3 const b ) const { return { x + b.x, y + b.y, z + b.z }; }
    dvec3 operator-( dvec3 const b ) const { return { x - b.x, y - b.y, z - b.z }; }
    dvec3 operator*( double const a ) const { return { a * x, a * y, a * z }; }
    double dot( dvec3 const b ) const { return x * b.x + y * b.y + z * b.z; }
    dvec3 cross( dvec3 const b ) const { return { y * b.z - z * b.y, z * b.x - x * b.z, x * b.y - y * b.x }; }
    double norm() const { return std::sqrt( dot( *this ) ); }
};

/// @brief Max. absolute difference between a float3 and a dvec3
double maxdiff( float3 const a, dvec3 const b ) {
    return std::max( { std::abs( a.x - b.x ), std::abs( a.y - b.y ), std::abs( a.z - b.z ) } );
}

/**
 * @brief Field test configuration: grid, cell size and time step
 *
 * @note Uses the FFT test grids with a non-cubic cell
 */
struct emf_setup {
    uint3 g;
    float3 dx;
    float3 box;
    double dt;

    emf_setup( fft_config const & cfg ) : g( cfg.gdims() ),
        dx( make_float3( 0.1f, 0.12f, 0.15f ) ),
        box( make_float3( g.x * dx.x, g.y * dx.y, g.z * dx.z ) ),
        dt( 0.05 ) {}

    /// @brief Position of global cell (i,j,k)
    dvec3 pos( int i, int j, int k ) const { return { i * (double) dx.x, j * (double) dx.y, k * (double) dx.z }; }

    /// @brief Wavevector of mode m
    dvec3 kvec( int3 const m ) const {
        return { 2 * M_PI * m.x / box.x, 2 * M_PI * m.y / box.y, 2 * M_PI * m.z / box.z };
    }
};

/// @brief Vacuum EM wave: E = e0 cos( k.x - w t + phi ), B = k^ x E
struct em_wave {
    dvec3 k, e0;
    double phi;
    dvec3 E( dvec3 const x, double const t ) const { return e0 * std::cos( k.dot( x ) - k.norm() * t + phi ); }
    dvec3 B( dvec3 const x, double const t ) const { return k.cross( e0 ) * ( std::cos( k.dot( x ) - k.norm() * t + phi ) / k.norm() ); }
};

/**
 * @brief Test vacuum waves for a given setup (2 waves with different
 *        directions / polarizations)
 */
std::vector<em_wave> test_waves( emf_setup const & s ) {
    std::vector<em_wave> w;
    dvec3 const k1 = s.kvec( make_int3( 1, 2, -1 ) );
    dvec3 const k2 = s.kvec( make_int3( 2, -1, 1 ) );
    dvec3 const e1 = k1.cross( { 0, 0, 1 } ); 
    dvec3 const e2 = k2.cross( { 1, 0, 0 } );
    w.push_back( { k1, e1 * ( 1.0 / e1.norm() ), 0.3 } );
    w.push_back( { k2, e2 * ( 0.5 / e2.norm() ), -1.1 } );
    return w;
}

/**
 * @brief Tests the PSATD field advance in vacuum (em3ds::emf::advance())
 *
 * @details Two plane EM waves (different directions and polarizations,
 *          non-cubic cells) are set in real space and transformed into the
 *          k-space field state; after N iterations the real space E and B
 *          fields must match the analytic solution (PSATD is exact in
 *          vacuum), and the field energy (per component) must match the
 *          analytic value.
 */
int test_emf_vacuum() {
    test_header( __func__ );
    int nconfig = 0;
    unsigned const P = mpi::size();

    for( auto const & cfg : fft_configs ) {
        if ( ! cfg.valid( P ) ) continue;
        mpi::cart3d part( make_uint3( 1, 1, P ) );
        emf_setup const s( cfg );
        auto const waves = test_waves( s );

        em3ds::emf emf( cfg.ntiles, cfg.tile_dims, s.box, s.dt, part );

        // Initial fields (t = 0), set in k-space
        fill_all( *emf.E, [&]( int i, int j, int k, bool ) {
            dvec3 v{0,0,0}; for( auto const & w : waves ) v = v + w.E( s.pos( i, j, k ), 0 );
            return make_float3( v.x, v.y, v.z );
        });
        fill_all( *emf.B, [&]( int i, int j, int k, bool ) {
            dvec3 v{0,0,0}; for( auto const & w : waves ) v = v + w.B( s.pos( i, j, k ), 0 );
            return make_float3( v.x, v.y, v.z );
        });
        {
            grid::fft::r2c_plan3d fwd( *emf.E );
            fwd.transform( *emf.fEt, *emf.E );
            fwd.transform( *emf.fB,  *emf.B );
        }

        int const N = 10;
        for( int n = 0; n < N; n++ ) emf.advance();
        CHECK( emf.get_iter() == N, "iteration number" );

        double const t = N * s.dt;
        double errE = 0, errB = 0;
        visit_inner( *emf.E, [&]( float3 v, int i, int j, int k ) {
            dvec3 ex{0,0,0}; for( auto const & w : waves ) ex = ex + w.E( s.pos( i, j, k ), t );
            errE = std::max( errE, maxdiff( v, ex ) );
        });
        visit_inner( *emf.B, [&]( float3 v, int i, int j, int k ) {
            dvec3 ex{0,0,0}; for( auto const & w : waves ) ex = ex + w.B( s.pos( i, j, k ), t );
            errB = std::max( errB, maxdiff( v, ex ) );
        });
        CHECK( errE < 5e-5, "vacuum: E max. error %g, dims %u,%u,%u", errE, s.g.x, s.g.y, s.g.z );
        CHECK( errB < 5e-5, "vacuum: B max. error %g, dims %u,%u,%u", errB, s.g.x, s.g.y, s.g.z );

        // Field energy: each wave contributes 1/4 e0_c^2 V per component
        double3 eneE, eneB;
        emf.get_energy( eneE, eneB );
        double const V = (double) s.box.x * s.box.y * s.box.z;
        dvec3 exE{0,0,0}, exB{0,0,0};
        for( auto const & w : waves ) {
            dvec3 const e = w.e0, b = w.k.cross( w.e0 ) * ( 1.0 / w.k.norm() );
            exE = exE + dvec3{ e.x * e.x, e.y * e.y, e.z * e.z } * ( 0.25 * V );
            exB = exB + dvec3{ b.x * b.x, b.y * b.y, b.z * b.z } * ( 0.25 * V );
        }
        double const etot = exE.x + exE.y + exE.z;
        double const eerr = std::max( { std::abs( eneE.x - exE.x ), std::abs( eneE.y - exE.y ), std::abs( eneE.z - exE.z ),
                                        std::abs( eneB.x - exB.x ), std::abs( eneB.y - exB.y ), std::abs( eneB.z - exB.z ) } );
        CHECK( eerr < 1e-5 * etot, "vacuum: field energy error %g (total E energy %g)", eerr, etot );

        nconfig++;
    }

    return test_result( __func__, nconfig );
}

/**
 * @brief Tests the PSATD field advance with a constant current
 *        (em3ds::emf::advance( current, charge ))
 *
 * @details Starting from zero fields, the current
 *          J = ( j0 + jl k^ ) cos( k.x ) + J_0 (j0 perpendicular to k, J_0
 *          uniform) is kept constant. The PSATD solution is exact:
 *          E = - j0 cos( k.x ) sin( w t ) / w,
 *          B = - ( 1 - cos( w t ) ) / k^2 ( k x j0 ) sin( k.x ),
 *          i.e. the longitudinal and uniform ( k = 0 ) parts of J must have
 *          no effect (zero charge).
 */
int test_emf_current() {
    test_header( __func__ );
    int nconfig = 0;
    unsigned const P = mpi::size();

    for( auto const & cfg : fft_configs ) {
        if ( ! cfg.valid( P ) ) continue;
        mpi::cart3d part( make_uint3( 1, 1, P ) );
        emf_setup const s( cfg );

        em3ds::emf emf( cfg.ntiles, cfg.tile_dims, s.box, s.dt, part );
        em3ds::current current( cfg.ntiles, cfg.tile_dims, s.box, s.dt, part );
        em3ds::charge charge( cfg.ntiles, cfg.tile_dims, s.box, s.dt, part );
        current.set_filter( em3ds::filter::none() );

        dvec3 const k = s.kvec( make_int3( 1, -1, 2 ) );
        dvec3 const kn = k * ( 1.0 / k.norm() );
        dvec3 j0 = k.cross( { 0.3, 1, 0 } ); j0 = j0 * ( 0.8 / j0.norm() );
        dvec3 const jl = kn * 0.6;
        dvec3 const J0 = { 0.3, -0.2, 0.1 };

        fill_all( *current.J, [&]( int i, int j, int kk, bool inner ) {
            if ( ! inner ) return make_float3( 0, 0, 0 );
            dvec3 const v = ( j0 + jl ) * std::cos( k.dot( s.pos( i, j, kk ) ) ) + J0;
            return make_float3( v.x, v.y, v.z );
        });
        current.advance();
        charge.advance();

        int const N = 10;
        for( int n = 0; n < N; n++ ) emf.advance( current, charge );

        double const t = N * s.dt, w = k.norm();
        double errE = 0, errB = 0;
        visit_inner( *emf.E, [&]( float3 v, int i, int j, int kk ) {
            dvec3 const ex = j0 * ( - std::cos( k.dot( s.pos( i, j, kk ) ) ) * std::sin( w * t ) / w );
            errE = std::max( errE, maxdiff( v, ex ) );
        });
        visit_inner( *emf.B, [&]( float3 v, int i, int j, int kk ) {
            dvec3 const ex = k.cross( j0 ) * ( - ( 1 - std::cos( w * t ) ) / ( w * w ) * std::sin( k.dot( s.pos( i, j, kk ) ) ) );
            errB = std::max( errB, maxdiff( v, ex ) );
        });
        CHECK( errE < 5e-5, "current: E max. error %g, dims %u,%u,%u", errE, s.g.x, s.g.y, s.g.z );
        CHECK( errB < 5e-5, "current: B max. error %g, dims %u,%u,%u", errB, s.g.x, s.g.y, s.g.z );

        nconfig++;
    }

    return test_result( __func__, nconfig );
}

/**
 * @brief Tests the longitudinal E field from the charge density (Gauss's law,
 *        em3ds::emf::advance( current, charge ))
 *
 * @details With zero current and fields, rho = sum rho_m cos( k_m.x + phi_m )
 *          + rho_0 must give E = sum rho_m k_m sin( k_m.x + phi_m ) / k_m^2
 *          (the uniform part has no field) and B = 0.
 */
int test_emf_gauss() {
    test_header( __func__ );
    int nconfig = 0;
    unsigned const P = mpi::size();

    for( auto const & cfg : fft_configs ) {
        if ( ! cfg.valid( P ) ) continue;
        mpi::cart3d part( make_uint3( 1, 1, P ) );
        emf_setup const s( cfg );

        em3ds::emf emf( cfg.ntiles, cfg.tile_dims, s.box, s.dt, part );
        em3ds::current current( cfg.ntiles, cfg.tile_dims, s.box, s.dt, part );
        em3ds::charge charge( cfg.ntiles, cfg.tile_dims, s.box, s.dt, part );
        charge.set_filter( em3ds::filter::none() );

        struct rmode { dvec3 k; double a, phi; };
        std::vector<rmode> const modes = {
            { s.kvec( make_int3( 1, 0, 0 ) ),  1.0,  0.2 },
            { s.kvec( make_int3( 0, 1, -2 ) ), 0.5, -0.7 },
            { s.kvec( make_int3( 2, -1, 1 ) ), 0.3,  1.3 },
        };
        double const rho0 = 0.7;

        fill_all( *charge.rho, [&]( int i, int j, int k, bool inner ) {
            if ( ! inner ) return 0.0f;
            double v = rho0;
            for( auto const & m : modes ) v += m.a * std::cos( m.k.dot( s.pos( i, j, k ) ) + m.phi );
            return (float) v;
        });
        current.advance();
        charge.advance();
        emf.advance( current, charge );

        double errE = 0, errB = 0;
        visit_inner( *emf.E, [&]( float3 v, int i, int j, int k ) {
            dvec3 ex{0,0,0};
            for( auto const & m : modes ) ex = ex + m.k * ( m.a * std::sin( m.k.dot( s.pos( i, j, k ) ) + m.phi ) / m.k.dot( m.k ) );
            errE = std::max( errE, maxdiff( v, ex ) );
        });
        visit_inner( *emf.B, [&]( float3 v, int, int, int ) {
            errB = std::max( errB, maxdiff( v, { 0, 0, 0 } ) );
        });
        CHECK( errE < 1e-5, "gauss: E max. error %g, dims %u,%u,%u", errE, s.g.x, s.g.y, s.g.z );
        CHECK( errB == 0, "gauss: B max. error %g", errB );

        nconfig++;
    }

    return test_result( __func__, nconfig );
}

/**
 * @brief Sum of a uniform field and several modes, a cos( k.x + phi ), for
 *        test_field()
 */
struct test_field_func {
    struct mode { double3 k, a; double phi; };

    double3 u;
    int n;
    mode m[4];

    __host__ __device__ double3 operator()( double3 const x ) const {
        double3 f = u;
        for( int i = 0; i < n; i++ ) {
            double const c = cos( m[i].k.x * x.x + m[i].k.y * x.y + m[i].k.z * x.z + m[i].phi );
            f.x += m[i].a.x * c;
            f.y += m[i].a.y * c;
            f.z += m[i].a.z * c;
        }
        return f;
    }

    /// @brief Adds a mode
    void add( dvec3 const k, dvec3 const a, double const phi ) {
        m[ n++ ] = { make_double3( k.x, k.y, k.z ), make_double3( a.x, a.y, a.z ), phi };
    }

    /// @brief Mean value of |f|^2 (all modes must be different)
    double power() const {
        double p = u.x * u.x + u.y * u.y + u.z * u.z;
        for( int i = 0; i < n; i++ ) p += 0.5 * ( m[i].a.x * m[i].a.x + m[i].a.y * m[i].a.y + m[i].a.z * m[i].a.z );
        return p;
    }
};

/// @brief Periodic double Harris sheet along direction dir, for test_field()
struct test_field_harris {
    int dir, comp;
    double k, w;

    __host__ __device__ double3 operator()( double3 const x ) const {
        double const p = ( dir == 0 ) ? x.x : ( ( dir == 1 ) ? x.y : x.z );
        double const b = tanh( sin( k * p ) / ( k * w ) );
        return make_double3( comp == 0 ? b : 0, comp == 1 ? b : 0, comp == 2 ? b : 0 );
    }
};

/**
 * @brief Tests field::electric and field::magnetic
 *
 * @details
 * 1. Starting from existing fields, adds E and then B, both the sum of a
 *    uniform field, EM waves and longitudinal modes. Everything except the
 *    longitudinal modes must be added to the real space fields (including
 *    guard cells) and to the k-space fields. Adding E must not change B and
 *    vice versa. The warnings must have the correct fraction for the
 *    longitudinal part. The fields are then advanced and compared with the
 *    analytic solution.
 * 2. Modes at the Nyquist wave number must be removed, with a warning.
 * 3. Transverse fields: a double Harris sheet for all directions and
 *    components, and uniform fields, must be kept, without any warnings.
 */
int test_field() {
    test_header( __func__ );
    int nconfig = 0;
    unsigned const P = mpi::size();

    // Runs f() and returns the text sent to std::cout
    auto capture = []( auto f ) {
        std::ostringstream out;
        auto * const old = std::cout.rdbuf( out.rdbuf() );
        f();
        std::cout.rdbuf( old );
        return out.str();
    };

    // Percentage in the (single) warning message with the given text, -1 if
    // not found (root only)
    auto percentage = []( std::string const & msg, std::string const & name, std::string const & text ) {
        std::string const start = "(*warning*) " + name + ": removed ";
        if ( std::count( msg.begin(), msg.end(), '\n' ) != 1 || msg.rfind( start, 0 ) != 0 ||
             msg.find( text ) == std::string::npos ) return -1.0;
        return std::atof( msg.c_str() + start.size() );
    };

    // All local values, including guard cells
    auto values = []( grid::tiled3d_vec3<float> & g ) {
        auto v = g.view();
        std::vector<float3> h( v.buffer_size() );
        gpu::device::memcpy_tohost( h.data(), v.d_buffer, h.size() );
        return h;
    };

    // All local values of a k-space grid
    auto kvalues = []( grid::flat3d_xyz<complex_t> & g ) {
        auto h = to_host( g.x(), g.buffer_size() );
        for( auto * p : { g.y(), g.z() } ) {
            auto const c = to_host( p, g.buffer_size() );
            h.insert( h.end(), c.begin(), c.end() );
        }
        return h;
    };

    auto identical = []( auto const & a, auto const & b ) {
        return a.size() == b.size() && std::memcmp( a.data(), b.data(), a.size() * sizeof( a[0] ) ) == 0;
    };

    // Max. difference to analytic values, including guard cells (all ranks)
    auto max_error = [&]( grid::tiled3d_vec3<float> & g, float3 const box, auto const & f ) {
        grid::tiled3d_vec3<float> expected( g.global_ntiles, g.tile_dims, g.gc, g.get_part() );
        uint3 const n = g.get_global_dims();
        fill_all( expected, [&]( int i, int j, int k, bool ) {
            double3 const v = f( make_double3( i * double( box.x ) / n.x, j * double( box.y ) / n.y, k * double( box.z ) / n.z ) );
            return make_float3( v.x, v.y, v.z );
        });
        auto const a = values( g ), b = values( expected );

        // The size of each tile in memory is rounded up, skip unused values
        size_t const vol = g.view().tile_vol;
        size_t const used = size_t( g.tile_ext_dims.x ) * g.tile_ext_dims.y * g.tile_ext_dims.z;

        double err = 0;
        for( size_t i = 0; i < a.size(); i++ ) {
            if ( i % vol >= used ) continue;
            double const e = maxdiff( a[i], { b[i].x, b[i].y, b[i].z } );
            if ( ! ( e <= err ) ) err = std::isfinite( e ) ? e : 1e30;
        }
        MPI_Allreduce( MPI_IN_PLACE, &err, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD );
        return err;
    };

    double max_add = 0, max_adv = 0, max_nyq = 0, max_sheet = 0;

    for( auto const & cfg : fft_configs ) {
        if ( ! cfg.valid( P ) ) continue;
        mpi::cart3d part( make_uint3( 1, 1, P ) );
        emf_setup const s( cfg );
        double const tmax = 10 * s.dt;

        // Checks the real and k-space fields
        auto check = [&]( em3ds::emf & emf, auto const & fE, auto const & fB, double const tol, char const * const msg ) {
            grid::tiled3d_vec3<float> kE( cfg.ntiles, cfg.tile_dims, emf.E -> gc, part ), kB( cfg.ntiles, cfg.tile_dims, emf.B -> gc, part );
            emf.fft_backward -> transform( kE, * emf.fEt );
            emf.fft_backward -> transform( kB, * emf.fB );
            double const err[4] = { max_error( * emf.E, s.box, fE ), max_error( kE, s.box, fE ),
                                    max_error( * emf.B, s.box, fB ), max_error( kB, s.box, fB ) };
            char const * const name[4] = { "E", "fEt", "B", "fB" };
            double max = 0;
            for( int i = 0; i < 4; i++ ) {
                CHECK( err[i] < tol, "%s: %s max. error %g, dims %u,%u,%u", msg, name[i], err[i], s.g.x, s.g.y, s.g.z );
                max = std::max( max, err[i] );
            }
            return max;
        };

        // 1. Values and advance
        {
            // Waves: 0,1 initial fields, 2,3 added fields (3 has kx = 0)
            auto waves = test_waves( s );
            dvec3 const k2 = s.kvec( make_int3( 3, 1, 2 ) ), k3 = s.kvec( make_int3( 0, 2, 1 ) );
            dvec3 const e2 = k2.cross( { 0.2, 1, 0 } ), e3 = k3.cross( { 1, 0.3, 0 } );
            waves.push_back( { k2, e2 * ( 0.7 / e2.norm() ), 0.9 } );
            waves.push_back( { k3, e3 * ( 0.4 / e3.norm() ), 2.0 } );

            // Uniform fields: 0 initial, 1 added
            dvec3 const uE[2] = { { 0.1, 0.05, -0.2 }, {  0.3, -0.2, 0.1 } };
            dvec3 const uB[2] = { { 0.2, -0.1, 0.15 }, { -0.1, 0.25, 0.2 } };

            // Waves [ i0, i1 [ and uniform fields [ u0, u1 [
            auto func = [&]( bool const electric, int const i0, int const i1, int const u0, int const u1, double const t ) {
                test_field_func f{};
                for( int i = u0; i < u1; i++ ) {
                    dvec3 const u = electric ? uE[i] : uB[i];
                    f.u = make_double3( f.u.x + u.x, f.u.y + u.y, f.u.z + u.z );
                }
                for( int i = i0; i < i1; i++ ) {
                    auto const & w = waves[i];
                    f.add( w.k, electric ? w.e0 : w.k.cross( w.e0 ) * ( 1 / w.k.norm() ), w.phi - w.k.norm() * t );
                }
                return f;
            };

            em3ds::emf emf( cfg.ntiles, cfg.tile_dims, s.box, s.dt, part );

            // Initial fields
            auto init = [&]( grid::tiled3d_vec3<float> & g, grid::flat3d_xyz<complex_t> & fg, test_field_func const & f ) {
                fill_all( g, [&]( int i, int j, int k, bool ) {
                    dvec3 const x = s.pos( i, j, k );
                    double3 const v = f( make_double3( x.x, x.y, x.z ) );
                    return make_float3( v.x, v.y, v.z );
                });
                grid::fft::r2c_plan3d fwd( g );
                fwd.transform( fg, g );
            };
            init( * emf.E, * emf.fEt, func( true,  0, 2, 0, 1, 0 ) );
            init( * emf.B, * emf.fB,  func( false, 0, 2, 0, 1, 0 ) );

            // Added fields, including longitudinal modes (with kx = 0 and kx > 0)
            auto const tE = func( true,  2, 4, 1, 2, 0 );
            auto const tB = func( false, 2, 4, 1, 2, 0 );
            auto fE = tE, fB = tB;
            dvec3 const kl0 = s.kvec( make_int3( 0, 1, -2 ) ), kl1 = s.kvec( make_int3( 2, 1, 1 ) );
            fE.add( kl0, kl0 * ( 0.5 / kl0.norm() ), 0.4 );
            fE.add( kl1, kl1 * ( 0.2 / kl1.norm() ), -0.6 );
            fB.add( kl1, kl1 * ( 0.6 / kl1.norm() ), 1.7 );

            auto const B0 = values( * emf.B );
            auto const kB0 = kvalues( * emf.fB );
            auto const msgE = capture( [&]() { em3ds::field::electric( fE ).add( emf ); } );
            CHECK( identical( B0, values( * emf.B ) ) && identical( kB0, kvalues( * emf.fB ) ), "field::electric changed B" );

            auto const E0 = values( * emf.E );
            auto const kE0 = kvalues( * emf.fEt );
            auto const msgB = capture( [&]() { em3ds::field::magnetic( fB ).add( emf ); } );
            CHECK( identical( E0, values( * emf.E ) ) && identical( kE0, kvalues( * emf.fEt ) ), "field::magnetic changed E" );

            if ( mpi::root() ) {
                double const pE = 100 * std::sqrt( 1 - tE.power() / fE.power() );
                double const pB = 100 * std::sqrt( 1 - tB.power() / fB.power() );
                CHECK( std::abs( percentage( msgE, "field::electric", "longitudinal" ) - pE ) < 1e-3, "wrong warning, expected %g%%: %s", pE, msgE.c_str() );
                CHECK( std::abs( percentage( msgB, "field::magnetic", "longitudinal" ) - pB ) < 1e-3, "wrong warning, expected %g%%: %s", pB, msgB.c_str() );
            } else {
                CHECK( msgE.empty() && msgB.empty(), "warning not printed by the root node" );
            }

            max_add = std::max( max_add, check( emf, func( true, 0, 4, 0, 2, 0 ), func( false, 0, 4, 0, 2, 0 ), 3e-6, "added fields" ) );

            for( int n = 0; n < 10; n++ ) emf.advance();
            max_adv = std::max( max_adv, check( emf, func( true, 0, 4, 0, 2, tmax ), func( false, 0, 4, 0, 2, tmax ), 3e-5, "advanced fields" ) );
        }

        // 2. Nyquist modes, polarization perpendicular to k
        for( int dir = 0; dir < 3; dir++ ) {
            unsigned const n[3] = { s.g.x, s.g.y, s.g.z };
            if ( n[dir] % 2 ) continue;

            dvec3 const k = s.kvec( make_int3( dir == 0 ? n[0]/2 : 0, dir == 1 ? n[1]/2 : 0, dir == 2 ? n[2]/2 : 0 ) );
            dvec3 const kt = s.kvec( make_int3( dir != 0, dir != 1, 0 ) );
            dvec3 const at = kt.cross( { 0, 0, 1 } );

            test_field_func t{};
            t.add( kt, at * ( 1 / at.norm() ), 0.5 );
            auto f = t;
            f.add( k, { 0.1 * ( dir == 2 ), 0.1 * ( dir == 0 ), 0.1 * ( dir == 1 ) }, 0 );

            em3ds::emf emf( cfg.ntiles, cfg.tile_dims, s.box, s.dt, part );
            auto const msgE = capture( [&]() { em3ds::field::electric( f ).add( emf ); } );
            auto const msgB = capture( [&]() { em3ds::field::magnetic( f ).add( emf ); } );

            // The mean of cos^2 is 1 for the Nyquist mode
            double const p = 100 * std::sqrt( 0.01 / ( 0.01 + 0.5 ) );
            if ( mpi::root() ) {
                CHECK( std::abs( percentage( msgE, "field::electric", "Nyquist" ) - p ) < 1e-3, "wrong warning, expected %g%%: %s", p, msgE.c_str() );
                CHECK( std::abs( percentage( msgB, "field::magnetic", "Nyquist" ) - p ) < 1e-3, "wrong warning, expected %g%%: %s", p, msgB.c_str() );
            }
            max_nyq = std::max( max_nyq, check( emf, t, t, 1e-6, "nyquist mode" ) );
        }

        nconfig++;
    }

    // 3. Transverse fields
    if ( 12 % P == 0 ) {
        mpi::cart3d part( make_uint3( 1, 1, P ) );
        float3 const box = make_float3( 4.8, 6.0, 7.2 );
        double const L[3] = { box.x, box.y, box.z };
        em3ds::field::uniform const u{ 0.1, -0.2, 0.3 };

        for( int dir = 0; dir < 3; dir++ ) for( int c = 1; c < 3; c++ ) {
            em3ds::emf emf( make_uint3( 12, 12, 12 ), make_uint3( 4, 4, 4 ), box, 0.05, part );
            test_field_harris const sheet{ dir, ( dir + c ) % 3, 2 * M_PI / L[dir], 0.06 * L[dir] };
            auto const msg = capture( [&]() {
                em3ds::field::magnetic( sheet ).add( emf );
                em3ds::field::electric( u ).add( emf );
            } );
            CHECK( msg.empty(), "unexpected warning: %s", msg.c_str() );

            double const errB = max_error( * emf.B, box, sheet );
            double const errE = max_error( * emf.E, box, u );
            CHECK( errB < 2e-6, "current sheet (direction %d, component %d): max. error %g", dir, sheet.comp, errB );
            CHECK( errE < 1e-7, "uniform field: max. error %g", errE );
            max_sheet = std::max( { max_sheet, errB, errE } );
        }
        nconfig++;
    }

    if ( mpi::root() )
        printf( "  max. error: added %.1e, advanced %.1e, nyquist %.1e, current sheets %.1e\n", max_add, max_adv, max_nyq, max_sheet );

    return test_result( __func__, nconfig );
}

/**
 * @brief Laser test configuration (long box along x)
 */
static const fft_config laser_config = { make_uint3( 16, 3, 12 ), make_uint3( 4, 4, 3 ) }; // 64 x 12 x 36

/**
 * @brief Copies the interior of a local vector grid to a host array indexed
 *        by ( k - kstart, j, i ) (x varying fastest)
 */
std::vector<float3> local_array( grid::tiled3d_vec3<float> & g ) {
    uint3 const ld = g.get_local_dims();
    int const k0 = g.get_local_tile_start().z * g.tile_dims.z;
    std::vector<float3> h( (size_t) ld.x * ld.y * ld.z );
    visit_inner( g, [&]( float3 v, int i, int j, int k ) {
        h[ ( (size_t) ( k - k0 ) * ld.y + j ) * ld.x + i ] = v;
    });
    return h;
}

/**
 * @brief Tests the plane wave laser (em3ds::laser::plane_wave)
 *
 * @details After laser::pulse::add() (default lowpass filter) the fields
 *          must match the analytic pulse (E_x = B_x = 0), and the
 *          k-space field state must hold the same fields. The pulse
 *          propagates along +x: after N iterations with
 *          N dt = 10 dx the fields must be the initial fields shifted by
 *          10 cells, and the field energy must be conserved.
 */
int test_laser_plane() {
    test_header( __func__ );
    int nconfig = 0;
    unsigned const P = mpi::size();

    auto const & cfg = laser_config;
    if ( cfg.valid( P ) ) {
        mpi::cart3d part( make_uint3( 1, 1, P ) );
        uint3 const g = cfg.gdims();
        float3 const dx = make_float3( 0.1f, 0.2f, 0.2f );
        float3 const box = make_float3( g.x * dx.x, g.y * dx.y, g.z * dx.z );
        double const dt = 0.05;

        em3ds::emf emf( cfg.ntiles, cfg.tile_dims, box, dt, part );

        em3ds::laser::plane_wave laser;
        laser.start = 4.0;
        laser.fwhm = 1.5;
        laser.a0 = 0.1;
        laser.omega0 = 2 * M_PI;
        laser.polarization = M_PI / 6;
        CHECK( laser.add( emf ) == 0, "laser::add() failed" );

        // Analytic pulse
        double const amp = laser.omega0 * laser.a0;
        double const cp = std::cos( laser.polarization ), sp = std::sin( laser.polarization );
        auto env = [&]( double x ) {
            double const st = laser.start, r = laser.fwhm;
            if ( x > st ) return 0.0;
            if ( x > st - r ) { double e = std::sin( M_PI_2 * ( x - st ) / r ); return e * e; }
            if ( x > st - 2 * r ) { double e = std::sin( M_PI_2 * ( x - ( st - 2 * r ) ) / r ); return e * e; }
            return 0.0;
        };
        double errE = 0, errB = 0;
        visit_inner( *emf.E, [&]( float3 v, int i, int, int ) {
            double const x = i * (double) dx.x, f = amp * env( x ) * std::cos( laser.omega0 * x );
            errE = std::max( errE, maxdiff( v, { 0, f * cp, f * sp } ) );
        });
        visit_inner( *emf.B, [&]( float3 v, int i, int, int ) {
            double const x = i * (double) dx.x, f = amp * env( x ) * std::cos( laser.omega0 * x );
            errB = std::max( errB, maxdiff( v, { 0, -f * sp, f * cp } ) );
        });
        CHECK( errE < 1e-3 * amp, "plane wave: E differs from analytic pulse by %g (amplitude %g)", errE, amp );
        CHECK( errB < 1e-3 * amp, "plane wave: B differs from analytic pulse by %g (amplitude %g)", errB, amp );

        auto const E0 = local_array( *emf.E ), B0 = local_array( *emf.B );
        double3 eE0, eB0;
        emf.get_energy( eE0, eB0 );

        // k-space field state must hold the same fields
        {
            grid::tiled3d_vec3<float> tmp( cfg.ntiles, cfg.tile_dims, emf.E -> gc, part );
            emf.fft_backward -> transform( tmp, *emf.fEt );
            auto const T = local_array( tmp );
            double err = 0;
            for( size_t n = 0; n < T.size(); n++ ) err = std::max( err, maxdiff( T[n], { E0[n].x, E0[n].y, E0[n].z } ) );
            CHECK( err < 1e-6, "plane wave: c2r( fEt ) differs from E by %g", err );
        }

        // Propagate 10 cells
        int const N = 20;
        for( int n = 0; n < N; n++ ) emf.advance();
        int const shift = 10;

        uint3 const ld = emf.E -> get_local_dims();
        auto const E1 = local_array( *emf.E ), B1 = local_array( *emf.B );
        double serr = 0;
        for( unsigned k = 0; k < ld.z; k++ ) for( unsigned j = 0; j < ld.y; j++ ) for( unsigned i = 0; i < ld.x; i++ ) {
            size_t const n1 = ( (size_t) k * ld.y + j ) * ld.x + i;
            size_t const n0 = ( (size_t) k * ld.y + j ) * ld.x + ( i + ld.x - shift ) % ld.x;
            serr = std::max( { serr, maxdiff( E1[n1], { E0[n0].x, E0[n0].y, E0[n0].z } ),
                                     maxdiff( B1[n1], { B0[n0].x, B0[n0].y, B0[n0].z } ) } );
        }
        CHECK( serr < 2e-5, "plane wave: propagated pulse differs from shifted pulse by %g", serr );

        double3 eE1, eB1;
        emf.get_energy( eE1, eB1 );
        double const e0 = eE0.x + eE0.y + eE0.z + eB0.x + eB0.y + eB0.z;
        double const e1 = eE1.x + eE1.y + eE1.z + eB1.x + eB1.y + eB1.z;
        CHECK( std::abs( e1 - e0 ) < 1e-5 * e0, "plane wave: energy %g -> %g", e0, e1 );
        CHECK( e0 > 0, "plane wave: zero energy" );

        nconfig++;
    }

    return test_result( __func__, nconfig );
}

/**
 * @brief Tests the Gaussian laser (em3ds::laser::gaussian)
 *
 * @details With the filter disabled, after laser::pulse::add() the
 *          transverse field components must match the analytic Gaussian
 *          beam, except for the (small, x independent) kx = 0 plane
 *          correction that makes the fields purely transverse, the
 *          k-space fields must be divergence free for all modes (with the
 *          x component zero for kx = 0), and the field energy must be
 *          conserved over N iterations (the PSATD solver requires purely
 *          transverse fEt / fB).
 */
int test_laser_gaussian() {
    test_header( __func__ );
    int nconfig = 0;
    unsigned const P = mpi::size();

    auto const & cfg = laser_config;
    if ( cfg.valid( P ) ) {
        mpi::cart3d part( make_uint3( 1, 1, P ) );
        uint3 const g = cfg.gdims();
        float3 const dx = make_float3( 0.1f, 0.2f, 0.2f );
        float3 const box = make_float3( g.x * dx.x, g.y * dx.y, g.z * dx.z );
        double const dt = 0.05;

        em3ds::emf emf( cfg.ntiles, cfg.tile_dims, box, dt, part );

        em3ds::laser::gaussian laser;
        laser.start = 4.0;
        laser.fwhm = 1.5;
        laser.a0 = 0.1;
        laser.omega0 = 2 * M_PI;
        laser.polarization = M_PI / 4;
        laser.W0 = 0.6;
        laser.focus = 3.0;
        laser.axis = make_float2( box.y / 2, box.z / 2 );
        laser.filter = make_float3( 1, 1, 1 );
        CHECK( laser.add( emf ) == 0, "laser::add() failed" );

        // Analytic beam
        double const amp = laser.omega0 * laser.a0;
        double const cp = std::cos( laser.polarization ), sp = std::sin( laser.polarization );
        auto fld = [&]( int i, int j, int k ) {
            double const x = i * (double) dx.x, st = laser.start, r = laser.fwhm;
            double env = 0;
            if ( x > st ) env = 0;
            else if ( x > st - r ) { double e = std::sin( M_PI_2 * ( x - st ) / r ); env = e * e; }
            else if ( x > st - 2 * r ) { double e = std::sin( M_PI_2 * ( x - ( st - 2 * r ) ) / r ); env = e * e; }
            double const ry = j * (double) dx.y - laser.axis.x, rz = k * (double) dx.z - laser.axis.y;
            double const rho2 = ry * ry + rz * rz;
            double const z = x - laser.focus, w0 = laser.W0, om = laser.omega0;
            double const z0 = om * w0 * w0 / 2;
            double const curv = 0.5 * rho2 * z / ( z0 * z0 + z * z );
            double const rWl2 = z0 * z0 / ( z0 * z0 + z * z );
            return amp * env * std::sqrt( rWl2 ) * std::exp( - rho2 * rWl2 / ( w0 * w0 ) ) *
                   std::cos( om * ( z + curv ) - std::atan2( z, z0 ) );
        };
        // The difference to the analytic beam must come only from the kx = 0
        // correction in lon_x(), i.e. it must not depend on x
        double errE = 0, errB = 0, corr = 0;
        {
            uint3 const ld = emf.E -> get_local_dims();
            int const k0 = emf.E -> get_local_tile_start().z * emf.E -> tile_dims.z;
            auto const hE = local_array( *emf.E ), hB = local_array( *emf.B );
            for( unsigned k = 0; k < ld.z; k++ ) for( unsigned j = 0; j < ld.y; j++ ) {
                double dE[2] = {0,0}, dB[2] = {0,0};
                for( unsigned i = 0; i < ld.x; i++ ) {
                    size_t const n = ( (size_t) k * ld.y + j ) * ld.x + i;
                    double const f = fld( i, j, k0 + k );
                    double const e[2] = { hE[n].y - f * cp, hE[n].z - f * sp };
                    double const b[2] = { hB[n].y + f * sp, hB[n].z - f * cp };
                    for( int c = 0; c < 2; c++ ) {
                        if ( i == 0 ) { dE[c] = e[c]; dB[c] = b[c]; }
                        errE = std::max( errE, std::abs( e[c] - dE[c] ) );
                        errB = std::max( errB, std::abs( b[c] - dB[c] ) );
                        corr = std::max( { corr, std::abs( e[c] ), std::abs( b[c] ) } );
                    }
                }
            }
        }
        CHECK( errE < 1e-5 * amp, "gaussian: E differs from analytic beam by %g (amplitude %g)", errE, amp );
        CHECK( errB < 1e-5 * amp, "gaussian: B differs from analytic beam by %g (amplitude %g)", errB, amp );
        CHECK( corr < 5e-3 * amp, "gaussian: kx = 0 correction too large (%g, amplitude %g)", corr, amp );

        // Spectral divergence
        float3 const dk = grid::fft::dk( box );
        uint3 const kd = emf.fEt -> get_local_dims(), ks = emf.fEt -> get_local_start(), gk = emf.fEt -> get_global_dims();
        double div = 0, ref = 0, fx0 = 0;
        for( auto * f : { emf.fEt, emf.fB } ) {
            auto const hx = to_host( f -> x(), f -> buffer_size() );
            auto const hy = to_host( f -> y(), f -> buffer_size() );
            auto const hz = to_host( f -> z(), f -> buffer_size() );
            for( unsigned k = 0; k < kd.z; k++ ) for( unsigned j = 0; j < kd.y; j++ ) for( unsigned i = 0; i < kd.x; i++ ) {
                size_t const idx = ( (size_t) k * kd.y + j ) * kd.x + i;
                float3 const kv = grid::fft::k( make_int3( ks.x + i, ks.y + j, ks.z + k ), gk, dk );
                std::complex<double> const fx( hx[idx].real(), hx[idx].imag() );
                std::complex<double> const fy( hy[idx].real(), hy[idx].imag() );
                std::complex<double> const fz( hz[idx].real(), hz[idx].imag() );
                if ( ks.x + i == 0 ) fx0 = std::max( fx0, std::abs( fx ) );
                div = std::max( div, std::abs( (double) kv.x * fx + (double) kv.y * fy + (double) kv.z * fz ) );
                ref = std::max( ref, std::sqrt( (double) kv.x * kv.x + kv.y * kv.y + kv.z * kv.z ) *
                                     std::sqrt( std::norm( fx ) + std::norm( fy ) + std::norm( fz ) ) );
            }
        }
        double gref;
        MPI_Allreduce( &ref, &gref, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD );
        CHECK( div < 1e-5 * gref, "gaussian: spectral divergence %g (reference %g)", div, gref );
        CHECK( fx0 == 0, "gaussian: kx = 0 x component not zero (%g)", fx0 );

        // Energy conservation
        double3 eE0, eB0, eE1, eB1;
        emf.get_energy( eE0, eB0 );
        for( int n = 0; n < 20; n++ ) emf.advance();
        emf.get_energy( eE1, eB1 );
        double const e0 = eE0.x + eE0.y + eE0.z + eB0.x + eB0.y + eB0.z;
        double const e1 = eE1.x + eE1.y + eE1.z + eB1.x + eB1.y + eB1.z;
        CHECK( std::abs( e1 - e0 ) < 1e-5 * e0, "gaussian: energy %g -> %g", e0, e1 );
        CHECK( eE0.x > 0, "gaussian: no longitudinal field" );

        nconfig++;
    }

    return test_result( __func__, nconfig );
}

/*******************************************************************************
 * Species tests (step 4)
 ******************************************************************************/

/**
 * @brief Host copy of a single particle
 */
struct host_part {
    int cell[3];        // Global cell
    float3 x;           // Position inside cell
    float3 u;           // Generalized velocity
    float q = 0;        // Individual particle charge (species_q only)
    int gtile = 0;      // Global tile id
    int idx = 0;        // Index inside the tile
    /// @brief Global position (cell units, node i at i)
    double X( int a ) const {
        float const xa = ( a == 0 ) ? x.x : ( ( a == 1 ) ? x.y : x.z );
        return cell[a] + 0.5 + (double) xa;
    }
};

/**
 * @brief Calls f( host_part & ) for all local particles, and copies the
 *        (possibly modified) positions inside the cell and velocities back
 *        to the device
 *
 * @note f() must not move the particle to a different cell. For particles
 *       with an individual charge (part3d_q) h.q holds the charge (read only)
 */
template< class P >
void visit_particles( P & p, std::function< void( host_part & ) > f ) {
    auto v = p.view();
    uint3 const nt = p.get_local_ntiles();
    int const nlt  = nt.x * nt.y * nt.z;
    std::vector<int> np( nlt ), off( nlt );
    gpu::device::memcpy_tohost( np.data(), v.tile_np, nlt );
    gpu::device::memcpy_tohost( off.data(), v.tile_offset, nlt );
    size_t size = 0;
    for( int t = 0; t < nlt; t++ ) size = std::max<size_t>( size, off[t] + np[t] );
    if ( size == 0 ) return;
    std::vector<int3> ix( size ); std::vector<float3> x( size ), u( size );
    gpu::device::memcpy_tohost( ix.data(), v.ix, size );
    gpu::device::memcpy_tohost( x.data(), v.x, size );
    gpu::device::memcpy_tohost( u.data(), v.u, size );
    std::vector<float> q;
    if constexpr ( em3ds::has_charge< decltype( v ) > ) {
        q.resize( size );
        gpu::device::memcpy_tohost( q.data(), v.q, size );
    }
    uint3 const ts = p.get_local_tile_start();
    uint3 const td = p.get_tile_dims();
    uint3 const gn = p.get_global_ntiles();
    for( int t = 0; t < nlt; t++ ) {
        int3 const c = part3d::tile_coords( t, make_int3( nt.x, nt.y, nt.z ) );
        for( int i = 0; i < np[t]; i++ ) {
            size_t const n = off[t] + i;
            host_part h;
            h.gtile = ( ( ts.z + c.z ) * gn.y + ( ts.y + c.y ) ) * gn.x + ( ts.x + c.x );
            h.idx = i;
            h.cell[0] = ( ts.x + c.x ) * td.x + ix[n].x;
            h.cell[1] = ( ts.y + c.y ) * td.y + ix[n].y;
            h.cell[2] = ( ts.z + c.z ) * td.z + ix[n].z;
            h.x = x[n]; h.u = u[n];
            if ( ! q.empty() ) h.q = q[n];
            f( h );
            x[n] = h.x;
            u[n] = h.u;
        }
    }
    gpu::host::memcpy_todevice( v.x, x.data(), size );
    gpu::host::memcpy_todevice( v.u, u.data(), size );
}

/**
 * @brief Tests the species current / charge deposition against a host
 *        deposit
 *
 * @details Particles (1 per cell) get random positions inside their cell and
 *          random velocities (up to ~0.4 cells per time step). After
 *          advance( current, charge ), every node must hold the host deposit
 *          of all particles: the current q v with linear weights at the time
 *          centered position x + delta / 2, and the charge q with linear
 *          weights at the new position x + delta. deposit_charge() must then
 *          give the same charge density. Repeated for all accumulator types
 *          (species::deposit), with the default species::deposit_max_np and
 *          with deposit_max_np = 7 (particles accumulated in shared memory in
 *          many small sets), with 2 particles per cell, and for 3 velocity
 *          distributions: random |u_i| < 0.75, random |u_i| < 7.5e-7 and a
 *          cold beam with |u_i| ~ 1e-6 (for these the current error must be
 *          below 1e-5 of the maximum value, as with float accumulation).
 * @note Besides the FFT test grids (several blocks per tile), uses a grid with
 *       2048 tiles, so that the move / deposit kernel uses a single block per
 *       tile (opt_move_min_blocks in species.cu), as in large simulations.
 */
int test_deposit() {
    test_header( __func__ );
    int nconfig = 0;
    unsigned const P = mpi::size();

    std::vector<fft_config> configs( std::begin( fft_configs ), std::end( fft_configs ) );
    configs.push_back( { make_uint3( 16, 16, 8 ), make_uint3( 3, 3, 3 ) } );   // 48 x 48 x 24, 2048 tiles

    for( auto const & cfg : configs ) {
      if ( ! cfg.valid( P ) ) continue;
      // All accumulator types, with the default / small sets
      using dep = em3ds::species::deposit;
      int const fmax = em3ds::species::deposit_fixed_max_np;
      struct { dep mode; int max_np; char const * name; } const runs[] = {
          { dep::fp32, fmax, "float" },
          { dep::fixed64, fmax, "fixed64" }, { dep::fixed64, 7, "fixed64" }
      };
      // Velocity distributions: random |u_i| < 0.75, random |u_i| < 7.5e-7,
      // cold beam
      float3 const u_beam = make_float3( 1e-6f, -2e-6f, 3e-7f );
      float const vmax_dist[] = { 0.75f, 7.5e-7f, 2e-6f };
      for( int vdist = 0; vdist < 3; vdist++ )
      for( auto const & run : runs ) {
        float const vmax = vmax_dist[ vdist ];
        int const max_np = run.max_np;
        mpi::cart3d part( make_uint3( 1, 1, P ) );
        emf_setup const s( cfg );
        uint3 const g = s.g;
        int const n[3] = { (int) g.x, (int) g.y, (int) g.z };

        em3ds::current cur( cfg.ntiles, cfg.tile_dims, s.box, s.dt, part );
        em3ds::charge chg( cfg.ntiles, cfg.tile_dims, s.box, s.dt, part );

        em3ds::species sp( "test", -2.0f, make_uint3( 2, 1, 1 ) );
        sp.deposit_type = run.mode;
        sp.deposit_max_np = max_np;
        sp.initialize( s.box, cfg.ntiles, cfg.tile_dims, s.dt, 1, part );
        float const q = sp.get_q();

        // Random positions / velocities and host deposit (global arrays)
        size_t const ncell = (size_t) g.x * g.y * g.z;
        std::vector<double> hJ( 3 * ncell, 0 ), hR( ncell, 0 );
        auto node = [&]( int i, int j, int k ) {
            i = ( i % n[0] + n[0] ) % n[0]; j = ( j % n[1] + n[1] ) % n[1]; k = ( k % n[2] + n[2] ) % n[2];
            return ( (size_t) k * g.y + j ) * g.x + i;
        };
        auto deposit = [&]( double const pos[3], double const val[], double * arr, int nc ) {
            int i0[3]; double w[3];
            for( int a = 0; a < 3; a++ ) { i0[a] = (int) std::floor( pos[a] ); w[a] = pos[a] - i0[a]; }
            for( int k = 0; k < 2; k++ ) for( int j = 0; j < 2; j++ ) for( int i = 0; i < 2; i++ ) {
                double const wt = ( i ? w[0] : 1 - w[0] ) * ( j ? w[1] : 1 - w[1] ) * ( k ? w[2] : 1 - w[2] );
                size_t const nd = node( i0[0] + i, i0[1] + j, i0[2] + k );
                for( int c = 0; c < nc; c++ ) arr[ nc * nd + c ] += wt * val[c];
            }
        };
        double const dtdx[3] = { s.dt / s.dx.x, s.dt / s.dx.y, s.dt / s.dx.z };
        visit_particles( sp.get_particles(), [&]( host_part & h ) {
            int const c[3] = { h.cell[0], h.cell[1], h.cell[2] };
            float r[6];
            // Different values for the 2 particles of each cell (x = -0.25, 0.25)
            for( int a = 0; a < 6; a++ ) r[a] = test_value( c[0], c[1], c[2], a + 7 + 6 * ( h.x.x > 0 ) );   // [-0.5, 0.5)
            h.x = make_float3( r[0], r[1], r[2] );
            h.u = ( vdist == 2 ) ? u_beam : make_float3( 2 * vmax * r[3], 2 * vmax * r[4], 2 * vmax * r[5] );
            double const rg = 1.0 / std::sqrt( 1.0 + (double) h.u.x * h.u.x + (double) h.u.y * h.u.y + (double) h.u.z * h.u.z );
            double const u[3] = { h.u.x, h.u.y, h.u.z };
            double const x[3] = { h.x.x, h.x.y, h.x.z };
            double pj[3], pr[3], jv[3];
            for( int a = 0; a < 3; a++ ) {
                double const d = dtdx[a] * rg * u[a];
                pj[a] = c[a] + 0.5 + x[a] + 0.5 * d;
                pr[a] = c[a] + 0.5 + x[a] + d;
                jv[a] = q * u[a] * rg;
            }
            double const qv = q;
            deposit( pj, jv, hJ.data(), 3 );
            deposit( pr, &qv, hR.data(), 1 );
        });
        MPI_Allreduce( MPI_IN_PLACE, hJ.data(), hJ.size(), MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD );
        MPI_Allreduce( MPI_IN_PLACE, hR.data(), hR.size(), MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD );

        cur.zero(); chg.zero();
        sp.advance( cur, chg );
        cur.advance(); chg.advance();

        double errJ = 0, errR = 0, Jmax = 0;
        visit_inner( *cur.J, [&]( float3 v, int i, int j, int k ) {
            size_t const nd = node( i, j, k );
            errJ = std::max( errJ, maxdiff( v, { hJ[ 3 * nd ], hJ[ 3 * nd + 1 ], hJ[ 3 * nd + 2 ] } ) );
            for( int c = 0; c < 3; c++ ) Jmax = std::max( Jmax, std::abs( hJ[ 3 * nd + c ] ) );
        });
        MPI_Allreduce( MPI_IN_PLACE, &Jmax, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD );
        visit_inner( *chg.rho, [&]( float v, int i, int j, int k ) {
            errR = std::max( errR, (double) std::abs( v - hR[ node( i, j, k ) ] ) );
        });
        // Fixed point accumulation rounds each contribution to |q| 2^-F (F
        // fractional bits): with up to 2 particles in each of the 8 (current:
        // up to 27) cells around a node the error is bounded by
        // ~ 54 * 0.5 * |q| 2^-F. Float rounding: ~ 1e-5 relative to the
        // maximum value (vmax for the current)
        int const F = ( run.mode == dep::fixed64 ) ? em3ds::species::deposit_fixed64_bits : 0;
        double const tround = ( F > 0 ) ? 54 * 0.5 * std::abs( q ) * std::ldexp( 1.0, -F ) : 0;
        double const tolR = 1e-5 + tround;
        double const tolJ = 1e-5 * vmax / 0.75 + tround;
        CHECK( errJ < tolJ, "deposit: current max. error %g (max. |J| %g), dims %u,%u,%u, %s, max_np %d, vdist %d", errJ, Jmax, g.x, g.y, g.z, run.name, max_np, vdist );
        CHECK( errR < tolR, "deposit: charge max. error %g, dims %u,%u,%u, %s, max_np %d, vdist %d", errR, g.x, g.y, g.z, run.name, max_np, vdist );
        // Slow particles: the current must be as precise as with float
        // accumulation (float rounding, ~ 1e-5 of the maximum value)
        if ( vdist > 0 ) {
            CHECK( Jmax > 0, "deposit: zero host current" );
            CHECK( errJ < 1e-5 * Jmax, "deposit: current precision, max. error %g (relative %g), %s, max_np %d, vdist %d", errJ, errJ / Jmax, run.name, max_np, vdist );
        }

        // deposit_charge() at the new positions
        grid::tiled3d<float> rho( cfg.ntiles, cfg.tile_dims, chg.rho -> gc, part );
        rho.zero();
        sp.deposit_charge( rho );
        rho.add_from_gc();
        double errD = 0;
        visit_inner( rho, [&]( float v, int i, int j, int k ) {
            errD = std::max( errD, (double) std::abs( v - hR[ node( i, j, k ) ] ) );
        });
        CHECK( errD < 1e-5, "deposit_charge: max. error %g", errD );

        nconfig++;
      }
    }

    return test_result( __func__, nconfig );
}

/// @brief Host version of the Boris pusher (see species.cu), double precision
dvec3 host_boris( double const alpha, dvec3 e, dvec3 b, dvec3 const u, double & energy ) {
    e = e * alpha;
    dvec3 ut = u + e;
    double const utsq = ut.dot( ut );
    double const gamma = std::sqrt( 1 + utsq );
    energy += utsq / ( gamma + 1 );
    b = b * ( alpha / gamma );
    dvec3 const up = ut + ut.cross( b );
    b = b * ( 2 / ( 1 + b.dot( b ) ) );
    ut = ut + up.cross( b );
    return ut + e;
}

/// @brief Host version of the Euler-Rodrigues pusher (see species.cu), double precision
dvec3 host_euler( double const alpha, dvec3 e, dvec3 b, dvec3 const u, double & energy ) {
    e = e * alpha;
    dvec3 const ut = u + e;
    double const utsq = ut.dot( ut );
    double const gamma = std::sqrt( 1 + utsq );
    energy += utsq / ( gamma + 1 );
    b = b * ( 2 * alpha / gamma );
    double const bn = b.norm();
    double const s = -( ( bn > 0 ) ? std::sin( bn / 2 ) / bn : 0.5 );
    double const ra = std::cos( bn / 2 ), rb = b.x * s, rc = b.y * s, rd = b.z * s;
    double const r11 = ra*ra + rb*rb - rc*rc - rd*rd, r12 = 2*(rb*rc + ra*rd), r13 = 2*(rb*rd - ra*rc);
    double const r21 = 2*(rb*rc - ra*rd), r22 = ra*ra + rc*rc - rb*rb - rd*rd, r23 = 2*(rc*rd + ra*rb);
    double const r31 = 2*(rb*rd + ra*rc), r32 = 2*(rc*rd - ra*rb), r33 = ra*ra + rd*rd - rb*rb - rc*rc;
    dvec3 const ur = { r11 * ut.x + r21 * ut.y + r31 * ut.z,
                       r12 * ut.x + r22 * ut.y + r32 * ut.z,
                       r13 * ut.x + r23 * ut.y + r33 * ut.z };
    return ur + e;
}

/**
 * @brief Tests the species push (field interpolation and Boris /
 *        Euler-Rodrigues pushers), using species::push_move()
 *
 * @details E and B are set to linear functions of the (node) position, so
 *          that linear interpolation is exact. Particles (1 per cell, random
 *          positions inside the cell and random momenta) are pushed once;
 *          the new momenta must match a double precision host push with the
 *          analytic fields at the particle positions (particles in the last
 *          cell along any direction, where the periodic field is not linear,
 *          are skipped), and the species energy must match the host value.
 */
int test_push() {
    test_header( __func__ );
    int nconfig = 0;
    unsigned const P = mpi::size();

    for( auto const & cfg : fft_configs ) {
        if ( ! cfg.valid( P ) ) continue;
        mpi::cart3d part( make_uint3( 1, 1, P ) );
        emf_setup const s( cfg );
        uint3 const g = s.g;
        int const n[3] = { (int) g.x, (int) g.y, (int) g.z };

        bounds_3d<unsigned int> gc;
        gc.x = {1,2}; gc.y = {1,2}; gc.z = {1,2};
        grid::tiled3d_vec3<float> E( cfg.ntiles, cfg.tile_dims, gc, part );
        grid::tiled3d_vec3<float> B( cfg.ntiles, cfg.tile_dims, gc, part );

        // Linear fields (node units, wrapped)
        auto fE = []( double x, double y, double z ) -> dvec3 {
            return { 0.1 + 0.02 * x - 0.01 * y + 0.015 * z, -0.2 + 0.01 * x + 0.03 * y - 0.005 * z, 0.05 - 0.02 * x + 0.01 * y + 0.02 * z };
        };
        auto fB = []( double x, double y, double z ) -> dvec3 {
            return { 0.4 - 0.03 * x + 0.02 * y + 0.01 * z, -0.3 + 0.02 * x - 0.01 * y + 0.04 * z, 0.6 + 0.01 * x + 0.02 * y - 0.03 * z };
        };
        auto wrap = [&]( int i, int a ) { return ( i % n[a] + n[a] ) % n[a]; };
        fill_all( E, [&]( int i, int j, int k, bool ) {
            dvec3 const v = fE( wrap( i, 0 ), wrap( j, 1 ), wrap( k, 2 ) ); return make_float3( v.x, v.y, v.z ); } );
        fill_all( B, [&]( int i, int j, int k, bool ) {
            dvec3 const v = fB( wrap( i, 0 ), wrap( j, 1 ), wrap( k, 2 ) ); return make_float3( v.x, v.y, v.z ); } );

        for( int pt = 0; pt < 2; pt++ ) {
            float const m_q = ( pt == 0 ) ? -1.0f : 2.0f;
            em3ds::species sp( "test", m_q, make_uint3( 1, 1, 1 ) );
            sp.push_type = ( pt == 0 ) ? em3ds::species::pusher::boris : em3ds::species::pusher::euler;
            sp.initialize( s.box, cfg.ntiles, cfg.tile_dims, s.dt, 1, part );

            // Random positions / momenta, keep a host copy
            std::vector<host_part> hp;
            visit_particles( sp.get_particles(), [&]( host_part & h ) {
                float r[6];
                for( int a = 0; a < 6; a++ ) r[a] = test_value( h.cell[0], h.cell[1], h.cell[2], a + 3 * pt + 20 );
                h.x = make_float3( r[0], r[1], r[2] );
                h.u = make_float3( 2 * r[3], 2 * r[4], 2 * r[5] );
                hp.push_back( h );
            });

            // push_move() also moves the particles (same order, momenta are
            // not affected) and deposits current / charge in scratch grids
            grid::tiled3d_vec3<float> J( cfg.ntiles, cfg.tile_dims, gc, part );
            grid::tiled3d<float> R( cfg.ntiles, cfg.tile_dims, gc, part );
            J.zero(); R.zero();
            sp.push_move( E, B, J, R );

            double const alpha = 0.5 * s.dt / m_q;
            double err = 0, henergy = 0;
            size_t idx = 0, nchk = 0;
            visit_particles( sp.get_particles(), [&]( host_part & h ) {
                host_part const & h0 = hp[ idx++ ];
                dvec3 const u0 = { h0.u.x, h0.u.y, h0.u.z };
                dvec3 const e = fE( h0.X(0), h0.X(1), h0.X(2) ), b = fB( h0.X(0), h0.X(1), h0.X(2) );
                dvec3 const u1 = ( pt == 0 ) ? host_boris( alpha, e, b, u0, henergy ) : host_euler( alpha, e, b, u0, henergy );
                if ( h0.cell[0] < n[0] - 1 && h0.cell[1] < n[1] - 1 && h0.cell[2] < n[2] - 1 ) {
                    err = std::max( err, maxdiff( h.u, u1 ) );
                    nchk++;
                }
            });
            CHECK( nchk > 0, "push: no particles checked" );
            CHECK( err < 2e-6, "push (%s): max. momentum error %g, dims %u,%u,%u",
                pt == 0 ? "boris" : "euler", err, g.x, g.y, g.z );

            // Energy (all particles, the field is the same for the device and
            // host away from the periodic wrap only, so only use a loose check)
            double energy = sp.get_energy();
            double const norm = sp.get_q() * m_q * s.dx.x * s.dx.y * s.dx.z;
            henergy *= norm;
            MPI_Allreduce( MPI_IN_PLACE, &energy, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD );
            MPI_Allreduce( MPI_IN_PLACE, &henergy, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD );
            CHECK( std::abs( energy - henergy ) < 0.05 * std::abs( henergy ), "push: energy %g, host %g", energy, henergy );
        }

        nconfig++;
    }

    return test_result( __func__, nconfig );
}

/**
 * @brief Tests the fused push / move / deposit kernel (species::push_move())
 *
 * @details Two identical species (random positions inside the cells and
 *          momenta, linear E and B fields): the first is advanced with
 *          push_move(); the second gets the new momenta of the first and is
 *          advanced with move() (move / deposit only). Positions, cells,
 *          current and charge must agree (to float rounding); the momentum
 *          advance itself is checked by test_push(). For both pushers and the
 *          float and fixed point (default and small sets) accumulators.
 * @note Besides the FFT test grids (several blocks per tile), uses a grid with
 *       2048 tiles (a single block per tile).
 */
int test_push_move() {
    test_header( __func__ );
    int nconfig = 0;
    unsigned const P = mpi::size();

    std::vector<fft_config> configs( std::begin( fft_configs ), std::end( fft_configs ) );
    configs.push_back( { make_uint3( 16, 16, 8 ), make_uint3( 3, 3, 3 ) } );   // 48 x 48 x 24, 2048 tiles

    struct { em3ds::species::deposit mode; int max_np; } const runs[] = {
        { em3ds::species::deposit::fp32,    em3ds::species::deposit_fixed_max_np },
        { em3ds::species::deposit::fixed64, em3ds::species::deposit_fixed_max_np },
        { em3ds::species::deposit::fixed64, 7 }
    };

    for( auto const & cfg : configs ) {
      if ( ! cfg.valid( P ) ) continue;
      mpi::cart3d part( make_uint3( 1, 1, P ) );
      emf_setup const s( cfg );
      uint3 const g = s.g;
      int const n[3] = { (int) g.x, (int) g.y, (int) g.z };

      bounds_3d<unsigned int> gc;
      gc.x = {1,2}; gc.y = {1,2}; gc.z = {1,2};
      grid::tiled3d_vec3<float> E( cfg.ntiles, cfg.tile_dims, gc, part );
      grid::tiled3d_vec3<float> B( cfg.ntiles, cfg.tile_dims, gc, part );
      auto wrap = [&]( int i, int a ) { return ( i % n[a] + n[a] ) % n[a]; };
      fill_all( E, [&]( int i, int j, int k, bool ) {
          double const x = wrap( i, 0 ), y = wrap( j, 1 ), z = wrap( k, 2 );
          return make_float3( 0.1 + 0.02 * x - 0.01 * y + 0.015 * z, -0.2 + 0.01 * x + 0.03 * y - 0.005 * z, 0.05 - 0.02 * x + 0.01 * y + 0.02 * z ); } );
      fill_all( B, [&]( int i, int j, int k, bool ) {
          double const x = wrap( i, 0 ), y = wrap( j, 1 ), z = wrap( k, 2 );
          return make_float3( 0.4 - 0.03 * x + 0.02 * y + 0.01 * z, -0.3 + 0.02 * x - 0.01 * y + 0.04 * z, 0.6 + 0.01 * x + 0.02 * y - 0.03 * z ); } );

      for( int pt = 0; pt < 2; pt++ ) {
       for( auto const & run : runs ) {
        bool const fixed = ( run.mode == em3ds::species::deposit::fixed64 );

        grid::tiled3d_vec3<float> J1( cfg.ntiles, cfg.tile_dims, gc, part ), J2( cfg.ntiles, cfg.tile_dims, gc, part );
        grid::tiled3d<float> R1( cfg.ntiles, cfg.tile_dims, gc, part ), R2( cfg.ntiles, cfg.tile_dims, gc, part );
        J1.zero(); J2.zero(); R1.zero(); R2.zero();

        // Two identical species
        std::vector< std::unique_ptr<em3ds::species> > sp;
        for( int a = 0; a < 2; a++ ) {
            sp.push_back( std::make_unique<em3ds::species>( "test", ( pt == 0 ) ? -1.0f : 2.0f, make_uint3( 2, 1, 1 ) ) );
            sp[a] -> push_type = ( pt == 0 ) ? em3ds::species::pusher::boris : em3ds::species::pusher::euler;
            sp[a] -> deposit_type = run.mode;
            sp[a] -> deposit_max_np = run.max_np;
            sp[a] -> initialize( s.box, cfg.ntiles, cfg.tile_dims, s.dt, 1, part );
            visit_particles( sp[a] -> get_particles(), [&]( host_part & h ) {
                float r[6];
                for( int c = 0; c < 6; c++ ) r[c] = test_value( h.cell[0], h.cell[1], h.cell[2], c + 6 * ( h.x.x > 0 ) + 40 );
                h.x = make_float3( r[0], r[1], r[2] );
                h.u = make_float3( 1.5f * r[3], 1.5f * r[4], 1.5f * r[5] );
            });
        }

        // Species 0 is advanced with push_move(); species 1 gets the new
        // momenta of species 0 (same particle order) and is moved with move()
        std::vector<host_part> hp[2];
        sp[0] -> push_move( E, B, J1, R1 );
        visit_particles( sp[0] -> get_particles(), [&]( host_part & h ) { hp[0].push_back( h ); } );
        {
            size_t idx = 0;
            visit_particles( sp[1] -> get_particles(), [&]( host_part & h ) {
                if ( idx < hp[0].size() ) h.u = hp[0][ idx ].u;
                idx++;
            });
        }
        sp[1] -> move( J2, R2 );
        visit_particles( sp[1] -> get_particles(), [&]( host_part & h ) { hp[1].push_back( h ); } );

        double errx = 0;
        size_t errc = 0;
        CHECK( hp[0].size() == hp[1].size(), "push_move: different number of particles" );
        for( size_t i = 0; i < std::min( hp[0].size(), hp[1].size() ); i++ ) {
            host_part const & a = hp[0][i], & b = hp[1][i];
            if ( a.cell[0] != b.cell[0] || a.cell[1] != b.cell[1] || a.cell[2] != b.cell[2] ) errc++;
            else errx = std::max( errx, maxdiff( a.x, { b.x.x, b.x.y, b.x.z } ) );
        }

        // Current / charge (including guard cell contributions)
        J1.add_from_gc(); J2.add_from_gc(); R1.add_from_gc(); R2.add_from_gc();
        std::vector<float3> j1, j2; std::vector<float> r1, r2;
        visit_inner( J1, [&]( float3 v, int, int, int ) { j1.push_back( v ); } );
        visit_inner( J2, [&]( float3 v, int, int, int ) { j2.push_back( v ); } );
        visit_inner( R1, [&]( float v, int, int, int ) { r1.push_back( v ); } );
        visit_inner( R2, [&]( float v, int, int, int ) { r2.push_back( v ); } );
        double errJ = 0, errR = 0;
        for( size_t i = 0; i < j1.size(); i++ ) errJ = std::max( errJ, maxdiff( j1[i], { j2[i].x, j2[i].y, j2[i].z } ) );
        for( size_t i = 0; i < r1.size(); i++ ) errR = std::max( errR, (double) std::abs( r1[i] - r2[i] ) );

        double e1 = sp[0] -> get_energy();
        MPI_Allreduce( MPI_IN_PLACE, &e1, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD );

        // Float rounding (the same operations in a different kernel)
        double const tol = 1e-5;
        char const * const name = ( pt == 0 ) ? "boris" : "euler";
        CHECK( errc == 0, "push_move (%s, %s): %zu particles in different cells", name, fixed ? "fixed64" : "float", errc );
        CHECK( errx < 1e-6, "push_move (%s, %s): max. position difference %g", name, fixed ? "fixed64" : "float", errx );
        CHECK( errJ < tol, "push_move (%s, %s, max_np %d): max. current difference %g, dims %u,%u,%u", name, fixed ? "fixed64" : "float", run.max_np, errJ, g.x, g.y, g.z );
        CHECK( errR < tol, "push_move (%s, %s, max_np %d): max. charge difference %g, dims %u,%u,%u", name, fixed ? "fixed64" : "float", run.max_np, errR, g.x, g.y, g.z );
        CHECK( std::abs( e1 ) > 0, "push_move: zero energy" );
        nconfig++;
       }
      }
    }

    return test_result( __func__, nconfig );
}

/**
 * @brief Returns the local particles as (tile, global cell, x, u) records,
 *        sorted, and counts the particles outside their tile
 *
 * @param p     Particles
 * @param nbad  (in/out) Number of particles outside their tile (added)
 */
std::vector< std::array<float, 10> > tile_particles( part3d::particles & p, int & nbad ) {
    using rec = std::array<float, 10>;
    auto v = p.view();
    uint3 const nt = p.get_local_ntiles();
    uint3 const td = p.get_tile_dims();
    uint3 const ts = p.get_local_tile_start();
    int const nlt  = nt.x * nt.y * nt.z;
    std::vector<int> np( nlt ), off( nlt );
    gpu::device::memcpy_tohost( np.data(), v.tile_np, nlt );
    gpu::device::memcpy_tohost( off.data(), v.tile_offset, nlt );
    size_t size = 0;
    for( int t = 0; t < nlt; t++ ) size = std::max<size_t>( size, off[t] + np[t] );
    std::vector<rec> out;
    if ( size == 0 ) return out;
    std::vector<int3> ix( size ); std::vector<float3> x( size ), u( size );
    gpu::device::memcpy_tohost( ix.data(), v.ix, size );
    gpu::device::memcpy_tohost( x.data(), v.x, size );
    gpu::device::memcpy_tohost( u.data(), v.u, size );
    for( int t = 0; t < nlt; t++ ) {
        int3 const c = part3d::tile_coords( t, make_int3( nt.x, nt.y, nt.z ) );
        for( int i = 0; i < np[t]; i++ ) {
            size_t const n = off[t] + i;
            if ( ix[n].x < 0 || ix[n].x >= (int) td.x || ix[n].y < 0 || ix[n].y >= (int) td.y ||
                 ix[n].z < 0 || ix[n].z >= (int) td.z ) nbad++;
            out.push_back( { float( t ),
                float( ( ts.x + c.x ) * td.x + ix[n].x ), float( ( ts.y + c.y ) * td.y + ix[n].y ),
                float( ( ts.z + c.z ) * td.z + ix[n].z ),
                x[n].x, x[n].y, x[n].z, u[n].x, u[n].y, u[n].z } );
        }
    }
    std::sort( out.begin(), out.end() );
    return out;
}

/**
 * @brief Test kernel: tracks all particles with part3d::tile_exit, as a
 *        particle advance kernel would (without moving them)
 *
 * @note Launch with grid( local tiles, blocks per tile )
 */
__global__ void tile_exit_test_kernel( part3d::particles_view const part, part3d::tile_exit_view const exit ) {
    const int tile_id  = blockIdx.x;
    const int np       = part.tile_np[ tile_id ];
    const int set_size = ( ( ( np + gridDim.y - 1 ) / gridDim.y + 31 ) / 32 ) * 32;
    const int begin    = blockIdx.y * set_size;
    if ( begin >= np ) return;
    const int end      = ( begin + set_size < np ) ? begin + set_size : np;

    int3 const * __restrict__ ix = & part.ix[ part.tile_offset[ tile_id ] ];

    part3d::tile_exit tracker( exit, tile_id );
    for( int i = begin + gpu::block::thread_rank(); i < end; i += gpu::block::num_threads() )
        tracker.check( i, ix[i] );
    tracker.finish( end - begin );
}

/**
 * @brief Order independent checksum of all particles (all nodes)
 *
 * @details Each particle (global cell, wrapped periodically, position inside
 *          the cell and velocity) is hashed; returns the global number of
 *          particles and two sums of the hashes (modulo 2^64). Any particle
 *          lost or duplicated changes the result.
 *
 * @param p     Particles
 * @return      { number of particles, sum of hashes, sum of mixed hashes }
 */
std::array< uint64_t, 3 > particle_checksum( part3d::particles & p ) {
    uint3 const gnt = p.get_global_ntiles();
    uint3 const td  = p.get_tile_dims();
    int const g[3]  = { int( gnt.x * td.x ), int( gnt.y * td.y ), int( gnt.z * td.z ) };

    auto mix = []( uint64_t h ) {
        h ^= h >> 33; h *= 0xff51afd7ed558ccdull;
        h ^= h >> 33; h *= 0xc4ceb9fe1a85ec53ull;
        h ^= h >> 33;
        return h;
    };

    std::array< uint64_t, 3 > sum{ 0, 0, 0 };
    visit_particles( p, [&]( host_part & h ) {
        uint32_t w[9];
        for( int a = 0; a < 3; a++ ) w[a] = uint32_t( ( ( h.cell[a] % g[a] ) + g[a] ) % g[a] );
        std::memcpy( &w[3], &h.x, sizeof( float3 ) );
        std::memcpy( &w[6], &h.u, sizeof( float3 ) );
        uint64_t k = 0x9e3779b97f4a7c15ull;
        for( int i = 0; i < 9; i++ ) k = mix( k ^ ( w[i] + 0x9e3779b97f4a7c15ull * ( i + 1 ) ) );
        sum[0] += 1;
        sum[1] += k;
        sum[2] += mix( k ^ 0x5bd1e9955bd1e995ull );
    });
    MPI_Allreduce( MPI_IN_PLACE, sum.data(), 3, MPI_UINT64_T, MPI_SUM, MPI_COMM_WORLD );
    return sum;
}

/**
 * @brief Tests the tracking of particles leaving their tiles inside a kernel
 *        (part3d::tile_exit, particles::tile_exit() and
 *        tile_sort( ..., bnd_checked = true ))
 *
 * @details Two identical particle sets; the cell of every particle is shifted
 *          by -1, 0 or +1 along each direction (deterministic pattern), so
 *          that particles leave their tile in all directions (and node, for
 *          P > 1). The first set is tracked with tile_exit_test_kernel() and
 *          sorted with bnd_checked = true, the second is sorted normally
 *          (bnd_check()). Both must give the same particles in each tile, all
 *          inside their tile. Repeated with 1 and 2 blocks per tile (block
 *          size 96). The global set of particles (checksum) must not change
 *          with the sort (no particles lost / duplicated).
 */
int test_tile_exit() {
    test_header( __func__ );
    int nconfig = 0;
    unsigned const P = mpi::size();

    std::vector<fft_config> configs( std::begin( fft_configs ), std::end( fft_configs ) );
    configs.push_back( { make_uint3( 16, 16, 8 ), make_uint3( 3, 3, 3 ) } );   // 48 x 48 x 24, 2048 tiles

    // Shift the cell of all particles by -1, 0, +1 (pattern from the tile and index)
    auto shift_cells = []( part3d::particles & p ) {
        auto v = p.view();
        uint3 const nt = p.get_local_ntiles();
        int const nlt  = nt.x * nt.y * nt.z;
        std::vector<int> np( nlt ), off( nlt );
        gpu::device::memcpy_tohost( np.data(), v.tile_np, nlt );
        gpu::device::memcpy_tohost( off.data(), v.tile_offset, nlt );
        size_t size = 0;
        for( int t = 0; t < nlt; t++ ) size = std::max<size_t>( size, off[t] + np[t] );
        if ( size == 0 ) return;
        std::vector<int3> ix( size );
        gpu::device::memcpy_tohost( ix.data(), v.ix, size );
        for( int t = 0; t < nlt; t++ )
            for( int i = 0; i < np[t]; i++ ) {
                int3 & c = ix[ off[t] + i ];
                unsigned const h = 2654435761u * ( 7u * t + 13u * i + 1u );
                c.x += int( ( h >> 7 ) % 3 ) - 1;
                c.y += int( ( h >> 13 ) % 3 ) - 1;
                c.z += int( ( h >> 19 ) % 3 ) - 1;
            }
        gpu::host::memcpy_todevice( v.ix, ix.data(), size );
    };


    for( auto const & cfg : configs ) {
      if ( ! cfg.valid( P ) ) continue;
      for( unsigned const blocks : { 1u, 2u } ) {
        mpi::cart3d part( make_uint3( 1, 1, P ) );
        emf_setup const s( cfg );

        // Two identical particle sets
        em3ds::species sa( "a", -1.0f, make_uint3( 2, 1, 1 ) ), sb( "b", -1.0f, make_uint3( 2, 1, 1 ) );
        sa.initialize( s.box, cfg.ntiles, cfg.tile_dims, s.dt, 1, part );
        sb.initialize( s.box, cfg.ntiles, cfg.tile_dims, s.dt, 1, part );
        part3d::particles & pa = sa.get_particles();
        part3d::particles & pb = sb.get_particles();
        shift_cells( pa );
        shift_cells( pb );
        auto const sum0 = particle_checksum( pa );

        part3d::particles tmp( pa.get_global_ntiles(), pa.get_tile_dims(), pa.get_max_part(), pa.get_parallel(), pa.get_periodic() );
        part3d::particle_sort sort( pa.get_local_ntiles(), pa.get_max_part(), pa.get_parallel(), pa.get_periodic() );

        // Tracked in a kernel
        auto const exit = pa.tile_exit( sort );
        dim3 const grid( part3d::local_tiles( pa.get_local_ntiles() ), blocks );
        tile_exit_test_kernel <<< grid, 96 >>> ( pa.view(), exit );
        pa.tile_sort( tmp, sort, nullptr, true );

        // Reference: bnd_check()
        pb.tile_sort( tmp, sort );

        int nbad = 0;
        auto const ra = tile_particles( pa, nbad );
        auto const rb = tile_particles( pb, nbad );
        CHECK( ra.size() == rb.size(), "tile_exit: %zu particles, reference %zu, blocks %u", ra.size(), rb.size(), blocks );
        CHECK( ra == rb, "tile_exit: particles differ from reference, blocks %u, dims %u,%u,%u", blocks, s.g.x, s.g.y, s.g.z );
        CHECK( nbad == 0, "tile_exit: %d particles outside their tile", nbad );
        auto const suma = particle_checksum( pa );
        auto const sumb = particle_checksum( pb );
        CHECK( suma == sum0, "tile_exit: particle set changed by sort (tracked), %llu -> %llu particles, blocks %u",
               (unsigned long long) sum0[0], (unsigned long long) suma[0], blocks );
        CHECK( sumb == sum0, "tile_exit: particle set changed by sort (reference), %llu -> %llu particles",
               (unsigned long long) sum0[0], (unsigned long long) sumb[0] );
        nconfig++;
      }
    }

    return test_result( __func__, nconfig );
}

/**
 * @brief Tests the species move and current / charge deposition
 *
 * @details A uniform cold species (2^3 particles per cell) drifting with
 *          u0 is advanced N iterations (no push) across tile and process
 *          boundaries. Linear (node) deposition of a uniform particle lattice
 *          is exact, so after each iteration J = n q v0 and rho = n q at every
 *          node. The total number of particles must be conserved, and the
 *          number of particles moved must be N np. deposit_charge() must give
 *          the same charge density.
 */
int test_species_drift() {
    test_header( __func__ );
    int nconfig = 0;
    unsigned const P = mpi::size();

    for( auto const & cfg : fft_configs ) {
        if ( ! cfg.valid( P ) ) continue;
        mpi::cart3d part( make_uint3( 1, 1, P ) );
        emf_setup const s( cfg );

        em3ds::current cur( cfg.ntiles, cfg.tile_dims, s.box, s.dt, part );
        em3ds::charge chg( cfg.ntiles, cfg.tile_dims, s.box, s.dt, part );

        float3 const u0 = make_float3( 0.6f, -0.4f, 1.5f );
        double const rg = 1.0 / std::sqrt( 1.0 + u0.x * u0.x + u0.y * u0.y + u0.z * u0.z );

        em3ds::species elec( "electrons", -1.0f, make_uint3( 2, 2, 2 ) );
        elec.set_udist( em3ds::udist::cold( u0 ) );
        elec.initialize( s.box, cfg.ntiles, cfg.tile_dims, s.dt, 1, part );

        uint64_t const np0 = elec.global_np( true );
        CHECK( np0 == 8ull * s.g.x * s.g.y * s.g.z, "number of particles %llu", (unsigned long long) np0 );

        int const N = 20;
        double errJ = 0, errR = 0;
        for( int n = 0; n < N; n++ ) {
            cur.zero(); chg.zero();
            elec.advance( cur, chg );
            cur.advance(); chg.advance();
            visit_inner( *cur.J, [&]( float3 v, int, int, int ) {
                errJ = std::max( errJ, maxdiff( v, dvec3{ -u0.x * rg, -u0.y * rg, -u0.z * rg } ) );
            });
            visit_inner( *chg.rho, [&]( float v, int, int, int ) {
                errR = std::max( errR, (double) std::abs( v + 1.0f ) );
            });
        }
        CHECK( errJ < 1e-5, "drift: current max. error %g, dims %u,%u,%u", errJ, s.g.x, s.g.y, s.g.z );
        CHECK( errR < 1e-5, "drift: charge max. error %g", errR );
        CHECK( elec.get_iter() == N, "iteration number" );

        uint64_t const np1 = elec.global_np( true );
        CHECK( np1 == np0, "particle number changed %llu -> %llu", (unsigned long long) np0, (unsigned long long) np1 );

        unsigned long long nmove = elec.get_nmove();
        MPI_Allreduce( MPI_IN_PLACE, &nmove, 1, MPI_UNSIGNED_LONG_LONG, MPI_SUM, MPI_COMM_WORLD );
        CHECK( nmove == N * np0, "nmove %llu, expected %llu", nmove, (unsigned long long)( N * np0 ) );

        // The particles must have moved by N dt v0
        double errX = 0;
        visit_particles( elec.get_particles(), [&]( host_part & h ) {
            // Initial positions are at 1/4, 3/4 of each cell (x = -0.25, 0.25)
            double const d[3] = { N * s.dt * u0.x * rg / s.dx.x, N * s.dt * u0.y * rg / s.dx.y, N * s.dt * u0.z * rg / s.dx.z };
            uint3 const g = s.g;
            int const n[3] = { (int) g.x, (int) g.y, (int) g.z };
            for( int a = 0; a < 3; a++ ) {
                // Distance to the nearest lattice position (spacing 1/2, offset 1/4)
                double r = std::fmod( h.X( a ) - d[a] - 0.25 + 4 * n[a], 0.5 );
                if ( r > 0.25 ) r -= 0.5;
                errX = std::max( errX, std::abs( r ) );
            }
        });
        CHECK( errX < 1e-4, "drift: particle positions error %g", errX );

        // deposit_charge()
        grid::tiled3d<float> rho( cfg.ntiles, cfg.tile_dims, chg.rho -> gc, part );
        rho.zero();
        elec.deposit_charge( rho );
        rho.add_from_gc();
        double errD = 0;
        visit_inner( rho, [&]( float v, int, int, int ) { errD = std::max( errD, (double) std::abs( v + 1.0f ) ); } );
        CHECK( errD < 1e-5, "deposit_charge: max. error %g", errD );

        nconfig++;
    }

    return test_result( __func__, nconfig );
}

/**
 * @brief Host copy of all local particles (see visit_particles())
 */
template< class P >
std::vector<host_part> host_particles( P & p ) {
    std::vector<host_part> hp;
    visit_particles( p, [&]( host_part & h ) { hp.push_back( h ); } );
    return hp;
}

/**
 * @brief Test density profile, f = ( 0.4 + 0.6 min( x / Lx, 1 ) ) ( 0.7 + 0.3 y / Ly ),
 *        in [0.28, 1] for y in [0, Ly]
 */
struct test_lin_profile {
    float Lx, Ly;
    __host__ __device__ float operator()( float3 const x ) const {
        float const s = ( x.x < Lx ) ? x.x / Lx : 1.0f;
        return ( 0.4f + 0.6f * s ) * ( 0.7f + 0.3f * ( x.y / Ly ) );
    }
};

/**
 * @brief Test density profile: f = s ( 0.5 + 0.5 y / Ly ), with s = 0 for
 *        x < x0, s = ( x - x0 ) / ( x1 - x0 ) for x in [x0, x1), 1 for
 *        x >= x1; f is in [0,1] for y in [0, Ly].
 */
struct test_ramp_profile {
    float x0, x1, Ly;
    __host__ __device__ float operator()( float3 const x ) const {
        float s = ( x.x - x0 ) / ( x1 - x0 );
        s = ( s < 0 ) ? 0 : (( s > 1 ) ? 1 : s );
        return s * ( 0.5f + 0.5f * ( x.y / Ly ) );
    }
};

/**
 * @brief Tests Gauss's law in k-space for a thermal plasma (em3ds::simulation)
 *
 * @details Electrons and positrons with a thermal distribution are advanced
 *          N iterations. The longitudinal field must come only from the
 *          charge density, i.e. i k.fE = frho for every mode (fEt must stay
 *          transverse). Repeated with species_q electrons with a non uniform
 *          density (test_lin_profile), so that the current and charge
 *          deposited with the individual particle charges must also agree.
 */
int test_gauss_kspace() {
    test_header( __func__ );
    int nconfig = 0;
    unsigned const P = mpi::size();

    for( auto const & cfg : fft_configs ) for( int wq = 0; wq < 2; wq++ ) {
        if ( ! cfg.valid( P ) ) continue;
        emf_setup const s( cfg );

        em3ds::simulation sim( cfg.ntiles, cfg.tile_dims, s.box, s.dt );

        // Electrons: species, or species_q with a non uniform density
        em3ds::species elec( "electrons", -1.0f, make_uint3( 1, 1, 2 ) );
        em3ds::species_q elec_q( "electrons", -1.0f, make_uint3( 1, 1, 2 ) );
        if ( wq ) {
            elec_q.set_density( em3ds::density::custom( 1.0f, test_lin_profile{ s.box.x, s.box.y } ) );
            elec_q.set_udist( em3ds::udist::thermal( make_float3( 0.1, 0.1, 0.1 ) ) );
            sim.add_species( elec_q );
        } else {
            elec.set_udist( em3ds::udist::thermal( make_float3( 0.1, 0.1, 0.1 ) ) );
            sim.add_species( elec );
        }
        em3ds::species pos( "positrons", 1.0f, make_uint3( 1, 2, 1 ) );
        pos.set_udist( em3ds::udist::thermal( make_float3( 0.1, 0.1, 0.1 ), make_float3( 0.2, 0, 0 ) ) );
        sim.add_species( pos );
        sim.init();

        for( int n = 0; n < 10; n++ ) sim.advance();

        auto & fE = *sim.emf.fE;
        auto & frho = *sim.charge.frho;
        float3 const dk = grid::fft::dk( s.box );
        uint3 const kd = fE.get_local_dims(), ks = fE.get_local_start(), gk = fE.get_global_dims();
        auto const hx = to_host( fE.x(), fE.buffer_size() );
        auto const hy = to_host( fE.y(), fE.buffer_size() );
        auto const hz = to_host( fE.z(), fE.buffer_size() );
        auto const hr = to_host( frho.data(), frho.buffer_size() );
        double err = 0, ref = 0;
        for( unsigned k = 0; k < kd.z; k++ ) for( unsigned j = 0; j < kd.y; j++ ) for( unsigned i = 0; i < kd.x; i++ ) {
            size_t const idx = ( (size_t) k * kd.y + j ) * kd.x + i;
            float3 const kv = grid::fft::k( make_int3( ks.x + i, ks.y + j, ks.z + k ), gk, dk );
            if ( kv.x == 0 && kv.y == 0 && kv.z == 0 ) continue;
            std::complex<double> const ex( hx[idx].real(), hx[idx].imag() );
            std::complex<double> const ey( hy[idx].real(), hy[idx].imag() );
            std::complex<double> const ez( hz[idx].real(), hz[idx].imag() );
            std::complex<double> const r( hr[idx].real(), hr[idx].imag() );
            std::complex<double> const div = std::complex<double>( 0, 1 ) * ( (double) kv.x * ex + (double) kv.y * ey + (double) kv.z * ez );
            err = std::max( err, std::abs( div - r ) );
            ref = std::max( ref, std::abs( r ) );
        }
        double gerr, gref;
        MPI_Allreduce( &err, &gerr, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD );
        MPI_Allreduce( &ref, &gref, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD );
        CHECK( gref > 0, "gauss k-space: zero charge density" );
        CHECK( gerr < 1e-5 * gref, "gauss k-space%s: max |i k.fE - frho| = %g (max |frho| = %g), dims %u,%u,%u",
            wq ? " (species_q)" : "", gerr, gref, s.g.x, s.g.y, s.g.z );

        nconfig++;
    }

    return test_result( __func__, nconfig );
}

/**
 * @brief Bitwise comparison of host particles (cell, position, velocity, q)
 */
bool same_bits( host_part const & a, host_part const & b ) {
    return std::memcmp( a.cell, b.cell, sizeof( a.cell ) ) == 0 &&
           std::memcmp( &a.x, &b.x, sizeof( a.x ) ) == 0 &&
           std::memcmp( &a.u, &b.u, sizeof( a.u ) ) == 0;
}

/**
 * @brief Host particles sorted by (cell, position, velocity) bit patterns, so
 *        that runs with a different particle order inside the tiles can be
 *        compared
 */
template< class P >
std::vector<host_part> sorted_particles( P & p ) {
    auto hp = host_particles( p );
    auto key = []( host_part const & h ) {
        std::array<uint32_t, 9> k;
        std::memcpy( &k[0], h.cell, 12 ); std::memcpy( &k[3], &h.x, 12 ); std::memcpy( &k[6], &h.u, 12 );
        return k;
    };
    std::sort( hp.begin(), hp.end(), [&]( host_part const & a, host_part const & b ) { return key( a ) < key( b ); } );
    return hp;
}

/**
 * @brief Result of an equivalence run (local data)
 */
struct equiv_result {
    std::vector<float3> E, B, J;
    std::vector<float> rho;
    std::vector<host_part> elec, pos;
    double energy = 0;
    unsigned long long nmove = 0;
    float q_ref = 0;
    bool all_q_ref = true;
};

/**
 * @brief Runs a thermal electron / positron plasma with species of type S
 *        (em3ds::simulation) and returns the local fields, current, charge
 *        and particle data
 */
template< class S >
equiv_result run_equiv( fft_config const & cfg, em3ds::species_base::pusher const push, int const niter ) {
    emf_setup const s( cfg );
    em3ds::simulation sim( cfg.ntiles, cfg.tile_dims, s.box, s.dt );

    S elec( "electrons", -1.0f, make_uint3( 1, 1, 2 ) );
    elec.set_udist( em3ds::udist::thermal( make_float3( 0.1, 0.1, 0.1 ), make_float3( -0.1, 0.05, 0.05 ) ) );
    elec.push_type = push;
    sim.add_species( elec );
    S pos( "positrons", 1.0f, make_uint3( 1, 2, 1 ) );
    pos.set_udist( em3ds::udist::thermal( make_float3( 0.1, 0.1, 0.1 ), make_float3( 0.2, 0, 0 ) ) );
    pos.push_type = push;
    sim.add_species( pos );
    sim.init();

    for( int n = 0; n < niter; n++ ) sim.advance();

    equiv_result r;
    visit_inner( *sim.emf.E, [&]( float3 v, int, int, int ) { r.E.push_back( v ); } );
    visit_inner( *sim.emf.B, [&]( float3 v, int, int, int ) { r.B.push_back( v ); } );
    visit_inner( *sim.current.J, [&]( float3 v, int, int, int ) { r.J.push_back( v ); } );
    visit_inner( *sim.charge.rho, [&]( float v, int, int, int ) { r.rho.push_back( v ); } );
    r.elec = sorted_particles( elec.get_particles() );
    r.pos  = sorted_particles( pos.get_particles() );
    r.energy = elec.get_energy() + pos.get_energy();
    MPI_Allreduce( MPI_IN_PLACE, &r.energy, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD );
    r.nmove = elec.get_nmove() + pos.get_nmove();
    r.q_ref = elec.get_q();
    if constexpr ( std::is_same_v< S, em3ds::species_q > ) {
        for( auto const & h : r.elec ) r.all_q_ref = r.all_q_ref && ( h.q == elec.get_q() );
        for( auto const & h : r.pos  ) r.all_q_ref = r.all_q_ref && ( h.q == pos.get_q() );
    }
    return r;
}

/**
 * @brief Bitwise comparison of float3 vectors
 */
bool same_bits( std::vector<float3> const & a, std::vector<float3> const & b ) {
    return a.size() == b.size() && ( a.empty() || std::memcmp( a.data(), b.data(), a.size() * sizeof( float3 ) ) == 0 );
}

bool same_bits( std::vector<float> const & a, std::vector<float> const & b ) {
    return a.size() == b.size() && ( a.empty() || std::memcmp( a.data(), b.data(), a.size() * sizeof( float ) ) == 0 );
}

bool same_bits( std::vector<host_part> const & a, std::vector<host_part> const & b ) {
    if ( a.size() != b.size() ) return false;
    for( size_t i = 0; i < a.size(); i++ ) if ( ! same_bits( a[i], b[i] ) ) return false;
    return true;
}

/**
 * @brief Tests that species_q with a uniform density gives the same results
 *        as species
 *
 * @details Runs the same electron / positron plasma (em3ds::simulation) with
 *          species and with species_q (same injection, same velocity
 *          distribution seeds), with the fixed64 current / charge
 *          accumulation, for both pushers. The fields, current, charge and
 *          particle data (sorted inside each rank) must be bitwise
 *          identical, all individual charges must be equal to the reference
 *          charge, and the energy must agree to round off (the double
 *          precision energy sums are order dependent).
 *
 * @note The run is only bitwise reproducible if the push / move / deposit
 *       kernel uses a single block per tile: with several blocks per tile
 *       (less than opt_fused_min_blocks = 2048 local tiles, see species.cu)
 *       the block currents are added to the global grid with float atomics,
 *       in a non deterministic order. The grid therefore uses 8192 tiles,
 *       i.e. at least 2048 local tiles for up to 4 ranks, and the test
 *       checks first that 2 species runs are bitwise identical.
 */
int test_species_q_equiv() {
    test_header( __func__ );
    int nconfig = 0;
    unsigned const P = mpi::size();

    // 8192 tiles (64 x 64 x 96 cells), see note above
    fft_config const cfg{ make_uint3( 16, 16, 32 ), make_uint3( 4, 4, 3 ) };
    if ( ! cfg.valid( P ) ) return test_result( __func__, nconfig );

    double max_ediff = 0;
    for( auto const push : { em3ds::species_base::pusher::boris, em3ds::species_base::pusher::euler } ) {
        int const niter = 10;
        auto const r0 = run_equiv< em3ds::species   >( cfg, push, niter );
        auto const rb = run_equiv< em3ds::species   >( cfg, push, niter );
        auto const r1 = run_equiv< em3ds::species_q >( cfg, push, niter );

        int ok[8] = {
            same_bits( r0.E, rb.E ) && same_bits( r0.B, rb.B ) && same_bits( r0.J, rb.J ) && same_bits( r0.rho, rb.rho ) &&
                same_bits( r0.elec, rb.elec ) && same_bits( r0.pos, rb.pos ),
            same_bits( r0.E, r1.E ), same_bits( r0.B, r1.B ), same_bits( r0.J, r1.J ), same_bits( r0.rho, r1.rho ),
            same_bits( r0.elec, r1.elec ), same_bits( r0.pos, r1.pos ),
            r1.all_q_ref && r0.nmove == r1.nmove
        };
        MPI_Allreduce( MPI_IN_PLACE, ok, 8, MPI_INT, MPI_MIN, MPI_COMM_WORLD );
        int const p = static_cast<int>( push );

        // Test design check: the run must be reproducible
        CHECK( ok[0], "pusher %d: species runs are not reproducible, equivalence test is invalid", p );
        CHECK( ok[1], "pusher %d: E differs", p );
        CHECK( ok[2], "pusher %d: B differs", p );
        CHECK( ok[3], "pusher %d: J differs", p );
        CHECK( ok[4], "pusher %d: charge density differs", p );
        CHECK( ok[5], "pusher %d: electron data differs", p );
        CHECK( ok[6], "pusher %d: positron data differs", p );
        CHECK( ok[7], "pusher %d: individual charges or nmove differ", p );

        double const ediff = std::abs( r1.energy - r0.energy ) / std::abs( r0.energy );
        CHECK( r0.energy > 0, "pusher %d: zero energy", p );
        CHECK( ediff < 1e-12, "pusher %d: energy relative difference %g", p, ediff );
        max_ediff = std::max( max_ediff, ediff );

        // Test design check: fields must be non zero
        double emax = 0;
        for( auto const & v : r0.E ) emax = std::max( emax, (double) std::abs( v.x ) + std::abs( v.y ) + std::abs( v.z ) );
        MPI_Allreduce( MPI_IN_PLACE, &emax, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD );
        CHECK( emax > 0, "pusher %d: zero E field", p );
        nconfig++;
    }
    if ( mpi::rank() == 0 ) printf( "  max. energy relative difference %.1e\n", max_ediff );

    return test_result( __func__, nconfig );
}

/**
 * @brief Tests the injection of a species_q with a custom density profile
 *
 * @details Uses test_ramp_profile (linear in x and y in the ramp region,
 *          zero below x0) and a threshold large enough that some candidate
 *          particles in the ramp have 0 < f < threshold. Checks, against a
 *          host model of the injection (same particle positions and
 *          profile function):
 *          - the global number of particles (only f >= threshold injected),
 *            and that no particle has q / q_ref < threshold;
 *          - the individual charge of each particle, q = q_ref f( x );
 *          - the charge deposit (deposit_charge()), which must be n0 f( x )
 *            on nodes inside the region where f is linear (linear
 *            interpolation of a linear function on a symmetric particle
 *            lattice is exact), and the charge deposited by the push / move
 *            / deposit kernel (advance( emf, current, charge ), particles at
 *            rest, zero fields) and by the move / deposit kernel
 *            ( advance( current, charge ) ), which must be the same;
 *          - the time centered energy of a push with E = B = 0, which must
 *            be the sum of the particle energies weighted by q / q_ref.
 */
int test_species_q_inject() {
    test_header( __func__ );
    int nconfig = 0;
    unsigned const P = mpi::size();

    uint3 const tile_dims = make_uint3( 4, 4, 3 );
    uint3 const ntiles    = make_uint3( 6, 3, 4 );
    uint3 const gdims     = ntiles * tile_dims;
    if ( ntiles.z % P != 0 ) return test_result( __func__, nconfig );

    double const dxv[3]   = { 0.5, 0.4, 0.45 };
    float3 const box      = make_float3( dxv[0] * gdims.x, dxv[1] * gdims.y, dxv[2] * gdims.z );
    // Cell size as used by the species / profile (float)
    float const dxf[3]    = { box.x / gdims.x, box.y / gdims.y, box.z / gdims.z };
    double const dt       = 0.1;
    uint3 const ppc       = make_uint3( 2, 2, 1 );
    float const n0        = 1.3f;

    // Ramp from x0 to x1 (inside the 12 unit box), threshold 0.05
    test_ramp_profile const prof{ 2.1f, 8.6f, box.y };
    float const thr = 0.05f;

    mpi::cart3d part( make_uint3( 1, 1, P ) );
    double max_qerr = 0, max_rerr = 0, max_eerr = 0;

    for( int run = 0; run < 3; run++ ) {
        // Charge deposit: run 0 deposit_charge(), run 1 push / move /
        // deposit kernel, run 2 move / deposit kernel
        em3ds::species_q s( "electrons", -1.0, ppc );
        s.set_density( em3ds::density::custom( n0, prof, thr ) );
        s.initialize( box, ntiles, tile_dims, dt, 0, part );
        float const q_ref = s.get_q();
        CHECK( q_ref == -n0 / ( ppc.x * ppc.y * ppc.z ), "invalid reference charge %g", q_ref );

        em3ds::emf emf( ntiles, tile_dims, box, dt, part );
        em3ds::current cur( ntiles, tile_dims, box, dt, part );
        em3ds::charge chg( ntiles, tile_dims, box, dt, part );

        // Host model of the profile at a particle position (same
        // expressions and types as density::detail::custom_mask)
        auto host_f = [&]( int const cell[3], float const pos[3] ) {
            float const x[3] = {
                (float) std::fma( cell[0] + ( pos[0] + 0.5 ), (double) dxf[0], 0.0 ),
                (float) std::fma( cell[1] + ( pos[1] + 0.5 ), (double) dxf[1], 0.0 ),
                (float) std::fma( cell[2] + ( pos[2] + 0.5 ), (double) dxf[2], 0.0 ) };
            return prof( make_float3( x[0], x[1], x[2] ) );
        };

        // Host model: number of candidate particles with f >= threshold
        double const dpc[3] = { 1.0 / ppc.x, 1.0 / ppc.y, 1.0 / ppc.z };
        unsigned const npc[3] = { ppc.x, ppc.y, ppc.z };
        uint64_t host_np = 0;
        double margin = 1;
        for( int k = 0; k < (int) gdims.z; k++ ) for( int j = 0; j < (int) gdims.y; j++ ) for( int i = 0; i < (int) gdims.x; i++ ) {
            int const cell[3] = { i, j, k };
            for( unsigned i2 = 0; i2 < npc[2]; i2++ ) for( unsigned i1 = 0; i1 < npc[1]; i1++ ) for( unsigned i0 = 0; i0 < npc[0]; i0++ ) {
                float const pos[3] = { (float) std::fma( dpc[0], i0 + 0.5, -0.5 ), (float) std::fma( dpc[1], i1 + 0.5, -0.5 ),
                                       (float) std::fma( dpc[2], i2 + 0.5, -0.5 ) };
                float const f = host_f( cell, pos );
                if ( f > 0 ) margin = std::min( margin, (double) std::abs( f - thr ) );
                host_np += ( f >= thr );
            }
        }
        // Test design check: no candidate too close to the threshold
        CHECK( margin > 1e-4, "candidate particle too close to the threshold (%g)", margin );

        auto hp = host_particles( s.get_particles() );
        uint64_t np = hp.size();
        MPI_Allreduce( MPI_IN_PLACE, &np, 1, MPI_UINT64_T, MPI_SUM, MPI_COMM_WORLD );
        CHECK( np == host_np, "number of particles %llu, expected %llu",
            (unsigned long long) np, (unsigned long long) host_np );
        CHECK( host_np > 0 && host_np < (uint64_t) gdims.x * gdims.y * gdims.z * ppc.x * ppc.y * ppc.z,
            "test profile must inject some, but not all, candidate particles" );

        // Individual charges
        double qerr = 0;
        size_t below = 0;
        for( auto const & h : hp ) {
            float const pos[3] = { h.x.x, h.x.y, h.x.z };
            double const f = host_f( h.cell, pos );
            qerr = std::max( qerr, std::abs( h.q / q_ref - f ) );
            below += ( h.q / q_ref < thr );
        }
        MPI_Allreduce( MPI_IN_PLACE, &qerr, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD );
        CHECK( qerr < 1e-6, "individual charge error %g", qerr );
        CHECK( below == 0, "%zu particles below the threshold", below );
        max_qerr = std::max( max_qerr, qerr );

        // Charge deposit vs. n0 f on nodes where f is linear: the 2 x 2 x 2
        // cells around the node must be inside the ramp along x, with all
        // particles above the threshold, and inside the box along y
        {
            grid::tiled3d<float> rho( ntiles, tile_dims, chg.rho -> gc, part );
            rho.zero();
            if ( run == 0 ) {
                s.deposit_charge( rho );
                rho.add_from_gc();
            } else {
                // Particles at rest (zero fields): the move kernels deposit
                // the charge at the (unchanged) particle positions
                cur.zero(); chg.zero();
                if ( run == 1 ) s.advance( emf, cur, chg );
                else            s.advance( cur, chg );
                cur.advance(); chg.advance();
            }
            grid::tiled3d<float> & r = ( run == 0 ) ? rho : *chg.rho;

            double rerr = 0;
            int nchecked = 0;
            visit_inner( r, [&]( float v, int i, int j, int ) {
                if ( i < 1 || i > (int) gdims.x - 1 ) return;
                if ( j < 1 || j > (int) gdims.y - 1 ) return;
                double const X = i * dxv[0], Y = j * dxv[1];
                double const slo = ( X - dxv[0] - prof.x0 ) / ( prof.x1 - prof.x0 );
                double const shi = ( X + dxv[0] - prof.x0 ) / ( prof.x1 - prof.x0 );
                if ( 0.5 * slo < thr + 0.01 || shi >= 1 ) return;
                double const f = ( ( X - prof.x0 ) / ( prof.x1 - prof.x0 ) ) * ( 0.5 + 0.5 * Y / prof.Ly );
                rerr = std::max( rerr, std::abs( v - ( - n0 * f ) ) / n0 );
                nchecked++;
            });
            MPI_Allreduce( MPI_IN_PLACE, &nchecked, 1, MPI_INT, MPI_SUM, MPI_COMM_WORLD );
            MPI_Allreduce( MPI_IN_PLACE, &rerr, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD );
            CHECK( nchecked > 0, "no nodes checked for the charge deposit" );
            char const * const what[] = { "deposit_charge", "push / move / deposit", "move / deposit" };
            CHECK( rerr < 1e-5, "charge deposit error %g (%s)", rerr, what[ run ] );
            max_rerr = std::max( max_rerr, rerr );
        }

        // Energy of a push with E = B = 0, weighted by q / q_ref
        if ( run == 0 ) {
            visit_particles( s.get_particles(), []( host_part & h ) {
                h.u = make_float3( 0.3f + 0.05f * ( h.cell[0] % 4 ), -0.2f * ( h.cell[1] % 3 ), 0.4f );
            } );
            auto const hp0 = host_particles( s.get_particles() );
            cur.zero(); chg.zero();
            s.push_move( * emf.E, * emf.B, * cur.J, * chg.rho );

            double energy = 0;
            for( auto const & h : hp0 ) {
                // Same expressions as dudt_boris() with zero fields
                float const utsq = fmaf( h.u.z, h.u.z, fmaf( h.u.y, h.u.y, h.u.x * h.u.x ) );
                float const gamma = std::sqrt( 1.0f + utsq );
                energy += ( h.q / q_ref ) * (double)( utsq / ( gamma + 1.0f ) );
            }
            double ene[2] = { s.get_energy(), energy };
            MPI_Allreduce( MPI_IN_PLACE, ene, 2, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD );
            double const norm = (double) q_ref * s.m_q * dxf[0] * dxf[1] * dxf[2];
            double const eerr = std::abs( ene[0] / ( norm * ene[1] ) - 1 );
            CHECK( ene[1] > 0, "zero test energy" );
            CHECK( eerr < 1e-5, "energy relative error %g", eerr );
            max_eerr = std::max( max_eerr, eerr );
        }

        nconfig++;
    }

    if ( mpi::rank() == 0 ) printf( "  max. charge error %.1e, max. charge deposit error %.1e, max. energy error %.1e\n",
        max_qerr, max_rerr, max_eerr );

    return test_result( __func__, nconfig );
}

/**
 * @brief Tests the cold plasma oscillation (em3ds::simulation)
 *
 * @details A cold electron plasma (n = 1) gets a small velocity perturbation
 *          u_a = A sin( 2 pi x_a / L_a ) along x (non distributed direction)
 *          or z (distributed direction). The kinetic energy minima must be
 *          spaced by pi / omega_p, with omega_p = 1 (2% tolerance), and the
 *          total energy must be conserved. The energy diagnostic is computed
 *          on every iteration (simulation::advance( true )), so the field
 *          energy is computed before the particle advance, at the same time
 *          as the time centered particle energy. Also checks that the energy
 *          data is only available after advance( true ).
 */
int test_plasma_osc() {
    test_header( __func__ );
    int nconfig = 0;
    unsigned const P = mpi::size();

    for( int axis : { 0, 2 } ) {
        uint3 const tile_dims = make_uint3( 4, 4, 3 );
        fft_config const cfg = ( axis == 0 ) ?
            fft_config{ make_uint3( 8, 2, 4 ), tile_dims } :     // 32 x 8 x 12
            fft_config{ make_uint3( 2, 2, 12 ), tile_dims };     //  8 x 8 x 36
        if ( ! cfg.valid( P ) ) continue;

        uint3 const g = cfg.gdims();
        float3 const dx = make_float3( 0.3f, 0.25f, 0.2f );
        float3 const box = make_float3( dx.x * g.x, dx.y * g.y, dx.z * g.z );
        double const dt = 0.05;
        int const n[3] = { (int) g.x, (int) g.y, (int) g.z };

        em3ds::simulation sim( cfg.ntiles, cfg.tile_dims, box, dt );

        // No neutralizing background is required: a uniform background only
        // changes the k = 0 mode, which the spectral field solve ignores
        em3ds::species elec( "electrons", -1.0f, make_uint3( 1, 1, 2 ) );
        sim.add_species( elec );
        sim.init();

        float const A = 1e-3;
        visit_particles( elec.get_particles(), [&]( host_part & h ) {
            float const v = A * std::sin( 2 * M_PI * h.X( axis ) / n[axis] );
            h.u = make_float3( axis == 0 ? v : 0, 0, axis == 2 ? v : 0 );
        });

        CHECK( ! sim.has_energy(), "plasma oscillation axis %d: energy data available before the first iteration", axis );

        // Kinetic and field energy at time it (energy diagnostic on every
        // iteration)
        int const niter = 110;
        std::vector<double> ke( niter ), fe( niter );
        bool iter_ok = true;
        for( int it = 0; it < niter; it++ ) {
            sim.advance( true );
            iter_ok = iter_ok && ( sim.get_energy_iter() == it );
            std::vector<double> pe; double3 eE, eB;
            sim.get_energy( pe, eE, eB );
            ke[it] = pe[0];
            fe[it] = eE.x + eE.y + eE.z + eB.x + eB.y + eB.z;
        }
        CHECK( iter_ok, "plasma oscillation axis %d: wrong energy data iteration", axis );

        // Energy data is not available after advance( false )
        sim.advance();
        CHECK( ! sim.has_energy() && sim.get_energy_iter() == -1,
            "plasma oscillation axis %d: energy data available after advance( false )", axis );

        // Kinetic energy minima
        std::vector<double> tmin;
        for( int it = 1; it < niter - 1 && tmin.size() < 2; it++ ) {
            if ( ke[it] < ke[it-1] && ke[it] <= ke[it+1] ) {
                double const d = ke[it-1] - 2 * ke[it] + ke[it+1];
                double const sh = ( d > 0 ) ? 0.5 * ( ke[it-1] - ke[it+1] ) / d : 0;
                tmin.push_back( ( it + sh ) * dt );
            }
        }
        double err = 1;
        if ( tmin.size() == 2 ) {
            double const w = M_PI / ( tmin[1] - tmin[0] );
            err = std::abs( w - 1 );
            if ( mpi::root() ) printf( "  axis %d: wp = %.4f (minima at t = %.3f, %.3f)\n", axis, w, tmin[0], tmin[1] );
        }
        CHECK( err < 0.02, "plasma oscillation axis %d: plasma frequency error %g", axis, err );

        // Energy conservation (kinetic and field energy at the same time)
        double emin = 1e300, emax = 0;
        for( int it = 0; it < niter; it++ ) {
            double const e = ke[it] + fe[it];
            emin = std::min( emin, e ); emax = std::max( emax, e );
        }
        if ( mpi::root() ) printf( "  axis %d: total energy variation %.2e\n", axis, ( emax - emin ) / emax );
        CHECK( emax - emin < 0.01 * emax, "plasma oscillation axis %d: total energy varies between %g and %g", axis, emin, emax );

        nconfig++;
    }

    return test_result( __func__, nconfig );
}

/**
 * @brief Tests the Weibel instability growth (em3ds::simulation, small box)
 *
 * @details Counter-streaming electron / positron beams (u_fl = +-0.6 along
 *          z, u_th = 0.1), as in the Weibel benchmark (main.cu), on a small
 *          box with 0.3 cells (the 0.1 cells of the benchmark would put the
 *          longest wavelength of this box close to the thermal cutoff). The
 *          magnetic field energy must grow by more than a factor of 30
 *          between t = 1 and t = 8 (~100 on the emulator, the em3d code
 *          reaches the same level at t = 8), and the total energy must be
 *          conserved within 0.1%.
 */
int test_weibel() {
    test_header( __func__ );
    int nconfig = 0;
    unsigned const P = mpi::size();

    fft_config const cfg = { make_uint3( 3, 3, 8 ), make_uint3( 4, 4, 3 ) };    // 12 x 12 x 24
    if ( cfg.valid( P ) ) {
        uint3 const g = cfg.gdims();
        float3 const box = make_float3( 0.3f * g.x, 0.3f * g.y, 0.3f * g.z );
        double const dt = 0.05;

        em3ds::simulation sim( cfg.ntiles, cfg.tile_dims, box, dt );

        uint3 const ppc = make_uint3( 2, 2, 2 );
        em3ds::species electrons( "electrons", -1.0f, ppc );
        electrons.set_udist( em3ds::udist::thermal_corr( make_float3( 0.1, 0.1, 0.1 ), make_float3( 0, 0, 0.6 ) ) );
        electrons.push_type = em3ds::species::pusher::euler;
        sim.add_species( electrons );

        em3ds::species positrons( "positrons", +1.0f, ppc );
        positrons.set_udist( em3ds::udist::thermal_corr( make_float3( 0.1, 0.1, 0.1 ), make_float3( 0, 0, -0.6 ) ) );
        positrons.push_type = em3ds::species::pusher::euler;
        sim.add_species( positrons );
        sim.init();

        auto energy = [&]( double & eB, double & etot ) {
            std::vector<double> pe; double3 E, B;
            sim.get_energy( pe, E, B );
            eB = B.x + B.y + B.z;
            etot = pe[0] + pe[1] + E.x + E.y + E.z + eB;
        };

        double eB1 = 0, et1 = 0, eB8 = 0, et8 = 0;
        int const n1 = 1.0 / dt, n8 = 8.0 / dt;
        while( sim.get_iter() < (unsigned) n8 ) {
            // Energy diagnostic on the iterations ending at n1 and n8
            unsigned const next = sim.get_iter() + 1;
            sim.advance( next == (unsigned) n1 || next == (unsigned) n8 );
            if ( sim.get_iter() == (unsigned) n1 ) energy( eB1, et1 );
        }
        energy( eB8, et8 );

        if ( mpi::root() ) printf( "  B energy %g (t = 1) -> %g (t = 8), total energy %g -> %g\n", eB1, eB8, et1, et8 );
        CHECK( eB8 > 30 * eB1, "weibel: B field energy grew from %g to %g only", eB1, eB8 );

        // All particles must be in their tiles (tracking of particles leaving
        // their tiles in the advance kernel, see part3d::tile_exit)
        for( auto const * name : { "electrons", "positrons" } ) {
            int nbad = 0;
            auto const * sp = dynamic_cast< em3ds::species * >( sim.get_species( name ) );
            CHECK( sp != nullptr, "weibel: %s not found", name );
            if ( sp ) tile_particles( sp -> get_particles(), nbad );
            CHECK( nbad == 0, "weibel: %d %s outside their tile", nbad, name );
        }
        CHECK( std::abs( et8 - et1 ) < 1e-3 * et1, "weibel: total energy %g -> %g", et1, et8 );

        nconfig++;
    }

    return test_result( __func__, nconfig );
}

/*******************************************************************************
 * Diagnostics tests (step 5)
 ******************************************************************************/

/**
 * @brief Tests grid::fft::kspace_rotate()
 *
 * @details Local k-space data holds its global (FFT order) index. After the
 *          rotation, the value at global (kx, ky', kz') must be the one from
 *          ky = (ky' + ceil(ny/2)) % ny, kz = (kz' + ceil(nz/2)) % nz, i.e. the
 *          ky and kz modes must be monotonic, from -floor(n/2) to
 *          floor((n-1)/2). Uses all FFT test configurations (including
 *          uneven ky splits), and a vector grid component.
 */
int test_kspace_rotate() {
    test_header( __func__ );
    int nconfig = 0;
    unsigned const P = mpi::size();

    for( auto const & cfg : fft_configs ) {
        if ( ! cfg.valid( P ) ) continue;
        mpi::cart3d part( make_uint3( 1, 1, P ) );
        bounds_3d<unsigned int> gc;
        gc.x = {1,2}; gc.y = {1,2}; gc.z = {1,2};
        grid::tiled3d<float> real( cfg.ntiles, cfg.tile_dims, gc, part );
        grid::fft::r2c_plan3d fwd( real );
        auto fv = fwd.kspace_grid3();

        uint3 const kd = fv.get_local_dims(), ks = fv.get_local_start(), gk = fv.get_global_dims();
        size_t const size = fv.buffer_size();

        // Global index, stored in the y component of the vector grid
        std::vector<complex_t> h( size );
        for( unsigned k = 0; k < kd.z; k++ ) for( unsigned j = 0; j < kd.y; j++ ) for( unsigned i = 0; i < kd.x; i++ )
            h[ ( (size_t) k * kd.y + j ) * kd.x + i ] = complex_t( ks.x + i + 1000.0f * ( ks.y + j ), ks.z + k );
        gpu::host::memcpy_todevice( fv.y(), h.data(), size );

        auto const r = grid::fft::kspace_rotate(
            to_host( grid::fft::kspace_component( fv, fcomp::y ), size ).data(),
            kd, ks, gk, fv.get_part().get_comm() );

        int const yroll = ( gk.y + 1 ) / 2, zroll = ( gk.z + 1 ) / 2;
        int bad = 0;
        for( unsigned k = 0; k < kd.z; k++ ) for( unsigned j = 0; j < kd.y; j++ ) for( unsigned i = 0; i < kd.x; i++ ) {
            int const jo = ks.y + j, ko = ks.z + k;
            int const ji = ( jo + yroll ) % gk.y, ki = ( ko + zroll ) % gk.z;
            complex_t const v = r[ ( (size_t) k * kd.y + j ) * kd.x + i ];
            if ( v.real() != ks.x + i + 1000.0f * ji || v.imag() != ki ) {
                if ( bad++ < 3 ) printf( "[%d] rotated (%u,%d,%d) = (%g,%g), expected (%g,%d)\n", mpi::rank(),
                    i, jo, ko, v.real(), v.imag(), ks.x + i + 1000.0f * ji, ki );
            }
            // The rotated modes must be monotonic: mode = index - floor(n/2)
            int const my = ( 2 * ji < (int) gk.y ) ? ji : ji - (int) gk.y;
            int const mz = ( 2 * ki < (int) gk.z ) ? ki : ki - (int) gk.z;
            if ( my != jo - (int) gk.y / 2 || mz != ko - (int) gk.z / 2 ) bad++;
        }
        CHECK( bad == 0, "kspace_rotate: %d wrong values, dims %u,%u,%u", bad, gk.x, gk.y, gk.z );

        nconfig++;
    }

    return test_result( __func__, nconfig );
}

/**
 * @brief Calls f( dims ) for all 3D partitions of the MPI world size
 */
template< class F >
void for_all_partitions( F f ) {
    int const size = mpi::size();
    for( int dx = 1; dx <= size; dx++ ) for( int dy = 1; dy <= size; dy++ ) {
        if ( size % ( dx * dy ) ) continue;
        f( make_uint3( dx, dy, size / ( dx * dy ) ) );
    }
}

/**
 * @brief 64 bit hash (splitmix64 finalizer)
 */
uint64_t hash64( uint64_t x ) {
    x += 0x9e3779b97f4a7c15ULL;
    x = ( x ^ ( x >> 30 ) ) * 0xbf58476d1ce4e5b9ULL;
    x = ( x ^ ( x >> 27 ) ) * 0x94d049bb133111ebULL;
    return x ^ ( x >> 31 );
}

/**
 * @brief Order dependent hash of a particle (tile, index, cell, x, u)
 */
uint64_t part_hash( host_part const & h ) {
    auto bits = []( float f ) { uint32_t b; std::memcpy( &b, &f, 4 ); return (uint64_t) b; };
    uint64_t s = hash64( ( (uint64_t) h.gtile << 32 ) | (uint32_t) h.idx );
    for( int a = 0; a < 3; a++ ) s = hash64( s ^ (uint64_t)(uint32_t) h.cell[a] );
    s = hash64( s ^ bits( h.x.x ) ); s = hash64( s ^ bits( h.x.y ) ); s = hash64( s ^ bits( h.x.z ) );
    s = hash64( s ^ bits( h.u.x ) ); s = hash64( s ^ bits( h.u.y ) ); s = hash64( s ^ bits( h.u.z ) );
    return s;
}

/**
 * @brief Global (all ranks) hash of the particle data, independent of the
 *        parallel partition
 */
uint64_t global_part_hash( std::vector<host_part> const & hp, MPI_Comm comm ) {
    uint64_t s = 0;
    for( auto const & h : hp ) s += part_hash( h );
    MPI_Allreduce( MPI_IN_PLACE, &s, 1, MPI_UINT64_T, MPI_SUM, comm );
    return s;
}

/**
 * @brief Test parameters function for udist::relmax_custom, T in [0.01,1] and
 *        |beta| <= 0.9, both changing along all directions
 */
struct test_relmax_profile {
    __host__ __device__ em3ds::udist::relmax_param operator()( double3 const x ) const {
        double const s = 0.5 + 0.5 * sin( 0.7 * x.x + 1.1 * x.y - 0.9 * x.z );
        return { 0.01 + 0.99 * s * s, 0.9 * cos( 1.3 * x.x - 0.8 * x.y + 0.6 * x.z ) };
    }
};

/// @brief Constant parameters function for udist::relmax_custom
struct test_relmax_const {
    double T, beta;
    __host__ __device__ em3ds::udist::relmax_param operator()( double3 const ) const { return { T, beta }; }
};

/**
 * @brief Exact marginal distributions of a boosted relativistic Maxwellian, by
 *        numerical integration over the rest frame energy (see em3d/udist/relmax.ipynb)
 */
class relmax_exact {
    double beta, gamma_b;
    std::vector<double> w, u, g;

    /// @brief Inverts a cumulative distribution
    template< class F >
    static double invert( F cdf, double const p, double lo, double hi ) {
        for( int i = 0; i < 40; i++ ) {
            double const m = 0.5 * ( lo + hi );
            ( cdf( m ) < p ? lo : hi ) = m;
        }
        return 0.5 * ( lo + hi );
    }

    public:

    relmax_exact( double const T, double const beta, int const n = 8000 ) :
        beta( beta ), gamma_b( 1 / std::sqrt( ( 1 - beta ) * ( 1 + beta ) ) ), w( n ), u( n ), g( n )
    {
        double sum = 0;
        for( int i = 0; i < n; i++ ) {
            double const y = ( i + 0.5 ) / n * 8;
            double const t = T * y * y;
            w[i] = y * y * ( 1 + t ) * std::sqrt( 2 + t ) * std::exp( - y * y );
            u[i] = std::sqrt( t * ( 2 + t ) );
            g[i] = 1 + t;
            sum += w[i];
        }
        for( auto & v : w ) v /= sum;
    }

    /// @brief P( u_par < U )
    double cdf_par( double const U ) const {
        double s = 0;
        for( size_t i = 0; i < w.size(); i++ ) {
            double const mu = std::clamp( ( U / gamma_b - beta * g[i] ) / u[i], -1.0, 1.0 );
            s += w[i] * ( ( 1 + mu ) / 2 + beta * u[i] / g[i] * ( mu * mu - 1 ) / 4 );
        }
        return s;
    }

    /// @brief P( u_perp < U )
    double cdf_perp( double const U ) const {
        double s = 0;
        for( size_t i = 0; i < w.size(); i++ ) {
            double const r = std::min( U / u[i], 1.0 );
            s += w[i] * r * r / ( 1 + std::sqrt( 1 - r * r ) );
        }
        return s;
    }

    /// @brief Edges of nbin bins with equal probability (inner edges only)
    std::vector<double> edges_par( int const nbin ) const {
        double const umax = gamma_b * ( u.back() + g.back() );
        std::vector<double> e;
        for( int i = 1; i < nbin; i++ )
            e.push_back( invert( [&]( double const v ) { return cdf_par( v ); }, double( i ) / nbin, -umax, umax ) );
        return e;
    }

    std::vector<double> edges_perp( int const nbin ) const {
        std::vector<double> e;
        for( int i = 1; i < nbin; i++ )
            e.push_back( invert( [&]( double const v ) { return cdf_perp( v ); }, double( i ) / nbin, 0, u.back() ) );
        return e;
    }
};

/**
 * @brief Chi^2 test for bins with equal probability, returns the deviation as
 *        an equivalent number of sigma (Wilson-Hilferty)
 */
double equal_bins_sigma( std::vector<double> const & h ) {
    double n = 0, c2 = 0;
    for( auto const v : h ) n += v;
    double const e = n / h.size();
    for( auto const v : h ) c2 += ( v - e ) * ( v - e ) / e;
    double const ndf = h.size() - 1;
    double const s2 = 2 / ( 9 * ndf );
    return ( std::cbrt( c2 / ndf ) - 1 + s2 ) / std::sqrt( s2 );
}

/**
 * @brief Injects a uniform density (all cells)
 */
template< class P >
void inject_uniform( P & part, uint3 const ppc, float3 const dx ) {
    uint3 const ln = part.get_local_ntiles();
    int const nlt  = ln.x * ln.y * ln.z;
    float3 const ref = make_float3( 0, 0, 0 );
    em3ds::density::uniform den( 1.0 );
    int * d_np = gpu::device::malloc<int>( nlt );
    den.np_inject( part, ppc, dx, ref, part.local_range(), d_np );
    int const total = gpu::device::exscan_reduce_add( part.get_tile_offset(), d_np, nlt );
    part.grow_buffer( total );
    if constexpr ( em3ds::has_charge< decltype( part.view() ) > ) den.inject( part, ppc, dx, ref, part.local_range(), 1.0f );
    else den.inject( part, ppc, dx, ref, part.local_range() );
    gpu::device::free( d_np );
}

/**
 * @brief Compares the particle momenta with a relmax_custom distribution using
 *        test_relmax_profile, evaluated on the host
 *
 * @note  A different host / device rounding may change the outcome of a
 *        rejection step, giving an unrelated momentum. This has a probability
 *        of ~1e-7 per particle.
 *
 *        Errors are relative to the rest frame energy gamma', since a particle
 *        moving opposite to the boost can have a much smaller momentum in the
 *        lab frame. The error in u_perp is large for particles moving along
 *        the boost direction ( u_perp = u' sqrt( 1 - mu^2 ) ), so the error in
 *        u_perp^2 is used instead.
 *
 * @param nbad      (out) Number of particles with an error above 5e-6
 * @return          Maximum error of the other particles
 */
double relmax_profile_error( std::vector<host_part> const & hp, float3 const dx, float3 const ref,
    coord::cart3d const dir, unsigned int const seed, uint64_t & nbad )
{
    test_relmax_profile const f;
    double max_err = 0;
    nbad = 0;
    for( auto const & h : hp ) {
        double3 const x = make_double3( ref.x + h.X(0) * dx.x, ref.y + h.X(1) * dx.y, ref.z + h.X(2) * dx.z );
        auto const p = f( x );
        // Expected momentum ( par, perp1, perp2 )
        float3 const r = em3ds::udist::detail::relmax_rand( p, h.idx, h.gtile, make_uint2( 12345 + seed, 67890 ) );
        int const d = static_cast<int>( dir );
        float const u[3] = { h.u.x, h.u.y, h.u.z };
        double const perp   = std::hypot( (double) r.y, (double) r.z );
        double const gamma  = std::sqrt( 1 + (double) r.x * r.x + perp * perp );
        double const gamma_b = 1 / std::sqrt( ( 1 - p.beta ) * ( 1 + p.beta ) );
        double const gamma_r = gamma_b * ( gamma - p.beta * r.x );
        double const e0 = std::abs( u[d] - r.x );
        double const e1 = std::max( std::abs( u[ ( d + 1 ) % 3 ] - r.y ), std::abs( u[ ( d + 2 ) % 3 ] - r.z ) );
        double const err = std::max( e0 / ( gamma_b * gamma_r ), e1 * std::max( e1, perp ) / ( gamma_r * gamma_r ) );
        if ( err < 5e-6 ) max_err = std::max( max_err, err );
        else nbad++;
    }
    return max_err;
}

/**
 * @brief Tests the boosted relativistic Maxwellian distributions
 *
 * @details Checks:
 *          - individual momenta and the average energy in a tile, against
 *            values generated by the python version of the algorithm in
 *            em3d/udist/relmax.ipynb;
 *          - the u_par and u_perp distributions against the exact values, the
 *            azimuthal angle, the average velocity (must be beta) and the
 *            temperature, T = gamma_b < u_perp^2 / 2 gamma >;
 *          - relmax_custom: identical to relmax for constant parameters, and
 *            with parameters changing along all directions, against the
 *            sampler evaluated on the host at the position of each particle,
 *            including when called by species::initialize();
 *          - cold beams with gamma_b = 1000 (double precision beta);
 *          - that the momenta do not depend on the partition or on the
 *            particle type (part3d / part3d_q).
 */
int test_relmax() {
    test_header( __func__ );
    int nconfig = 0;

    // Different sizes along all directions. The values from the notebook
    // require 6144 particles per tile.
    uint3 const tile_dims = make_uint3( 8, 16, 4 );
    uint3 const ntiles    = make_uint3( 5, 4, 6 );
    uint3 const gdims     = ntiles * tile_dims;
    uint3 const ppc       = make_uint3( 3, 2, 2 );
    float3 const dx       = make_float3( 0.5, 0.4, 0.3 );
    float3 const ref      = make_float3( 100.25, -3.5, 7.125 );
    unsigned int const seed = 7;

    using coord::cart3d;
    struct conf { double T, beta; cart3d dir; };
    conf const configs[] = {
        { 0.01, 0.5, cart3d::x }, { 0.3, -0.9, cart3d::y }, { 2, 0.99, cart3d::z },
        { 1e-4, 0, cart3d::x }, { 100, 0.2, cart3d::y }
    };
    int const nconf = std::size( configs );

    // Values from em3d/udist/relmax.ipynb (seed = 7). The second particle in each group
    // of 3 requires more than 1 attempt.
    struct ref_value { double T, beta; int dir, tile, idx; float u[3]; };
    ref_value const refs[] = {
        { 0.01, 0.5, 0, 0, 5, { 0.46098718f, 0.019812973f, -0.06657394f } },
        { 0.01, 0.5, 0, 0, 108, { 0.48808968f, -0.16497865f, -0.010396024f } },
        { 0.01, 0.5, 0, 0, 6143, { 0.50865048f, 0.045414615f, 0.020304155f } },
        { 0.01, 0.5, 0, 37, 5, { 0.71658146f, 0.010323545f, -0.013203498f } },
        { 0.01, 0.5, 0, 37, 121, { 0.664105f, 0.066898152f, -0.038852509f } },
        { 0.01, 0.5, 0, 37, 6143, { 0.52284914f, 0.12633255f, -0.18562783f } },
        { 0.01, 0.5, 0, 63, 5, { 0.72722208f, 0.033272125f, -0.063181274f } },
        { 0.01, 0.5, 0, 63, 173, { 0.58272105f, 0.10500587f, 0.050154805f } },
        { 0.01, 0.5, 0, 63, 6143, { 0.53842592f, 0.016332135f, -0.038655326f } },
        { 0.3, -0.9, 1, 0, 5, { -0.31006482f, -4.0434623f, 0.092277944f } },
        { 0.3, -0.9, 1, 0, 172, { -0.83463871f, -7.6359291f, -2.4716637f } },
        { 0.3, -0.9, 1, 0, 6143, { 0.098385483f, -3.1033623f, 0.22006032f } },
        { 0.3, -0.9, 1, 37, 5, { -0.11013667f, -0.97051191f, 0.086113609f } },
        { 0.3, -0.9, 1, 37, 121, { -0.57445365f, -2.2376966f, 0.98912239f } },
        { 0.3, -0.9, 1, 37, 6143, { -0.85919887f, -4.9003916f, 0.58474416f } },
        { 0.3, -0.9, 1, 63, 5, { -0.51871198f, -1.3105129f, 0.27316085f } },
        { 0.3, -0.9, 1, 63, 173, { 0.37628409f, -3.4153533f, 0.78780168f } },
        { 0.3, -0.9, 1, 63, 6143, { -0.44790897f, -3.8672585f, 0.18924454f } },
        { 2, 0.99, 2, 0, 5, { 1.6027067f, -5.3852844f, 24.473797f } },
        { 2, 0.99, 2, 0, 108, { -6.543725f, -0.41234863f, 46.18261f } },
        { 2, 0.99, 2, 0, 6143, { 0.86680615f, 0.38753527f, 6.4472895f } },
        { 2, 0.99, 2, 37, 5, { 0.21076758f, -0.26956531f, 47.039108f } },
        { 2, 0.99, 2, 37, 121, { 2.3480856f, -1.3637002f, 62.403137f } },
        { 2, 0.99, 2, 37, 6143, { 4.5511117f, -6.6872158f, 67.567451f } },
        { 2, 0.99, 2, 63, 5, { 1.0637946f, -2.0200665f, 83.494606f } },
        { 2, 0.99, 2, 63, 144, { 3.8154886f, 0.8358044f, 34.158615f } },
        { 2, 0.99, 2, 63, 6143, { 0.98300457f, -2.326601f, 15.758505f } },
    };

    // Average gamma of all particles in tile 37 for the first 3 configurations,
    // also from em3d/udist/relmax.ipynb. This is sensitive to small errors in the energy
    // distribution that are not visible in the statistical tests.
    double const ref_gamma[] = { 1.1755437, 4.16957293, 58.6809808 };
    int const ref_tile = 37, ref_np = 6144;

    double max_ref = 0, max_chi = 0, max_mom = 0, max_prof = 0, max_cold = 0;
    std::vector<uint64_t> ref_hash;

    for_all_partitions( [&]( uint3 const dims ) {
        if ( ntiles.x < dims.x || ntiles.y < dims.y || ntiles.z < dims.z ) return;
        mpi::cart3d parallel( dims, make_int3( 1, 1, 1 ) );
        bool const first = ref_hash.empty();

        part3d::particles part( ntiles, tile_dims, 1, parallel );
        part3d_q::particles part_q( ntiles, tile_dims, 1, parallel );
        inject_uniform( part, ppc, dx );
        inject_uniform( part_q, ppc, dx );

        std::vector<uint64_t> hash;

        for( int ic = 0; ic < nconf; ic++ ) {
            auto const & c = configs[ic];
            int const d = static_cast<int>( c.dir );

            // Use a clone, as species::set_udist()
            em3ds::udist::relmax( c.T, c.beta, c.dir ).clone() -> set( part, dx, ref, seed );
            auto const hp = host_particles( part );
            hash.push_back( global_part_hash( hp, parallel.get_comm() ) );

            // Same values for part3d_q and for relmax_custom
            em3ds::udist::relmax( c.T, c.beta, c.dir ).set( part_q, dx, ref, seed );
            CHECK( global_part_hash( host_particles( part_q ), parallel.get_comm() ) == hash.back(),
                "relmax: part3d_q momenta differ (config %d)", ic );
            em3ds::udist::relmax_custom( test_relmax_const{ c.T, c.beta }, c.dir ).clone() -> set( part, dx, ref, seed );
            CHECK( global_part_hash( host_particles( part ), parallel.get_comm() ) == hash.back(),
                "relmax_custom: momenta differ from relmax for constant parameters (config %d)", ic );
            em3ds::udist::relmax_custom( test_relmax_const{ c.T, c.beta }, c.dir ).set( part_q, dx, ref, seed );
            CHECK( global_part_hash( host_particles( part_q ), parallel.get_comm() ) == hash.back(),
                "relmax_custom: part3d_q momenta differ from relmax for constant parameters (config %d)", ic );

            // Values from the notebook
            std::map< std::pair<int,int>, float3 > values;
            for( auto const & h : hp ) values[ { h.gtile, h.idx } ] = h.u;
            int found = 0, expected = 0;
            for( auto const & r : refs ) {
                if ( r.T != c.T || r.beta != c.beta || r.dir != d ) continue;
                expected++;
                auto const v = values.find( { r.tile, r.idx } );
                if ( v == values.end() ) continue;
                found++;
                double const g = std::sqrt( 1 + (double) r.u[0] * r.u[0] + (double) r.u[1] * r.u[1] + (double) r.u[2] * r.u[2] );
                double const err = std::max( { std::abs( v -> second.x - r.u[0] ), std::abs( v -> second.y - r.u[1] ),
                    std::abs( v -> second.z - r.u[2] ) } ) / g;
                CHECK( err < 2e-6, "relmax: T %g, beta %g, tile %d, particle %d: relative difference %g from the notebook",
                    c.T, c.beta, r.tile, r.idx, err );
                max_ref = std::max( max_ref, err );
            }
            MPI_Allreduce( MPI_IN_PLACE, &found, 1, MPI_INT, MPI_SUM, parallel.get_comm() );
            CHECK( found == expected && ( ic > 2 || expected == 9 ), "relmax: %d of %d reference particles found", found, expected );

            if ( ic < (int) std::size( ref_gamma ) ) {
                double sum[2] = { 0, 0 };
                for( auto const & h : hp ) if ( h.gtile == ref_tile ) {
                    sum[0] += std::sqrt( 1 + (double) h.u.x * h.u.x + (double) h.u.y * h.u.y + (double) h.u.z * h.u.z );
                    sum[1] += 1;
                }
                MPI_Allreduce( MPI_IN_PLACE, sum, 2, MPI_DOUBLE, MPI_SUM, parallel.get_comm() );
                double const err = std::abs( sum[0] / sum[1] / ref_gamma[ic] - 1 );
                CHECK( sum[1] == ref_np && err < 1e-6, "relmax: T %g, beta %g: average gamma relative difference %g from the notebook (%g particles)",
                    c.T, c.beta, err, sum[1] );
                max_ref = std::max( max_ref, err );
            }

            // Distribution (does not depend on the partition, checked below)
            if ( first ) {
                int const nbin = 50, nphi = 16;
                relmax_exact const exact( c.T, c.beta );
                auto const e0 = exact.edges_par( nbin ), e1 = exact.edges_perp( nbin );
                std::vector<double> h0( nbin, 0 ), h1( nbin, 0 ), h2( nphi, 0 ), m( 5, 0 );
                double const gamma_b = 1 / std::sqrt( ( 1 - c.beta ) * ( 1 + c.beta ) );
                for( auto const & h : hp ) {
                    double const u[3] = { h.u.x, h.u.y, h.u.z };
                    double const par = u[d], p1 = u[ ( d + 1 ) % 3 ], p2 = u[ ( d + 2 ) % 3 ];
                    double const perp = std::hypot( p1, p2 );
                    h0[ std::upper_bound( e0.begin(), e0.end(), par ) - e0.begin() ]++;
                    h1[ std::upper_bound( e1.begin(), e1.end(), perp ) - e1.begin() ]++;
                    h2[ std::min( nphi - 1, (int)( ( std::atan2( p2, p1 ) / M_PI + 1 ) * nphi / 2 ) ) ]++;
                    double const g = std::sqrt( 1 + par * par + perp * perp );
                    double const v = par / g, t = gamma_b * perp * perp / ( 2 * g );
                    m[0] += 1; m[1] += v; m[2] += v * v; m[3] += t; m[4] += t * t;
                }
                for( auto * v : { &h0, &h1, &h2, &m } )
                    MPI_Allreduce( MPI_IN_PLACE, v -> data(), v -> size(), MPI_DOUBLE, MPI_SUM, parallel.get_comm() );
                CHECK( m[0] == (double) gdims.x * gdims.y * gdims.z * ppc.x * ppc.y * ppc.z, "invalid number of particles" );

                double const chi[3] = { equal_bins_sigma( h0 ), equal_bins_sigma( h1 ), equal_bins_sigma( h2 ) };
                double const v = m[1] / m[0], t = m[3] / m[0];
                double const sv = ( v - c.beta ) / std::sqrt( ( m[2] / m[0] - v * v ) / m[0] );
                double const st = ( t - c.T ) / std::sqrt( ( m[4] / m[0] - t * t ) / m[0] );
                CHECK( std::abs( chi[0] ) < 4.5, "relmax: T %g, beta %g: u_par distribution deviation %g sigma", c.T, c.beta, chi[0] );
                CHECK( std::abs( chi[1] ) < 4.5, "relmax: T %g, beta %g: u_perp distribution deviation %g sigma", c.T, c.beta, chi[1] );
                CHECK( std::abs( chi[2] ) < 4.5, "relmax: T %g, beta %g: azimuthal angle deviation %g sigma", c.T, c.beta, chi[2] );
                CHECK( std::abs( sv ) < 4.5, "relmax: T %g, beta %g: average velocity %g (%g sigma)", c.T, c.beta, v, sv );
                CHECK( std::abs( st ) < 4.5, "relmax: T %g, beta %g: temperature %g (%g sigma)", c.T, c.beta, t, st );
                for( auto const x : chi ) max_chi = std::max( max_chi, std::abs( x ) );
                max_mom = std::max( { max_mom, std::abs( sv ), std::abs( st ) } );
            }
        }

        // A different seed must change the momenta
        em3ds::udist::relmax( configs[0].T, configs[0].beta, configs[0].dir ).set( part, dx, ref, seed + 1 );
        CHECK( global_part_hash( host_particles( part ), parallel.get_comm() ) != hash[0], "relmax: momenta do not depend on the seed" );

        // Spatially resolved parameters
        auto check_profile = [&]( char const * msg, std::vector<host_part> const & hp, float3 const dx, float3 const ref,
            cart3d const dir, unsigned int const seed )
        {
            uint64_t nbad, np = hp.size();
            double const err = relmax_profile_error( hp, dx, ref, dir, seed, nbad );
            MPI_Allreduce( MPI_IN_PLACE, &nbad, 1, MPI_UINT64_T, MPI_SUM, parallel.get_comm() );
            MPI_Allreduce( MPI_IN_PLACE, &np, 1, MPI_UINT64_T, MPI_SUM, parallel.get_comm() );
            CHECK( np > 0 && nbad <= 2, "relmax_custom, %s: %llu of %llu particles have wrong momenta", msg,
                (unsigned long long) nbad, (unsigned long long) np );
            max_prof = std::max( max_prof, err );
            hash.push_back( global_part_hash( hp, parallel.get_comm() ) );
        };
        for( auto const dir : coord::cart3d_all ) {
            em3ds::udist::relmax_custom( test_relmax_profile{}, dir ).set( part, dx, ref, seed );
            check_profile( "part3d", host_particles( part ), dx, ref, dir, seed );
        }
        em3ds::udist::relmax_custom( test_relmax_profile{} ).set( part_q, dx, ref, seed );
        check_profile( "part3d_q", host_particles( part_q ), dx, ref, cart3d::x, seed );

        // species::initialize()
        {
            int const id = 3;
            float3 const box = make_float3( dx.x * gdims.x, dx.y * gdims.y, dx.z * gdims.z );
            float3 const dxs = make_float3( box.x / gdims.x, box.y / gdims.y, box.z / gdims.z );
            em3ds::species s( "electrons", -1.0, ppc );
            s.set_udist( em3ds::udist::relmax_custom( test_relmax_profile{}, cart3d::y ) );
            s.initialize( box, ntiles, tile_dims, 0.1, id, parallel );
            check_profile( "species", host_particles( s.get_particles() ), dxs, make_float3( 0, 0, 0 ), cart3d::y, id );
        }

        // Cold beams, gamma_b = 1000. With a float beta this would be 1024
        {
            double const gamma_b = 1000;
            double const beta = std::sqrt( ( gamma_b - 1 ) * ( gamma_b + 1 ) ) / gamma_b;
            double const u0 = std::sqrt( ( gamma_b - 1 ) * ( gamma_b + 1 ) );
            for( int i = 0; i < 2; i++ ) {
                if ( i == 0 ) em3ds::udist::relmax( 0, -beta, cart3d::z ).set( part, dx, ref, seed );
                else em3ds::udist::relmax_custom( test_relmax_const{ 0, -beta }, cart3d::z ).set( part, dx, ref, seed );
                double err = 0;
                for( auto const & h : host_particles( part ) )
                    err = std::max( { err, std::abs( h.u.z / u0 + 1 ), (double) std::abs( h.u.x ), (double) std::abs( h.u.y ) } );
                CHECK( err < 1e-6, "%s: cold beam relative error %g", i ? "relmax_custom" : "relmax", err );
                max_cold = std::max( max_cold, err );
            }
        }

        // Partition independence
        if ( first ) ref_hash = hash;
        for( size_t i = 0; i < hash.size(); i++ )
            CHECK( hash[i] == ref_hash[i], "relmax: momenta depend on the partition (%u,%u,%u), case %zu", dims.x, dims.y, dims.z, i );

        nconfig++;
    });

    if ( mpi::rank() == 0 ) {
        printf( "  notebook values: %.1e, distributions: %.2f sigma, velocity / temperature: %.2f sigma\n", max_ref, max_chi, max_mom );
        printf( "  spatial profile: %.1e, cold beams: %.1e, hash %016llx\n", max_prof, max_cold, (unsigned long long) ref_hash.front() );
    }

    return test_result( __func__, nconfig );
}

/**
 * @brief Species used by the diagnostic tests
 *
 * @details Thermal plasma (with a fluid velocity) in a 16 x 8 x 12 cell box
 *          (4 x 4 x 3 tiles, anisotropic cells), advanced with zero fields
 *          for `niter` iterations, so that the particles are spread across
 *          tiles / ranks. species_q uses a non uniform density profile
 *          (test_lin_profile), so the particles have different charges.
 *
 * @tparam S    Species type (species or species_q)
 */
template< class S = em3ds::species >
struct diag_setup {
    static constexpr bool has_q = std::is_same_v< S, em3ds::species_q >;
    fft_config const cfg   = { make_uint3( 4, 2, 4 ), make_uint3( 4, 4, 3 ) };
    uint3  const gdims     = cfg.gdims();
    float3 const dx        = make_float3( 0.5, 0.4, 0.45 );
    float3 const box       = make_float3( dx.x * gdims.x, dx.y * gdims.y, dx.z * gdims.z );
    double const dt        = 0.24;

    mpi::cart3d parallel;
    em3ds::emf emf;
    em3ds::current cur;
    em3ds::charge chg;
    S s;

    diag_setup( int const niter ) :
        parallel( make_uint3( 1, 1, mpi::size() ) ),
        emf( cfg.ntiles, cfg.tile_dims, box, dt, parallel ),
        cur( cfg.ntiles, cfg.tile_dims, box, dt, parallel ),
        chg( cfg.ntiles, cfg.tile_dims, box, dt, parallel ),
        s( has_q ? "electrons_q" : "electrons", -1.0f, make_uint3( 2, 1, 2 ) )
    {
        if constexpr ( has_q ) s.set_density( em3ds::density::custom( 1.0f, test_lin_profile{ box.x, box.y } ) );
        s.set_udist( em3ds::udist::thermal( make_float3( 0.1, 0.2, 0.15 ), make_float3( -0.05, 0.1, 0.02 ) ) );
        s.initialize( box, cfg.ntiles, cfg.tile_dims, dt, 0, parallel );
        for( int i = 0; i < niter; i++ ) {
            cur.zero(); chg.zero();
            s.advance( emf, cur, chg );
        }
    }

    /// @brief Checks if the setup can be used with P processes
    static bool valid( unsigned const P ) {
        return fft_config{ make_uint3( 4, 2, 4 ), make_uint3( 4, 4, 3 ) }.valid( P );
    }
};

/**
 * @brief Tests species::gather()
 *
 * @details For all quantities (positions scaled as in species::save(), i.e.
 *          by the cell size) the gathered value of every particle (at its
 *          particle buffer position) must match the particle data. The
 *          charge must be the individual particle charge for species_q
 *          (non uniform profile), and the reference charge for species.
 *          Also checks that the particle buffer is compact (required by
 *          save()).
 */
template< class S >
void test_gather_species( int & nconfig ) {
    if ( ! diag_setup<S>::valid( mpi::size() ) ) return;
    diag_setup<S> d( 10 );

    auto & p = d.s.get_particles();
    auto v = p.view();
    uint3 const nt = p.get_local_ntiles();
    uint3 const ts = p.get_local_tile_start();
    uint3 const td = p.get_tile_dims();
    int const nlt  = nt.x * nt.y * nt.z;
    std::vector<int> np( nlt ), off( nlt );
    gpu::device::memcpy_tohost( np.data(), v.tile_np, nlt );
    gpu::device::memcpy_tohost( off.data(), v.tile_offset, nlt );

    // Compact buffer
    uint64_t const local = d.s.local_np();
    size_t end = 0;
    for( int t = 0; t < nlt; t++ ) end = std::max<size_t>( end, off[t] + np[t] );
    CHECK( end == local, "particle buffer not compact (%zu, %lu particles)", end, (unsigned long) local );

    std::vector<int3> ix( end ); std::vector<float3> x( end ), u( end ); std::vector<float> q( end );
    if ( end ) {
        gpu::device::memcpy_tohost( ix.data(), v.ix, end );
        gpu::device::memcpy_tohost( x.data(), v.x, end );
        gpu::device::memcpy_tohost( u.data(), v.u, end );
        if constexpr ( em3ds::has_charge< decltype( v ) > ) gpu::device::memcpy_tohost( q.data(), v.q, end );
    }

    float * d_data = gpu::device::malloc<float>( std::max<size_t>( end, 1 ) );
    std::vector<float> g[7];
    float2 const scale[7] = {
        make_float2( d.dx.x, 0 ), make_float2( d.dx.y, 0 ), make_float2( d.dx.z, 0 ),
        make_float2( 1, 0 ), make_float2( 1, 0 ), make_float2( 1, 0 ), make_float2( 1, 0 )
    };
    part3d::quantity const quant[7] = { part3d::quantity::x, part3d::quantity::y, part3d::quantity::z,
        part3d::quantity::ux, part3d::quantity::uy, part3d::quantity::uz, part3d::quantity::q };
    for( int c = 0; c < 7; c++ ) {
        g[c].resize( end );
        d.s.gather( quant[c], d_data, scale[c] );
        if ( end ) gpu::device::memcpy_tohost( g[c].data(), d_data, end );
    }
    gpu::device::free( d_data );

    size_t bad = 0;
    double const dxv[3] = { d.dx.x, d.dx.y, d.dx.z };
    float qmin = std::numeric_limits<float>::max(), qmax = std::numeric_limits<float>::lowest();
    for( int t = 0; t < nlt; t++ ) {
        int3 const c = part3d::tile_coords( t, make_int3( nt.x, nt.y, nt.z ) );
        int const o[3] = { (int)( ( ts.x + c.x ) * td.x ), (int)( ( ts.y + c.y ) * td.y ), (int)( ( ts.z + c.z ) * td.z ) };
        for( int i = 0; i < np[t]; i++ ) {
            size_t const n = off[t] + i;
            int const cell[3] = { o[0] + ix[n].x, o[1] + ix[n].y, o[2] + ix[n].z };
            float const pos[3] = { x[n].x, x[n].y, x[n].z };
            for( int a = 0; a < 3; a++ ) {
                double const ex = dxv[a] * ( cell[a] + 0.5 + pos[a] );
                bad += std::abs( g[a][n] - ex ) > 1e-5 * ( 1 + std::abs( ex ) );
            }
            bad += ( g[3][n] != u[n].x ) + ( g[4][n] != u[n].y ) + ( g[5][n] != u[n].z );
            bad += ( g[6][n] != ( d.has_q ? q[n] : d.s.get_q() ) );
            qmin = std::min( qmin, g[6][n] ); qmax = std::max( qmax, g[6][n] );
        }
    }

    MPI_Allreduce( MPI_IN_PLACE, &bad, 1, MPI_UNSIGNED_LONG, MPI_SUM, MPI_COMM_WORLD );
    MPI_Allreduce( MPI_IN_PLACE, &qmin, 1, MPI_FLOAT, MPI_MIN, MPI_COMM_WORLD );
    MPI_Allreduce( MPI_IN_PLACE, &qmax, 1, MPI_FLOAT, MPI_MAX, MPI_COMM_WORLD );
    CHECK( bad == 0, "%s: %zu wrong gathered values", d.s.name.c_str(), bad );
    // Test design check: species_q particles must have different charges
    CHECK( d.has_q == ( qmin < qmax ), "%s: charge range [%g, %g]", d.s.name.c_str(), qmin, qmax );
    nconfig++;
}

int test_gather() {
    test_header( __func__ );
    int nconfig = 0;
    test_gather_species< em3ds::species   >( nconfig );
    test_gather_species< em3ds::species_q >( nconfig );
    return test_result( __func__, nconfig );
}

/**
 * @brief Host phasespace value of a particle (spatial quantities in cell
 *        units)
 */
double host_pha_value( host_part const & h, em3ds::phasespace::quantity q ) {
    switch( q ) {
    case em3ds::phasespace::quantity::x  : return h.X(0);
    case em3ds::phasespace::quantity::y  : return h.X(1);
    case em3ds::phasespace::quantity::z  : return h.X(2);
    case em3ds::phasespace::quantity::ux : return h.u.x;
    case em3ds::phasespace::quantity::uy : return h.u.y;
    case em3ds::phasespace::quantity::uz : return h.u.z;
    }
    return 0;
}

/**
 * @brief Tests species::dep_phasespace() (1D and 2D)
 *
 * @details Phasespaces of several quantities / quantity pairs (spatial,
 *          momentum and mixed, with ranges covering and cutting the particle
 *          distribution) are compared with a host (double precision)
 *          deposit, after summing over all ranks. A 2D phasespace with
 *          quant1 <= quant0 must be left zeroed. For species_q (non uniform
 *          profile) each particle is weighted by q_i / q_ref.
 */
template< class S >
void test_phasespace_species( int & nconfig, double & max_err ) {
    using Q = em3ds::phasespace::quantity;

    struct p1 { Q q; float2 range; int size; };
    struct p2 { Q q0; float2 r0; int n0; Q q1; float2 r1; int n1; };

    if ( ! diag_setup<S>::valid( mpi::size() ) ) return;
    diag_setup<S> d( 10 );

    double const dxv[3] = { d.dx.x, d.dx.y, d.dx.z };
    double const q = std::abs( d.s.get_q() );
    auto const hp = host_particles( d.s.get_particles() );

    // Particle weight (individual charge / reference charge)
    auto weight = [&]( host_part const & h ) {
        return d.has_q ? static_cast<double>( h.q ) / d.s.get_q() : 1.0;
    };

    // Spatial ranges in simulation units, converted to cell units for the host deposit
    auto crange = [&]( Q const qq, float2 r ) {
        int const a = static_cast<int>( qq );
        if ( a < 3 ) return std::make_pair( r.x / dxv[a], r.y / dxv[a] );
        return std::make_pair( (double) r.x, (double) r.y );
    };

    auto compare = [&]( std::vector<float> & dev, std::vector<double> & host, char const * what ) {
        MPI_Allreduce( MPI_IN_PLACE, dev.data(), dev.size(), MPI_FLOAT, MPI_SUM, MPI_COMM_WORLD );
        MPI_Allreduce( MPI_IN_PLACE, host.data(), host.size(), MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD );
        double hmax = 0, err = 0;
        for( size_t i = 0; i < host.size(); i++ ) {
            hmax = std::max( hmax, std::abs( host[i] ) );
            err  = std::max( err, std::abs( dev[i] - host[i] ) );
        }
        CHECK( hmax > 0, "%s %s: empty phasespace", d.s.name.c_str(), what );
        CHECK( err <= 1e-4 * hmax, "%s %s: max. difference %g (max. value %g)",
            d.s.name.c_str(), what, err, hmax );
        max_err = std::max( max_err, err / hmax );
    };

    // 1D phasespaces
    p1 const pha1[] = {
        { Q::x,  make_float2( 0, d.box.x ), 32 },
        { Q::z,  make_float2( 0.5, d.box.z - 1.0 ), 20 },
        { Q::uy, make_float2( -0.3, 0.4 ), 25 },
    };
    for( auto const & c : pha1 ) {
        std::vector<double> host( c.size, 0 );
        auto const r = crange( c.q, c.range );
        double const rdx  = c.size / ( r.second - r.first );
        double const norm = q * dxv[0] * dxv[1] * dxv[2] * c.size / ( c.range.y - c.range.x );
        for( auto const & h : hp ) {
            double const n = ( host_pha_value( h, c.q ) - r.first ) * rdx - 0.5;
            int const k = std::floor( n ); double const w = n - k;
            double const pn = weight( h ) * norm;
            if ( k   >= 0 && k   < c.size ) host[k  ] += ( 1 - w ) * pn;
            if ( k+1 >= 0 && k+1 < c.size ) host[k+1] +=      w   * pn;
        }
        float * d_data = gpu::device::malloc<float>( c.size );
        d.s.dep_phasespace( d_data, c.q, c.range, c.size );
        std::vector<float> dev( c.size );
        gpu::device::memcpy_tohost( dev.data(), d_data, c.size );
        gpu::device::free( d_data );
        std::string qn, ql, qu; em3ds::phasespace::qinfo( c.q, qn, ql, qu );
        compare( dev, host, qn.c_str() );
    }

    // 2D phasespaces
    p2 const pha2[] = {
        { Q::x,  make_float2( 0, d.box.x ), 16, Q::ux, make_float2( -0.4, 0.3 ), 12 },
        { Q::y,  make_float2( 0, d.box.y ), 8,  Q::z,  make_float2( 0, d.box.z ), 12 },
        { Q::ux, make_float2( -0.2, 0.2 ), 10, Q::uz, make_float2( -0.3, 0.3 ), 14 },
    };
    for( auto const & c : pha2 ) {
        std::vector<double> host( c.n0 * c.n1, 0 );
        auto const r0 = crange( c.q0, c.r0 );
        auto const r1 = crange( c.q1, c.r1 );
        double const rdx0 = c.n0 / ( r0.second - r0.first );
        double const rdx1 = c.n1 / ( r1.second - r1.first );
        double const norm = q * dxv[0] * dxv[1] * dxv[2] * ( c.n0 / ( c.r0.y - c.r0.x ) ) * ( c.n1 / ( c.r1.y - c.r1.x ) );
        for( auto const & h : hp ) {
            double const n0 = ( host_pha_value( h, c.q0 ) - r0.first ) * rdx0 - 0.5;
            double const n1 = ( host_pha_value( h, c.q1 ) - r1.first ) * rdx1 - 0.5;
            int const k0 = std::floor( n0 ); double const w0 = n0 - k0;
            int const k1 = std::floor( n1 ); double const w1 = n1 - k1;
            for( int j = 0; j < 2; j++ ) for( int i = 0; i < 2; i++ ) {
                int const a = k0 + i, b = k1 + j;
                if ( a >= 0 && a < c.n0 && b >= 0 && b < c.n1 )
                    host[ b * c.n0 + a ] += ( i ? w0 : 1 - w0 ) * ( j ? w1 : 1 - w1 ) * weight( h ) * norm;
            }
        }
        float * d_data = gpu::device::malloc<float>( c.n0 * c.n1 );
        d.s.dep_phasespace( d_data, c.q0, c.r0, c.n0, c.q1, c.r1, c.n1 );
        std::vector<float> dev( c.n0 * c.n1 );
        gpu::device::memcpy_tohost( dev.data(), d_data, c.n0 * c.n1 );
        gpu::device::free( d_data );
        std::string qn0, qn1, ql, qu;
        em3ds::phasespace::qinfo( c.q0, qn0, ql, qu );
        em3ds::phasespace::qinfo( c.q1, qn1, ql, qu );
        compare( dev, host, ( qn0 + qn1 ).c_str() );
    }

    // Invalid 2D phasespace (quant1 <= quant0): data is only zeroed
    {
        int const n = 8 * 8;
        float * d_data = gpu::device::malloc<float>( n );
        std::vector<float> dev( n, 1 );
        gpu::host::memcpy_todevice( d_data, dev.data(), n );
        d.s.dep_phasespace( d_data, Q::uz, make_float2( -1, 1 ), 8, Q::x, make_float2( 0, d.box.x ), 8 );
        gpu::device::memcpy_tohost( dev.data(), d_data, n );
        gpu::device::free( d_data );
        bool zero = true;
        for( auto v : dev ) zero = zero && ( v == 0 );
        CHECK( zero, "uz-x phasespace not zeroed" );
    }
    nconfig++;
}

int test_phasespace() {
    test_header( __func__ );
    int nconfig = 0;
    double max_err = 0;
    test_phasespace_species< em3ds::species   >( nconfig, max_err );
    test_phasespace_species< em3ds::species_q >( nconfig, max_err );
    if ( mpi::rank() == 0 ) printf( "  max. rel. difference %.1e\n", max_err );

    return test_result( __func__, nconfig );
}

/**
 * @brief Density profile of the species_q in test_save(),
 *        f = 0.25 + 0.75 x / Lx (in [0.25, 1) inside the box)
 */
struct test_save_profile {
    float Lx;
    __host__ __device__ float operator()( float3 const x ) const { return 0.25f + 0.75f * ( x.x / Lx ); }
};

/**
 * @brief Writes the diagnostic files checked by check_save.py
 *
 * @details On a 16 x 12 x 36 grid (P = 1, 2, 3, 4, 6, 12):
 *          - charge: rho = cos( 2 pi ( 2 x / Lx - 3 y / Ly - 5 z / Lz ) ),
 *            saved as rho and frho (no filter)
 *          - current: Jy = 0.5 rho, saved as Jy and fJy
 *          - emf: after advance( current, charge ), Ey, Bx, fEy, fEty and
 *            fBx
 *          - species (uniform, 2^3 particles per cell, cold u = (0.1, 0.2,
 *            0.3)): particles, charge, x and ux-uz phasespaces
 *          - species_q "test_q" (same, with the custom density profile
 *            f = 0.25 + 0.75 x / Lx, see test_save_profile): particles
 *            (including q), charge and x phasespace
 *          The grid files are written at iteration 1 (after advance()),
 *          the species files at iteration 0, see check_save.py for the
 *          expected values.
 */
void test_save() {
    test_header( __func__ );
    unsigned const P = mpi::size();

    fft_config const cfg = { make_uint3( 4, 3, 12 ), make_uint3( 4, 4, 3 ) };     // 16 x 12 x 36
    if ( ! cfg.valid( P ) ) {
        if ( mpi::root() ) std::cout << "  not run (requires P = 1, 2, 3, 4, 6, 12)\n";
        return;
    }

    mpi::cart3d part( make_uint3( 1, 1, P ) );
    uint3 const g = cfg.gdims();
    float3 const dx = make_float3( 0.1f, 0.2f, 0.15f );
    float3 const box = make_float3( g.x * dx.x, g.y * dx.y, g.z * dx.z );
    double const dt = 0.05;

    em3ds::charge chg( cfg.ntiles, cfg.tile_dims, box, dt, part );
    em3ds::current cur( cfg.ntiles, cfg.tile_dims, box, dt, part );
    em3ds::emf emf( cfg.ntiles, cfg.tile_dims, box, dt, part );
    chg.set_filter( em3ds::filter::none() );
    cur.set_filter( em3ds::filter::none() );

    auto f = [&]( int i, int j, int k ) {
        return std::cos( 2 * M_PI * ( 2.0 * i / g.x - 3.0 * j / g.y - 5.0 * k / g.z ) );
    };
    fill_all( *chg.rho, [&]( int i, int j, int k, bool inner ) { return inner ? (float) f( i, j, k ) : 0.0f; } );
    fill_all( *cur.J, [&]( int i, int j, int k, bool inner ) {
        return inner ? make_float3( 0, 0.5f * f( i, j, k ), 0 ) : make_float3( 0, 0, 0 ); } );
    chg.advance();
    cur.advance();

    chg.save( em3ds::charge::quantity::rho );
    chg.save( em3ds::charge::quantity::frho );
    cur.save( em3ds::current::quantity::j, fcomp::y );
    cur.save( em3ds::current::quantity::fj, fcomp::y );

    emf.advance( cur, chg );
    emf.save( em3ds::emf::quantity::e, fcomp::y );
    emf.save( em3ds::emf::quantity::b, fcomp::x );
    emf.save( em3ds::emf::quantity::fe, fcomp::y );
    emf.save( em3ds::emf::quantity::fet, fcomp::y );
    emf.save( em3ds::emf::quantity::fb, fcomp::x );

    em3ds::species sp( "test", -1.0f, make_uint3( 2, 2, 2 ) );
    sp.set_udist( em3ds::udist::cold( make_float3( 0.1, 0.2, 0.3 ) ) );
    sp.initialize( box, cfg.ntiles, cfg.tile_dims, dt, 1, part );
    sp.save();
    sp.save_charge();
    sp.save_phasespace( em3ds::phasespace::quantity::x, make_float2( 0, box.x ), 32 );
    sp.save_phasespace( em3ds::phasespace::quantity::ux, make_float2( -1, 1 ), 64,
                        em3ds::phasespace::quantity::uz, make_float2( -1, 1 ), 32 );

    em3ds::species_q spq( "test_q", -1.0f, make_uint3( 2, 2, 2 ) );
    spq.set_density( em3ds::density::custom( 1.0f, test_save_profile{ box.x } ) );
    spq.set_udist( em3ds::udist::cold( make_float3( 0.1, 0.2, 0.3 ) ) );
    spq.initialize( box, cfg.ntiles, cfg.tile_dims, dt, 2, part );
    spq.save();
    spq.save_charge();
    spq.save_phasespace( em3ds::phasespace::quantity::x, make_float2( 0, box.x ), 32 );

    if ( mpi::root() ) std::cout << "  wrote CHARGE, CURRENT, EMF, PARTICLES and PHASESPACE files,"
                                    " check with ./check_save.py\n";
}

/**
 * @brief Tests the initialization of the species in simulation::init()
 *
 * @details Two thermal species with the same parameters, added to a
 *          simulation. The density and momentum distribution of the first one
 *          are only set after add_species(). The particles created by
 *          init() must be the same (bit-identical momenta) as those of
 *          species initialized directly, with ids 1 and 2 (the id sets the
 *          random numbers), and the two species must have different momenta.
 *
 *          The errors for calls in the wrong order are tested separately,
 *          see error_cases.
 */
int test_init() {
    test_header( __func__ );
    int nconfig = 0;

    // The parallel partition is always (1, 1, P)
    unsigned const P = mpi::size();
    {
        uint3 const tile_dims = make_uint3( 4, 4, 4 );
        uint3 const ntiles    = make_uint3( 4, 4, 2 * P );
        float3 const box = make_float3( 3.2, 3.2, 1.6 * P );
        double const dt  = 0.05;
        auto const ppc   = make_uint3( 2, 1, 1 );
        em3ds::density::step const density( coord::cart3d::x, 0.5, 1.0 );
        em3ds::udist::thermal const udist( make_float3( 0.1, 0.2, 0.3 ), make_float3( 0, 0, 0.5 ) );

        em3ds::simulation sim( ntiles, tile_dims, box, dt );
        em3ds::species a( "a", -1.0f, ppc ), b( "b", -1.0f, ppc );
        sim.add_species( a );
        a.set_density( density );
        a.set_udist( udist );
        b.set_density( density );
        b.set_udist( udist );
        sim.add_species( b );

        CHECK( ! sim.is_initialized(), "simulation initialized before init()" );
        sim.init();
        CHECK( sim.is_initialized(), "simulation not initialized after init()" );

        em3ds::species ref_a( "ref_a", -1.0f, ppc ), ref_b( "ref_b", -1.0f, ppc );
        ref_a.set_density( density );
        ref_a.set_udist( udist );
        ref_b.set_density( density );
        ref_b.set_udist( udist );
        ref_a.initialize( box, ntiles, tile_dims, dt, 1, sim.parallel );
        ref_b.initialize( box, ntiles, tile_dims, dt, 2, sim.parallel );

        // Local momenta, in the order of the particle buffer
        auto momenta = []( em3ds::species const & s ) {
            size_t const np = s.local_np();
            std::vector<float> u( 3 * np );
            if ( np == 0 ) return u;
            float * d = gpu::device::malloc<float>( np );
            part3d::quantity const quants[] = { part3d::quantity::ux, part3d::quantity::uy, part3d::quantity::uz };
            for( int i = 0; i < 3; i++ ) {
                s.gather( quants[i], d );
                gpu::device::memcpy_tohost( & u[ i * np ], d, np );
            }
            gpu::device::free( d );
            return u;
        };

        // The density step is at x = 1, box.x = 3.2
        uint64_t const np = a.global_np( true );
        uint64_t const all = 2ull * 16 * 16 * 8 * P;
        CHECK( np > all / 2 && np < all, "wrong number of particles %lu (set_density() ignored?)", np );

        auto const ua = momenta( a ), ub = momenta( b );
        CHECK( ua == momenta( ref_a ), "species a differs from the reference (id 1)" );
        CHECK( ub == momenta( ref_b ), "species b differs from the reference (id 2)" );
        CHECK( ua.empty() || ua != ub, "both species have the same momenta" );
        CHECK( a.get_q() == ref_a.get_q(), "wrong reference charge %g / %g", a.get_q(), ref_a.get_q() );
        nconfig++;
    }

    return test_result( __func__, nconfig );
}

/**
 * @brief Test case for a fatal error
 */
struct error_case {
    /// @brief Name (-e option)
    char const * name;
    /// @brief Text expected in the error message
    char const * msg;
    /// @brief Code causing the error, called with a simulation that was not
    ///        initialized, a species already added to it and another species
    void (*run)( em3ds::simulation &, em3ds::species &, em3ds::species & );
};

/**
 * @brief Calls in the wrong order, before / after simulation::init(),
 *        and parallel partitions that are not periodic
 *
 * @note util::fatal() aborts the parallel job, so each case needs a separate
 *       run (`./zpic_test -e name`), see the `test_errors` script
 */
#define ERROR_CASE( name, msg, ... ) { name, msg, \
    []( [[maybe_unused]] em3ds::simulation & sim, [[maybe_unused]] em3ds::species & s, \
        [[maybe_unused]] em3ds::species & s2 ) { __VA_ARGS__; } }

/// @brief All objects must reject a partition that is not periodic along one axis
#define PERIODIC_CASES( axis, ... ) \
    ERROR_CASE( "periodic_species_" axis, "em3ds::species: only periodic boundaries are supported", \
        mpi::cart3d part( make_uint3( 1, 1, mpi::size() ), make_int3( __VA_ARGS__ ) ); \
        s2.initialize( sim.box, sim.global_ntiles, sim.tile_dims, sim.dt, 1, part ) ), \
    ERROR_CASE( "periodic_current_" axis, "em3ds::current: only periodic boundaries are supported", \
        mpi::cart3d part( make_uint3( 1, 1, mpi::size() ), make_int3( __VA_ARGS__ ) ); \
        em3ds::current current( sim.global_ntiles, sim.tile_dims, sim.box, sim.dt, part ) ), \
    ERROR_CASE( "periodic_charge_" axis, "em3ds::charge: only periodic boundaries are supported", \
        mpi::cart3d part( make_uint3( 1, 1, mpi::size() ), make_int3( __VA_ARGS__ ) ); \
        em3ds::charge charge( sim.global_ntiles, sim.tile_dims, sim.box, sim.dt, part ) ), \
    ERROR_CASE( "periodic_emf_" axis, "EMF algorithm only supports periodic boundaries", \
        mpi::cart3d part( make_uint3( 1, 1, mpi::size() ), make_int3( __VA_ARGS__ ) ); \
        em3ds::emf emf( sim.global_ntiles, sim.tile_dims, sim.box, sim.dt, part ) )

error_case const error_cases[] = {
    ERROR_CASE( "advance", "init() must be called before the first iteration", sim.advance() ),
    ERROR_CASE( "init_twice", "can only be called once", sim.init(); sim.init() ),
    ERROR_CASE( "add_species", "must be added before calling simulation::init()",
        sim.init(); sim.add_species( s2 ) ),
    ERROR_CASE( "set_density", "set_density() called after",
        sim.init(); s.set_density( em3ds::density::uniform( 2.0 ) ) ),
    ERROR_CASE( "set_udist", "set_udist() called after", sim.init(); s.set_udist( em3ds::udist::none() ) ),
    ERROR_CASE( "get_q", "get_q() called before", s.get_q() ),
    ERROR_CASE( "global_np", "global_np() called before", s.global_np() ),
    ERROR_CASE( "local_np", "local_np() called before", s.local_np() ),
    ERROR_CASE( "tile_np_max", "tile_np_max() called before", s.tile_np_max() ),
    ERROR_CASE( "get_particles", "get_particles() called before", s.get_particles() ),
    ERROR_CASE( "get_energy", "get_energy() called before", s.get_energy() ),
    ERROR_CASE( "get_nmove", "get_nmove() called before", sim.get_nmove() ),
    ERROR_CASE( "save", "save() called before", s.save() ),
    ERROR_CASE( "save_charge", "save_charge() called before", s.save_charge() ),
    ERROR_CASE( "save_phasespace_1d", "save_phasespace() called before",
        s.save_phasespace( em3ds::phasespace::quantity::ux, make_float2( -1, 1 ), 16 ) ),
    ERROR_CASE( "save_phasespace_2d", "save_phasespace() called before",
        s.save_phasespace( em3ds::phasespace::quantity::x, make_float2( 0, 1 ), 16,
            em3ds::phasespace::quantity::ux, make_float2( -1, 1 ), 16 ) ),
    ERROR_CASE( "dep_phasespace_1d", "dep_phasespace() called before",
        s.dep_phasespace( nullptr, em3ds::phasespace::quantity::ux, make_float2( -1, 1 ), 16 ) ),
    ERROR_CASE( "dep_phasespace_2d", "dep_phasespace() called before",
        s.dep_phasespace( nullptr, em3ds::phasespace::quantity::x, make_float2( 0, 1 ), 16,
            em3ds::phasespace::quantity::ux, make_float2( -1, 1 ), 16 ) ),
    ERROR_CASE( "gather", "gather() called before", s.gather( part3d::quantity::ux, nullptr ) ),
    ERROR_CASE( "deposit_charge", "deposit_charge() called before",
        bounds_3d<unsigned int> gc;
        gc.x = {0,1}; gc.y = {0,1}; gc.z = {0,1};
        grid::tiled3d<float> rho( sim.global_ntiles, sim.tile_dims, gc, sim.parallel );
        s.deposit_charge( rho ) ),
    PERIODIC_CASES( "x", 0, 1, 1 ),
    PERIODIC_CASES( "y", 1, 0, 1 ),
    PERIODIC_CASES( "z", 1, 1, 0 ),
};
#undef PERIODIC_CASES
#undef ERROR_CASE

/**
 * @brief Runs an error test case, which should abort the code
 *
 * @param name  Test case name
 * @return      1 (failed), if the code was not aborted
 */
int run_error_case( std::string const & name ) {
    for( auto const & c : error_cases ) {
        if ( name != c.name ) continue;
        uint3 const n = make_uint3( 4, 4, 4 );
        em3ds::simulation sim( n, n, make_float3( 3.2, 3.2, 3.2 ), 0.05 );
        em3ds::species s( "electrons", -1.0f, make_uint3( 1, 1, 1 ) ), s2( "other", -1.0f, make_uint3( 1, 1, 1 ) );
        sim.add_species( s );
        c.run( sim, s, s2 );
        if ( mpi::root() ) std::cout << "error case " << name << ": the code did not stop\n";
        return 1;
    }
    if ( mpi::root() ) std::cout << "unknown error case " << name << '\n';
    return 1;
}

/**
 * @brief Test case for a fatal error in the startup code (zpic.hpp), for codes
 *        that set the parallel partition. The others are tested in em3d.
 */
struct startup_case {
    /// @brief Name (-e option)
    char const * name;
    /// @brief Text expected in the error message
    char const * msg;
    /// @brief Code causing the error, called before zpic::init()
    void (*run)();
};

/// @brief Calls zpic::init() with the specified arguments
void startup( std::vector< std::string > args ) {
    args.insert( args.begin(), "zpic_test" );
    std::vector< char * > argv;
    for ( auto & a : args ) argv.push_back( a.data() );
    argv.push_back( nullptr );
    zpic::init( args.size(), argv.data() );
}

startup_case const startup_cases[] = {
    { "partition_option", "option -p is not available", []() { startup( { "-p", "1,1,1" } ); } },
    { "partition_call", "zpic::partition() is not available",
        []() { startup( {} ); uint3 const p = zpic::partition(); std::cout << p; } }
};

/// @brief Checks that NVSHMEM and MPI were finalized when the program ends, see
///        zpic::init()
void check_finalized() {
    int finalized = 0;
    MPI_Finalized( & finalized );
    bool const nvshmem = nvshmemx_init_status() >= NVSHMEM_STATUS_IS_INITIALIZED;
    if ( ! finalized || nvshmem ) {
        std::cerr << "FAIL: " << ( nvshmem ? "NVSHMEM" : "MPI" )
                  << " was not finalized at the end of the program" << std::endl;
        std::_Exit( 3 );
    }
}

int main( int argc, char *argv[] ) {

    // List of the error test cases (name|message), for the test_errors script
    if ( argc == 2 && std::string( argv[1] ) == "-l" ) {
        for( auto const & c : startup_cases ) std::cout << c.name << '|' << c.msg << '\n';
        for( auto const & c : error_cases ) std::cout << c.name << '|' << c.msg << '\n';
        return 0;
    }

    // Single error test case, startup code (these call zpic::init())
    if ( argc == 3 && std::string( argv[1] ) == "-e" ) {
        for( auto const & c : startup_cases ) {
            if ( std::string( argv[2] ) != c.name ) continue;
            c.run();
            std::cout << "error case " << c.name << ": the code did not stop\n";
            return 1;
        }
    }

    // Initialize MPI, the gpu device and NVSHMEM (required by cuFFTMp).
    // (functions registered by atexit() run in reverse order,
    // check_finalized() is the last one)
    std::atexit( check_finalized );
    startup( { "-s" } );

    // Single error test case
    if ( argc == 3 && std::string( argv[1] ) == "-e" ) {
        return run_error_case( argv[2] );
    }

    int errors = 0;
    errors += test_swap_yz();
    errors += test_flat3d();
    errors += test_fft_k();
    errors += test_fft_modes();
    errors += test_fft_vec3();
    errors += test_lowpass();
    errors += test_charge();
    errors += test_current();
    errors += test_emf_vacuum();
    errors += test_emf_current();
    errors += test_emf_gauss();
    errors += test_field();
    errors += test_laser_plane();
    errors += test_laser_gaussian();
    errors += test_species_drift();
    errors += test_deposit();
    errors += test_push();
    errors += test_push_move();
    errors += test_tile_exit();
    errors += test_gauss_kspace();
    errors += test_species_q_equiv();
    errors += test_species_q_inject();
    errors += test_relmax();
    errors += test_gather();
    errors += test_phasespace();
    errors += test_plasma_osc();
    errors += test_weibel();
    errors += test_kspace_rotate();
    errors += test_init();
    test_save();

    if ( mpi::root() ) {
        std::cout << ansi::bold;
        if ( errors ) std::cout << ansi::red << errors << " errors found";
        else std::cout << ansi::green << "All tests passed";
        std::cout << ansi::reset << '\n';
    }

    // (NVSHMEM and MPI are finalized automatically)
    return ( errors > 0 );
}
