/**
 * @file test.cu
 * @brief em3ds unit tests (built with `make test`)
 *
 * @note Steps 1 (3D FFTs) and 2 (charge, current, lowpass filter). The
 *       FFTs use the cuFFTMp built-in slab
 *       distributions, so the parallel partition must be (1, 1, P): the
 *       tests run on that partition for the number of MPI processes. Run
 *       with e.g.
 *
 *          ./mpgrun 4 ./zpic_test
 */

#include <iostream>
#include <cstdio>
#include <cstdint>
#include <vector>
#include <string>
#include <algorithm>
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

#include <type_traits>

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

int main( int argc, char *argv[] ) {

    // Initialize the MPI environment
    mpi::init( & argc, & argv );

    // Initialize the gpu device
    gpu::parallel_init( MPI_COMM_WORLD );

    // Initialize NVSHMEM (required by cuFFTMp)
    grid::fft::init();

    int errors = 0;
    errors += test_swap_yz();
    errors += test_flat3d();
    errors += test_fft_k();
    errors += test_fft_modes();
    errors += test_fft_vec3();
    errors += test_lowpass();
    errors += test_charge();
    errors += test_current();

    if ( mpi::root() ) {
        std::cout << ansi::bold;
        if ( errors ) std::cout << ansi::red << errors << " errors found";
        else std::cout << ansi::green << "All tests passed";
        std::cout << ansi::reset << '\n';
    }

    // All symmetric allocations (k-space grids, plans) are out of scope
    grid::fft::cleanup();

    // Finalize the MPI environment
    mpi::finalize();

    return ( errors > 0 );
}
