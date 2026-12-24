/**
 * @file test.cu
 * @brief em3d unit tests (built with `make test`)
 *
 * @note Step 1 (3D partition and grids). Each test runs on every 3D
 *       partition of the number of MPI processes (e.g. with 4 processes:
 *       4x1x1, 2x2x1, 1x2x2, ...), for all combinations of periodic
 *       boundaries and for several tile / guard cell layouts. Run with e.g.
 *
 *          ./mpgrun 8 ./zpic_test
 */

#include <iostream>
#include <cstdio>
#include <cstdint>
#include <vector>
#include <array>
#include <string>
#include <algorithm>
#include <limits>
#include <cstring>
#include <cmath>
#include <map>
#include <memory>

#include "core/gpu.cuh"
#include "parallel/mpi.hpp"
#include "parallel/partition.hpp"
#include "util/term.hpp"

#include "core/bounds.hpp"
#include "core/vec_types.cuh"
#include "grid/tiled3d.cuh"
#include "grid/tiled3d_vec3.cuh"

#include "part3d/particles.hpp"

#include "emf.hpp"
#include "filter.hpp"
#include "laser.hpp"
#include "current.hpp"
#include <filesystem>
#include <random>

#include "species.hpp"
#include "cathode.hpp"
#include "em3d.hpp"
#include "zpic.hpp"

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
 * @brief Neighbor coordinate (wrapped if periodic), -1 if outside
 */
int wrap( int c, int const n, int const periodic ) {
    if ( periodic ) { c %= n; if ( c < 0 ) c += n; }
    return ( c >= 0 && c < n ) ? c : -1;
}

/**
 * @brief Tests mpi::cart3d
 *
 * @note Checks coordinates / rank ordering, all 26 neighbors, on_edge() and
 *       that grid_local() splits a grid exactly over all nodes
 */
int test_cart3d() {
    test_header( __func__ );
    int nconfig = 0;

    for_all_partitions( [&]( uint3 const dims ) {
    for( int p = 0; p < 8; p++ ) {
        int3 const per = make_int3( p & 1, (p >> 1) & 1, (p >> 2) & 1 );
        mpi::cart3d part( dims, per );
        int3 const c  = part.get_coords();
        int const rank = part.get_rank();
        nconfig++;

        CHECK( part.coords_id() == rank, "coords_id %d, rank %d", part.coords_id(), rank );
        CHECK( part.get_rank_coords( c ) == rank, "get_rank_coords" );
        CHECK( rank == (int)(( c.x * dims.y + c.y ) * dims.z + c.z), "row-major ordering" );

        for( int dz = -1; dz <= 1; dz++ ) for( int dy = -1; dy <= 1; dy++ ) for( int dx = -1; dx <= 1; dx++ ) {
            int const ex = wrap( c.x + dx, dims.x, per.x );
            int const ey = wrap( c.y + dy, dims.y, per.y );
            int const ez = wrap( c.z + dz, dims.z, per.z );
            int const n  = part.get_neighbor( dx, dy, dz );
            if ( ex < 0 || ey < 0 || ez < 0 ) {
                CHECK( n == -1, "neighbor (%d,%d,%d) should be -1, got %d", dx, dy, dz, n );
            } else {
                CHECK( n >= 0 && part.get_coords_rank( n ) == make_int3( ex, ey, ez ),
                       "neighbor (%d,%d,%d) = %d", dx, dy, dz, n );
            }
        }

        CHECK( part.on_edge( coord::cart3d::x, edge::lower ) == ( c.x == 0 ), "on_edge x lower" );
        CHECK( part.on_edge( coord::cart3d::x, edge::upper ) == ( c.x == (int) dims.x - 1 ), "on_edge x upper" );
        CHECK( part.on_edge( coord::cart3d::y, edge::lower ) == ( c.y == 0 ), "on_edge y lower" );
        CHECK( part.on_edge( coord::cart3d::y, edge::upper ) == ( c.y == (int) dims.y - 1 ), "on_edge y upper" );
        CHECK( part.on_edge( coord::cart3d::z, edge::lower ) == ( c.z == 0 ), "on_edge z lower" );
        CHECK( part.on_edge( coord::cart3d::z, edge::upper ) == ( c.z == (int) dims.z - 1 ), "on_edge z upper" );

        // grid_local(): every global cell must belong to exactly one node
        uint3 const g = make_uint3( dims.x + 3, dims.y + 2, dims.z + 1 );
        uint3 ls, lo;
        part.grid_local( g, ls, lo );
        std::vector<int> owned( (size_t) g.x * g.y * g.z, 0 );
        for( unsigned k = lo.z; k < lo.z + ls.z; k++ )
        for( unsigned j = lo.y; j < lo.y + ls.y; j++ )
        for( unsigned i = lo.x; i < lo.x + ls.x; i++ )
            owned[ ( k * g.y + j ) * g.x + i ] = 1;
        MPI_Allreduce( MPI_IN_PLACE, owned.data(), static_cast<int>( owned.size() ), MPI_INT, MPI_SUM, part.get_comm() );
        bool exact = true;
        for( auto o : owned ) exact = exact && ( o == 1 );
        CHECK( exact, "grid_local does not split the grid exactly" );
    }});

    return test_result( __func__, nconfig );
}

/**
 * @brief Test configuration for tiled grids
 */
struct grid_config {
    uint3 pdims;                    ///< Partition dimensions
    int3 periodic;                  ///< Periodic boundaries
    uint3 ntiles;                   ///< Global number of tiles
    uint3 tile_dims;                ///< Tile dimensions
    bounds_3d<unsigned int> gc;     ///< Guard cells
};

/// @brief Value of global cell g on a G grid (unique, > 0)
int64_t cell_value( int3 const g, uint3 const G ) {
    return 1 + g.x + G.x * ( g.y + (int64_t) G.y * g.z );
}

/// @brief Distinct value for buffer position p of global tile t
int64_t buffer_value( int64_t const t, int64_t const p ) {
    return ( ( t * 7919 + p * 104729 ) % 1000003 ) + 1;
}

/**
 * @brief Tests grid::tiled3d / grid::tiled3d_vec3 for one configuration
 *
 * @note Checks:
 *       1. scatter() + copy_to_gc(): every cell of every tile buffer (guard
 *          cells included) holds the value of the global cell it maps to
 *          (unchanged for guard cells outside a non-periodic boundary), and
 *          gather() returns the scattered data
 *       2. add_from_gc(): with every buffer cell set to a distinct value,
 *          each cell ends up with the sum of all buffer cells (in all tiles,
 *          on all nodes) that map to it
 *       3. tiled3d_vec3 scatter( x, y, z, scale ), gather( fc ),
 *          gather( x, y, z ), copy_to_gc() and add_from_gc() (all 3
 *          components)
 *       Also checks kernel3_x / y / z() and the separable kernel3_xy / xz /
 *       yz / xyz() (when there are guard cells on all sides) and x_shift_left() (up to gc.x.upper cells), comparing every
 *       cell of every tile buffer with the expected values.
 */
void test_tiled3d_config( grid_config const & c ) {
    mpi::cart3d part( c.pdims, c.periodic );
    grid::tiled3d<int64_t> g( c.ntiles, c.tile_dims, c.gc, part );

    uint3 const G  = g.get_global_dims();
    uint3 const L  = g.get_local_dims();
    uint3 const lt = g.get_local_ntiles();
    uint3 const ts = g.get_local_tile_start();
    uint3 const E  = g.tile_ext_dims;
    int3 const gl  = make_int3( c.gc.x.lower, c.gc.y.lower, c.gc.z.lower );
    int3 const l0  = make_int3( ts.x * c.tile_dims.x, ts.y * c.tile_dims.y, ts.z * c.tile_dims.z );
    size_t const tile_vol = g.tile_vol;

    // Global cell that position (i,j,k) of the buffer of global tile T maps to
    auto map = [&]( uint3 const T, int const i, int const j, int const k, int3 & out ) {
        out.x = wrap( (int)( T.x * c.tile_dims.x ) + i - gl.x, G.x, c.periodic.x );
        out.y = wrap( (int)( T.y * c.tile_dims.y ) + j - gl.y, G.y, c.periodic.y );
        out.z = wrap( (int)( T.z * c.tile_dims.z ) + k - gl.z, G.z, c.periodic.z );
        return out.x >= 0 && out.y >= 0 && out.z >= 0;
    };

    // Host copy of the tiled grid buffer
    std::vector<int64_t> h_buffer( g.buffer_size() );
    auto local_tid = [&]( unsigned tx, unsigned ty, unsigned tz ) {
        return ( tz * lt.y + ty ) * (size_t) lt.x + tx;
    };

    // --- 1. scatter + copy_to_gc, gather ---
    size_t const ncells = (size_t) L.x * L.y * L.z;
    std::vector<int64_t> h_in( ncells ), h_out( ncells );
    for( unsigned k = 0; k < L.z; k++ ) for( unsigned j = 0; j < L.y; j++ ) for( unsigned i = 0; i < L.x; i++ )
        h_in[ (k * L.y + j) * L.x + i ] = cell_value( make_int3( l0.x + i, l0.y + j, l0.z + k ), G );

    int64_t * d_data = gpu::device::malloc<int64_t>( ncells );
    gpu::host::memcpy_todevice( d_data, h_in.data(), ncells );

    g.zero();
    CHECK( g.scatter( d_data ) == ncells, "scatter size" );
    gpu::device::memcpy_tohost( h_buffer.data(), g.buffer(), h_buffer.size() );

    for( unsigned tz = 0; tz < lt.z; tz++ ) for( unsigned ty = 0; ty < lt.y; ty++ ) for( unsigned tx = 0; tx < lt.x; tx++ ) {
        int64_t const * buf = & h_buffer[ local_tid( tx, ty, tz ) * tile_vol ];
        uint3 const T = make_uint3( ts.x + tx, ts.y + ty, ts.z + tz );
        for( unsigned k = 0; k < E.z; k++ ) for( unsigned j = 0; j < E.y; j++ ) for( unsigned i = 0; i < E.x; i++ ) {
            int3 gx;
            int64_t const expected = map( T, i, j, k, gx ) ? cell_value( gx, G ) : 0;
            int64_t const v = buf[ ( k * E.y + j ) * E.x + i ];
            CHECK( v == expected, "copy_to_gc tile (%u,%u,%u) pos (%u,%u,%u): %ld expected %ld",
                T.x, T.y, T.z, i, j, k, (long) v, (long) expected );
        }
    }

    g.gather( d_data );
    gpu::device::memcpy_tohost( h_out.data(), d_data, ncells );
    CHECK( h_out == h_in, "gather" );

    // --- Filters and shift ---
    // `cur` holds the expected values of the whole global grid; cells outside
    // a non-periodic boundary are 0 (their guard cells are never set)
    std::vector<int64_t> cur( (size_t) G.x * G.y * G.z );
    for( unsigned k = 0; k < G.z; k++ ) for( unsigned j = 0; j < G.y; j++ ) for( unsigned i = 0; i < G.x; i++ )
        cur[ ( k * G.y + j ) * (size_t) G.x + i ] = cell_value( make_int3( i, j, k ), G );

    auto value_at = [&]( std::vector<int64_t> const & v, int i, int j, int k ) -> int64_t {
        i = wrap( i, G.x, c.periodic.x ); j = wrap( j, G.y, c.periodic.y ); k = wrap( k, G.z, c.periodic.z );
        return ( i < 0 || j < 0 || k < 0 ) ? 0 : v[ ( k * G.y + j ) * (size_t) G.x + i ];
    };

    // Checks every cell of every local tile buffer (guard cells included).
    // If `outside` is false, guard cells outside a non-periodic boundary
    // are not checked (their values are not defined after x_shift_left())
    auto check_buffer = [&]( char const * what, bool const outside = true ) {
        gpu::device::memcpy_tohost( h_buffer.data(), g.buffer(), h_buffer.size() );
        int fails = 0;
        for( unsigned tz = 0; tz < lt.z; tz++ ) for( unsigned ty = 0; ty < lt.y; ty++ ) for( unsigned tx = 0; tx < lt.x; tx++ ) {
            int64_t const * buf = & h_buffer[ local_tid( tx, ty, tz ) * tile_vol ];
            uint3 const T = make_uint3( ts.x + tx, ts.y + ty, ts.z + tz );
            for( unsigned k = 0; k < E.z; k++ ) for( unsigned j = 0; j < E.y; j++ ) for( unsigned i = 0; i < E.x; i++ ) {
                int3 gx;
                bool const inside = map( T, i, j, k, gx );
                if ( ! inside && ! outside ) continue;
                int64_t const expected = inside ? value_at( cur, gx.x, gx.y, gx.z ) : 0;
                if ( buf[ ( k * E.y + j ) * E.x + i ] != expected ) fails++;
            }
        }
        CHECK( fails == 0, "%s: %d cells differ", what, fails );
    };

    // 3 point filters [1,2,1] along x, y and z
    if ( c.gc.x.lower > 0 && c.gc.x.upper > 0 && c.gc.y.lower > 0 && c.gc.y.upper > 0 &&
         c.gc.z.lower > 0 && c.gc.z.upper > 0 ) {
        int3 const dir[] = { make_int3(1,0,0), make_int3(0,1,0), make_int3(0,0,1) };
        char const * const name[] = { "kernel3_x", "kernel3_y", "kernel3_z" };
        for( int d = 0; d < 3; d++ ) {
            switch( d ) {
                case 0: g.kernel3_x( 1, 2, 1 ); break;
                case 1: g.kernel3_y( 1, 2, 1 ); break;
                case 2: g.kernel3_z( 1, 2, 1 ); break;
            }
            std::vector<int64_t> next( cur.size() );
            for( unsigned k = 0; k < G.z; k++ ) for( unsigned j = 0; j < G.y; j++ ) for( unsigned i = 0; i < G.x; i++ ) {
                next[ ( k * G.y + j ) * (size_t) G.x + i ] = 
                        value_at( cur, i - dir[d].x, j - dir[d].y, k - dir[d].z ) +
                    2 * value_at( cur, i, j, k ) +
                        value_at( cur, i + dir[d].x, j + dir[d].y, k + dir[d].z );
            }
            cur = next;
            check_buffer( name[d] );
        }

        // Separable filters [2,1,-1] (asymmetric, to catch direction errors)
        // along 2 and 3 directions, compared with 1D passes in x, y, z order
        unsigned const masks[] = { 3, 5, 6, 7 };
        char const * const sname[] = { "kernel3_xy", "kernel3_xz", "kernel3_yz", "kernel3_xyz" };
        for( int s = 0; s < 4; s++ ) {
            switch( masks[s] ) {
                case 3: g.kernel3_xy ( 2, 1, -1 ); break;
                case 5: g.kernel3_xz ( 2, 1, -1 ); break;
                case 6: g.kernel3_yz ( 2, 1, -1 ); break;
                case 7: g.kernel3_xyz( 2, 1, -1 ); break;
            }
            for( int d = 0; d < 3; d++ ) {
                if ( ! ( masks[s] & ( 1u << d ) ) ) continue;
                std::vector<int64_t> next( cur.size() );
                for( unsigned k = 0; k < G.z; k++ ) for( unsigned j = 0; j < G.y; j++ ) for( unsigned i = 0; i < G.x; i++ ) {
                    next[ ( k * G.y + j ) * (size_t) G.x + i ] = 
                        2 * value_at( cur, i - dir[d].x, j - dir[d].y, k - dir[d].z ) +
                            value_at( cur, i, j, k ) -
                            value_at( cur, i + dir[d].x, j + dir[d].y, k + dir[d].z );
                }
                cur = next;
            }
            check_buffer( sname[s] );
        }
    }

    // Left shifts along x, by 1 up to gc.x.upper cells
    for( unsigned shift = 1; shift <= c.gc.x.upper; shift++ ) {
        g.x_shift_left( shift );
        std::vector<int64_t> next( cur.size() );
        for( unsigned k = 0; k < G.z; k++ ) for( unsigned j = 0; j < G.y; j++ ) for( unsigned i = 0; i < G.x; i++ )
            next[ ( k * G.y + j ) * (size_t) G.x + i ] = value_at( cur, i + shift, j, k );
        cur = next;
        check_buffer( "x_shift_left", false );
    }

    // --- 2. add_from_gc ---
    // Expected values: sum over all global tiles / buffer positions mapping to each cell
    std::vector<int64_t> expected( (size_t) G.x * G.y * G.z, 0 );
    uint3 const GT = c.ntiles;
    for( unsigned tz = 0; tz < GT.z; tz++ ) for( unsigned ty = 0; ty < GT.y; ty++ ) for( unsigned tx = 0; tx < GT.x; tx++ ) {
        int64_t const tid = ( tz * GT.y + ty ) * GT.x + tx;
        for( unsigned k = 0; k < E.z; k++ ) for( unsigned j = 0; j < E.y; j++ ) for( unsigned i = 0; i < E.x; i++ ) {
            int3 gx;
            if ( map( make_uint3( tx, ty, tz ), i, j, k, gx ) )
                expected[ ( gx.z * G.y + gx.y ) * (size_t) G.x + gx.x ] += buffer_value( tid, ( k * E.y + j ) * E.x + i );
        }
    }

    for( unsigned tz = 0; tz < lt.z; tz++ ) for( unsigned ty = 0; ty < lt.y; ty++ ) for( unsigned tx = 0; tx < lt.x; tx++ ) {
        int64_t * buf = & h_buffer[ local_tid( tx, ty, tz ) * tile_vol ];
        int64_t const tid = ( ( ts.z + tz ) * GT.y + ts.y + ty ) * GT.x + ts.x + tx;
        for( unsigned p = 0; p < E.x * E.y * E.z; p++ ) buf[p] = buffer_value( tid, p );
    }
    gpu::host::memcpy_todevice( g.buffer(), h_buffer.data(), h_buffer.size() );

    g.add_from_gc();

    g.gather( d_data );
    gpu::device::memcpy_tohost( h_out.data(), d_data, ncells );
    for( unsigned k = 0; k < L.z; k++ ) for( unsigned j = 0; j < L.y; j++ ) for( unsigned i = 0; i < L.x; i++ ) {
        size_t const gidx = ( ( l0.z + k ) * G.y + l0.y + j ) * (size_t) G.x + l0.x + i;
        int64_t const v = h_out[ (k * L.y + j) * L.x + i ];
        CHECK( v == expected[ gidx ], "add_from_gc local cell (%u,%u,%u): %ld expected %ld",
            i, j, k, (long) v, (long) expected[gidx] );
    }

    gpu::device::free( d_data );

    // --- 3. tiled3d_vec3 ---
    grid::tiled3d_vec3<float> v( c.ntiles, c.tile_dims, c.gc, part );
    std::vector<float> h_x( ncells ), h_y( ncells ), h_z( ncells );
    for( size_t i = 0; i < ncells; i++ ) { h_x[i] = h_in[i]; h_y[i] = -h_in[i]; h_z[i] = 0.5f * h_in[i]; }

    float * d_x = gpu::device::malloc<float>( ncells );
    float * d_y = gpu::device::malloc<float>( ncells );
    float * d_z = gpu::device::malloc<float>( ncells );
    gpu::host::memcpy_todevice( d_x, h_x.data(), ncells );
    gpu::host::memcpy_todevice( d_y, h_y.data(), ncells );
    gpu::host::memcpy_todevice( d_z, h_z.data(), ncells );

    v.zero();
    v.scatter( d_x, d_y, d_z, 2.0f );
    v.gather( d_x, d_y, d_z );

    std::vector<float> o_x( ncells ), o_y( ncells ), o_z( ncells ), o_fy( ncells );
    gpu::device::memcpy_tohost( o_x.data(), d_x, ncells );
    gpu::device::memcpy_tohost( o_y.data(), d_y, ncells );
    gpu::device::memcpy_tohost( o_z.data(), d_z, ncells );
    v.gather( fcomp::y, d_y );
    gpu::device::memcpy_tohost( o_fy.data(), d_y, ncells );

    bool ok = true;
    for( size_t i = 0; i < ncells; i++ ) {
        ok = ok && ( o_x[i] == 2 * h_x[i] ) && ( o_y[i] == 2 * h_y[i] ) && ( o_z[i] == 2 * h_z[i] );
        ok = ok && ( o_fy[i] == 2 * h_y[i] );
    }
    CHECK( ok, "tiled3d_vec3 scatter / gather" );

    // Guard cells of the vec3 grid (y component)
    std::vector<float3> h_vbuffer( v.buffer_size() );
    gpu::device::memcpy_tohost( h_vbuffer.data(), v.buffer(), h_vbuffer.size() );
    for( unsigned tz = 0; tz < lt.z; tz++ ) for( unsigned ty = 0; ty < lt.y; ty++ ) for( unsigned tx = 0; tx < lt.x; tx++ ) {
        float3 const * buf = & h_vbuffer[ local_tid( tx, ty, tz ) * v.tile_vol ];
        uint3 const T = make_uint3( ts.x + tx, ts.y + ty, ts.z + tz );
        for( unsigned k = 0; k < E.z; k++ ) for( unsigned j = 0; j < E.y; j++ ) for( unsigned i = 0; i < E.x; i++ ) {
            int3 gx;
            bool const in = map( T, i, j, k, gx );
            float const cv = in ? cell_value( gx, G ) : 0;
            float3 const val = buf[ ( k * E.y + j ) * E.x + i ];
            CHECK( val.x == 2.0f * cv && val.y == -2.0f * cv && val.z == cv, "tiled3d_vec3 copy_to_gc" );
        }
    }

    // add_from_gc of the vec3 grid (distinct values on every component of
    // every buffer cell; all sums are exact in single precision)
    {
        auto comp_value = []( int64_t const bv, int const fc ) -> int64_t {
            return ( fc == 0 ) ? bv : ( ( fc == 1 ) ? -bv : ( bv * 3 ) % 1001 + 1 );
        };
        std::vector<int64_t> vexp( 3 * (size_t) G.x * G.y * G.z, 0 );
        uint3 const GT = c.ntiles;
        for( unsigned tz = 0; tz < GT.z; tz++ ) for( unsigned ty = 0; ty < GT.y; ty++ ) for( unsigned tx = 0; tx < GT.x; tx++ ) {
            int64_t const tid = ( tz * GT.y + ty ) * GT.x + tx;
            for( unsigned k = 0; k < E.z; k++ ) for( unsigned j = 0; j < E.y; j++ ) for( unsigned i = 0; i < E.x; i++ ) {
                int3 gx;
                if ( map( make_uint3( tx, ty, tz ), i, j, k, gx ) ) {
                    int64_t const bv = buffer_value( tid, ( k * E.y + j ) * E.x + i );
                    size_t const gidx = ( gx.z * G.y + gx.y ) * (size_t) G.x + gx.x;
                    for( int fc = 0; fc < 3; fc++ ) vexp[ 3 * gidx + fc ] += comp_value( bv, fc );
                }
            }
        }

        for( unsigned tz = 0; tz < lt.z; tz++ ) for( unsigned ty = 0; ty < lt.y; ty++ ) for( unsigned tx = 0; tx < lt.x; tx++ ) {
            float3 * buf = & h_vbuffer[ local_tid( tx, ty, tz ) * v.tile_vol ];
            int64_t const tid = ( ( ts.z + tz ) * GT.y + ts.y + ty ) * GT.x + ts.x + tx;
            for( unsigned p = 0; p < E.x * E.y * E.z; p++ ) {
                int64_t const bv = buffer_value( tid, p );
                buf[p] = make_float3( comp_value( bv, 0 ), comp_value( bv, 1 ), comp_value( bv, 2 ) );
            }
        }
        gpu::host::memcpy_todevice( v.buffer(), h_vbuffer.data(), h_vbuffer.size() );

        v.add_from_gc();

        v.gather( d_x, d_y, d_z );
        gpu::device::memcpy_tohost( o_x.data(), d_x, ncells );
        gpu::device::memcpy_tohost( o_y.data(), d_y, ncells );
        gpu::device::memcpy_tohost( o_z.data(), d_z, ncells );
        size_t bad = 0;
        for( unsigned k = 0; k < L.z; k++ ) for( unsigned j = 0; j < L.y; j++ ) for( unsigned i = 0; i < L.x; i++ ) {
            size_t const gidx = ( ( l0.z + k ) * G.y + l0.y + j ) * (size_t) G.x + l0.x + i;
            size_t const lidx = (k * L.y + j) * L.x + i;
            bad += ( o_x[lidx] != vexp[ 3 * gidx ] ) || ( o_y[lidx] != vexp[ 3 * gidx + 1 ] ) || ( o_z[lidx] != vexp[ 3 * gidx + 2 ] );
        }
        CHECK( bad == 0, "tiled3d_vec3 add_from_gc: %zu cells differ", bad );
    }

    gpu::device::free( d_z );
    gpu::device::free( d_y );
    gpu::device::free( d_x );
}

/**
 * @brief Tests grid::tiled3d / grid::tiled3d_vec3 on all partitions,
 *        periodic boundaries and several tile / guard cell layouts
 */
int test_tiled3d() {
    test_header( __func__ );

    // Guard cells (lower + upper must not exceed the tile size)
    std::vector< bounds_3d<unsigned int> > gcs;
    {   bounds_3d<unsigned int> a; a.x = {1,2}; a.y = {2,1}; a.z = {1,1}; gcs.push_back(a); }
    {   bounds_3d<unsigned int> b; b.x = {0,1}; b.y = {1,0}; b.z = {2,2}; gcs.push_back(b); }
    gcs.push_back( bounds_3d<unsigned int>(0) );
    uint3 const tile_dims[] = { make_uint3( 4, 3, 5 ), make_uint3( 3, 2, 4 ), make_uint3( 2, 2, 2 ) };

    int nconfig = 0;
    for_all_partitions( [&]( uint3 const dims ) {
        for( int p = 0; p < 8; p++ ) for( int ig = 0; ig < 3; ig++ ) {
            grid_config c;
            c.pdims     = dims;
            c.periodic  = make_int3( p & 1, (p >> 1) & 1, (p >> 2) & 1 );
            // Uneven number of tiles per node, at least 1 tile per node
            c.ntiles    = make_uint3( dims.x + 2, dims.y + 1, dims.z + 2 );
            c.tile_dims = tile_dims[ig];
            c.gc        = gcs[ig];
            test_tiled3d_config( c );
            nconfig++;
        }
    });

    return test_result( __func__, nconfig );
}

/**
 * @brief Saves a tiled3d grid and one component of a tiled3d_vec3 grid
 *
 * @note Writes "test3d.zdf" and "vec3d-z-000000.zdf", partitioned along x.
 *       Both hold 1 + i + nx * ( j + ny * k ) (the vec3 file with a minus
 *       sign) and can be checked with the zdf Python module
 */
void test_save() {
    test_header( __func__ );
    int const size = mpi::size();

    mpi::cart3d part( make_uint3( size, 1, 1 ) );
    bounds_3d<unsigned int> gc; gc.x = {1,2}; gc.y = {1,2}; gc.z = {1,2};
    uint3 const ntiles = make_uint3( size + 1, 2, 3 );
    uint3 const tile_dims = make_uint3( 4, 3, 5 );

    grid::tiled3d<float> g( ntiles, tile_dims, gc, part );
    uint3 const L = g.get_local_dims(), G = g.get_global_dims();
    int3 const l0 = make_int3( g.get_local_tile_start().x * tile_dims.x, 0, 0 );

    size_t const ncells = (size_t) L.x * L.y * L.z;
    std::vector<float> h_in( ncells );
    for( unsigned k = 0; k < L.z; k++ ) for( unsigned j = 0; j < L.y; j++ ) for( unsigned i = 0; i < L.x; i++ )
        h_in[ (k * L.y + j) * L.x + i ] = cell_value( make_int3( l0.x + i, j, k ), G );
    float * d_in = gpu::device::malloc<float>( ncells );
    gpu::host::memcpy_todevice( d_in, h_in.data(), ncells );

    g.scatter( d_in );
    g.name = "test3d";
    g.save( "test3d.zdf" );

    grid::tiled3d_vec3<float> v( ntiles, tile_dims, gc, part );
    v.scatter( d_in, d_in, d_in, -1.0f );

    zdf::grid_axis axis[3];
    char const * names[] = { "x", "y", "z" };
    for( int i = 0; i < 3; i++ ) {
        axis[i] = zdf::grid_axis {
            .name  = (char *) names[i],
            .min   = 0.0,
            .max   = 1.0 * ( i == 0 ? G.x : ( i == 1 ? G.y : G.z ) ),
            .label = (char *) names[i],
            .units = (char *) "c/\\omega_n"
        };
    }
    zdf::grid_info info = {
        .name  = (char *) "vec3d-z",
        .label = (char *) "V_z",
        .units = (char *) "a.u.",
        .axis  = axis
    };
    zdf::iteration iter = { .n = 0, .t = 0, .time_units = (char *) "1/\\omega_n" };
    v.save( fcomp::z, info, iter, "." );

    gpu::device::free( d_in );

    if ( mpi::root() ) std::cout << "  wrote test3d.zdf and vec3d-z-000000.zdf\n";
}

namespace kernel {

/**
 * @brief Sets every cell of a tile to the global index of the tile
 * 
 * @note Launch with grid( local_ntiles.x, local_ntiles.y, local_ntiles.z )
 */
__global__
void test_tiled( 
    grid::tiled3d_view<float> tiles,
    uint3 const global_ntiles )
{
    const uint3 tile_idx = make_uint3( blockIdx.x, blockIdx.y, blockIdx.z );
    auto * const __restrict__ tile_data = tiles.tile_data( tile_idx );

    const float tile_val = 
        ( ( tiles.local_tile_start.z + tile_idx.z ) * global_ntiles.y + 
            tiles.local_tile_start.y + tile_idx.y ) * global_ntiles.x + 
        ( tiles.local_tile_start.x + tile_idx.x );

    const auto tile_dims = tiles.tile_dims;
    for( unsigned int idx = gpu::block::thread_rank(); 
        idx < tile_dims.z * tile_dims.y * tile_dims.x; 
        idx += gpu::block::num_threads() ) {
        const auto ix = idx % tile_dims.x;
        const auto iy = ( idx / tile_dims.x ) % tile_dims.y;
        const auto iz = idx / ( tile_dims.x * tile_dims.y );
        tile_data[ iz * tiles.tile_zstride() + iy * tiles.tile_ystride() + ix ] = tile_val;
    }
}

} // namespace kernel

/**
 * @brief 3D version of em2ds test_tiled_grid(), for visual inspection
 * 
 * @note Sets every tile to its global index, then exchanges guard cells,
 *       shifts the grid left by 10 cells (1 cell at a time) and applies a
 *       [1,2,1] filter along x, y and z. The result is saved to
 *       "test_tiled_grid.zdf" and can be viewed with e.g.
 * 
 *          import visxd as vis
 *          vis.grid3d( "test_tiled_grid.zdf", axis = 'z' )
 * 
 *       The partition is chosen by MPI_Dims_create(), so the test runs on
 *       any number of processes.
 */
void test_tiled_grid( ) {
    test_header( __func__ );

    // Parallel partition
    int pdims[3] = {0,0,0};
    MPI_Dims_create( mpi::size(), 3, pdims );
    uint3 const partition = make_uint3( pdims[0], pdims[1], pdims[2] );

    // Global number of tiles (at least 1 per node along each direction)
    uint3 const global_ntiles = make_uint3( 
        std::max( 4u, partition.x ), std::max( 4u, partition.y ), std::max( 4u, partition.z ) );
    uint3 const tile_dims = make_uint3( 8, 8, 8 );

    bounds_3d<unsigned int> gc;
    gc.x = {1,2};
    gc.y = {1,2};
    gc.z = {1,2};

    mpi::cart3d parallel( partition );
    if ( mpi::root() ) {
        std::cout << "  partition " << partition << ", " << global_ntiles 
                  << " tiles of " << tile_dims << " cells\n";
    }

    grid::tiled3d<float> data( global_ntiles, tile_dims, gc, parallel );
    data.name = "Test grid";

    // Get local number of tiles
    const auto ntiles = data.get_local_ntiles();

    data.zero( );

    dim3 grid( ntiles.x, ntiles.y, ntiles.z );
    dim3 block( 64 );
    kernel::test_tiled <<< grid, block >>> ( data.view(), global_ntiles );

    data.add_from_gc();
    data.copy_to_gc();

    for( auto i = 0; i < 10; i++) {
        data.x_shift_left( 1 );
    }

    data.kernel3_x( 1.f, 2.f, 1.f );
    data.kernel3_y( 1.f, 2.f, 1.f );
    data.kernel3_z( 1.f, 2.f, 1.f );

    data.save( "test_tiled_grid.zdf" );
    gpu::device::check();

    if ( mpi::root() ) std::cout << "  wrote test_tiled_grid.zdf\n";
}

// -----------------------------------------------------------------------------
// Particles (step 2a): tile helpers and counts
// -----------------------------------------------------------------------------

/**
 * @brief Integer hash (lowbias32), used to generate test particle data
 */
__host__ __device__
uint32_t hash32( uint32_t x ) {
    x ^= x >> 16; x *= 0x7feb352dU;
    x ^= x >> 15; x *= 0x846ca68bU;
    x ^= x >> 16;
    return x;
}

/**
 * @brief Number of test particles in global tile `gtid`
 *
 * @note Some tiles are empty and some have more particles than a warp
 */
int test_tile_np( int const gtid ) {
    uint32_t const h = hash32( 2 * gtid + 1 );
    if ( h % 5 == 0 ) return 0;
    if ( ( h >> 4 ) % 6 == 0 ) return 40 + ( h >> 8 ) % 100;
    return 1 + ( h >> 8 ) % 24;
}

/**
 * @brief Test particle `j` of global tile `gtid`
 *
 * @note About half of the particles have moved out of the tile (cell index
 *       -1 or tile_dims along some direction), so that all 27 directions
 *       occur. u holds a unique particle id (u.x), the global tile id (u.y)
 *       and `j` (u.z)
 */
part3d::particle_t test_particle( int const gtid, int const j, uint3 const tile_dims ) {
    uint32_t const h0 = hash32( 0x9e3779b9U * ( gtid + 1 ) + 3 * j );
    uint32_t const h1 = hash32( h0 ^ 0x5bd1e995U );
    uint32_t const h2 = hash32( h1 ^ 0x1b873593U );
    auto coord = [&]( uint32_t h, unsigned n ) -> int {
        // ~ 1/4 of the particles leave the tile along each direction
        if ( h & 3 ) return h % n;
        return ( h & 4 ) ? int(n) : -1;
    };
    part3d::particle_t p;
    p.ix = make_int3( coord( h0, tile_dims.x ), coord( h1, tile_dims.y ), coord( h2, tile_dims.z ) );
    p.x  = make_float3( ( ( h0 >> 20 ) & 0xff ) / 256.f - 0.5f, 
                        ( ( h1 >> 20 ) & 0xff ) / 256.f - 0.5f,
                        ( ( h2 >> 20 ) & 0xff ) / 256.f - 0.5f );
    p.u  = make_float3( float( gtid * 1024 + j ), float( gtid ), float( j ) );
    return p;
}

/**
 * @brief Expected edge tile layout (independent of part_tiles3d.cuh)
 *
 * @note Edge tiles are grouped by direction (dir = (dz+1)*9 + (dy+1)*3 +
 *       (dx+1), local direction 13 excluded) and indexed by the tile
 *       coordinates along the directions with no shift, x fastest
 */
struct test_edge_layout {
    int start[27];
    int size[27];
    int total;
    int3 n;

    test_edge_layout( uint3 const ntiles ) : n( make_int3( ntiles.x, ntiles.y, ntiles.z ) ) {
        total = 0;
        for( int dir = 0; dir < 27; dir++ ) {
            int const d[3] = { dir % 3 - 1, ( dir / 3 ) % 3 - 1, dir / 9 - 1 };
            int sz = 1;
            if ( d[0] == 0 ) sz *= n.x;
            if ( d[1] == 0 ) sz *= n.y;
            if ( d[2] == 0 ) sz *= n.z;
            if ( dir == 13 ) sz = 0;
            start[dir] = total; size[dir] = sz; total += sz;
        }
    }

    /// @brief Edge tile index (relative to the first edge tile) for local tile coordinates c and node shift s
    int index( int3 const c, int3 const s ) const {
        int const dir = ( s.z + 1 ) * 9 + ( s.y + 1 ) * 3 + ( s.x + 1 );
        int k = 0, stride = 1;
        if ( s.x == 0 ) { k += c.x * stride; stride *= n.x; }
        if ( s.y == 0 ) { k += c.y * stride; stride *= n.y; }
        if ( s.z == 0 ) { k += c.z * stride; }
        return start[ dir ] + k;
    }
};

/**
 * @brief Tests the first stage of the 3D tile sort for a single configuration
 *
 * @details Fills a particle buffer with deterministic test data, runs
 *          bnd_check(), particle_sort::exchange_np() and update_tile_info()
 *          and checks all the results against a (global) host calculation:
 *
 *          + sort.npt, sort.nidx, sort.idx (particles leaving each tile)
 *          + sort.new_np (local and edge tiles)
 *          + number of particles per outgoing / incoming message
 *          + tile offsets of the sorted buffer (with and without extra space)
 *            i.e. the final number of particles in each local tile, which
 *            is computed from the global tile ownership only
 *          + local_np(), global_np(), tile_np_max() and validate()
 */
void test_part_counts_config( uint3 const pdims, int3 const pperiodic, int3 const periodic,
    uint3 const global_ntiles, uint3 const tile_dims ) {

    mpi::cart3d parallel( pdims, pperiodic );
    int const rank = parallel.get_rank();
    int const size = parallel.get_size();

    // Global tile ownership
    uint3 lnt, lstart;
    parallel.grid_local( global_ntiles, lnt, lstart );
    std::vector<int> all_info( 6 * size );
    {
        int const info[6] = { (int) lstart.x, (int) lstart.y, (int) lstart.z, (int) lnt.x, (int) lnt.y, (int) lnt.z };
        MPI_Allgather( info, 6, MPI_INT, all_info.data(), 6, MPI_INT, parallel.get_comm() );
    }

    int const G = global_ntiles.x * global_ntiles.y * global_ntiles.z;
    auto gtid = [&]( int3 g ) { return ( g.z * (int) global_ntiles.y + g.y ) * (int) global_ntiles.x + g.x; };
    std::vector<int> owner( G ), owner_lid( G );
    std::vector<int3> owner_lc( G );
    for( int r = 0; r < size; r++ ) {
        int const * in = &all_info[ 6 * r ];
        for( int k = 0; k < in[5]; k++ ) for( int j = 0; j < in[4]; j++ ) for( int i = 0; i < in[3]; i++ ) {
            int const t = gtid( make_int3( in[0] + i, in[1] + j, in[2] + k ) );
            owner[t] = r;
            owner_lc[t] = make_int3( i, j, k );
            owner_lid[t] = ( k * in[4] + j ) * in[3] + i;
        }
    }

    int const nlocal = lnt.x * lnt.y * lnt.z;
    test_edge_layout const edge( lnt );
    int const nall = nlocal + edge.total;

    CHECK( part3d::local_tiles( lnt ) == nlocal, "local_tiles" );
    CHECK( part3d::msg_tiles( lnt ) == edge.total, "msg_tiles %d, expected %d", part3d::msg_tiles( lnt ), edge.total );
    for( int dir = 0; dir < 27; dir++ ) {
        int3 const n = make_int3( lnt.x, lnt.y, lnt.z );
        CHECK( part3d::edge_ntiles( dir, n ) == edge.size[dir], "edge_ntiles( %d )", dir );
        CHECK( part3d::edge_tile_start( dir, n ) == edge.start[dir], "edge_tile_start( %d )", dir );
    }

    // Local particle data
    std::vector<int> h_np( nall, 0 ), h_off( nall, 0 );
    std::vector< part3d::particle_t > h_part;
    for( int lid = 0; lid < nlocal; lid++ ) {
        int3 const lc = part3d::tile_coords( lid, make_int3( lnt.x, lnt.y, lnt.z ) );
        int const t = gtid( make_int3( lstart.x + lc.x, lstart.y + lc.y, lstart.z + lc.z ) );
        h_off[lid] = h_part.size();
        h_np[lid]  = test_tile_np( t );
        for( int j = 0; j < h_np[lid]; j++ ) h_part.push_back( test_particle( t, j, tile_dims ) );
    }
    int const np_local = h_part.size();
    for( int i = nlocal; i < nall; i++ ) h_off[i] = np_local;

    // Expected values
    std::vector<int> exp_npt( 27 * nlocal, 0 ), exp_nidx( nlocal, 0 );
    std::vector< std::vector<int> > exp_idx( nlocal );
    std::vector<int> exp_new_np( nall, 0 );     // particles from this node only
    std::vector<int> exp_final( nlocal, 0 );    // particles from all nodes
    int exp_send[27] = {0}, exp_recv[27] = {0};
    int exp_max = 0;
    uint64_t exp_global = 0;

    int const gn[3]  = { (int) global_ntiles.x, (int) global_ntiles.y, (int) global_ntiles.z };
    int const pd[3]  = { (int) pdims.x, (int) pdims.y, (int) pdims.z };
    int const per[3] = { periodic.x, periodic.y, periodic.z };
    int const td[3]  = { (int) tile_dims.x, (int) tile_dims.y, (int) tile_dims.z };

    for( int t = 0; t < G; t++ ) {
        int3 const g3 = make_int3( t % gn[0], ( t / gn[0] ) % gn[1], t / ( gn[0] * gn[1] ) );
        int const g[3] = { g3.x, g3.y, g3.z };
        int const o = owner[t];
        int const * oin = &all_info[ 6 * o ];
        int const np = test_tile_np( t );
        exp_global += np;
        if ( o == rank && np > exp_max ) exp_max = np;

        for( int j = 0; j < np; j++ ) {
            part3d::particle_t const p = test_particle( t, j, tile_dims );
            int const ix[3] = { p.ix.x, p.ix.y, p.ix.z };
            int s[3], dg[3];
            bool dropped = false;
            for( int a = 0; a < 3; a++ ) {
                s[a] = ( ix[a] >= td[a] ) - ( ix[a] < 0 );
                dg[a] = g[a] + s[a];
                if ( dg[a] < 0 || dg[a] >= gn[a] ) {
                    if ( per[a] ) dg[a] = ( dg[a] + gn[a] ) % gn[a];
                    else dropped = true;
                }
            }
            int const dir = ( s[2] + 1 ) * 9 + ( s[1] + 1 ) * 3 + ( s[0] + 1 );

            if ( o == rank ) {
                int const lid = owner_lid[t];
                exp_npt[ 27 * lid + dir ]++;
                if ( dir != 13 ) { exp_nidx[lid]++; exp_idx[lid].push_back( j ); }
            }
            if ( dropped ) continue;

            int const dt = gtid( make_int3( dg[0], dg[1], dg[2] ) );
            if ( owner[dt] == rank ) exp_final[ owner_lid[dt] ]++;

            if ( o == rank ) {
                if ( owner[dt] == rank ) {
                    exp_new_np[ owner_lid[dt] ]++;
                } else {
                    // Node shift and local coordinates (on the source node)
                    int3 const lc = owner_lc[t];
                    int const c[3] = { lc.x, lc.y, lc.z };
                    int rs[3], dc[3];
                    for( int a = 0; a < 3; a++ ) {
                        int const n = oin[ 3 + a ];
                        dc[a] = c[a] + s[a];
                        if ( pd[a] == 1 ) { dc[a] = ( dc[a] + n ) % n; rs[a] = 0; }
                        else rs[a] = ( dc[a] >= n ) - ( dc[a] < 0 );
                    }
                    int const rdir = ( rs[2] + 1 ) * 9 + ( rs[1] + 1 ) * 3 + ( rs[0] + 1 );
                    CHECK( rdir != 13, "particle leaving node with no node shift" );
                    exp_new_np[ nlocal + edge.index( make_int3( dc[0], dc[1], dc[2] ), make_int3( rs[0], rs[1], rs[2] ) ) ]++;
                    exp_send[ rdir ]++;
                }
            } else if ( owner[dt] == rank ) {
                // Incoming particle, direction seen from the destination node
                int3 const dl = owner_lc[dt];
                int const c[3] = { dl.x, dl.y, dl.z };
                int rs[3];
                for( int a = 0; a < 3; a++ ) {
                    int const n = all_info[ 6 * rank + 3 + a ];
                    int const sc = c[a] - s[a];
                    rs[a] = ( pd[a] == 1 ) ? 0 : ( sc >= n ) - ( sc < 0 );
                }
                exp_recv[ ( rs[2] + 1 ) * 9 + ( rs[1] + 1 ) * 3 + ( rs[0] + 1 ) ]++;
            }
        }
    }

    // Particle buffer
    uint32_t const max_part = np_local + 64;
    part3d::particles part( global_ntiles, tile_dims, max_part, parallel, periodic );
    CHECK( part.get_local_ntiles() == lnt, "local ntiles" );
    CHECK( part.get_local_tile_start() == lstart, "local tile start" );

    {
        auto v = part.view();
        std::vector<int3> h_ix( np_local );
        std::vector<float3> h_x( np_local ), h_u( np_local );
        for( int i = 0; i < np_local; i++ ) { h_ix[i] = h_part[i].ix; h_x[i] = h_part[i].x; h_u[i] = h_part[i].u; }
        gpu::host::memcpy_todevice( v.ix, h_ix.data(), np_local );
        gpu::host::memcpy_todevice( v.x,  h_x.data(),  np_local );
        gpu::host::memcpy_todevice( v.u,  h_u.data(),  np_local );
        gpu::host::memcpy_todevice( v.tile_np, h_np.data(), nall );
        gpu::host::memcpy_todevice( v.tile_offset, h_off.data(), nall );
    }

    // Local boundaries
    {
        auto const bnd = part.get_local_bnd();
        int3 const c = parallel.get_coords();
        int const cc[3] = { c.x, c.y, c.z };
        part3d::bnd_t::type const lo[3] = { bnd.x.lower, bnd.y.lower, bnd.z.lower };
        part3d::bnd_t::type const up[3] = { bnd.x.upper, bnd.y.upper, bnd.z.upper };
        for( int a = 0; a < 3; a++ ) {
            part3d::bnd_t::type el, eu;
            if ( pd[a] == 1 ) {
                el = eu = per[a] ? part3d::bnd_t::periodic : part3d::bnd_t::none;
            } else {
                el = ( per[a] || cc[a] > 0 ) ? part3d::bnd_t::comm : part3d::bnd_t::none;
                eu = ( per[a] || cc[a] < pd[a] - 1 ) ? part3d::bnd_t::comm : part3d::bnd_t::none;
            }
            CHECK( lo[a] == el && up[a] == eu, "local_bnd axis %d: (%d,%d), expected (%d,%d)", a, lo[a], up[a], el, eu );
        }
    }

    CHECK( part.local_np() == (uint32_t) np_local, "local_np() = %u, expected %d", part.local_np(), np_local );
    {
        uint64_t const gnp = part.global_np( true );
        CHECK( gnp == exp_global, "global_np( true ) = %lu, expected %lu", (unsigned long) gnp, (unsigned long) exp_global );
    }
    CHECK( part.tile_np_max() == (uint32_t) exp_max, "tile_np_max() = %u, expected %d", part.tile_np_max(), exp_max );
    // validate() prints a message on every node, so only run it once
    static bool validated = false;
    if ( ! validated ) { part.validate( "test_part_counts", 1 ); validated = true; }

    // Sort
    part3d::particle_sort sort( lnt, max_part, parallel, periodic );
    for( int dir = 0; dir < 27; dir++ ) {
        int sx, sy, sz;
        part3d::edge_shift_dir( dir, sx, sy, sz );
        CHECK( part3d::edge_dir_shift( sx, sy, sz ) == dir, "edge_dir_shift / edge_shift_dir" );
    }

    sort.reset();
    part3d::bnd_check( part.view(), sort.view(), part.get_local_bnd() );
    sort.exchange_np();

    // Check bnd_check() results
    {
        auto sv = sort.view();
        std::vector<int> h_npt( 27 * nlocal ), h_nidx( nlocal ), h_new_np( nall ), h_idx( np_local + 1 );
        gpu::device::memcpy_tohost( h_npt.data(), sv.npt, 27 * nlocal );
        gpu::device::memcpy_tohost( h_nidx.data(), sv.nidx, nlocal );
        gpu::device::memcpy_tohost( h_new_np.data(), sv.new_np, nall );
        if ( np_local > 0 ) gpu::device::memcpy_tohost( h_idx.data(), sv.idx, np_local );

        int bad_npt = 0, bad_idx = 0, bad_new = 0;
        for( int i = 0; i < 27 * nlocal; i++ ) bad_npt += ( h_npt[i] != exp_npt[i] );
        for( int lid = 0; lid < nlocal; lid++ ) {
            if ( h_nidx[lid] != exp_nidx[lid] ) { bad_idx++; continue; }
            std::vector<int> got( &h_idx[ h_off[lid] ], &h_idx[ h_off[lid] ] + h_nidx[lid] );
            std::sort( got.begin(), got.end() );
            bad_idx += ( got != exp_idx[lid] );
        }
        for( int i = 0; i < nall; i++ ) bad_new += ( h_new_np[i] != exp_new_np[i] );
        CHECK( bad_npt == 0, "npt: %d wrong values", bad_npt );
        CHECK( bad_idx == 0, "nidx / idx: %d wrong tiles", bad_idx );
        CHECK( bad_new == 0, "new_np: %d wrong values", bad_new );

        int h_send[27], h_recv[27];
        gpu::device::memcpy_tohost( h_send, sort.send.d_msg_np, 27 );
        gpu::device::memcpy_tohost( h_recv, sort.recv.d_msg_np, 27 );
        for( int dir = 0; dir < 27; dir++ ) {
            CHECK( h_send[dir] == exp_send[dir], "send msg_np[%d] = %d, expected %d", dir, h_send[dir], exp_send[dir] );
            CHECK( h_recv[dir] == exp_recv[dir], "recv msg_np[%d] = %d, expected %d", dir, h_recv[dir], exp_recv[dir] );
        }
    }

    // Check update_tile_info(), without and with extra space
    part3d::particles tmp( global_ntiles, tile_dims, max_part, parallel, periodic );
    int * d_extra = gpu::device::malloc<int>( nlocal );
    gpu::device::var<uint32_t> dev_np;
    std::vector<int> h_extra( nlocal );
    for( int i = 0; i < nlocal; i++ ) h_extra[i] = ( 7 * i + rank ) % 5;
    gpu::host::memcpy_todevice( d_extra, h_extra.data(), nlocal );

    for( int use_extra = 0; use_extra < 2; use_extra++ ) {
        // Make sure tile_np is overwritten
        gpu::device::set( tmp.get_tile_np(), nall, -1 );
        
        size_t scan_bytes;
        void * scan_tmp = tmp.get_scan_tmp( scan_bytes );
        uint32_t const total = part3d::update_tile_info( tmp.view(), sort, dev_np, scan_tmp, scan_bytes, use_extra ? d_extra : nullptr );

        std::vector<int> exp_off( nall );
        int sum = 0;
        for( int i = 0; i < nall; i++ ) {
            exp_off[i] = sum;
            sum += ( i < nlocal ) ? exp_final[i] + ( use_extra ? h_extra[i] : 0 ) : exp_new_np[i];
        }

        std::vector<int> off( nall ), np( nall );
        gpu::device::memcpy_tohost( off.data(), tmp.get_tile_offset(), nall );
        gpu::device::memcpy_tohost( np.data(), tmp.get_tile_np(), nall );

        int bad_off = 0, bad_np = 0;
        for( int i = 0; i < nall; i++ ) { bad_off += ( off[i] != exp_off[i] ); bad_np += ( np[i] != 0 ); }
        CHECK( total == (uint32_t) sum, "update_tile_info() total = %u, expected %d (extra = %d)", total, sum, use_extra );
        CHECK( bad_off == 0, "tile_offset: %d wrong values (extra = %d)", bad_off, use_extra );
        CHECK( bad_np == 0, "tile_np not zeroed: %d values (extra = %d)", bad_np, use_extra );
    }

    // Particle conservation: final count + dropped == global total
    {
        uint64_t fin = 0;
        for( auto v : exp_final ) fin += v;
        MPI_Allreduce( MPI_IN_PLACE, &fin, 1, MPI_UINT64_T, MPI_SUM, parallel.get_comm() );
        if ( periodic.x && periodic.y && periodic.z ) 
            CHECK( fin == exp_global, "particles not conserved (%lu, %lu)", (unsigned long) fin, (unsigned long) exp_global );
    }

    gpu::device::free( d_extra );
}

/**
 * @brief Tests the first stage of the 3D tile sort (bnd_check(),
 *        exchange_np(), update_tile_info()) on all partitions and periodic
 *        boundaries
 *
 * @note  Also tests non-periodic particle boundaries on a periodic
 *        partition (moving window) and tile grids with a single tile per
 *        node along y
 */
int test_part_counts() {
    test_header( __func__ );
    int nconfig = 0;

    uint3 const tile_dims = make_uint3( 3, 2, 4 );

    for_all_partitions( [&]( uint3 const dims ) {
        for( int p = 0; p < 8; p++ ) for( int q = 0; q < 2; q++ ) for( int g = 0; g < 2; g++ ) {
            int3 const per  = make_int3( p & 1, (p >> 1) & 1, (p >> 2) & 1 );
            int3 const pper = q ? make_int3( 1, 1, 1 ) : per;
            uint3 const ntiles = g ? make_uint3( 2 * dims.x + 1, dims.y, 2 * dims.z + 1 ) :
                                     make_uint3( dims.x + 2, dims.y + 1, dims.z + 2 );
            test_part_counts_config( dims, pper, per, ntiles, tile_dims );
            nconfig++;
        }
    });

    return test_result( __func__, nconfig );
}

// -----------------------------------------------------------------------------
// Particles (step 2b/2c): tile sort, with particle exchange between nodes
// -----------------------------------------------------------------------------

/**
 * @brief New cell index of particle `id` for test iteration `iter`
 *
 * @note About half of the particles leave their tile, in all 27 directions
 */
__host__ __device__
int3 test_move_ix( int const id, int const iter, uint3 const tile_dims ) {
    uint32_t const h0 = hash32( 0x85ebca6bU * ( id + 1 ) + 0xc2b2ae35U * iter );
    uint32_t const h1 = hash32( h0 ^ 0x27d4eb2fU );
    uint32_t const h2 = hash32( h1 ^ 0x165667b1U );
    auto coord = [&]( uint32_t h, unsigned n ) -> int {
        if ( h & 3 ) return h % n;
        return ( h & 4 ) ? int(n) : -1;
    };
    return make_int3( coord( h0, tile_dims.x ), coord( h1, tile_dims.y ), coord( h2, tile_dims.z ) );
}

namespace kernel {

/**
 * @brief Moves all particles to a new cell (see test_move_ix())
 *
 * @note Launch with grid( local tiles )
 */
__global__
void test_move( part3d::particles_view part, int const iter ) {
    const int tile_id = blockIdx.x;
    const int offset  = part.tile_offset[ tile_id ];
    const int np      = part.tile_np[ tile_id ];
    for( int i = gpu::block::thread_rank(); i < np; i += gpu::block::num_threads() ) {
        part3d::particle_t p = part.load( offset + i );
        p.ix = test_move_ix( (int) p.u.x, iter, part.tile_dims );
        part.store( offset + i, p );
    }
}

} // namespace kernel

/**
 * @brief Test particle state (host model)
 */
struct test_part {
    int3 g;             // global tile
    int3 ix;            // cell inside tile
    part3d::particle_t p;
    bool alive;
};

/**
 * @brief Reads the particles of one tile of a particle buffer (host)
 *
 * @return Particles sorted by id (u.x)
 */
std::vector< part3d::particle_t > test_read_tile( part3d::particles & part, int const tid ) {
    int np, off;
    gpu::device::memcpy_tohost( &np,  &part.get_tile_np()[ tid ], 1 );
    gpu::device::memcpy_tohost( &off, &part.get_tile_offset()[ tid ], 1 );
    std::vector< part3d::particle_t > out( np );
    if ( np > 0 ) {
        auto v = part.view();
        std::vector<int3> ix( np );
        std::vector<float3> x( np ), u( np );
        gpu::device::memcpy_tohost( ix.data(), &v.ix[ off ], np );
        gpu::device::memcpy_tohost( x.data(),  &v.x[ off ], np );
        gpu::device::memcpy_tohost( u.data(),  &v.u[ off ], np );
        for( int i = 0; i < np; i++ ) out[i] = { ix[i], x[i], u[i] };
        std::sort( out.begin(), out.end(), []( auto const & a, auto const & b ) { return a.u.x < b.u.x; } );
    }
    return out;
}

/**
 * @brief Compares two (sorted) lists of particles, returns true if equal
 */
bool test_same( std::vector< part3d::particle_t > const & a, std::vector< part3d::particle_t > const & b ) {
    if ( a.size() != b.size() ) return false;
    for( size_t i = 0; i < a.size(); i++ ) {
        if ( !( a[i].ix == b[i].ix ) ) return false;
        if ( memcmp( &a[i].x, &b[i].x, sizeof(float3) ) || memcmp( &a[i].u, &b[i].u, sizeof(float3) ) ) return false;
    }
    return true;
}

/**
 * @brief Tests particles::tile_sort() for a single configuration
 *
 * @details Runs several sort iterations, moving all particles to a new cell
 *          (in a neighboring tile for about half of them) before each one,
 *          and alternating between the copy_out() / copy_in() path and the
 *          copy_sorted() path (forced by requesting more extra space than
 *          the buffer can hold). After each sort, checks against a host model
 *          of all particles:
 *
 *          + the contents of every local tile (all particle data), and that
 *            the tiles are packed with the requested extra space
 *          + the contents of the edge tiles (particles leaving the node,
 *            as sent to the neighbors)
 *          + which sort path was taken
 *          + the global number of particles
 *
 *          Particles leaving a node must arrive at the correct tile of the
 *          destination node (up to 26 neighbors), with all their data.
 */
void test_tile_sort_config( uint3 const pdims, int3 const pperiodic, int3 const periodic,
    uint3 const global_ntiles, uint3 const tile_dims, bool const small_tmp ) {

    mpi::cart3d parallel( pdims, pperiodic );
    int const rank = parallel.get_rank();
    int const size = parallel.get_size();

    // Global tile ownership
    uint3 lnt, lstart;
    parallel.grid_local( global_ntiles, lnt, lstart );
    std::vector<int> all_info( 6 * size );
    {
        int const info[6] = { (int) lstart.x, (int) lstart.y, (int) lstart.z, (int) lnt.x, (int) lnt.y, (int) lnt.z };
        MPI_Allgather( info, 6, MPI_INT, all_info.data(), 6, MPI_INT, parallel.get_comm() );
    }
    int const G = global_ntiles.x * global_ntiles.y * global_ntiles.z;
    int const gn[3]  = { (int) global_ntiles.x, (int) global_ntiles.y, (int) global_ntiles.z };
    int const pd[3]  = { (int) pdims.x, (int) pdims.y, (int) pdims.z };
    int const per[3] = { periodic.x, periodic.y, periodic.z };
    int const td[3]  = { (int) tile_dims.x, (int) tile_dims.y, (int) tile_dims.z };
    auto gtid = [&]( int3 g ) { return ( g.z * gn[1] + g.y ) * gn[0] + g.x; };
    std::vector<int> owner( G ), owner_lid( G );
    std::vector<int3> owner_lc( G );
    for( int r = 0; r < size; r++ ) {
        int const * in = &all_info[ 6 * r ];
        for( int k = 0; k < in[5]; k++ ) for( int j = 0; j < in[4]; j++ ) for( int i = 0; i < in[3]; i++ ) {
            int const t = gtid( make_int3( in[0] + i, in[1] + j, in[2] + k ) );
            owner[t] = r; owner_lc[t] = make_int3( i, j, k ); owner_lid[t] = ( k * in[4] + j ) * in[3] + i;
        }
    }
    int const nlocal = lnt.x * lnt.y * lnt.z;
    test_edge_layout const edge( lnt );

    // Host model (all particles, all nodes)
    std::vector< test_part > model;
    for( int t = 0; t < G; t++ ) {
        int3 const g = make_int3( t % gn[0], ( t / gn[0] ) % gn[1], t / ( gn[0] * gn[1] ) );
        for( int j = 0; j < test_tile_np( t ); j++ ) {
            test_part m;
            m.g = g; m.p = test_particle( t, j, tile_dims ); m.ix = m.p.ix; m.alive = true;
            model.push_back( m );
        }
    }

    // Initial (local) particle buffer
    uint32_t np_local = 0;
    for( auto & m : model ) if ( owner[ gtid( m.g ) ] == rank ) np_local++;
    uint32_t const max_part = np_local + 128;

    part3d::particles part( global_ntiles, tile_dims, max_part, parallel, periodic );
    {
        std::vector<int> h_np( nlocal, 0 ), h_off( nlocal + 1, 0 );
        std::vector< std::vector< part3d::particle_t > > tiles( nlocal );
        for( auto & m : model ) if ( owner[ gtid( m.g ) ] == rank ) tiles[ owner_lid[ gtid( m.g ) ] ].push_back( m.p );
        std::vector<int3> ix; std::vector<float3> x, u;
        for( int i = 0; i < nlocal; i++ ) {
            h_off[i] = ix.size(); h_np[i] = tiles[i].size();
            for( auto & q : tiles[i] ) { ix.push_back( q.ix ); x.push_back( q.x ); u.push_back( q.u ); }
        }
        auto v = part.view();
        if ( np_local > 0 ) {
            gpu::host::memcpy_todevice( v.ix, ix.data(), np_local );
            gpu::host::memcpy_todevice( v.x,  x.data(),  np_local );
            gpu::host::memcpy_todevice( v.u,  u.data(),  np_local );
        }
        gpu::host::memcpy_todevice( v.tile_np, h_np.data(), nlocal );
        gpu::host::memcpy_todevice( v.tile_offset, h_off.data(), nlocal );
    }

    // A smaller tmp buffer forces the copy_sorted() path on the first sort
    part3d::particles tmp( global_ntiles, tile_dims, small_tmp ? max_part / 2 + 1 : max_part, parallel, periodic );
    part3d::particle_sort sort( lnt, max_part, parallel, periodic );

    int * d_extra = gpu::device::malloc<int>( nlocal );
    std::vector<int> h_extra( nlocal );

    int const niter = 5;
    for( int iter = 0; iter < niter; iter++ ) {

        // Extra space: none, large (forces copy_sorted), small, none, large
        int const mode = iter % 3 == 0 ? 0 : ( iter % 3 == 1 ? 2 : 1 );
        for( int i = 0; i < nlocal; i++ ) 
            h_extra[i] = ( mode == 0 ) ? 0 : ( mode == 1 ? ( 7 * i + rank + iter ) % 5 : 64 + i % 3 );
        gpu::host::memcpy_todevice( d_extra, h_extra.data(), nlocal );

        // Move particles
        if ( iter > 0 ) {
            kernel::test_move <<< nlocal, 64 >>> ( part.view(), iter );
            for( auto & m : model ) if ( m.alive ) { m.ix = test_move_ix( (int) m.p.u.x, iter, tile_dims ); m.p.ix = m.ix; }
        }

        // Model sort
        std::vector< std::vector< part3d::particle_t > > exp_tile( nlocal ), exp_edge( edge.total );
        for( auto & m : model ) {
            if ( ! m.alive ) continue;
            int const t0 = gtid( m.g );
            int const o  = owner[ t0 ];
            int const g[3]  = { m.g.x, m.g.y, m.g.z };
            int const ix[3] = { m.ix.x, m.ix.y, m.ix.z };
            int s[3], dg[3];
            bool dropped = false;
            for( int a = 0; a < 3; a++ ) {
                s[a] = ( ix[a] >= td[a] ) - ( ix[a] < 0 );
                dg[a] = g[a] + s[a];
                if ( dg[a] < 0 || dg[a] >= gn[a] ) {
                    if ( per[a] ) dg[a] = ( dg[a] + gn[a] ) % gn[a];
                    else dropped = true;
                }
            }
            if ( dropped ) { m.alive = false; continue; }

            part3d::particle_t q = m.p;
            q.ix = make_int3( ix[0] - s[0] * td[0], ix[1] - s[1] * td[1], ix[2] - s[2] * td[2] );
            int const t1 = gtid( make_int3( dg[0], dg[1], dg[2] ) );

            // Particle moves to the destination tile (on this or another node)
            m.g = make_int3( dg[0], dg[1], dg[2] ); m.ix = q.ix; m.p = q;
            if ( owner[t1] == rank ) exp_tile[ owner_lid[t1] ].push_back( q );

            if ( owner[t1] != o ) {
                // Leaving the node: goes through an edge tile of the source node
                if ( o == rank ) {
                    int3 const lc = owner_lc[t0];
                    int const c[3] = { lc.x, lc.y, lc.z };
                    int rs[3], dc[3];
                    for( int a = 0; a < 3; a++ ) {
                        int const n = all_info[ 6 * o + 3 + a ];
                        dc[a] = c[a] + s[a];
                        if ( pd[a] == 1 ) { dc[a] = ( dc[a] + n ) % n; rs[a] = 0; }
                        else rs[a] = ( dc[a] >= n ) - ( dc[a] < 0 );
                    }
                    exp_edge[ edge.index( make_int3( dc[0], dc[1], dc[2] ), make_int3( rs[0], rs[1], rs[2] ) ) ].push_back( q );
                }
            }
        }
        uint64_t total = 0;
        for( int i = 0; i < nlocal; i++ ) total += exp_tile[i].size() + h_extra[i];
        for( auto & e : exp_edge ) total += e.size();
        bool const exp_sorted_path = ( total > part.get_max_part() ) || ( total > tmp.get_max_part() );

        // Sort
        int3 * const ix_before = part.view().ix;
        part.tile_sort( tmp, sort, mode ? d_extra : nullptr );
        bool const sorted_path = ( part.view().ix != ix_before );
        CHECK( sorted_path == exp_sorted_path, "iter %d: sort path %d, expected %d", iter, sorted_path, exp_sorted_path );

        // The sort buffer must always be able to index the whole particle
        // buffer, and tmp is grown to match it after a copy_sorted() sort
        CHECK( sort.view().max_part >= part.get_max_part(), "iter %d: sort buffer smaller than particle buffer", iter );
        if ( sorted_path ) 
            CHECK( tmp.get_max_part() >= part.get_max_part(), "iter %d: tmp buffer (%u) smaller than particle buffer (%u)",
                   iter, tmp.get_max_part(), part.get_max_part() );

        // Check local tiles
        {
            std::vector<int> np( nlocal ), off( nlocal );
            gpu::device::memcpy_tohost( np.data(),  part.get_tile_np(), nlocal );
            gpu::device::memcpy_tohost( off.data(), part.get_tile_offset(), nlocal );
            int bad_layout = 0, bad_data = 0, sum = 0;
            for( int i = 0; i < nlocal; i++ ) {
                std::sort( exp_tile[i].begin(), exp_tile[i].end(), []( auto const & a, auto const & b ) { return a.u.x < b.u.x; } );
                bad_layout += ( np[i] != (int) exp_tile[i].size() ) || ( off[i] != sum );
                sum += exp_tile[i].size() + h_extra[i];
                if ( ! test_same( test_read_tile( part, i ), exp_tile[i] ) ) bad_data++;
            }
            CHECK( bad_layout == 0, "iter %d: %d tiles with wrong np / offset", iter, bad_layout );
            CHECK( bad_data == 0, "iter %d: %d tiles with wrong particle data", iter, bad_data );
            CHECK( (uint32_t) sum <= part.get_max_part(), "iter %d: buffer overflow", iter );
        }

        // Global particle conservation
        {
            uint64_t alive = 0;
            for( auto & m : model ) alive += m.alive;
            uint64_t np = part.local_np();
            MPI_Allreduce( MPI_IN_PLACE, &np, 1, MPI_UINT64_T, MPI_SUM, parallel.get_comm() );
            CHECK( np == alive, "iter %d: global number of particles %lu, expected %lu", 
                   iter, (unsigned long) np, (unsigned long) alive );
        }

        // Check edge tiles (in tmp before the buffer swap)
        {
            part3d::particles & e = sorted_path ? part : tmp;
            int bad = 0;
            for( int k = 0; k < edge.total; k++ ) {
                std::sort( exp_edge[k].begin(), exp_edge[k].end(), []( auto const & a, auto const & b ) { return a.u.x < b.u.x; } );
                if ( ! test_same( test_read_tile( e, nlocal + k ), exp_edge[k] ) ) bad++;
            }
            CHECK( bad == 0, "iter %d: %d edge tiles with wrong particle data", iter, bad );
        }
    }

    gpu::device::free( d_extra );
}

/**
 * @brief Tests particles::tile_sort(), including the particle exchange
 *        between nodes, on all partitions and periodic boundaries, both sort
 *        paths
 */
int test_tile_sort() {
    test_header( __func__ );
    int nconfig = 0;

    uint3 const tile_dims = make_uint3( 3, 2, 4 );

    for_all_partitions( [&]( uint3 const dims ) {
        for( int p = 0; p < 8; p++ ) for( int q = 0; q < 2; q++ ) for( int g = 0; g < 2; g++ ) {
            int3 const per  = make_int3( p & 1, (p >> 1) & 1, (p >> 2) & 1 );
            int3 const pper = q ? make_int3( 1, 1, 1 ) : per;
            uint3 const ntiles = g ? make_uint3( 2 * dims.x + 1, dims.y, 2 * dims.z + 1 ) :
                                     make_uint3( dims.x + 2, dims.y + 1, dims.z + 2 );
            test_tile_sort_config( dims, pper, per, ntiles, tile_dims, g == 1 );
            nconfig++;
        }
    });

    return test_result( __func__, nconfig );
}

// -----------------------------------------------------------------------------
// Fields (step 3a): 3D Yee solver, periodic boundaries
// -----------------------------------------------------------------------------

/**
 * @brief Exact plane wave eigenmode of the 3D Yee scheme (periodic box)
 *
 * @details For a plane wave exp(i(k.r - w t)), with each field component
 *          evaluated at its staggered position, the Yee curl operator is
 *          i kappa x, with kappa_i = 2 sin( k_i dx_i / 2 ) / dx_i, and the
 *          leapfrog time step gives 2 sin( w dt / 2 ) / dt = |kappa|. The
 *          mode is then
 *
 *              E = E0 cos( k.r_E - w t ),  E0 . kappa = 0
 *              B = cB B0 cos( k.r_B - w t ), B0 = kappa^ x E0
 *
 *          with cB = cos( w dt / 2 ): the solver keeps E and B at integer
 *          times (B/2 - E - B/2 split), and B at integer times is the average
 *          of the two neighboring half time step values. The Yee solver
 *          advances this mode exactly, apart from floating point round-off.
 */
struct yee_mode {
    double k[3];        // wavevector
    double E0[3];       // E amplitude
    double B0[3];       // B amplitude (including cB)
    double w;           // numerical frequency
    double dx[3];       // cell size

    yee_mode( int3 const m, double3 const box, uint3 const gdims, double const dt, double3 const a ) {
        double const L[3]  = { box.x, box.y, box.z };
        int    const mm[3] = { m.x, m.y, m.z };
        unsigned const n[3] = { gdims.x, gdims.y, gdims.z };
        double kappa[3], k2 = 0;
        for( int i = 0; i < 3; i++ ) {
            dx[i] = L[i] / n[i];
            k[i] = 2 * M_PI * mm[i] / L[i];
            kappa[i] = 2 * std::sin( k[i] * dx[i] / 2 ) / dx[i];
            k2 += kappa[i] * kappa[i];
        }
        double const kn = std::sqrt( k2 );
        w = 2 / dt * std::asin( kn * dt / 2 );

        // E0 = a projected perpendicular to kappa, normalized
        double const av[3] = { a.x, a.y, a.z };
        double ak = 0;
        for( int i = 0; i < 3; i++ ) ak += av[i] * kappa[i] / kn;
        double en = 0;
        for( int i = 0; i < 3; i++ ) { E0[i] = av[i] - ak * kappa[i] / kn; en += E0[i] * E0[i]; }
        en = std::sqrt( en );
        for( int i = 0; i < 3; i++ ) E0[i] /= en;

        // B0 = kappa^ x E0, times cB
        double const cB = std::cos( w * dt / 2 );
        double const kh[3] = { kappa[0] / kn, kappa[1] / kn, kappa[2] / kn };
        B0[0] = cB * ( kh[1] * E0[2] - kh[2] * E0[1] );
        B0[1] = cB * ( kh[2] * E0[0] - kh[0] * E0[2] );
        B0[2] = cB * ( kh[0] * E0[1] - kh[1] * E0[0] );
    }

    /// @brief Phase k.r for global cell (i,j,k) with offsets (in cells) o
    double phase( int const i, int const j, int const l, double const ox, double const oy, double const oz ) const {
        return k[0] * ( i + ox ) * dx[0] + k[1] * ( j + oy ) * dx[1] + k[2] * ( l + oz ) * dx[2];
    }

    /// @brief E component c at global cell (i,j,l), time t
    double E( int const c, int const i, int const j, int const l, double const t ) const {
        double const o[3][3] = { { 0.5, 0, 0 }, { 0, 0.5, 0 }, { 0, 0, 0.5 } };
        return E0[c] * std::cos( phase( i, j, l, o[c][0], o[c][1], o[c][2] ) - w * t );
    }

    /// @brief B component c at global cell (i,j,l), time t
    double B( int const c, int const i, int const j, int const l, double const t ) const {
        double const o[3][3] = { { 0, 0.5, 0.5 }, { 0.5, 0, 0.5 }, { 0.5, 0.5, 0 } };
        return B0[c] * std::cos( phase( i, j, l, o[c][0], o[c][1], o[c][2] ) - w * t );
    }
};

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
 * @brief Tests the Yee solver for a single partition / tile configuration
 *
 * @details Initializes an exact Yee eigenmode (see yee_mode), advances it
 *          `niter` iterations and checks:
 *
 *          + all E and B values against the analytic solution
 *          + the field energy (constant for a single traveling mode, with
 *            B energy = cB^2 E energy)
 *          + that the final fields are bit-identical for all partitions and
 *            tile sizes (order independent checksum of all values, using the
 *            global cell index)
 *
 * @return uint64_t     Checksum of the final fields
 */
uint64_t test_yee_config( uint3 const pdims, uint3 const tile_dims, uint3 const gdims,
    double3 const box, int const niter, bool const save ) {

    mpi::cart3d parallel( pdims );
    uint3 const ntiles = make_uint3( gdims.x / tile_dims.x, gdims.y / tile_dims.y, gdims.z / tile_dims.z );

    float3 const fbox = make_float3( box.x, box.y, box.z );
    float3 const dx   = make_float3( box.x / gdims.x, box.y / gdims.y, box.z / gdims.z );
    double const dt   = 0.95 * em3d::emf::courant( dx );

    em3d::emf emf( ntiles, tile_dims, fbox, dt, parallel );

    yee_mode const mode( make_int3( 1, -2, 1 ), box, gdims, dt, double3{ 0.3, -1.0, 0.7 } );

    // Local grid
    uint3 const ldims  = emf.E -> get_local_dims();
    uint3 const lstart = emf.E -> get_local_tile_start() * tile_dims;
    size_t const ncells = static_cast<size_t>( ldims.x ) * ldims.y * ldims.z;

    std::vector<float> h[6];
    for( auto & v : h ) v.resize( ncells );
    float * d[6];
    for( auto & p : d ) p = gpu::device::malloc<float>( ncells );

    // Initial fields
    for( unsigned l = 0; l < ldims.z; l++ ) for( unsigned j = 0; j < ldims.y; j++ ) for( unsigned i = 0; i < ldims.x; i++ ) {
        size_t const idx = ( static_cast<size_t>( l ) * ldims.y + j ) * ldims.x + i;
        int const gi = lstart.x + i, gj = lstart.y + j, gl = lstart.z + l;
        for( int c = 0; c < 3; c++ ) {
            h[c][idx]   = mode.E( c, gi, gj, gl, 0 );
            h[3+c][idx] = mode.B( c, gi, gj, gl, 0 );
        }
    }
    for( int q = 0; q < 6; q++ ) gpu::host::memcpy_todevice( d[q], h[q].data(), ncells );
    emf.E -> scatter( d[0], d[1], d[2], 1.0f );
    emf.B -> scatter( d[3], d[4], d[5], 1.0f );

    double3 eneE0, eneB0;
    emf.get_energy( eneE0, eneB0 );

    // Advance
    for( int n = 0; n < niter; n++ ) emf.advance();
    CHECK( emf.get_iter() == niter, "iteration counter" );

    if ( save ) {
        emf.save( em3d::emf::quantity::e, fcomp::z );
        emf.save( em3d::emf::quantity::b, fcomp::y );
    }

    // Compare with analytic solution
    emf.E -> gather( d[0], d[1], d[2] );
    emf.B -> gather( d[3], d[4], d[5] );
    for( int q = 0; q < 6; q++ ) gpu::device::memcpy_tohost( h[q].data(), d[q], ncells );

    double const t = niter * dt;
    double err = 0;
    uint64_t checksum = 0;
    for( unsigned l = 0; l < ldims.z; l++ ) for( unsigned j = 0; j < ldims.y; j++ ) for( unsigned i = 0; i < ldims.x; i++ ) {
        size_t const idx = ( static_cast<size_t>( l ) * ldims.y + j ) * ldims.x + i;
        int const gi = lstart.x + i, gj = lstart.y + j, gl = lstart.z + l;
        uint64_t const gidx = ( static_cast<uint64_t>( gl ) * gdims.y + gj ) * gdims.x + gi;
        for( int c = 0; c < 3; c++ ) {
            err = std::max( err, std::abs( h[c][idx]   - mode.E( c, gi, gj, gl, t ) ) );
            err = std::max( err, std::abs( h[3+c][idx] - mode.B( c, gi, gj, gl, t ) ) );
        }
        for( int q = 0; q < 6; q++ ) {
            uint32_t bits; std::memcpy( &bits, &h[q][idx], 4 );
            checksum ^= hash64( ( gidx * 8 + q ) ^ ( static_cast<uint64_t>( bits ) << 40 ) ^ ( static_cast<uint64_t>( bits ) * 0x2545F4914F6CDD1DULL ) );
        }
    }
    MPI_Allreduce( MPI_IN_PLACE, &err, 1, MPI_DOUBLE, MPI_MAX, parallel.get_comm() );
    MPI_Allreduce( MPI_IN_PLACE, &checksum, 1, MPI_UINT64_T, MPI_BXOR, parallel.get_comm() );

    // Amplitude is 1; round-off only
    CHECK( err < 1e-5, "max. error vs. analytic solution %g (pdims %u,%u,%u tile %u,%u,%u)", 
        err, pdims.x, pdims.y, pdims.z, tile_dims.x, tile_dims.y, tile_dims.z );

    // Energy: constant for a single traveling mode, B energy = cB^2 E energy
    double3 eneE, eneB;
    emf.get_energy( eneE, eneB );
    double ene[4] = { eneE0.x + eneE0.y + eneE0.z, eneB0.x + eneB0.y + eneB0.z, 
                      eneE.x + eneE.y + eneE.z, eneB.x + eneB.y + eneB.z };
    MPI_Allreduce( MPI_IN_PLACE, ene, 4, MPI_DOUBLE, MPI_SUM, parallel.get_comm() );
    double const cB = std::cos( mode.w * dt / 2 );
    double const vol = box.x * box.y * box.z;
    CHECK( std::abs( ene[0] / ( 0.25 * vol ) - 1 ) < 1e-5, "initial E energy %g, expected %g", ene[0], 0.25 * vol );
    CHECK( std::abs( ene[2] / ene[0] - 1 ) < 1e-6, "E energy changed by %g", ene[2] / ene[0] - 1 );
    CHECK( std::abs( ene[3] / ( cB * cB * ene[2] ) - 1 ) < 1e-5, "B / E energy ratio %g, expected %g", ene[3] / ene[2], cB * cB );

    if ( save && parallel.root() ) {
        printf( "  %d iterations, dt = %g: max. error vs. analytic %.2e, E energy change %.2e\n", 
            niter, dt, err, ene[2] / ene[0] - 1 );
        printf( "  wrote EMF/Ez-%06d.zdf and EMF/By-%06d.zdf\n", niter, niter );
    }

    for( auto & p : d ) gpu::device::free( p );
    return checksum;
}

/**
 * @brief Tests the 3D Yee solver (periodic boundaries) on all partitions,
 *        for several tile sizes
 *
 * @note The final fields must be bit-identical for all configurations
 */
int test_yee() {
    test_header( __func__ );
    int nconfig = 0;

    // Tile sizes must be >= 3 (1 lower + 2 upper guard cells) along each
    // direction
    uint3   const gdims = make_uint3( 36, 24, 24 );
    double3 const box   = double3{ 3.6, 2.0, 1.8 };
    int     const niter = 20;
    uint3   const tiles[] = { make_uint3( 4, 4, 3 ), make_uint3( 3, 4, 6 ), make_uint3( 6, 3, 4 ), make_uint3( 12, 8, 12 ) };

    uint64_t ref = 0;
    bool have_ref = false;

    for_all_partitions( [&]( uint3 const dims ) {
        for( auto const & td : tiles ) {
            // Each node must have at least one tile along each direction
            if ( gdims.x / td.x < dims.x || gdims.y / td.y < dims.y || gdims.z / td.z < dims.z ) continue;

            uint64_t const cs = test_yee_config( dims, td, gdims, box, niter, ! have_ref );
            if ( ! have_ref ) { ref = cs; have_ref = true; }
            CHECK( cs == ref, "fields not bit-identical to the first configuration (pdims %u,%u,%u tile %u,%u,%u)",
                dims.x, dims.y, dims.z, td.x, td.y, td.z );
            nconfig++;
        }
    });

    return test_result( __func__, nconfig );
}

// -----------------------------------------------------------------------------
// Fields (step 3b): boundary conditions
// -----------------------------------------------------------------------------

/**
 * @brief Exact standing wave (cavity) eigenmode of the 3D Yee scheme
 *
 * @details Same discrete dispersion relation as yee_mode, with standing
 *          waves along each direction:
 *
 *              E_c = E0_c prod_a f_ca( k_a x_a + phi_a ) cos( w t )
 *              B_c = cB B0_c prod_a g_ca( k_a x_a + phi_a ) sin( w t )
 *
 *          with f_ca = cos if a == c (sin otherwise), g_ca = sin if a == c
 *          (cos otherwise), E0 . kappa = 0, B0 = - kappa^ x E0 and
 *          cB = cos( w dt / 2 ). With phi_a = 0 tangential E and normal B
 *          vanish on the nodes where k_a x_a = n pi (PEC wall), and with
 *          phi_a = pi/2 the pattern is shifted by a quarter wavelength (PMC
 *          wall). The wave numbers / phases for each pair of walls are:
 *
 *          | lower | upper | k_a                | phi_a  |
 *          |-------|-------|--------------------|--------|
 *          | pec   | pec   | m pi / L           | 0      |
 *          | pmc   | pmc   | m pi / L           | pi / 2 |
 *          | pec   | pmc   | ( m + 1/2 ) pi / L | 0      |
 *          | pmc   | pec   | ( m + 1/2 ) pi / L | pi / 2 |
 *          | periodic / none | | 2 m pi / L     | any    |
 */
struct yee_standing {
    double k[3], phi[3];
    double E0[3], B0[3];
    double w;
    double dx[3];

    yee_standing( int3 const m, em3d::emf::bc_type const bc, double3 const box, uint3 const gdims,
        double const dt, double3 const a ) {
        double const L[3]  = { box.x, box.y, box.z };
        int    const mm[3] = { m.x, m.y, m.z };
        unsigned const n[3] = { gdims.x, gdims.y, gdims.z };
        em3d::emf::bc::type const lo[3] = { bc.x.lower, bc.y.lower, bc.z.lower };
        em3d::emf::bc::type const up[3] = { bc.x.upper, bc.y.upper, bc.z.upper };

        double kappa[3], k2 = 0;
        for( int i = 0; i < 3; i++ ) {
            dx[i] = L[i] / n[i];
            bool const wall_lo = ( lo[i] == em3d::emf::bc::pec || lo[i] == em3d::emf::bc::pmc );
            if ( wall_lo ) {
                double const half = ( lo[i] != up[i] ) ? 0.5 : 0.0;
                k[i]   = ( mm[i] + half ) * M_PI / L[i];
                phi[i] = ( lo[i] == em3d::emf::bc::pmc ) ? M_PI / 2 : 0.0;
            } else {
                k[i]   = 2 * M_PI * mm[i] / L[i];
                phi[i] = 0.37 * ( i + 1 );
            }
            kappa[i] = 2 * std::sin( k[i] * dx[i] / 2 ) / dx[i];
            k2 += kappa[i] * kappa[i];
        }
        double const kn = std::sqrt( k2 );
        w = 2 / dt * std::asin( kn * dt / 2 );

        double const av[3] = { a.x, a.y, a.z };
        double ak = 0;
        for( int i = 0; i < 3; i++ ) ak += av[i] * kappa[i] / kn;
        double en = 0;
        for( int i = 0; i < 3; i++ ) { E0[i] = av[i] - ak * kappa[i] / kn; en += E0[i] * E0[i]; }
        en = std::sqrt( en );
        for( int i = 0; i < 3; i++ ) E0[i] /= en;

        // B0 = - kappa^ x E0, times cB
        double const cB = std::cos( w * dt / 2 );
        double const kh[3] = { kappa[0] / kn, kappa[1] / kn, kappa[2] / kn };
        B0[0] = - cB * ( kh[1] * E0[2] - kh[2] * E0[1] );
        B0[1] = - cB * ( kh[2] * E0[0] - kh[0] * E0[2] );
        B0[2] = - cB * ( kh[0] * E0[1] - kh[1] * E0[0] );
    }

    /// @brief Spatial shape: cos along axes where cosaxis[a] is true, sin otherwise
    double shape( int const g[3], double const o[3], bool const cosaxis[3] ) const {
        double v = 1;
        for( int a = 0; a < 3; a++ ) {
            double const arg = k[a] * ( g[a] + o[a] ) * dx[a] + phi[a];
            v *= cosaxis[a] ? std::cos( arg ) : std::sin( arg );
        }
        return v;
    }

    double E( int const c, int const i, int const j, int const l, double const t ) const {
        int const g[3] = { i, j, l };
        double o[3] = { 0, 0, 0 }; o[c] = 0.5;
        bool ca[3] = { false, false, false }; ca[c] = true;
        return E0[c] * shape( g, o, ca ) * std::cos( w * t );
    }

    double B( int const c, int const i, int const j, int const l, double const t ) const {
        int const g[3] = { i, j, l };
        double o[3] = { 0.5, 0.5, 0.5 }; o[c] = 0;
        bool ca[3] = { true, true, true }; ca[c] = false;
        return B0[c] * shape( g, o, ca ) * std::sin( w * t );
    }
};

/**
 * @brief Sets all values of a tiled vector grid, including guard cells
 *
 * @param g     Tiled grid
 * @param f     Function f( c, i, j, k, inner ) returning component c at
 *              global cell (i,j,k); `inner` is true for cells inside the tile
 *              (not guard cells)
 */
template< class F >
void fill_all( grid::tiled3d_vec3<float> & g, F f ) {
    auto v = g.view();
    std::vector<float3> h( v.buffer_size(), make_float3( 0, 0, 0 ) );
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
            float3 & val = h[ t0 + ( k * ext.y + j ) * ext.x + i ];
            int const gi = ox + (int) i, gj = oy + (int) j, gk = oz + (int) k;
            val.x = f( 0, gi, gj, gk, inner );
            val.y = f( 1, gi, gj, gk, inner );
            val.z = f( 2, gi, gj, gk, inner );
        }
    }
    gpu::host::memcpy_todevice( v.d_buffer, h.data(), h.size() );
}

/**
 * @brief Visits all values of a tiled vector grid, including guard cells
 *
 * @param g     Tiled grid
 * @param f     Function f( v, i, j, k, inner ) called with the value v at
 *              global cell (i,j,k); `inner` is true for cells inside the
 *              tile (not guard cells)
 */
template< class F >
void visit_all( grid::tiled3d_vec3<float> & g, F f ) {
    auto v = g.view();
    std::vector<float3> h( v.buffer_size() );
    gpu::device::memcpy_tohost( h.data(), v.d_buffer, h.size() );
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
            f( h[ t0 + ( k * ext.y + j ) * ext.x + i ], ox + (int) i, oy + (int) j, oz + (int) k, inner );
        }
    }
}

/**
 * @brief Sets the E and B fields of an emf object to a cavity mode at time t
 *
 * @details Only the values inside the tiles (and on the upper PMC wall nodes,
 *          see emf::update_gc()) are set from the mode; all other guard
 *          cells are set to an invalid value and then updated with
 *          emf::update_gc(). Guard cells beyond open (none) boundaries are
 *          not modified by update_gc(), these are set to 0.
 */
void set_mode_fields( em3d::emf & emf, yee_standing const & mode, em3d::emf::bc_type const bc,
    uint3 const gdims, double const t ) {
    int const gd[3] = { (int) gdims.x, (int) gdims.y, (int) gdims.z };
    em3d::emf::bc::type const lo[3] = { bc.x.lower, bc.y.lower, bc.z.lower };
    em3d::emf::bc::type const up[3] = { bc.x.upper, bc.y.upper, bc.z.upper };
    auto init = [&]( bool isE, int c, int gi, int gj, int gl, bool inner ) -> float {
        int const g[3] = { gi, gj, gl };
        // `wall_node` is true if the cell is outside the global grid only
        // along axes where it is on an upper PMC wall node
        bool open_out = false, wall_node = true;
        for( int a = 0; a < 3; a++ ) {
            if ( g[a] < 0 && lo[a] == em3d::emf::bc::none ) open_out = true;
            if ( g[a] >= gd[a] && up[a] == em3d::emf::bc::none ) open_out = true;
            if ( ( g[a] < 0 || g[a] >= gd[a] ) &&
                ! ( g[a] == gd[a] && up[a] == em3d::emf::bc::pmc ) ) wall_node = false;
        }
        if ( inner || wall_node )
            return isE ? mode.E( c, gi, gj, gl, t ) : mode.B( c, gi, gj, gl, t );
        if ( open_out ) return 0;
        return 1e30f;
    };
    fill_all( * emf.E, [&]( int c, int i, int j, int l, bool inner ) { return init( true,  c, i, j, l, inner ); } );
    fill_all( * emf.B, [&]( int c, int i, int j, int l, bool inner ) { return init( false, c, i, j, l, inner ); } );
    emf.update_gc();
}

/**
 * @brief Tests the Yee solver with boundary conditions, single configuration
 *
 * @details Initializes an exact cavity mode (see yee_standing), advances it
 *          `niter` iterations and checks all E and B values, including the
 *          guard cells, against the analytic solution, for cells with global
 *          x index in [xmin, xmax) (for open boundaries only the region the
 *          boundary cannot have reached is checked). The guard cells outside
 *          conducting walls must hold the image values.
 *
 *          The initial fields are only set inside the tiles (and on the
 *          upper PMC wall nodes); all other guard cells start with an invalid
 *          value and must be set by emf::update_gc().
 *
 * @return uint64_t     Checksum of the final fields (cells inside tiles)
 */
uint64_t test_yee_bc_config( uint3 const pdims, uint3 const tile_dims, uint3 const gdims,
    double3 const box, int const niter, em3d::emf::bc_type const bc, int3 const m,
    unsigned const xmin, unsigned const xmax, double & max_err ) {

    int3 const periodic = make_int3( bc.x.lower == em3d::emf::bc::periodic,
                                     bc.y.lower == em3d::emf::bc::periodic,
                                     bc.z.lower == em3d::emf::bc::periodic );
    mpi::cart3d parallel( pdims, periodic );
    uint3 const ntiles = make_uint3( gdims.x / tile_dims.x, gdims.y / tile_dims.y, gdims.z / tile_dims.z );

    float3 const fbox = make_float3( box.x, box.y, box.z );
    float3 const dx   = make_float3( box.x / gdims.x, box.y / gdims.y, box.z / gdims.z );
    double const dt   = 0.95 * em3d::emf::courant( dx );

    em3d::emf emf( ntiles, tile_dims, fbox, dt, parallel );
    emf.set_bc( bc );

    yee_standing const mode( m, bc, box, gdims, dt, double3{ 0.3, -1.0, 0.7 } );

    // Initial fields (all guard cells are set by emf::update_gc())
    set_mode_fields( emf, mode, bc, gdims, 0 );

    for( int n = 0; n < niter; n++ ) emf.advance();

    // Compare all values, including guard cells, with the analytic solution
    // (outside conducting walls the cavity mode gives the image values)
    double const t = niter * dt;
    double err = 0;
    uint64_t checksum = 0;
    for( int q = 0; q < 2; q++ ) {
        visit_all( q == 0 ? * emf.E : * emf.B, [&]( float3 const & val, int gi, int gj, int gl, bool inner ) {
            float const v3[3] = { val.x, val.y, val.z };
            if ( gi >= (int) xmin && gi < (int) xmax ) {
                for( int c = 0; c < 3; c++ ) {
                    double const ref = ( q == 0 ) ? mode.E( c, gi, gj, gl, t ) : mode.B( c, gi, gj, gl, t );
                    err = std::max( err, std::abs( v3[c] - ref ) );
                }
            }
            // Checksum of the cells inside tiles only (each global cell once)
            if ( inner ) {
                uint64_t const gidx = ( static_cast<uint64_t>( gl ) * gdims.y + gj ) * gdims.x + gi;
                for( int c = 0; c < 3; c++ ) {
                    uint32_t bits; std::memcpy( &bits, &v3[c], 4 );
                    checksum ^= hash64( ( gidx * 8 + 3 * q + c ) ^ ( static_cast<uint64_t>( bits ) << 40 ) ^ ( static_cast<uint64_t>( bits ) * 0x2545F4914F6CDD1DULL ) );
                }
            }
        });
    }
    MPI_Allreduce( MPI_IN_PLACE, &err, 1, MPI_DOUBLE, MPI_MAX, parallel.get_comm() );
    MPI_Allreduce( MPI_IN_PLACE, &checksum, 1, MPI_UINT64_T, MPI_BXOR, parallel.get_comm() );

    CHECK( err < 1e-5, "max. error vs. analytic solution %g (pdims %u,%u,%u tile %u,%u,%u)", 
        err, pdims.x, pdims.y, pdims.z, tile_dims.x, tile_dims.y, tile_dims.z );
    max_err = std::max( max_err, err );

    return checksum;
}

/**
 * @brief Tests the 3D Yee solver with PEC / PMC / open boundaries on all
 *        partitions, for several tile sizes
 *
 * @details For each set of boundary conditions an exact cavity mode is
 *          advanced and compared with the analytic solution, and the final
 *          fields must be bit-identical for all partitions and tile sizes.
 *          Open (none) boundaries cannot be compared with an analytic
 *          solution; for those only the cells that the boundary cannot have
 *          reached in `niter` iterations (2 cells per iteration) are checked.
 */
int test_yee_bc() {
    test_header( __func__ );
    int nconfig = 0;

    using bc = em3d::emf::bc;
    uint3   const gdims = make_uint3( 36, 24, 24 );
    double3 const box   = double3{ 3.6, 2.0, 1.8 };
    uint3   const tiles[] = { make_uint3( 4, 4, 3 ), make_uint3( 6, 3, 4 ) };

    struct bc_config {
        const char * name;
        em3d::emf::bc_type bc;
        int niter;
        unsigned xmin, xmax;
    };

    auto make_bc = []( bc::type xl, bc::type xu, bc::type yl, bc::type yu, bc::type zl, bc::type zu ) {
        em3d::emf::bc_type b;
        b.x.lower = xl; b.x.upper = xu;
        b.y.lower = yl; b.y.upper = yu;
        b.z.lower = zl; b.z.upper = zu;
        return b;
    };

    bc_config const configs[] = {
        { "pec (all faces)",             make_bc( bc::pec, bc::pec, bc::pec, bc::pec, bc::pec, bc::pec ), 20, 0, gdims.x },
        { "pmc (all faces)",             make_bc( bc::pmc, bc::pmc, bc::pmc, bc::pmc, bc::pmc, bc::pmc ), 20, 0, gdims.x },
        { "x pec/pmc, y pmc/pec, z per", make_bc( bc::pec, bc::pmc, bc::pmc, bc::pec, bc::periodic, bc::periodic ), 20, 0, gdims.x },
        { "x per, y pec, z pmc",         make_bc( bc::periodic, bc::periodic, bc::pec, bc::pec, bc::pmc, bc::pmc ), 20, 0, gdims.x },
        { "x none, y pec, z pmc/pec",    make_bc( bc::none, bc::none, bc::pec, bc::pec, bc::pmc, bc::pec ), 5, 12, gdims.x - 12 },
    };

    for( auto const & c : configs ) {
        uint64_t ref = 0;
        bool have_ref = false;
        int n = 0;
        double max_err = 0;
        for_all_partitions( [&]( uint3 const dims ) {
            for( auto const & td : tiles ) {
                if ( gdims.x / td.x < dims.x || gdims.y / td.y < dims.y || gdims.z / td.z < dims.z ) continue;

                uint64_t const cs = test_yee_bc_config( dims, td, gdims, box, c.niter, c.bc, 
                    make_int3( 1, 2, 1 ), c.xmin, c.xmax, max_err );
                if ( ! have_ref ) { ref = cs; have_ref = true; }
                CHECK( cs == ref, "%s: fields not bit-identical to the first configuration (pdims %u,%u,%u tile %u,%u,%u)",
                    c.name, dims.x, dims.y, dims.z, td.x, td.y, td.z );
                n++;
            }
        });
        if ( mpi::rank() == 0 ) printf( "  %-28s %3d configurations, max. error %.2e\n", c.name, n, max_err );
        nconfig += n;
    }

    return test_result( __func__, nconfig );
}

/// @brief Filter used by test_filter()
struct filter_config {
    char const * name;
    bool compensated;
    em3d::filter::axis dirs;
    unsigned order;

    em3d::filter::digital make() const {
        if ( compensated ) return em3d::filter::compensated( dirs, order );
        return em3d::filter::binomial( dirs, order );
    }

    /// @brief Transfer function for a mode with phase advance θ = k Δ along `axis`
    double transfer( int const axis, double const theta ) const {
        if ( ! ( static_cast<unsigned>( dirs ) & ( 1u << axis ) ) ) return 1;
        double const c = std::cos( theta );
        double f = std::pow( 0.5 + 0.5 * c, order );
        if ( compensated ) f *= 1 + 0.5 * order * ( 1 - c );
        return f;
    }
};

/**
 * @brief Tests a digital filter on E and B, single configuration
 *
 * @details Sets the fields to a cavity mode (see yee_standing), applies the
 *          filter to E and B with `ext` (and, with conducting walls, a
 *          post-pass hook calling emf::update_gc()), and compares all values
 *          in the range xmin <= ix < xmax, including guard cells, with the
 *          mode times the exact filter transfer function (any 3 point
 *          symmetric kernel multiplies a sinusoid by a constant, regardless
 *          of its phase / staggering).
 *
 * @return  Checksum of the final fields (inside the tiles)
 */
uint64_t test_filter_config( uint3 const pdims, uint3 const tile_dims, uint3 const gdims,
    double3 const box, em3d::emf::bc_type const bc, int3 const m, filter_config const & fc,
    unsigned const xmin, unsigned const xmax, double & max_err ) {

    int3 const periodic = make_int3( bc.x.lower == em3d::emf::bc::periodic,
                                     bc.y.lower == em3d::emf::bc::periodic,
                                     bc.z.lower == em3d::emf::bc::periodic );
    mpi::cart3d parallel( pdims, periodic );
    uint3 const ntiles = make_uint3( gdims.x / tile_dims.x, gdims.y / tile_dims.y, gdims.z / tile_dims.z );

    float3 const fbox = make_float3( box.x, box.y, box.z );
    float3 const dx   = make_float3( box.x / gdims.x, box.y / gdims.y, box.z / gdims.z );
    double const dt   = 0.95 * em3d::emf::courant( dx );

    em3d::emf emf( ntiles, tile_dims, fbox, dt, parallel );
    emf.set_bc( bc );

    yee_standing const mode( m, bc, box, gdims, dt, double3{ 0.3, -1.0, 0.7 } );

    // Time at which both E and B are non-zero
    double const t = 0.3 / mode.w;
    set_mode_fields( emf, mode, bc, gdims, t );

    auto cond = []( em3d::emf::bc::type const t ) { return t == em3d::emf::bc::pec || t == em3d::emf::bc::pmc; };
    bool const walls = cond( bc.x.lower ) || cond( bc.x.upper ) || cond( bc.y.lower ) ||
                       cond( bc.y.upper ) || cond( bc.z.lower ) || cond( bc.z.upper );
    em3d::filter::digital::hook post_pass;
    if ( walls ) post_pass = [ &emf ]() { emf.update_gc(); };

    auto filter = fc.make();
    filter.apply( * emf.E, true, post_pass );
    filter.apply( * emf.B, true, post_pass );

    double factor = 1;
    for( int a = 0; a < 3; a++ ) factor *= fc.transfer( a, mode.k[a] * mode.dx[a] );

    double err = 0;
    uint64_t checksum = 0;
    for( int q = 0; q < 2; q++ ) {
        visit_all( q == 0 ? * emf.E : * emf.B, [&]( float3 const & val, int gi, int gj, int gl, bool inner ) {
            float const v3[3] = { val.x, val.y, val.z };
            if ( gi >= (int) xmin && gi < (int) xmax ) {
                for( int c = 0; c < 3; c++ ) {
                    double const ref = factor * ( ( q == 0 ) ? mode.E( c, gi, gj, gl, t ) : mode.B( c, gi, gj, gl, t ) );
                    err = std::max( err, std::abs( v3[c] - ref ) );
                }
            }
            if ( inner ) {
                uint64_t const gidx = ( static_cast<uint64_t>( gl ) * gdims.y + gj ) * gdims.x + gi;
                for( int c = 0; c < 3; c++ ) {
                    uint32_t bits; std::memcpy( &bits, &v3[c], 4 );
                    checksum ^= hash64( ( gidx * 8 + 3 * q + c ) ^ ( static_cast<uint64_t>( bits ) << 40 ) ^ ( static_cast<uint64_t>( bits ) * 0x2545F4914F6CDD1DULL ) );
                }
            }
        });
    }
    MPI_Allreduce( MPI_IN_PLACE, &err, 1, MPI_DOUBLE, MPI_MAX, parallel.get_comm() );
    MPI_Allreduce( MPI_IN_PLACE, &checksum, 1, MPI_UINT64_T, MPI_BXOR, parallel.get_comm() );

    CHECK( err < 1e-5, "%s: max. error vs. analytic solution %g (pdims %u,%u,%u tile %u,%u,%u)", 
        fc.name, err, pdims.x, pdims.y, pdims.z, tile_dims.x, tile_dims.y, tile_dims.z );
    max_err = std::max( max_err, err );

    return checksum;
}

/**
 * @brief Tests the digital filters (all filter directions, binomial and
 *        compensated) with periodic, PEC / PMC and open boundaries, on all
 *        partitions, for several tile sizes
 *
 * @details See test_filter_config(). The filtered fields must also be
 *          bit-identical for all partitions and tile sizes. For open (none)
 *          boundaries only the cells that the boundary cannot affect (1 cell
 *          per pass) are checked.
 */
int test_filter() {
    test_header( __func__ );
    int nconfig = 0;

    using bc = em3d::emf::bc;
    using ax = em3d::filter::axis;
    uint3   const gdims = make_uint3( 36, 24, 24 );
    double3 const box   = double3{ 3.6, 2.0, 1.8 };
    uint3   const tiles[] = { make_uint3( 4, 4, 3 ), make_uint3( 6, 3, 4 ) };

    auto make_bc = []( bc::type xl, bc::type xu, bc::type yl, bc::type yu, bc::type zl, bc::type zu ) {
        em3d::emf::bc_type b;
        b.x.lower = xl; b.x.upper = xu;
        b.y.lower = yl; b.y.upper = yu;
        b.z.lower = zl; b.z.upper = zu;
        return b;
    };

    struct bc_config {
        const char * name;
        em3d::emf::bc_type bc;
        unsigned xmin, xmax;
    };

    bc_config const bcs[] = {
        { "periodic",                    make_bc( bc::periodic, bc::periodic, bc::periodic, bc::periodic, bc::periodic, bc::periodic ), 0, gdims.x },
        { "pec (all faces)",             make_bc( bc::pec, bc::pec, bc::pec, bc::pec, bc::pec, bc::pec ), 0, gdims.x },
        { "pmc (all faces)",             make_bc( bc::pmc, bc::pmc, bc::pmc, bc::pmc, bc::pmc, bc::pmc ), 0, gdims.x },
        { "x pec/pmc, y pmc/pec, z per", make_bc( bc::pec, bc::pmc, bc::pmc, bc::pec, bc::periodic, bc::periodic ), 0, gdims.x },
        { "x none, y pec, z pmc/pec",    make_bc( bc::none, bc::none, bc::pec, bc::pec, bc::pmc, bc::pec ), 6, gdims.x - 6 },
    };

    filter_config const filters[] = {
        { "binomial x 1",      false, ax::x,   1 },
        { "compensated y 2",   true,  ax::y,   2 },
        { "binomial z 2",      false, ax::z,   2 },
        { "compensated xy 1",  true,  ax::xy,  1 },
        { "binomial xz 3",     false, ax::xz,  3 },
        { "compensated yz 1",  true,  ax::yz,  1 },
        { "binomial xyz 1",    false, ax::xyz, 1 },
        { "compensated xyz 2", true,  ax::xyz, 2 },
    };

    for( auto const & b : bcs ) {
        int n = 0;
        double max_err = 0;
        for( auto const & f : filters ) {
            uint64_t ref = 0;
            bool have_ref = false;
            for_all_partitions( [&]( uint3 const dims ) {
                for( auto const & td : tiles ) {
                    if ( gdims.x / td.x < dims.x || gdims.y / td.y < dims.y || gdims.z / td.z < dims.z ) continue;

                    uint64_t const cs = test_filter_config( dims, td, gdims, box, b.bc, 
                        make_int3( 3, 2, 2 ), f, b.xmin, b.xmax, max_err );
                    if ( ! have_ref ) { ref = cs; have_ref = true; }
                    CHECK( cs == ref, "%s, %s: fields not bit-identical to the first configuration (pdims %u,%u,%u tile %u,%u,%u)",
                        b.name, f.name, dims.x, dims.y, dims.z, td.x, td.y, td.z );
                    n++;
                }
            });
        }
        if ( mpi::rank() == 0 ) printf( "  %-28s %3d configurations, max. error %.2e\n", b.name, n, max_err );
        nconfig += n;
    }

    return test_result( __func__, nconfig );
}

/**
 * @brief Host model of a plane wave laser along x (1D Yee scheme)
 *
 * @details A plane wave along x, uniform in y and z, is an exact solution of
 *          the 3D Yee scheme that reduces to the 1D scheme for the pair
 *          ( Et, Bt ), with Ey = cos(pol) Et, Ez = sin(pol) Et,
 *          By = - sin(pol) Bt, Bz = cos(pol) Bt (Et at x = i Δx, Bt at
 *          x = (i+1/2) Δx), obtained from the vector potential
 *          A = a0 env(x) sin(k x) as Et = ∂A/∂x, Bt = ∂A/∂x (centered
 *          differences). All other components are 0. The model follows
 *          the operations done by laser::pulse::add() (launch on the interior
 *          and first upper guard cell, compensated filter along x with the
 *          upper guard cell extension, guard cell / boundary update) and
 *          emf::advance() (B/2, E, B/2 on the extended ranges, then guard cell
 *          / boundary update), in double precision.
 */
struct laser_line {
    int n;
    em3d::emf::bc::type lo, up;
    std::vector<double> Et, Bt;     // index i + 2, i in [-2, n+1]

    double & e( int i ) { return Et[ i + 2 ]; }
    double & b( int i ) { return Bt[ i + 2 ]; }

    bool periodic() const { return lo == em3d::emf::bc::periodic; }

    /// @brief Guard cell update and boundary conditions (emf::update_gc())
    void update_gc() {
        using bc = em3d::emf::bc;
        if ( periodic() ) {
            for( int g : { -2, -1 } ) { e(g) = e(g+n); b(g) = b(g+n); }
            for( int g : { n, n+1 } ) { e(g) = e(g-n); b(g) = b(g-n); }
            return;
        }
        // Tangential E / B images (Et, Bt are tangential to x walls)
        if ( lo == bc::pec ) { e(0) = 0; e(-1) = - e(1); b(-1) =   b(0); }
        if ( lo == bc::pmc ) {           e(-1) =   e(1); b(-1) = - b(0); }
        if ( up == bc::pec ) { e(n) = 0; e(n+1) = - e(n-1); b(n) =   b(n-1); b(n+1) =   b(n-2); }
        if ( up == bc::pmc ) {           e(n+1) =   e(n-1); b(n) = - b(n-1); b(n+1) = - b(n-2); }
    }

    /// @brief Laser envelope (see laser::kernel::lon_env())
    static double env( em3d::laser::envelope const & p, double const x ) {
        if ( x > p.start ) return 0;
        if ( x > p.start - p.rise ) { double const e = std::sin( M_PI_2 * ( x - p.start ) / p.rise ); return e*e; }
        if ( x > p.start - ( p.rise + p.flat ) ) return 1;
        if ( x > p.start - ( p.rise + p.flat + p.fall ) ) {
            double const e = std::sin( M_PI_2 * ( x - ( p.start - p.rise - p.flat - p.fall ) ) / p.fall ); return e*e;
        }
        return 0;
    }

    /// @brief One 3 point filter pass [a,b,c] on f (see filter::compensated)
    void kernel3( std::vector<double> & f, double const a, double const bb, double const c ) {
        std::vector<double> g( f );
        auto at = [&]( int i ) { return f[ i + 2 ]; };
        int const imax = periodic() ? n : n + 1;
        if ( periodic() ) { f[ 1 ] = f[ n + 1 ]; f[ n + 2 ] = f[ 2 ]; }
        for( int i = 0; i < imax; i++ ) g[ i + 2 ] = a * at( i - 1 ) + bb * at( i ) + c * at( i + 1 );
        f = g;
    }

    /// @brief laser::pulse::add() on zero fields
    laser_line( int const n, em3d::emf::bc::type const lo, em3d::emf::bc::type const up,
        em3d::laser::pulse const & laser, double const dx ) :
        n( n ), lo( lo ), up( up ), Et( n + 4, 0. ), Bt( n + 4, 0. ) {

        em3d::laser::envelope const p = laser.get_envelope();
        double const k = laser.omega0, a0 = laser.a0;
        auto A = [&]( double const x ) { return a0 * env( p, x ) * std::sin( k * x ); };

        // Interior and first upper guard cell (overwritten if periodic)
        for( int i = 0; i <= n; i++ ) {
            e(i) = ( A( ( i + 0.5 ) * dx ) - A( ( i - 0.5 ) * dx ) ) / dx;
            b(i) = ( A( ( i + 1.0 ) * dx ) - A( i * dx ) ) / dx;
        }
        if ( periodic() ) { e(n) = e(0); b(n) = b(0); }

        // Compensated filter along x (non-periodic guard cells stay 0)
        if ( laser.filter > 0 ) {
            for( unsigned f = 0; f < laser.filter; f++ ) {
                kernel3( Et, 0.25, 0.5, 0.25 );
                kernel3( Bt, 0.25, 0.5, 0.25 );
            }
            double const a = -0.25 * laser.filter, bb = 1 + 0.5 * laser.filter;
            kernel3( Et, a, bb, a );
            kernel3( Bt, a, bb, a );
        }
        update_gc();
    }

    /// @brief emf::advance()
    void advance( double const dt_dx ) {
        using bc = em3d::emf::bc;
        for( int i = -1; i <= n; i++ ) b(i) -= 0.5 * dt_dx * ( e(i+1) - e(i) );
        for( int i = 0; i <= n + 1; i++ ) e(i) -= dt_dx * ( b(i) - b(i-1) );
        if ( lo == bc::pec ) e(0) = 0;
        if ( up == bc::pec ) e(n) = 0;
        for( int i = -1; i <= n; i++ ) b(i) -= 0.5 * dt_dx * ( e(i+1) - e(i) );
        update_gc();
    }
};

/// @brief Laser test configuration (see test_laser())
struct laser_config {
    char const * name;
    em3d::emf::bc_type bc;
    float start, fwhm;
    float cos_pol, sin_pol, polarization;
    unsigned filter;
    int niter;
};

/**
 * @brief Tests the plane wave laser, single configuration
 *
 * @details Adds a plane wave laser to zero fields, and compares all E and B
 *          values (including guard cells) with the host model (laser_line)
 *          after the laser is added, and after `niter` iterations.
 *
 * @return  Checksum of the final fields (inside the tiles)
 */
uint64_t test_laser_config( uint3 const pdims, uint3 const tile_dims, uint3 const gdims,
    double3 const box, laser_config const & c, double & max_err ) {

    int3 const periodic = make_int3( c.bc.x.lower == em3d::emf::bc::periodic,
                                     c.bc.y.lower == em3d::emf::bc::periodic,
                                     c.bc.z.lower == em3d::emf::bc::periodic );
    mpi::cart3d parallel( pdims, periodic );
    uint3 const ntiles = make_uint3( gdims.x / tile_dims.x, gdims.y / tile_dims.y, gdims.z / tile_dims.z );

    float3 const fbox = make_float3( box.x, box.y, box.z );
    float3 const dx   = make_float3( box.x / gdims.x, box.y / gdims.y, box.z / gdims.z );
    double const dt   = 0.95 * em3d::emf::courant( dx );

    em3d::emf emf( ntiles, tile_dims, fbox, dt, parallel );
    emf.set_bc( c.bc );

    em3d::laser::plane_wave laser;
    laser.start  = c.start;
    laser.fwhm   = c.fwhm;
    laser.a0     = 1.0;
    laser.omega0 = 4.0;
    laser.cos_pol = c.cos_pol;
    laser.sin_pol = c.sin_pol;
    laser.polarization = c.polarization;
    laser.filter = c.filter;

    laser.add( emf );

    laser_line line( gdims.x, c.bc.x.lower, c.bc.x.upper, laser, dx.x );
    float2 const pol = laser.get_polarization();
    double const amp = laser.omega0 * laser.a0;

    double err = 0;
    uint64_t checksum = 0;
    auto compare = [&]( bool const final ) {
        for( int q = 0; q < 2; q++ ) {
            visit_all( q == 0 ? * emf.E : * emf.B, [&]( float3 const & val, int gi, int gj, int gl, bool inner ) {
                double ref[3];
                if ( q == 0 ) { double const f = line.e( gi ); ref[0] = 0; ref[1] = pol.x * f; ref[2] =   pol.y * f; }
                else          { double const f = line.b( gi ); ref[0] = 0; ref[1] = - pol.y * f; ref[2] = pol.x * f; }
                float const v3[3] = { val.x, val.y, val.z };
                for( int k = 0; k < 3; k++ ) err = std::max( err, std::abs( v3[k] - ref[k] ) / amp );
                if ( final && inner ) {
                    uint64_t const gidx = ( static_cast<uint64_t>( gl ) * gdims.y + gj ) * gdims.x + gi;
                    for( int k = 0; k < 3; k++ ) {
                        uint32_t bits; std::memcpy( &bits, &v3[k], 4 );
                        checksum ^= hash64( ( gidx * 8 + 3 * q + k ) ^ ( static_cast<uint64_t>( bits ) << 40 ) ^ ( static_cast<uint64_t>( bits ) * 0x2545F4914F6CDD1DULL ) );
                    }
                }
            });
        }
    };

    compare( false );
    double const err0 = err;
    for( int n = 0; n < c.niter; n++ ) {
        emf.advance();
        line.advance( dt / dx.x );
    }
    err = 0;
    compare( true );
    err = std::max( err, err0 );

    MPI_Allreduce( MPI_IN_PLACE, &err, 1, MPI_DOUBLE, MPI_MAX, parallel.get_comm() );
    MPI_Allreduce( MPI_IN_PLACE, &checksum, 1, MPI_UINT64_T, MPI_BXOR, parallel.get_comm() );

    double e0 = err0;
    MPI_Allreduce( MPI_IN_PLACE, &e0, 1, MPI_DOUBLE, MPI_MAX, parallel.get_comm() );
    CHECK( err < 1e-5, "%s: max. error vs. host model %g (after add() %g) (pdims %u,%u,%u tile %u,%u,%u)",
        c.name, err, e0, pdims.x, pdims.y, pdims.z, tile_dims.x, tile_dims.y, tile_dims.z );
    max_err = std::max( max_err, err );

    return checksum;
}

/**
 * @brief Tests the plane wave laser on all partitions, for several tile
 *        sizes
 *
 * @details See test_laser_config(). Configurations include periodic
 *          boundaries (with the pulse wrapping around), PEC / PMC walls along
 *          y and z (with a polarization compatible with the walls, so that
 *          the plane wave is still an exact solution), PEC / PMC walls along
 *          x (with the pulse overlapping the upper PMC wall when added, and
 *          reflecting from it) and open x boundaries; filter levels 0, 1 and
 *          2, and the polarization given by angle or by cos / sin. The final
 *          fields must be bit-identical for all partitions and tile sizes.
 */
int test_laser() {
    test_header( __func__ );
    int nconfig = 0;

    using bc = em3d::emf::bc;
    uint3   const gdims = make_uint3( 48, 12, 12 );
    double3 const box   = double3{ 4.8, 1.2, 1.2 };
    uint3   const tiles[] = { make_uint3( 4, 4, 3 ), make_uint3( 6, 3, 4 ) };

    auto make_bc = []( bc::type xl, bc::type xu, bc::type yl, bc::type yu, bc::type zl, bc::type zu ) {
        em3d::emf::bc_type b;
        b.x.lower = xl; b.x.upper = xu;
        b.y.lower = yl; b.y.upper = yu;
        b.z.lower = zl; b.z.upper = zu;
        return b;
    };

    laser_config const configs[] = {
        { "periodic, pol. 0.3",       make_bc( bc::periodic, bc::periodic, bc::periodic, bc::periodic, bc::periodic, bc::periodic ),
            3.6, 1.2, 0, 0, 0.3, 1, 40 },
        { "y pec, z pmc, pol. y",     make_bc( bc::periodic, bc::periodic, bc::pec, bc::pec, bc::pmc, bc::pmc ),
            3.6, 1.2, 0, 0, 0.0, 0, 40 },
        { "y pmc, z pec, pol. z",     make_bc( bc::periodic, bc::periodic, bc::pmc, bc::pmc, bc::pec, bc::pec ),
            3.6, 1.2, 0, 1, 0.0, 2, 40 },
        { "x pec/pmc, pol. 0.3",      make_bc( bc::pec, bc::pmc, bc::periodic, bc::periodic, bc::periodic, bc::periodic ),
            5.0, 1.2, 0, 0, 0.3, 1, 40 },
        { "x pmc/pec, pol. 0.3",      make_bc( bc::pmc, bc::pec, bc::periodic, bc::periodic, bc::periodic, bc::periodic ),
            5.0, 1.2, 0, 0, 0.3, 2, 40 },
        { "x none, pol. 0.3",         make_bc( bc::none, bc::none, bc::periodic, bc::periodic, bc::periodic, bc::periodic ),
            3.0, 1.0, 0, 0, 0.3, 1, 10 },
    };

    for( auto const & c : configs ) {
        uint64_t ref = 0;
        bool have_ref = false;
        int n = 0;
        double max_err = 0;
        for_all_partitions( [&]( uint3 const dims ) {
            for( auto const & td : tiles ) {
                if ( gdims.x / td.x < dims.x || gdims.y / td.y < dims.y || gdims.z / td.z < dims.z ) continue;
                uint64_t const cs = test_laser_config( dims, td, gdims, box, c, max_err );
                if ( ! have_ref ) { ref = cs; have_ref = true; }
                CHECK( cs == ref, "%s: fields not bit-identical to the first configuration (pdims %u,%u,%u tile %u,%u,%u)",
                    c.name, dims.x, dims.y, dims.z, td.x, td.y, td.z );
                n++;
            }
        });
        if ( mpi::rank() == 0 ) printf( "  %-28s %3d configurations, max. rel. error %.2e\n", c.name, n, max_err );
        nconfig += n;
    }

    return test_result( __func__, nconfig );
}

/**
 * @brief Host model of laser::gaussian::add() (double precision)
 *
 * @details Follows the operations done on the temporary laser grids:
 *          transverse E and all B components from the vector potential, set
 *          on the interior and first upper guard cell (see
 *          laser::kernel::laser_fields()), guard cell update (periodic
 *          directions only, since the global grid is modeled), longitudinal
 *          E component (lon_x(), on all rows including the first upper y / z
 *          guard cells), and the compensated filter along x with the upper
 *          guard cell extension.
 */
struct gaussian_model {
    int n[3];
    bool periodic[3];
    std::vector<double> f[6];   // Ex, Ey, Ez, Bx, By, Bz; index -1 .. n+1 on each axis

    size_t id( int i, int j, int k ) const {
        return ( ( k + 1 ) * (size_t) ( n[1] + 3 ) + ( j + 1 ) ) * ( n[0] + 3 ) + ( i + 1 );
    }
    double & at( int c, int i, int j, int k ) { return f[c][ id( i, j, k ) ]; }

    /// @brief Guard cell update along periodic directions (copy_to_gc())
    void wrap() {
        for( int a = 0; a < 3; a++ ) {
            if ( ! periodic[a] ) continue;
            for( int c = 0; c < 6; c++ )
            for( int k = -1; k <= n[2] + 1; k++ ) for( int j = -1; j <= n[1] + 1; j++ ) for( int i = -1; i <= n[0] + 1; i++ ) {
                int g[3] = { i, j, k };
                if ( g[a] >= 0 && g[a] < n[a] ) continue;
                int s[3] = { i, j, k };
                s[a] = ( g[a] + n[a] ) % n[a];
                at( c, i, j, k ) = at( c, s[0], s[1], s[2] );
            }
        }
    }

    /// @brief Vector potential profile (without polarization)
    static double gauss_A( em3d::laser::gaussian const & p, double const x, double const y, double const z ) {
        double const r2   = ( y - p.axis.x ) * ( y - p.axis.x ) + ( z - p.axis.y ) * ( z - p.axis.y );
        double const zf   = x - p.focus;
        double const z0   = p.omega0 * p.W0 * p.W0 / 2;
        double const curv = 0.5 * r2 * zf / ( z0*z0 + zf*zf );
        double const rWl2 = z0*z0 / ( z0*z0 + zf*zf );
        return p.a0 * laser_line::env( p.get_envelope(), x ) * 
               std::sqrt( rWl2 ) * std::exp( - r2 * rWl2 / ( p.W0 * p.W0 ) ) *
               std::sin( p.omega0 * ( zf + curv ) - std::atan2( zf, z0 ) );
    }

    void kernel3_x( double const a, double const b, double const c ) {
        for( int q : { 0, 1, 2, 3, 4, 5 } ) {
            std::vector<double> g( f[q] );
            for( int k = 0; k <= n[2]; k++ ) for( int j = 0; j <= n[1]; j++ ) for( int i = 0; i <= n[0]; i++ )
                g[ id( i, j, k ) ] = a * at( q, i-1, j, k ) + b * at( q, i, j, k ) + c * at( q, i+1, j, k );
            f[q] = g;
        }
        wrap();
    }

    gaussian_model( uint3 const gdims, int3 const per, em3d::laser::gaussian const & p, double3 const dx ) {
        n[0] = gdims.x; n[1] = gdims.y; n[2] = gdims.z;
        periodic[0] = per.x; periodic[1] = per.y; periodic[2] = per.z;
        for( auto & v : f ) v.assign( (size_t) ( n[0] + 3 ) * ( n[1] + 3 ) * ( n[2] + 3 ), 0. );

        float2 const pol = p.get_polarization();

        // Vector potential at grid position (i,j,k) (cell units)
        auto Ay = [&]( double i, double j, double k ) { return gauss_A( p, i * dx.x, j * dx.y, k * dx.z ) * pol.x; };
        auto Az = [&]( double i, double j, double k ) { return gauss_A( p, i * dx.x, j * dx.y, k * dx.z ) * pol.y; };

        // Transverse E and all B components, interior and first upper guard cell
        for( int k = 0; k <= n[2]; k++ ) for( int j = 0; j <= n[1]; j++ ) for( int i = 0; i <= n[0]; i++ ) {
            at( 1, i, j, k ) = ( Ay( i + 0.5, j + 0.5, k ) - Ay( i - 0.5, j + 0.5, k ) ) / dx.x;
            at( 2, i, j, k ) = ( Az( i + 0.5, j, k + 0.5 ) - Az( i - 0.5, j, k + 0.5 ) ) / dx.x;
            at( 3, i, j, k ) = ( Az( i, j + 1, k + 0.5 ) - Az( i, j, k + 0.5 ) ) / dx.y -
                               ( Ay( i, j + 0.5, k + 1 ) - Ay( i, j + 0.5, k ) ) / dx.z;
            at( 4, i, j, k ) = - ( Az( i + 1, j, k + 0.5 ) - Az( i, j, k + 0.5 ) ) / dx.x;
            at( 5, i, j, k ) =   ( Ay( i + 1, j + 0.5, k ) - Ay( i, j + 0.5, k ) ) / dx.x;
        }
        wrap();

        // Longitudinal E component
        double const dx_dy = dx.x / dx.y, dx_dz = dx.x / dx.z;
        for( int k = 0; k <= n[2]; k++ ) for( int j = 0; j <= n[1]; j++ ) {
            double sE = 0;
            for( int i = n[0] - 1; i >= 0; i-- ) {
                sE += dx_dy * ( at( 1, i+1, j, k ) - at( 1, i+1, j-1, k ) ) + dx_dz * ( at( 2, i+1, j, k ) - at( 2, i+1, j, k-1 ) );
                at( 0, i, j, k ) = sE;
            }
        }
        wrap();

        // Compensated filter along x
        if ( p.filter > 0 ) {
            for( unsigned q = 0; q < p.filter; q++ ) kernel3_x( 0.25, 0.5, 0.25 );
            double const a = -0.25 * p.filter, b = 1 + 0.5 * p.filter;
            kernel3_x( a, b, a );
        }
    }
};

/// @brief Gaussian laser test configuration (see test_gaussian())
struct gaussian_config {
    char const * name;
    em3d::emf::bc_type bc;
    float start, fwhm, W0, focus;
    float2 axis;
    float cos_pol, sin_pol, polarization;
    unsigned filter;
    int niter;
};

/**
 * @brief Tests the Gaussian laser, single configuration
 *
 * @details Adds a Gaussian laser to zero fields and compares the values with
 *          the host model (gaussian_model): all values inside the tiles, and
 *          the values on the PEC / PMC wall nodes (0 for E tangential / B
 *          normal on PEC walls, the laser value for E tangential / B normal
 *          on PMC walls, including the free values on the first upper guard
 *          cell). Also checks that the discrete div E and div B are 0 (away
 *          from the walls) after add() and after `niter` iterations, and
 *          that all fields are 0 behind the pulse (no static tail).
 *
 * @note The results are not required to be bit-identical for different
 *       partitions / tile sizes, since the order of the sums done by
 *       lon_x() depends on these.
 */
void test_gaussian_config( uint3 const pdims, uint3 const tile_dims, uint3 const gdims,
    double3 const box, gaussian_config const & c, double & max_err, double & max_div, double & max_tail ) {

    int3 const periodic = make_int3( c.bc.x.lower == em3d::emf::bc::periodic,
                                     c.bc.y.lower == em3d::emf::bc::periodic,
                                     c.bc.z.lower == em3d::emf::bc::periodic );
    mpi::cart3d parallel( pdims, periodic );
    uint3 const ntiles = make_uint3( gdims.x / tile_dims.x, gdims.y / tile_dims.y, gdims.z / tile_dims.z );

    float3 const fbox = make_float3( box.x, box.y, box.z );
    float3 const dx   = make_float3( box.x / gdims.x, box.y / gdims.y, box.z / gdims.z );
    double const dt   = 0.95 * em3d::emf::courant( dx );

    em3d::emf emf( ntiles, tile_dims, fbox, dt, parallel );
    emf.set_bc( c.bc );

    em3d::laser::gaussian laser;
    laser.start  = c.start;
    laser.fwhm   = c.fwhm;
    laser.a0     = 1.0;
    laser.omega0 = 4.0;
    laser.W0     = c.W0;
    laser.focus  = c.focus;
    laser.axis   = c.axis;
    laser.cos_pol = c.cos_pol;
    laser.sin_pol = c.sin_pol;
    laser.polarization = c.polarization;
    laser.filter = c.filter;

    laser.add( emf );

    gaussian_model model( gdims, periodic, laser, double3{ dx.x, dx.y, dx.z } );
    double const amp = laser.omega0 * laser.a0;

    using bc = em3d::emf::bc;
    int const gd[3] = { (int) gdims.x, (int) gdims.y, (int) gdims.z };
    bc::type const lo[3] = { c.bc.x.lower, c.bc.y.lower, c.bc.z.lower };
    bc::type const up[3] = { c.bc.x.upper, c.bc.y.upper, c.bc.z.upper };
    auto wall = []( bc::type t ) { return t == bc::pec || t == bc::pmc; };

    // Expected value of component c of field q (0 - E, 1 - B) at global cell
    // g, returns false if the value is not checked (guard cells other than
    // wall nodes, image values)
    auto expected = [&]( int const q, int const comp, int const g[3], double & val ) {
        bool zero = false;
        for( int a = 0; a < 3; a++ ) {
            bool const lower_node = ( g[a] == 0     && wall( lo[a] ) );
            bool const upper_node = ( g[a] == gd[a] && wall( up[a] ) );
            if ( g[a] < 0 || g[a] > gd[a] || ( g[a] == gd[a] && ! upper_node ) ) return false;
            if ( lower_node || upper_node ) {
                // Components on the wall plane: E tangential, B normal
                bool const on_wall = ( q == 0 ) ? ( comp != a ) : ( comp == a );
                if ( ! on_wall ) {
                    if ( upper_node ) return false;     // image value
                    continue;
                }
                bc::type const t = lower_node ? lo[a] : up[a];
                if ( t == bc::pec ) zero = true;
            }
        }
        val = zero ? 0 : model.at( 3 * q + comp, g[0], g[1], g[2] );
        return true;
    };

    double err = 0;
    for( int q = 0; q < 2; q++ ) {
        visit_all( q == 0 ? * emf.E : * emf.B, [&]( float3 const & v, int gi, int gj, int gl, bool ) {
            int const g[3] = { gi, gj, gl };
            float const v3[3] = { v.x, v.y, v.z };
            for( int comp = 0; comp < 3; comp++ ) {
                double ref;
                if ( expected( q, comp, g, ref ) ) err = std::max( err, std::abs( v3[comp] - ref ) / amp );
            }
        });
    }

    // Discrete divergence (global fields, gathered on all ranks)
    size_t const ncell = (size_t) gd[0] * gd[1] * gd[2];
    std::vector<double> glob( 6 * ncell );
    auto div = [&]( ) {
        std::fill( glob.begin(), glob.end(), 0. );
        for( int q = 0; q < 2; q++ ) {
            visit_all( q == 0 ? * emf.E : * emf.B, [&]( float3 const & v, int gi, int gj, int gl, bool inner ) {
                if ( ! inner ) return;
                size_t const id = ( (size_t) gl * gd[1] + gj ) * gd[0] + gi;
                glob[ ( 3 * q + 0 ) * ncell + id ] = v.x;
                glob[ ( 3 * q + 1 ) * ncell + id ] = v.y;
                glob[ ( 3 * q + 2 ) * ncell + id ] = v.z;
            });
        }
        MPI_Allreduce( MPI_IN_PLACE, glob.data(), glob.size(), MPI_DOUBLE, MPI_SUM, parallel.get_comm() );
        auto F = [&]( int q, int i, int j, int k ) { return glob[ q * ncell + ( (size_t) k * gd[1] + j ) * gd[0] + i ]; };
        // Cells next to lower walls are skipped (div B there uses the normal
        // B on the wall, set to 0 on PEC walls)
        double d = 0;
        for( int k = 2; k < gd[2] - 1; k++ ) for( int j = 2; j < gd[1] - 1; j++ ) for( int i = 2; i < gd[0] - 1; i++ ) {
            // div E at node (i,j,k), div B at cell center (i-1/2, j-1/2, k-1/2)
            double const dE = ( F(0,i,j,k) - F(0,i-1,j,k) ) / dx.x + ( F(1,i,j,k) - F(1,i,j-1,k) ) / dx.y +
                              ( F(2,i,j,k) - F(2,i,j,k-1) ) / dx.z;
            double const dB = ( F(3,i,j-1,k-1) - F(3,i-1,j-1,k-1) ) / dx.x + ( F(4,i-1,j,k-1) - F(4,i-1,j-1,k-1) ) / dx.y +
                              ( F(5,i-1,j-1,k) - F(5,i-1,j-1,k-1) ) / dx.z;
            d = std::max( d, std::max( std::abs( dE ), std::abs( dB ) ) * dx.x / amp );
        }
        return d;
    };

    double dv = div();

    // No static tail: all fields must be 0 behind the pulse (allowing for
    // the cells reached by the filter)
    double tail = 0;
    {
        em3d::laser::envelope const env = laser.get_envelope();
        double const back = env.start - ( env.rise + env.flat + env.fall );
        int const imax = std::floor( back / dx.x ) - 2 - (int) c.filter;
        for( int q = 0; q < 2; q++ ) {
            visit_all( q == 0 ? * emf.E : * emf.B, [&]( float3 const & v, int gi, int, int, bool inner ) {
                if ( inner && gi < imax ) 
                    tail = std::max( tail, std::max( std::abs( v.x ), std::max( std::abs( v.y ), std::abs( v.z ) ) ) / amp );
            });
        }
        MPI_Allreduce( MPI_IN_PLACE, &tail, 1, MPI_DOUBLE, MPI_MAX, parallel.get_comm() );
    }

    for( int n = 0; n < c.niter; n++ ) emf.advance();
    dv = std::max( dv, div() );

    MPI_Allreduce( MPI_IN_PLACE, &err, 1, MPI_DOUBLE, MPI_MAX, parallel.get_comm() );

    CHECK( err < 1e-5, "%s: max. error vs. host model %g (pdims %u,%u,%u tile %u,%u,%u)",
        c.name, err, pdims.x, pdims.y, pdims.z, tile_dims.x, tile_dims.y, tile_dims.z );
    CHECK( dv < 1e-5, "%s: max. divergence %g (pdims %u,%u,%u tile %u,%u,%u)",
        c.name, dv, pdims.x, pdims.y, pdims.z, tile_dims.x, tile_dims.y, tile_dims.z );
    CHECK( tail < 1e-6, "%s: max. field behind the pulse %g (pdims %u,%u,%u tile %u,%u,%u)",
        c.name, tail, pdims.x, pdims.y, pdims.z, tile_dims.x, tile_dims.y, tile_dims.z );
    max_err = std::max( max_err, err );
    max_div = std::max( max_div, dv );
    max_tail = std::max( max_tail, tail );
}

/**
 * @brief Tests the Gaussian laser on all partitions, for several tile sizes
 *
 * @details See test_gaussian_config(). Configurations include open and
 *          periodic boundaries, and PEC / PMC walls along x, y and z with the
 *          beam close to the upper walls (and overlapping the upper x wall
 *          when added); filter levels 0 to 2 and the polarization given by
 *          angle or by cos / sin.
 */
int test_gaussian() {
    test_header( __func__ );
    int nconfig = 0;

    using bc = em3d::emf::bc;
    uint3   const gdims = make_uint3( 48, 24, 24 );
    double3 const box   = double3{ 4.8, 2.4, 2.4 };
    // The 48 cell tile has more than 1 warp-sized chunk along x in lon_x()
    uint3   const tiles[] = { make_uint3( 4, 4, 3 ), make_uint3( 6, 3, 4 ), make_uint3( 48, 4, 4 ) };

    auto make_bc = []( bc::type xl, bc::type xu, bc::type yl, bc::type yu, bc::type zl, bc::type zu ) {
        em3d::emf::bc_type b;
        b.x.lower = xl; b.x.upper = xu;
        b.y.lower = yl; b.y.upper = yu;
        b.z.lower = zl; b.z.upper = zu;
        return b;
    };

    gaussian_config const configs[] = {
        { "x none, y/z per., pol. 0.3",  make_bc( bc::none, bc::none, bc::periodic, bc::periodic, bc::periodic, bc::periodic ),
            3.6, 1.2, 0.6, 2.4, make_float2( 1.2, 1.2 ), 0, 0, 0.3, 1, 10 },
        { "x per., y/z pmc, pol. y",     make_bc( bc::periodic, bc::periodic, bc::pmc, bc::pmc, bc::pmc, bc::pmc ),
            3.6, 1.2, 0.8, 3.0, make_float2( 1.8, 1.6 ), 0, 0, 0.0, 0, 10 },
        { "x pec/pmc, y pec/pmc, z per.", make_bc( bc::pec, bc::pmc, bc::pec, bc::pmc, bc::periodic, bc::periodic ),
            4.7, 1.2, 0.8, 4.0, make_float2( 1.8, 1.2 ), 0, 0, 0.3, 2, 10 },
        { "x none, y pmc/pec, z pec/pmc", make_bc( bc::none, bc::none, bc::pmc, bc::pec, bc::pec, bc::pmc ),
            3.6, 1.2, 0.8, 2.0, make_float2( 1.6, 1.8 ), 0, 1, 0.0, 1, 10 },
    };

    for( auto const & c : configs ) {
        int n = 0;
        double max_err = 0, max_div = 0, max_tail = 0;
        for_all_partitions( [&]( uint3 const dims ) {
            for( auto const & td : tiles ) {
                if ( gdims.x / td.x < dims.x || gdims.y / td.y < dims.y || gdims.z / td.z < dims.z ) continue;
                test_gaussian_config( dims, td, gdims, box, c, max_err, max_div, max_tail );
                n++;
            }
        });
        if ( mpi::rank() == 0 ) printf( "  %-30s %3d configs, max. rel. error %.2e, div %.2e, tail %.2e\n", c.name, n, max_err, max_div, max_tail );
        nconfig += n;
    }

    return test_result( __func__, nconfig );
}

/**
 * @brief Test function for field::electric / field::magnetic, with a
 *        different dependence on x, y and z for each component
 */
struct test_field_func {
    double amp, phase;

    __host__ __device__ double3 operator()( double3 const p ) const {
        return make_double3(
            amp * ( 0.3 + sin( 1.1 * p.x + 0.7 * p.y - 0.4 * p.z + phase ) ),
            amp * ( 0.1 - sin( 0.6 * p.x - 1.3 * p.y + 0.9 * p.z + phase ) ),
            amp * ( 0.2 + cos( 0.8 * p.x + 0.5 * p.y + 1.4 * p.z + phase ) )
        );
    }
};

/**
 * @brief E or B field of a cavity mode (see yee_standing) at a given time, as
 *        a function of the position
 */
struct test_field_mode {
    double3 amp, k, phi;
    bool electric;

    test_field_mode( yee_standing const & m, bool const electric, double const t ) :
        k( make_double3( m.k[0], m.k[1], m.k[2] ) ), phi( make_double3( m.phi[0], m.phi[1], m.phi[2] ) ),
        electric( electric )
    {
        double const * const a = electric ? m.E0 : m.B0;
        double const f = electric ? std::cos( m.w * t ) : std::sin( m.w * t );
        amp = make_double3( a[0] * f, a[1] * f, a[2] * f );
    }

    __host__ __device__ double3 operator()( double3 const p ) const {
        double const ax = k.x * p.x + phi.x, ay = k.y * p.y + phi.y, az = k.z * p.z + phi.z;
        double const cx = cos( ax ), cy = cos( ay ), cz = cos( az );
        double const sx = sin( ax ), sy = sin( ay ), sz = sin( az );
        if ( electric ) return make_double3( amp.x * cx * sy * sz, amp.y * sx * cy * sz, amp.z * sx * sy * cz );
        return make_double3( amp.x * sx * cy * cz, amp.y * cx * sy * cz, amp.z * cx * cy * sz );
    }
};

/**
 * @brief Function that is only finite inside a box (NaN outside)
 */
struct test_field_inside {
    double3 box;

    __host__ __device__ double3 operator()( double3 const p ) const {
        double const v = sqrt( p.x ) + sqrt( box.x - p.x ) + sqrt( p.y ) + sqrt( box.y - p.y ) +
                         sqrt( p.z ) + sqrt( box.z - p.z );
        return make_double3( v, v, v );
    }
};

/**
 * @brief Tests field::electric, field::magnetic and field::vector_potential
 *
 * @details For several boundary conditions, tile sizes, and all partitions:
 *          - Values: starting from non zero fields, adds E, then B, and then B
 *            from a vector potential, and compares all values, including all
 *            guard cells, with a host calculation. Adding E must not change B
 *            and vice versa, and the fields must be bit-identical for all
 *            partitions and tile sizes.
 *          - Cavity mode: E and B are set from the exact mode at t > 0 (both
 *            non zero), and compared with the exact solution after 20
 *            iterations. B is set with field::magnetic and with
 *            field::vector_potential (the discrete curl of the E mode is
 *            proportional to the B mode).
 *          Also checks that:
 *          - uniform E and B fields with open boundaries do not change when
 *            advancing the fields (this requires the guard cells);
 *          - with a moving window the position includes the window motion;
 *          - the function is not evaluated outside periodic and conducting
 *            boundaries (a function that is not finite there can be used).
 */
int test_field() {
    test_header( __func__ );
    int nconfig = 0;

    using bc = em3d::emf::bc;
    uint3   const gdims = make_uint3( 36, 24, 24 );
    double3 const box   = double3{ 3.6, 2.0, 1.8 };
    float3  const fbox  = make_float3( box.x, box.y, box.z );
    float3  const dx    = make_float3( fbox.x / gdims.x, fbox.y / gdims.y, fbox.z / gdims.z );
    double  const dt    = 0.95 * em3d::emf::courant( dx );
    uint3   const tiles[] = { make_uint3( 4, 4, 3 ), make_uint3( 6, 3, 4 ) };

    auto make_bc = []( bc::type xl, bc::type xu, bc::type yl, bc::type yu, bc::type zl, bc::type zu ) {
        em3d::emf::bc_type b;
        b.x.lower = xl; b.x.upper = xu;
        b.y.lower = yl; b.y.upper = yu;
        b.z.lower = zl; b.z.upper = zu;
        return b;
    };

    struct { char const * name; em3d::emf::bc_type bc; } const configs[] = {
        { "periodic",                     make_bc( bc::periodic, bc::periodic, bc::periodic, bc::periodic, bc::periodic, bc::periodic ) },
        { "open",                         make_bc( bc::none, bc::none, bc::none, bc::none, bc::none, bc::none ) },
        { "pec",                          make_bc( bc::pec, bc::pec, bc::pec, bc::pec, bc::pec, bc::pec ) },
        { "pmc",                          make_bc( bc::pmc, bc::pmc, bc::pmc, bc::pmc, bc::pmc, bc::pmc ) },
        { "x pec/pmc, y pmc/pec, z per",  make_bc( bc::pec, bc::pmc, bc::pmc, bc::pec, bc::periodic, bc::periodic ) },
        { "x open, y pec/pmc, z per",     make_bc( bc::none, bc::none, bc::pec, bc::pmc, bc::periodic, bc::periodic ) },
        { "x per, y open/pmc, z pec/open", make_bc( bc::periodic, bc::periodic, bc::none, bc::pmc, bc::pec, bc::none ) },
    };

    // Host value of component c of f at the Yee position of cell (i,j,k)
    auto host_value = [&]( auto const & f, bool const electric, int const c, int const i, int const j, int const k, double const x0 = 0 ) {
        double const own = electric ? 0.5 : 0.0, other = electric ? 0.0 : 0.5;
        double3 const v = f( make_double3(
            x0 + ( i + ( c == 0 ? own : other ) ) * dx.x,
                 ( j + ( c == 1 ? own : other ) ) * dx.y,
                 ( k + ( c == 2 ? own : other ) ) * dx.z ) );
        return ( c == 0 ) ? v.x : ( ( c == 1 ) ? v.y : v.z );
    };

    // Host value of component c of the discrete curl of f at cell (i,j,k)
    auto host_curl = [&]( auto const & f, int const c, int const i, int const j, int const k ) {
        double const d[3] = { dx.x, dx.y, dx.z };
        int const c1 = ( c + 1 ) % 3, c2 = ( c + 2 ) % 3;
        // Derivative of component q of f along direction dir
        auto deriv = [&]( int const q, int const dir ) {
            return ( host_value( f, true, q, i + ( dir == 0 ), j + ( dir == 1 ), k + ( dir == 2 ) ) -
                     host_value( f, true, q, i, j, k ) ) / d[ dir ];
        };
        return deriv( c2, c1 ) - deriv( c1, c2 );
    };

    // All values, including guard cells
    auto get_all = []( grid::tiled3d_vec3<float> & g ) {
        std::vector<float3> v;
        visit_all( g, [&]( float3 const & val, int, int, int, bool ) { v.push_back( val ); } );
        return v;
    };
    auto same = []( std::vector<float3> const & a, std::vector<float3> const & b ) {
        return a.size() == b.size() && std::memcmp( a.data(), b.data(), a.size() * sizeof( float3 ) ) == 0;
    };

    // Checksum of the values inside the tiles, does not depend on the partition
    auto checksum = [&]( em3d::emf & emf, MPI_Comm comm ) {
        uint64_t cs = 0;
        for( int q = 0; q < 2; q++ ) {
            visit_all( q == 0 ? * emf.E : * emf.B, [&]( float3 const & val, int gi, int gj, int gk, bool inner ) {
                if ( ! inner ) return;
                uint64_t const gidx = ( static_cast<uint64_t>( gk ) * gdims.y + gj ) * gdims.x + gi;
                uint32_t bits[3]; std::memcpy( bits, &val, sizeof( bits ) );
                for( int c = 0; c < 3; c++ ) cs ^= hash64( hash64( gidx * 8 + 3 * q + c ) ^ bits[c] );
            });
        }
        MPI_Allreduce( MPI_IN_PLACE, &cs, 1, MPI_UINT64_T, MPI_BXOR, comm );
        return cs;
    };

    auto comm_max = []( double v, MPI_Comm comm ) {
        MPI_Allreduce( MPI_IN_PLACE, &v, 1, MPI_DOUBLE, MPI_MAX, comm );
        return v;
    };

    test_field_func const E0{ 0.5, 0.3 }, B0{ 0.7, 1.9 }, fE{ 1.3, -0.8 }, fB{ 0.9, 2.6 }, fA{ 0.6, 0.7 };

    // Values and cavity modes
    for( auto const & c : configs ) {
        em3d::emf::bc::type const lo[3] = { c.bc.x.lower, c.bc.y.lower, c.bc.z.lower };
        em3d::emf::bc::type const up[3] = { c.bc.x.upper, c.bc.y.upper, c.bc.z.upper };
        int const gd[3] = { (int) gdims.x, (int) gdims.y, (int) gdims.z };
        int3 const periodic = make_int3( lo[0] == bc::periodic, lo[1] == bc::periodic, lo[2] == bc::periodic );
        bool const open = lo[0] == bc::none || lo[1] == bc::none || lo[2] == bc::none ||
                          up[0] == bc::none || up[1] == bc::none || up[2] == bc::none;

        // Checks if the value on a cell is set directly (inside the box, open
        // boundary guard cells and upper pmc wall nodes). All other guard cells
        // are images / copies.
        auto direct = [&]( int const i, int const j, int const k ) {
            int const g[3] = { i, j, k };
            for( int a = 0; a < 3; a++ ) {
                if ( g[a] < 0 && lo[a] != bc::none ) return false;
                if ( g[a] >= gd[a] && up[a] != bc::none && ! ( g[a] == gd[a] && up[a] == bc::pmc ) ) return false;
            }
            return true;
        };

        uint64_t ref = 0;
        bool have_ref = false;
        double max_err = 0, max_mode = 0;
        int n = 0;

        for_all_partitions( [&]( uint3 const dims ) {
            for( auto const & td : tiles ) {
                if ( gdims.x / td.x < dims.x || gdims.y / td.y < dims.y || gdims.z / td.z < dims.z ) continue;
                mpi::cart3d parallel( dims, periodic );
                uint3 const ntiles = gdims / td;

                // Values
                {
                    em3d::emf emf( ntiles, td, fbox, dt, parallel ), expected( ntiles, td, fbox, dt, parallel );
                    emf.set_bc( c.bc );
                    expected.set_bc( c.bc );

                    // added: 0 - initial fields, 1 - after adding E and B,
                    //        2 - after also adding B from a vector potential
                    auto fill = [&]( em3d::emf & e, int const added ) {
                        fill_all( * e.E, [&]( int q, int i, int j, int k, bool ) -> float {
                            if ( ! direct( i, j, k ) ) return 1e30f;
                            float const v = host_value( E0, true, q, i, j, k );
                            return added ? v + host_value( fE, true, q, i, j, k ) : v;
                        } );
                        fill_all( * e.B, [&]( int q, int i, int j, int k, bool ) -> float {
                            if ( ! direct( i, j, k ) ) return 1e30f;
                            float v = host_value( B0, false, q, i, j, k );
                            if ( added > 0 ) v += host_value( fB, false, q, i, j, k );
                            if ( added > 1 ) v += host_curl( fA, q, i, j, k );
                            return v;
                        } );
                        e.update_gc();
                    };
                    fill( emf, 0 );

                    auto const B_before = get_all( * emf.B );
                    em3d::field::electric( fE ).add( emf );
                    CHECK( same( B_before, get_all( * emf.B ) ), "%s: field::electric changed B", c.name );

                    auto const E_before = get_all( * emf.E );
                    em3d::field::magnetic( fB ).add( emf );
                    CHECK( same( E_before, get_all( * emf.E ) ), "%s: field::magnetic changed E", c.name );

                    auto compare = [&]( int const added ) {
                        fill( expected, added );

                        // The function is evaluated in double precision, so (almost)
                        // all values must be identical
                        double err[2] = { 0, 0 };
                        long ndiff = 0, ntotal = 0;
                        for( int q = 0; q < 2; q++ ) {
                            auto const a = get_all( q == 0 ? * emf.E      : * emf.B      );
                            auto const b = get_all( q == 0 ? * expected.E : * expected.B );
                            for( size_t i = 0; i < a.size(); i++ ) {
                                double const e = std::max( { std::abs( double( a[i].x ) - b[i].x ),
                                    std::abs( double( a[i].y ) - b[i].y ), std::abs( double( a[i].z ) - b[i].z ) } );
                                if ( ! ( e <= err[q] ) ) err[q] = std::isfinite( e ) ? e : 1e30;
                                if ( e != 0 ) ndiff++;
                                ntotal++;
                            }
                            err[q] = comm_max( err[q], parallel.get_comm() );
                            CHECK( err[q] < 5e-7, "%s: %s max. error %g (pdims %u,%u,%u tile %u,%u,%u)", c.name,
                                q == 0 ? "E" : "B", err[q], dims.x, dims.y, dims.z, td.x, td.y, td.z );
                            max_err = std::max( max_err, err[q] );
                        }

                        CHECK( ndiff <= ntotal / 1000, "%s: %ld of %ld values are not identical", c.name, ndiff, ntotal );
                    };
                    compare( 1 );

                    auto const E_added = get_all( * emf.E );
                    em3d::field::vector_potential( fA ).add( emf );
                    CHECK( same( E_added, get_all( * emf.E ) ), "%s: field::vector_potential changed E", c.name );
                    compare( 2 );

                    uint64_t const cs = checksum( emf, parallel.get_comm() );
                    if ( ! have_ref ) { ref = cs; have_ref = true; }
                    CHECK( cs == ref, "%s: fields not bit-identical to the first configuration (pdims %u,%u,%u tile %u,%u,%u)",
                        c.name, dims.x, dims.y, dims.z, td.x, td.y, td.z );
                }

                // Cavity mode, B from the field or from a vector potential
                if ( ! open ) for( bool const vecpot : { false, true } ) {
                    em3d::emf emf( ntiles, td, fbox, dt, parallel );
                    emf.set_bc( c.bc );

                    yee_standing const mode( make_int3( 1, 2, 1 ), c.bc, box, gdims, dt, double3{ 0.3, -1.0, 0.7 } );
                    double const t0 = 0.6 / mode.w;
                    em3d::field::electric( test_field_mode( mode, true,  t0 ) ).add( emf );
                    if ( vecpot ) {
                        // From the exact mode: curl E0 = - 2 sin( w dt / 2 ) / ( dt cos( w dt / 2 ) ) B0
                        test_field_mode A( mode, true, 0 );
                        double const f = - std::sin( mode.w * t0 ) * dt / ( 2 * std::tan( mode.w * dt / 2 ) );
                        A.amp = make_double3( f * A.amp.x, f * A.amp.y, f * A.amp.z );
                        em3d::field::vector_potential( A ).add( emf );
                    } else {
                        em3d::field::magnetic( test_field_mode( mode, false, t0 ) ).add( emf );
                    }

                    int const niter = 20;
                    for( int i = 0; i < niter; i++ ) emf.advance();

                    double const t = t0 + niter * dt;
                    double err = 0;
                    for( int q = 0; q < 2; q++ ) {
                        visit_all( q == 0 ? * emf.E : * emf.B, [&]( float3 const & val, int i, int j, int k, bool ) {
                            float const v[3] = { val.x, val.y, val.z };
                            for( int d = 0; d < 3; d++ )
                                err = std::max( err, std::abs( v[d] - ( q == 0 ? mode.E( d, i, j, k, t ) : mode.B( d, i, j, k, t ) ) ) );
                        });
                    }
                    err = comm_max( err, parallel.get_comm() );
                    CHECK( err < 1e-5, "%s: cavity mode max. error %g (pdims %u,%u,%u)", c.name, err, dims.x, dims.y, dims.z );
                    max_mode = std::max( max_mode, err );

                    // Not finite outside the box, stops the code if evaluated
                    // there. The box is slightly larger because of the round
                    // off in dx, and to include the upper wall nodes.
                    double3 const fin = make_double3( box.x + 1e-6, box.y + 1e-6, box.z + 1e-6 );
                    em3d::field::electric( test_field_inside{ fin } ).add( emf );
                    em3d::field::vector_potential( test_field_inside{ fin } ).add( emf );
                }
                n++;
            }
        });
        if ( mpi::root() ) {
            printf( "  %-30s %3d configurations, max. error %.1e", c.name, n, max_err );
            if ( ! open ) printf( ", cavity mode %.1e", max_mode );
            printf( "\n" );
        }
        nconfig += n;
    }

    // Uniform fields and moving window, open boundaries along x, y and z
    for_all_partitions( [&]( uint3 const dims ) {
        uint3 const td = tiles[0];
        uint3 const ntiles = gdims / td;
        if ( ntiles.x < dims.x || ntiles.y < dims.y || ntiles.z < dims.z ) return;
        mpi::cart3d parallel( dims, make_int3( 0, 0, 0 ) );

        {
            em3d::emf emf( ntiles, td, fbox, dt, parallel );
            em3d::field::electric( em3d::field::uniform{ 0.4, -0.5, 0.6 } ).add( emf );
            em3d::field::magnetic( em3d::field::uniform{ 0.1, 0.2, -0.3 } ).add( emf );
            for( int i = 0; i < 40; i++ ) emf.advance();

            size_t bad = 0;
            visit_all( * emf.E, [&]( float3 const & v, int, int, int, bool ) { if ( v.x != 0.4f || v.y != -0.5f || v.z != 0.6f ) bad++; } );
            visit_all( * emf.B, [&]( float3 const & v, int, int, int, bool ) { if ( v.x != 0.1f || v.y != 0.2f || v.z != -0.3f ) bad++; } );
            CHECK( bad == 0, "uniform fields with open boundaries: %zu values changed (pdims %u,%u,%u)", bad, dims.x, dims.y, dims.z );
        }

        {
            em3d::emf emf( ntiles, td, fbox, dt, parallel, true );
            while( emf.get_moving_window().n_move() < 5 ) emf.advance();
            em3d::field::electric( fE ).add( emf );
            em3d::field::magnetic( fB ).add( emf );

            double const x0 = emf.get_moving_window().motion();
            double err = 0;
            for( int q = 0; q < 2; q++ ) {
                visit_all( q == 0 ? * emf.E : * emf.B, [&]( float3 const & val, int i, int j, int k, bool ) {
                    float const v[3] = { val.x, val.y, val.z };
                    for( int d = 0; d < 3; d++ )
                        err = std::max( err, std::abs( v[d] - ( q == 0 ? host_value( fE, true, d, i, j, k, x0 ) : host_value( fB, false, d, i, j, k, x0 ) ) ) );
                });
            }
            CHECK( err < 5e-7, "moving window: max. error %g (pdims %u,%u,%u)", err, dims.x, dims.y, dims.z );
        }
        nconfig++;
    });

    return test_result( __func__, nconfig );
}

/**
 * @brief Periodic vector potential, 3 waves along different directions, for
 *        test_vector_potential()
 */
struct test_vecpot_A {
    /// @brief 2 pi / box
    double3 k;
    static constexpr double amp = 0.1;

    /// @brief Phases of A.x, A.y and A.z
    __host__ __device__ double3 phase( double3 const p ) const {
        return make_double3(
            k.x * p.x + 2 * k.y * p.y + k.z * p.z + 0.3,
            2 * k.x * p.x + k.y * p.y - k.z * p.z + 1.2,
            k.x * p.x - k.y * p.y + 2 * k.z * p.z + 2.1 );
    }

    __host__ __device__ double3 operator()( double3 const p ) const {
        double3 const a = phase( p );
        return make_double3( amp * cos( a.x ), amp * cos( a.y ), amp * cos( a.z ) );
    }
};

/// @brief Analytic curl of test_vecpot_A
struct test_vecpot_B {
    test_vecpot_A A;

    __host__ __device__ double3 operator()( double3 const p ) const {
        double3 const a = A.phase( p );
        double const sx = A.amp * sin( a.x ), sy = A.amp * sin( a.y ), sz = A.amp * sin( a.z );
        return make_double3(     A.k.y * sz -     A.k.z * sy,
                             -   A.k.z * sx +     A.k.x * sz,
                             - 2 * A.k.x * sy + 2 * A.k.y * sx );
    }
};

/// @brief Non periodic vector potential of a uniform B field
struct test_vecpot_uniform {
    double3 B;

    __host__ __device__ double3 operator()( double3 const p ) const {
        return make_double3( B.y * p.z, B.z * p.x, B.x * p.y );
    }
};

/**
 * @brief Maximum value of the discrete div B, in units of 1 / dx (local)
 */
double max_div_b( em3d::emf & emf ) {
    float3 const dx = emf.get_dx();
    double const d = std::min( { dx.x, dx.y, dx.z } );
    auto v = emf.B -> view();
    std::vector<float3> h( v.buffer_size() );
    gpu::device::memcpy_tohost( h.data(), v.d_buffer, h.size() );
    size_t const sy = v.tile_ystride(), sz = v.tile_zstride();

    double max = 0;
    for( unsigned t = 0; t < v.local_ntiles.x * v.local_ntiles.y * v.local_ntiles.z; t++ ) {
        float3 const * const B = & h[ t * v.tile_vol + v.inner_offset ];
        for( unsigned k = 0; k < v.tile_dims.z; k++ ) for( unsigned j = 0; j < v.tile_dims.y; j++ ) for( unsigned i = 0; i < v.tile_dims.x; i++ ) {
            float3 const * const b = & B[ k * sz + j * sy + i ];
            double const div = ( double( b[ 1].x ) - b[0].x ) / dx.x +
                               ( double( b[sy].y ) - b[0].y ) / dx.y +
                               ( double( b[sz].z ) - b[0].z ) / dx.z;
            max = std::max( max, std::abs( div * d ) );
        }
    }
    return max;
}

/**
 * @brief Tests the B field obtained from a vector potential
 *        (field::vector_potential), see also test_field()
 *
 * @details For all partitions, with periodic and open boundaries, checks that:
 *          - the discrete div B is 0 (round off) after adding the field, and
 *            after advancing it 20 iterations. As a control, this must not be
 *            the case for the same field added with field::magnetic;
 *          - B converges to the analytic curl of A with second order in the
 *            cell size;
 *          - uniform fields (the vector potential is not periodic) are exact,
 *            and do not change when advancing the fields.
 */
int test_vector_potential() {
    test_header( __func__ );
    int nconfig = 0;

    float3 const box = make_float3( 3.6, 2.0, 1.8 );
    uint3  const td  = make_uint3( 6, 4, 4 );
    test_vecpot_A const A{ make_double3( 2 * M_PI / box.x, 2 * M_PI / box.y, 2 * M_PI / box.z ) };
    test_vecpot_B const B{ A };

    double max_div = 0, max_div_adv = 0, min_control = 1e30, order_min = 1e30, order_max = 0;

    for( int const periodic : { 1, 0 } ) {
        for_all_partitions( [&]( uint3 const dims ) {
            uint3 const nt0 = make_uint3( 6, 6, 6 );
            if ( nt0.x < dims.x || nt0.y < dims.y || nt0.z < dims.z ) return;
            mpi::cart3d parallel( dims, make_int3( periodic, periodic, periodic ) );
            auto global_max = [&]( double v ) {
                MPI_Allreduce( MPI_IN_PLACE, &v, 1, MPI_DOUBLE, MPI_MAX, parallel.get_comm() );
                return v;
            };

            double err[2];
            for( int res = 0; res < 2; res++ ) {
                uint3 const ntiles = make_uint3( nt0.x << res, nt0.y << res, nt0.z << res );
                uint3 const gdims = ntiles * td;
                float3 const dx = make_float3( box.x / gdims.x, box.y / gdims.y, box.z / gdims.z );
                double const dt = 0.95 * em3d::emf::courant( dx );

                // Difference to the analytic field
                em3d::emf emf( ntiles, td, box, dt, parallel );
                em3d::field::vector_potential( A ).add( emf );
                err[res] = 0;
                visit_all( * emf.B, [&]( float3 const & v, int i, int j, int k, bool inner ) {
                    if ( ! inner ) return;
                    double const x = i * dx.x, y = j * dx.y, z = k * dx.z;
                    double const hx = 0.5 * dx.x, hy = 0.5 * dx.y, hz = 0.5 * dx.z;
                    err[res] = std::max( { err[res],
                        std::abs( v.x - B( make_double3( x, y + hy, z + hz ) ).x ),
                        std::abs( v.y - B( make_double3( x + hx, y, z + hz ) ).y ),
                        std::abs( v.z - B( make_double3( x + hx, y + hy, z ) ).z ) } );
                });
                err[res] = global_max( err[res] );

                if ( res > 0 ) continue;

                double const div0 = global_max( max_div_b( emf ) );
                for( int i = 0; i < 20; i++ ) emf.advance();
                double const div1 = global_max( max_div_b( emf ) );
                CHECK( div0 < 5e-7, "div B is not 0: %g / dx (periodic %d, pdims %u,%u,%u)", div0, periodic, dims.x, dims.y, dims.z );
                CHECK( div1 < 3e-6, "div B is not 0 after advancing the fields: %g / dx (periodic %d, pdims %u,%u,%u)", div1, periodic, dims.x, dims.y, dims.z );
                max_div = std::max( max_div, div0 );
                max_div_adv = std::max( max_div_adv, div1 );

                em3d::emf control( ntiles, td, box, dt, parallel );
                em3d::field::magnetic( B ).add( control );
                double const div2 = global_max( max_div_b( control ) );
                CHECK( div2 > 1e-4, "control: div B with field::magnetic is too small (%g / dx)", div2 );
                min_control = std::min( min_control, div2 );

                // Uniform field
                em3d::emf uni( ntiles, td, box, dt, parallel );
                em3d::field::vector_potential( test_vecpot_uniform{ make_double3( 0.1, 0.2, -0.3 ) } ).add( uni );
                for( int i = 0; i < 20; i++ ) uni.advance();
                double du = 0;
                visit_all( * uni.B, [&]( float3 const & v, int, int, int, bool ) {
                    du = std::max( { du, std::abs( v.x - 0.1 ), std::abs( v.y - 0.2 ), std::abs( v.z + 0.3 ) } );
                });
                visit_all( * uni.E, [&]( float3 const & v, int, int, int, bool ) {
                    du = std::max( { du, double( std::abs( v.x ) ), double( std::abs( v.y ) ), double( std::abs( v.z ) ) } );
                });
                du = global_max( du );
                CHECK( du < 5e-8, "uniform field: max. error %g (periodic %d, pdims %u,%u,%u)", du, periodic, dims.x, dims.y, dims.z );
            }

            double const order = std::log2( err[0] / err[1] );
            CHECK( order > 1.9 && order < 2.1, "order of convergence %g, errors %g, %g", order, err[0], err[1] );
            order_min = std::min( order_min, order );
            order_max = std::max( order_max, order );
            nconfig++;
        });
    }
    if ( mpi::root() ) {
        printf( "  div B (1/dx): %.1e, after 20 iterations %.1e, field::magnetic (control) %.1e\n", max_div, max_div_adv, min_control );
        printf( "  order of convergence: %.2f - %.2f\n", order_min, order_max );
    }

    return test_result( __func__, nconfig );
}

/**
 * @brief Host reference trajectory split (port of the OSIRIS vsplit3D
 *        routine, x first, then y, then z), in double precision
 *
 * @param p     Initial position (x0) and final position (x0 + Δ, not
 *              corrected for the cell crossing) of the particle, cell (0,0,0)
 * @param seg   (out) Segments: x0[3], x1[3] (cell coordinates), cell[3]
 */
struct ref_segment { double x0[3], x1[3]; int c[3]; };

std::vector<ref_segment> ref_split( double const xo[3], double const xn[3] ) {
    // Virtual particle buffer (SOA, as in vsplit3D)
    double x0[4], x1[4], y0[4], y1[4], z0[4], z1[4];
    int ix[4], iy[4], iz[4];
    int dix = ( xn[0] >= 0.5 ) - ( xn[0] < -0.5 );
    int diy = ( xn[1] >= 0.5 ) - ( xn[1] < -0.5 );
    int diz = ( xn[2] >= 0.5 ) - ( xn[2] < -0.5 );

    x0[0] = xo[0]; y0[0] = xo[1]; z0[0] = xo[2];
    x1[0] = xn[0]; y1[0] = xn[1]; z1[0] = xn[2];
    ix[0] = iy[0] = iz[0] = 0;

    int const k = 0;
    int np = 1;
    double xint, yint, zint, xint2, yint2, zint2, delta;
    int const cross = abs( dix ) + 2 * abs( diy ) + 4 * abs( diz );

    switch( cross ) {
    case 0: break;
    case 1:
        xint = 0.5 * dix; delta = ( xint - x0[k] ) / ( x1[k] - x0[k] );
        yint = y0[k] + ( y1[k] - y0[k] ) * delta; zint = z0[k] + ( z1[k] - z0[k] ) * delta;
        x0[np] = -xint; x1[np] = x1[k] - dix; y0[np] = yint; y1[np] = y1[k]; z0[np] = zint; z1[np] = z1[k];
        ix[np] = ix[k] + dix; iy[np] = iy[k]; iz[np] = iz[k]; np++;
        x1[k] = xint; y1[k] = yint; z1[k] = zint;
        break;
    case 2:
        yint = 0.5 * diy; delta = ( yint - y0[k] ) / ( y1[k] - y0[k] );
        xint = x0[k] + ( x1[k] - x0[k] ) * delta; zint = z0[k] + ( z1[k] - z0[k] ) * delta;
        x0[np] = xint; x1[np] = x1[k]; y0[np] = -yint; y1[np] = y1[k] - diy; z0[np] = zint; z1[np] = z1[k];
        ix[np] = ix[k]; iy[np] = iy[k] + diy; iz[np] = iz[k]; np++;
        x1[k] = xint; y1[k] = yint; z1[k] = zint;
        break;
    case 4:
        zint = 0.5 * diz; delta = ( zint - z0[k] ) / ( z1[k] - z0[k] );
        xint = x0[k] + ( x1[k] - x0[k] ) * delta; yint = y0[k] + ( y1[k] - y0[k] ) * delta;
        x0[np] = xint; x1[np] = x1[k]; y0[np] = yint; y1[np] = y1[k]; z0[np] = -zint; z1[np] = z1[k] - diz;
        ix[np] = ix[k]; iy[np] = iy[k]; iz[np] = iz[k] + diz; np++;
        x1[k] = xint; y1[k] = yint; z1[k] = zint;
        break;
    case 3:
    case 7:
        xint = 0.5 * dix; delta = ( xint - x0[k] ) / ( x1[k] - x0[k] );
        yint = y0[k] + ( y1[k] - y0[k] ) * delta; zint = z0[k] + ( z1[k] - z0[k] ) * delta;
        if ( yint >= -0.5 && yint < 0.5 ) {
            yint2 = 0.5 * diy; delta = ( yint2 - yint ) / ( y1[k] - yint );
            xint2 = -xint + ( x1[k] - xint ) * delta; zint2 = zint + ( z1[k] - zint ) * delta;
            x0[np] = -xint; x1[np] = xint2; y0[np] = yint; y1[np] = yint2; z0[np] = zint; z1[np] = zint2;
            ix[np] = ix[k] + dix; iy[np] = iy[k]; iz[np] = iz[k]; np++;
            x0[np] = xint2; x1[np] = x1[k] - dix; y0[np] = -yint2; y1[np] = y1[k] - diy; z0[np] = zint2; z1[np] = z1[k];
            ix[np] = ix[k] + dix; iy[np] = iy[k] + diy; iz[np] = iz[k]; np++;
            x1[k] = xint; y1[k] = yint; z1[k] = zint;
        } else {
            yint2 = 0.5 * diy; delta = ( yint2 - y0[k] ) / ( yint - y0[k] );
            xint2 = x0[k] + ( xint - x0[k] ) * delta; zint2 = z0[k] + ( zint - z0[k] ) * delta;
            x0[np] = xint2; x1[np] = xint; y0[np] = -yint2; y1[np] = yint - diy; z0[np] = zint2; z1[np] = zint;
            ix[np] = ix[k]; iy[np] = iy[k] + diy; iz[np] = iz[k]; np++;
            x0[np] = -xint; x1[np] = x1[k] - dix; y0[np] = yint - diy; y1[np] = y1[k] - diy; z0[np] = zint; z1[np] = z1[k];
            ix[np] = ix[k] + dix; iy[np] = iy[k] + diy; iz[np] = iz[k]; np++;
            x1[k] = xint2; y1[k] = yint2; z1[k] = zint2;
        }
        if ( cross == 7 ) {
            // One of the 3 vp requires an additional z split
            int const vpidx[3] = { k, np - 2, np - 1 };
            zint = 0.5 * diz;
            for( int i = 0; i < 3; i++ ) {
                int idx = vpidx[i];
                if ( z1[idx] < -0.5 || z1[idx] >= 0.5 ) {
                    delta = ( zint - z0[idx] ) / ( z1[idx] - z0[idx] );
                    xint = x0[idx] + ( x1[idx] - x0[idx] ) * delta;
                    yint = y0[idx] + ( y1[idx] - y0[idx] ) * delta;
                    x0[np] = xint; x1[np] = x1[idx]; y0[np] = yint; y1[np] = y1[idx]; z0[np] = -zint; z1[np] = z1[idx] - diz;
                    ix[np] = ix[idx]; iy[np] = iy[idx]; iz[np] = iz[idx] + diz; np++;
                    x1[idx] = xint; y1[idx] = yint; z1[idx] = zint;
                    for( int j = i + 1; j < 3; j++ ) {
                        idx = vpidx[j];
                        z0[idx] -= diz; z1[idx] -= diz; iz[idx] += diz;
                    }
                    break;
                }
            }
        }
        break;
    case 5:
    case 6: {
        // x-z (5) or y-z (6) cross, split along the first direction first
        double * const a0 = ( cross == 5 ) ? x0 : y0;
        double * const a1 = ( cross == 5 ) ? x1 : y1;
        double * const b0 = ( cross == 5 ) ? y0 : x0;
        double * const b1 = ( cross == 5 ) ? y1 : x1;
        int * const ia = ( cross == 5 ) ? ix : iy;
        int const dia  = ( cross == 5 ) ? dix : diy;
        double aint, bint, aint2, bint2;
        aint = 0.5 * dia; delta = ( aint - a0[k] ) / ( a1[k] - a0[k] );
        bint = b0[k] + ( b1[k] - b0[k] ) * delta; zint = z0[k] + ( z1[k] - z0[k] ) * delta;
        if ( zint >= -0.5 && zint < 0.5 ) {
            zint2 = 0.5 * diz; delta = ( zint2 - zint ) / ( z1[k] - zint );
            aint2 = -aint + ( a1[k] - aint ) * delta; bint2 = bint + ( b1[k] - bint ) * delta;
            a0[np] = -aint; a1[np] = aint2; b0[np] = bint; b1[np] = bint2; z0[np] = zint; z1[np] = zint2;
            ix[np] = ix[k]; iy[np] = iy[k]; iz[np] = iz[k]; ia[np] += dia; np++;
            a0[np] = aint2; a1[np] = a1[k] - dia; b0[np] = bint2; b1[np] = b1[k]; z0[np] = -zint2; z1[np] = z1[k] - diz;
            ix[np] = ix[k]; iy[np] = iy[k]; iz[np] = iz[k] + diz; ia[np] += dia; np++;
            a1[k] = aint; b1[k] = bint; z1[k] = zint;
        } else {
            zint2 = 0.5 * diz; delta = ( zint2 - z0[k] ) / ( zint - z0[k] );
            aint2 = a0[k] + ( aint - a0[k] ) * delta; bint2 = b0[k] + ( bint - b0[k] ) * delta;
            a0[np] = aint2; a1[np] = aint; b0[np] = bint2; b1[np] = bint; z0[np] = -zint2; z1[np] = zint - diz;
            ix[np] = ix[k]; iy[np] = iy[k]; iz[np] = iz[k] + diz; np++;
            a0[np] = -aint; a1[np] = a1[k] - dia; b0[np] = bint; b1[np] = b1[k]; z0[np] = zint - diz; z1[np] = z1[k] - diz;
            ix[np] = ix[k]; iy[np] = iy[k]; iz[np] = iz[k] + diz; ia[np] += dia; np++;
            a1[k] = aint2; b1[k] = bint2; z1[k] = zint2;
        }
        } break;
    }

    std::vector<ref_segment> seg( np );
    for( int i = 0; i < np; i++ ) {
        seg[i] = ref_segment{ { x0[i], y0[i], z0[i] }, { x1[i], y1[i], z1[i] }, { ix[i], iy[i], iz[i] } };
    }
    return seg;
}

/// @brief Local grid used by test_dep_current(): 4 x 4 x 4 nodes, cell (0,0,0) at node (1,1,1)
constexpr int dep_n = 4;
__host__ __device__ inline int dep_idx( int i, int j, int k ) { return ( ( k + 1 ) * dep_n + ( j + 1 ) ) * dep_n + ( i + 1 ); }

/// @brief Deposits the current of particle trajectories on a set of grids (species.cu)
namespace em3d { namespace dep {
void test_deposit( acc::type type, int ngrids, int const * off, int3 const * cell,
    float3 const * x0, float3 const * x1, float3 const * qnx, float qref,
    float3 * J, int grid_stride, int offset, int ystride, int zstride );
} }

/// @brief Accumulator types tested by test_dep_current() / test_current()
struct { acc::type type; char const * name; } const dep_acc_types[] = {
    { acc::type::fixed64, "fixed64" }, { acc::type::fp32, "float" }
};

/**
 * @brief Tests the 3D charge conserving current deposition
 *        (em3d::dep::dep_current())
 *
 * @details Deposits the current of random and special case trajectories
 *          (all 8 cell crossing combinations, both directions, crossings at
 *          the same time, trajectories starting / ending on cell faces, zero
 *          displacements, |Δ| close to 1), each particle on its own local
 *          grid, and checks:
 *          - the discrete continuity equation, (ρ1 - ρ0) + Σ_i Δt/Δx_i
 *            ( J_i(n) - J_i(n - e_i) ) = 0 on every node, with ρ the linear
 *            (CIC) charge density of the initial and final positions
 *          - the deposited current against a double precision host
 *            reference: the OSIRIS vsplit3D trajectory split (x, then y,
 *            then z) followed by the same segment deposit
 *
 *          Repeated for all shared memory accumulator types (acc::type).
 */
int test_dep_current() {
    test_header( __func__ );

    std::vector<float3> x0, x1, qnx;
    std::vector<float> q;

    // Cell size and time step (non uniform, to check the normalization)
    double const dx[3] = { 0.5, 0.8, 1.2 };
    double const dt    = 0.3;

    auto add = [&]( float3 a, float3 d, float qp ) {
        x0.push_back( a );
        x1.push_back( make_float3( a.x + d.x, a.y + d.y, a.z + d.z ) );
        q.push_back( qp );
        qnx.push_back( make_float3( qp * dx[0] / dt, qp * dx[1] / dt, qp * dx[2] / dt ) );
    };

    // Special cases
    add( make_float3( 0.1f, -0.2f, 0.3f ), make_float3( 0, 0, 0 ), 1 );                 // no motion
    add( make_float3( 0.1f, 0.1f, 0.1f ), make_float3( 0.8f, 0.8f, 0.8f ), 1 );        // x, y, z cross at the same time
    add( make_float3( -0.1f, -0.1f, -0.1f ), make_float3( -0.8f, -0.8f, -0.8f ), -1 ); // same, negative
    add( make_float3( 0.3f, -0.3f, 0.45f ), make_float3( 0.4f, -0.4f, 0.1f ), 1 );     // x, y at the same time, then z
    add( make_float3( -0.5f, 0.0f, 0.0f ), make_float3( -0.3f, 0.2f, 0.1f ), 1 );      // starts on face, leaves through it
    add( make_float3( 0.25f, 0.25f, -0.25f ), make_float3( 0.25f, 0.25f, -0.25f ), 1 );// ends on (x, y, z) faces
    add( make_float3( 0.0f, 0.0f, 0.0f ), make_float3( 0.999f, -0.999f, 0.999f ), 2 ); // large displacement
    add( make_float3( 0.49f, -0.5f, 0.2f ), make_float3( 0.02f, -0.3f, 0.0f ), 1 );
    // All crossing combinations, both directions
    for( int c = 1; c < 8; c++ ) for( int s = -1; s <= 1; s += 2 ) {
        float3 d = make_float3( ( c & 1 ) ? 0.7f * s : 0.1f * s, ( c & 2 ) ? 0.6f * s : -0.05f * s, ( c & 4 ) ? 0.8f * s : 0.15f * s );
        add( make_float3( 0.2f * s, 0.3f * s, 0.1f * s ), d, s );
    }

    // Random trajectories
    uint64_t state = 12345;
    auto rnd = [&]() {
        state = state * 6364136223846793005ULL + 1442695040888963407ULL;
        return static_cast<float>( ( state >> 40 ) * ( 1.0 / 16777216.0 ) );
    };
    for( int i = 0; i < 20000; i++ ) {
        float3 a = make_float3( rnd() - 0.5f, rnd() - 0.5f, rnd() - 0.5f );
        // Mix of small and large displacements, some components 0
        float3 d;
        float * const dd = &d.x;
        for( int c = 0; c < 3; c++ ) {
            float const r = rnd();
            dd[c] = ( r < 0.1f ) ? 0.0f : 0.998f * ( 2 * rnd() - 1 ) * ( ( r < 0.5f ) ? 1.0f : 0.3f );
        }
        add( a, d, 2 * rnd() - 1 );
    }

    int const np = x0.size();
    int const nloc = dep_n * dep_n * dep_n;

    float3 * d_x0  = gpu::device::malloc<float3>( np );
    float3 * d_x1  = gpu::device::malloc<float3>( np );
    float3 * d_qnx = gpu::device::malloc<float3>( np );
    float3 * d_J   = gpu::device::malloc<float3>( np * nloc );
    gpu::device::memcpy_todevice( d_x0, x0.data(), np );
    gpu::device::memcpy_todevice( d_x1, x1.data(), np );
    gpu::device::memcpy_todevice( d_qnx, qnx.data(), np );

    float qref = 0;
    for( float const qp : q ) qref = std::max( qref, std::abs( qp ) );

    int nseg[5] = {0};

    for( auto const & at : dep_acc_types ) {
    gpu::device::zero( d_J, np * nloc );
    {
        // 1 particle per grid, starting in cell (0,0,0)
        std::vector<int> off( np + 1 );
        for( int p = 0; p <= np; p++ ) off[p] = p;
        std::vector<int3> cell( np, make_int3( 0, 0, 0 ) );
        int  * d_off  = gpu::device::malloc<int>( np + 1 );
        int3 * d_cell = gpu::device::malloc<int3>( np );
        gpu::device::memcpy_todevice( d_off, off.data(), np + 1 );
        gpu::device::memcpy_todevice( d_cell, cell.data(), np );
        em3d::dep::test_deposit( at.type, np, d_off, d_cell, d_x0, d_x1, d_qnx, qref, d_J, nloc, dep_idx( 0, 0, 0 ), dep_n, dep_n * dep_n );
        gpu::device::free( d_off );
        gpu::device::free( d_cell );
    }

    std::vector<float3> J( np * nloc );
    gpu::device::memcpy_tohost( J.data(), d_J, J.size() );

    double max_cont = 0, max_ref = 0;
    bool const count = ( &at == &dep_acc_types[0] );

    for( int p = 0; p < np; p++ ) {
        double const xo[3] = { x0[p].x, x0[p].y, x0[p].z };
        double const xn[3] = { x1[p].x, x1[p].y, x1[p].z };
        int di[3];
        for( int c = 0; c < 3; c++ ) di[c] = ( xn[c] >= 0.5 ) - ( xn[c] < -0.5 );

        // Linear (CIC) charge density of the initial and final positions
        double rho0[ dep_n * dep_n * dep_n ] = {0}, rho1[ dep_n * dep_n * dep_n ] = {0};
        for( int a = 0; a < 2; a++ ) for( int b = 0; b < 2; b++ ) for( int c = 0; c < 2; c++ ) {
            auto w = []( double x, int s ) { return s ? 0.5 + x : 0.5 - x; };
            // Final position in the final cell (same float operations as the particle push)
            double const xf[3] = { (double)( x1[p].x - di[0] ), (double)( x1[p].y - di[1] ), (double)( x1[p].z - di[2] ) };
            rho0[ dep_idx( a, b, c ) ] += q[p] * w( xo[0], a ) * w( xo[1], b ) * w( xo[2], c );
            rho1[ dep_idx( di[0] + a, di[1] + b, di[2] + c ) ] += q[p] * w( xf[0], a ) * w( xf[1], b ) * w( xf[2], c );
        }

        // Continuity equation on all nodes
        float3 const * Jp = & J[ p * nloc ];
        auto Jc = [&]( int c, int i, int j, int k ) -> double {
            if ( i < -1 || i >= dep_n - 1 || j < -1 || j >= dep_n - 1 || k < -1 || k >= dep_n - 1 ) return 0;
            float3 const v = Jp[ dep_idx( i, j, k ) ];
            return ( c == 0 ) ? v.x : ( ( c == 1 ) ? v.y : v.z );
        };
        for( int k = -1; k < dep_n - 1; k++ ) for( int j = -1; j < dep_n - 1; j++ ) for( int i = -1; i < dep_n - 1; i++ ) {
            double const div = dt / dx[0] * ( Jc( 0, i, j, k ) - Jc( 0, i-1, j, k ) ) +
                               dt / dx[1] * ( Jc( 1, i, j, k ) - Jc( 1, i, j-1, k ) ) +
                               dt / dx[2] * ( Jc( 2, i, j, k ) - Jc( 2, i, j, k-1 ) );
            double const res = rho1[ dep_idx( i, j, k ) ] - rho0[ dep_idx( i, j, k ) ] + div;
            max_cont = std::max( max_cont, std::abs( res ) / std::max( 1e-3, (double) std::abs( q[p] ) ) );
        }

        // Host reference (OSIRIS split, double precision)
        auto seg = ref_split( xo, xn );
        if ( count ) nseg[ seg.size() ]++;
        double Jr[ 3 * dep_n * dep_n * dep_n ] = {0};
        for( auto & s : seg ) {
            double d[3], m[3], w[3][2];
            for( int c = 0; c < 3; c++ ) {
                d[c] = s.x1[c] - s.x0[c]; m[c] = 0.5 * ( s.x0[c] + s.x1[c] );
                w[c][0] = 0.5 - m[c]; w[c][1] = 0.5 + m[c];
            }
            for( int c = 0; c < 3; c++ ) {
                int const a1 = ( c + 1 ) % 3, a2 = ( c + 2 ) % 3;
                double const jc = q[p] * dx[c] / dt * d[c];
                for( int u = 0; u < 2; u++ ) for( int v = 0; v < 2; v++ ) {
                    double const sgn = ( u == v ) ? 1 : -1;
                    int idx[3] = { s.c[0], s.c[1], s.c[2] };
                    idx[a1] += u; idx[a2] += v;
                    Jr[ 3 * dep_idx( idx[0], idx[1], idx[2] ) + c ] += jc * ( w[a1][u] * w[a2][v] + sgn * d[a1] * d[a2] / 12 );
                }
            }
        }
        double const jnorm = std::abs( q[p] ) * 4.0;
        for( int i = 0; i < nloc; i++ ) {
            float const * v = &Jp[i].x;
            for( int c = 0; c < 3; c++ ) max_ref = std::max( max_ref, std::abs( v[c] - Jr[ 3 * i + c ] ) / std::max( 1e-3, jnorm ) );
        }
    }

    if ( mpi::root() ) {
        if ( count ) printf( "  %d trajectories (%d / %d / %d / %d with 1 / 2 / 3 / 4 segments)\n",
                             np, nseg[1], nseg[2], nseg[3], nseg[4] );
        printf( "  %-8s max. continuity residual %.2e, max. difference vs. reference %.2e\n",
                at.name, max_cont, max_ref );
    }

    CHECK( max_cont < 1e-6, "%s: continuity equation residual %g", at.name, max_cont );
    CHECK( max_ref  < 1e-6, "%s: difference vs. reference deposit %g", at.name, max_ref );
    }

    gpu::device::free( d_J ); gpu::device::free( d_qnx ); gpu::device::free( d_x1 ); gpu::device::free( d_x0 );

    return test_result( __func__, np );
}

/**
 * @brief Global grid (including 1 lower and 2 upper guard cells) gathered
 *        from a tiled grid on all ranks, see gather_global()
 */
struct global3 {
    int n[3];
    std::vector<double> v;      // 3 components per cell
    global3( uint3 const g ) : n{ (int) g.x, (int) g.y, (int) g.z }, v( 3 * (size_t) ( g.x + 3 ) * ( g.y + 3 ) * ( g.z + 3 ), 0. ) {}
    size_t id( int i, int j, int k ) const {
        return ( ( (size_t) ( k + 1 ) * ( n[1] + 3 ) + ( j + 1 ) ) * ( n[0] + 3 ) + ( i + 1 ) );
    }
    double & at( int c, int i, int j, int k ) { return v[ 3 * id( i, j, k ) + c ]; }
    double & at( int c, int const m[3] ) { return at( c, m[0], m[1], m[2] ); }
    double & at( int c, std::array<int,3> const & m ) { return at( c, m[0], m[1], m[2] ); }
};

/**
 * @brief Gathers a tiled grid (all ranks) into a global grid with guard
 *        cells, on all ranks
 * 
 * @note Each global position is written by a single tile: the tile holding
 *       it inside, or, for positions outside the global grid, the edge tile
 *       along those directions
 */
global3 gather_global( grid::tiled3d_vec3<float> & g, MPI_Comm comm ) {
    global3 out( g.get_global_dims() );
    auto v = g.view();
    std::vector<float3> h( v.buffer_size() );
    gpu::device::memcpy_tohost( h.data(), v.d_buffer, h.size() );

    uint3 const ext = v.tile_ext_dims;
    int const gnt[3]  = { (int) g.global_ntiles.x, (int) g.global_ntiles.y, (int) g.global_ntiles.z };
    int const dims[3] = { (int) v.tile_dims.x, (int) v.tile_dims.y, (int) v.tile_dims.z };
    int const gcl[3]  = { (int) v.gc.x.lower, (int) v.gc.y.lower, (int) v.gc.z.lower };
    int const ex[3]   = { (int) ext.x, (int) ext.y, (int) ext.z };

    for( unsigned tz = 0; tz < v.local_ntiles.z; tz++ )
    for( unsigned ty = 0; ty < v.local_ntiles.y; ty++ )
    for( unsigned tx = 0; tx < v.local_ntiles.x; tx++ ) {
        int const t[3] = { (int)( v.local_tile_start.x + tx ), (int)( v.local_tile_start.y + ty ), (int)( v.local_tile_start.z + tz ) };
        size_t const t0 = static_cast<size_t>( v.tile_id( tx, ty, tz ) ) * v.tile_vol;
        for( int k = 0; k < ex[2]; k++ ) for( int j = 0; j < ex[1]; j++ ) for( int i = 0; i < ex[0]; i++ ) {
            int const l[3] = { i, j, k };
            int m[3];
            bool owned = true;
            for( int a = 0; a < 3; a++ ) {
                m[a] = t[a] * dims[a] + l[a] - gcl[a];
                bool const inner = ( l[a] >= gcl[a] && l[a] < gcl[a] + dims[a] );
                bool const low   = ( m[a] < 0 && t[a] == 0 );
                bool const high  = ( m[a] >= out.n[a] && t[a] == gnt[a] - 1 );
                owned = owned && ( inner || low || high ) && m[a] >= -1 && m[a] <= out.n[a] + 1;
            }
            if ( ! owned ) continue;
            float3 const val = h[ t0 + ( k * ext.y + j ) * ext.x + i ];
            out.at( 0, m ) = val.x; out.at( 1, m ) = val.y; out.at( 2, m ) = val.z;
        }
    }
    MPI_Allreduce( MPI_IN_PLACE, out.v.data(), out.v.size(), MPI_DOUBLE, MPI_SUM, comm );
    return out;
}

/// @brief Current test configuration (see test_current())
struct current_config {
    char const * name;
    em3d::current::bc_type bc;
};

/**
 * @brief Host model of current::process_bc( false ) (image currents) on a
 *        global grid: sets the guard cells (and the tangential current on
 *        pec wall nodes) of all wall faces, directions processed in order
 */
void host_current_images( global3 & G, em3d::current::bc_type const bc ) {
    using cbc = em3d::current::bc;
    cbc::type const lo[3] = { bc.x.lower, bc.y.lower, bc.z.lower };
    cbc::type const up[3] = { bc.x.upper, bc.y.upper, bc.z.upper };
    auto wall = []( cbc::type t ) { return t == cbc::pec || t == cbc::pmc || t == cbc::pec_absorbing; };
    for( int a = 0; a < 3; a++ ) {
        int const a1 = ( a + 1 ) % 3, a2 = ( a + 2 ) % 3, n = G.n[a];
        for( int side = 0; side < 2; side++ ) {
            cbc::type const t = side ? up[a] : lo[a];
            if ( ! wall( t ) ) continue;
            bool const pec = ( t != cbc::pmc );
            double const pn = pec ? 1 : -1, pt = -pn;
            for( int v = -1; v <= G.n[a2] + 1; v++ ) for( int u = -1; u <= G.n[a1] + 1; u++ ) {
                auto P = [&]( int w ) { std::array<int,3> m; m[a] = w; m[a1] = u; m[a2] = v; return m; };
                if ( side == 0 ) {
                    if ( pec ) { G.at( a1, P(0) ) = 0; G.at( a2, P(0) ) = 0; }
                    G.at( a,  P(-1) ) = pn * G.at( a,  P(0) );
                    G.at( a1, P(-1) ) = pt * G.at( a1, P(1) );
                    G.at( a2, P(-1) ) = pt * G.at( a2, P(1) );
                } else {
                    if ( pec ) { G.at( a1, P(n) ) = 0; G.at( a2, P(n) ) = 0; }
                    G.at( a,  P(n) )   = pn * G.at( a,  P(n-1) );
                    G.at( a,  P(n+1) ) = pn * G.at( a,  P(n-2) );
                    G.at( a1, P(n+1) ) = pt * G.at( a1, P(n-1) );
                    G.at( a2, P(n+1) ) = pt * G.at( a2, P(n-1) );
                }
            }
        }
    }
}

/**
 * @brief Tests the current class (and emf::advance( current )), single
 *        configuration
 * 
 * @details Deposits the current of random particles (many crossing the
 *          domain boundaries) on the tiled grid, calls current::advance()
 *          and checks:
 *          - the discrete continuity equation on every node not affected by
 *            open boundaries, for the charge density of the real particles
 *            plus their images (pec: opposite sign, pmc: same sign), with
 *            the final positions reflected on pec / pmc walls, removed on
 *            pec_absorbing walls and wrapped on periodic boundaries
 *          - that the guard cells beyond walls hold the image currents
 *          - Gauss's law after one field advance from E = B = 0,
 *            emf::advance( current ): div E = Δρ
 *          - (walls / periodic only) that the filtered current matches a
 *            host model of the filter passes with image refresh
 *          The current is deposited with fixed point accumulation
 *          (acc::type::fixed64); a final float accumulation deposit
 *          (acc::type::fp32) must give the same current up to roundoff.
 */
void test_current_config( uint3 const pdims, uint3 const tile_dims, uint3 const gdims,
    current_config const & c, double & max_cont, double & max_img, double & max_gauss, double & max_filt ) {

    using cbc = em3d::current::bc;
    em3d::current::bc_type const bc = c.bc;
    cbc::type const lo[3] = { bc.x.lower, bc.y.lower, bc.z.lower };
    cbc::type const up[3] = { bc.x.upper, bc.y.upper, bc.z.upper };

    int3 const periodic = make_int3( lo[0] == cbc::periodic, lo[1] == cbc::periodic, lo[2] == cbc::periodic );
    mpi::cart3d parallel( pdims, periodic );
    uint3 const ntiles = make_uint3( gdims.x / tile_dims.x, gdims.y / tile_dims.y, gdims.z / tile_dims.z );
    int const n[3] = { (int) gdims.x, (int) gdims.y, (int) gdims.z };

    double const dxv[3] = { 0.5, 0.8, 0.6 };
    float3 const dx  = make_float3( dxv[0], dxv[1], dxv[2] );
    float3 const box = make_float3( dx.x * gdims.x, dx.y * gdims.y, dx.z * gdims.z );
    double const dt  = 0.3;

    // Particles (same on all ranks): global cell coordinates X ∈ [0, n)
    struct particle { double X0[3], d[3], q; };
    std::vector<particle> part;
    uint64_t state = 987654321;
    auto rnd = [&]() {
        state = state * 6364136223846793005ULL + 1442695040888963407ULL;
        return ( state >> 11 ) * ( 1.0 / 9007199254740992.0 );
    };
    for( int i = 0; i < 3000; i++ ) {
        particle p;
        for( int a = 0; a < 3; a++ ) {
            p.X0[a] = rnd() * n[a];
            p.d[a]  = 0.95 * ( 2 * rnd() - 1 );
        }
        // 40% close to a face
        if ( rnd() < 0.4 ) {
            int const a = std::min( 2, (int)( 3 * rnd() ) );
            p.X0[a] = ( rnd() < 0.5 ) ? rnd() * 0.999 : n[a] - 1e-3 - rnd() * 0.998;
        }
        // float positions are used on the device
        for( int a = 0; a < 3; a++ ) {
            int const c0 = std::floor( p.X0[a] );
            float const xf = (float)( p.X0[a] - c0 - 0.5 );
            p.X0[a] = c0 + 0.5 + xf;
            p.d[a] = (float) p.d[a];
        }
        p.q = 2 * rnd() - 1;
        part.push_back( p );
    }

    // Sort particles by local tile
    uint3 const lnt = make_uint3( 0, 0, 0 );
    (void) lnt;

    em3d::current cur( ntiles, tile_dims, box, dt, parallel );
    cur.set_bc( bc );

    auto Jv = cur.J -> view();
    uint3 const ts = cur.J -> get_local_tile_start();
    uint3 const ln = cur.J -> get_local_ntiles();
    int const nlt = ln.x * ln.y * ln.z;
    std::vector< std::vector<int> > lists( nlt );
    for( int i = 0; i < (int) part.size(); i++ ) {
        int t[3];
        bool local = true;
        int const tsv[3] = { (int) ts.x, (int) ts.y, (int) ts.z }, lnv[3] = { (int) ln.x, (int) ln.y, (int) ln.z };
        int const td[3] = { (int) tile_dims.x, (int) tile_dims.y, (int) tile_dims.z };
        for( int a = 0; a < 3; a++ ) {
            t[a] = (int) std::floor( part[i].X0[a] ) / td[a] - tsv[a];
            local = local && t[a] >= 0 && t[a] < lnv[a];
        }
        if ( local ) lists[ Jv.tile_id( t[0], t[1], t[2] ) ].push_back( i );
    }
    std::vector<int> off( nlt + 1, 0 );
    std::vector<int3> cell; std::vector<float3> x0, x1, qnx;
    for( int t = 0; t < nlt; t++ ) {
        off[t] = cell.size();
        for( int i : lists[t] ) {
            auto const & p = part[i];
            int c0[3]; float xs[3];
            for( int a = 0; a < 3; a++ ) { c0[a] = std::floor( p.X0[a] ); xs[a] = (float)( p.X0[a] - c0[a] - 0.5 ); }
            cell.push_back( make_int3( c0[0] % tile_dims.x, c0[1] % tile_dims.y, c0[2] % tile_dims.z ) );
            x0.push_back( make_float3( xs[0], xs[1], xs[2] ) );
            x1.push_back( make_float3( xs[0] + (float) p.d[0], xs[1] + (float) p.d[1], xs[2] + (float) p.d[2] ) );
            qnx.push_back( make_float3( p.q * dxv[0] / dt, p.q * dxv[1] / dt, p.q * dxv[2] / dt ) );
        }
    }
    off[nlt] = cell.size();
    int const np = std::max<int>( 1, cell.size() );

    int * d_off = gpu::device::malloc<int>( nlt + 1 );
    int3 * d_cell = gpu::device::malloc<int3>( np );
    float3 * d_x0 = gpu::device::malloc<float3>( np );
    float3 * d_x1 = gpu::device::malloc<float3>( np );
    float3 * d_qnx = gpu::device::malloc<float3>( np );
    gpu::device::memcpy_todevice( d_off, off.data(), nlt + 1 );
    if ( cell.size() ) {
        gpu::device::memcpy_todevice( d_cell, cell.data(), cell.size() );
        gpu::device::memcpy_todevice( d_x0, x0.data(), cell.size() );
        gpu::device::memcpy_todevice( d_x1, x1.data(), cell.size() );
        gpu::device::memcpy_todevice( d_qnx, qnx.data(), cell.size() );
    }

    // Particle charges are in [-1, 1)
    auto deposit = [&]( acc::type const type = acc::type::fixed64 ) {
        cur.zero();
        auto const Jv = cur.J -> view();
        em3d::dep::test_deposit( type, nlt, d_off, d_cell, d_x0, d_x1, d_qnx, 1.0f, Jv.tile_buffer( 0 ), Jv.tile_vol, Jv.inner_offset,
            Jv.tile_ystride(), Jv.tile_zstride() );
        cur.advance();
    };

    deposit();
    global3 G = gather_global( * cur.J, parallel.get_comm() );

    // Last fixed64 deposit (compared with the float deposit below)
    global3 Glast = G;

    // Charge density (real + image charges) of the initial and final positions
    auto wall = []( cbc::type t ) { return t == cbc::pec || t == cbc::pmc || t == cbc::pec_absorbing; };
    global3 rho( gdims );     // component 0: initial, component 1: final
    for( auto const & p : part ) {
        for( int f = 0; f < 2; f++ ) {
            double X[3];
            bool alive = true;
            for( int a = 0; a < 3; a++ ) {
                X[a] = p.X0[a] + ( f ? p.d[a] : 0 );
                if ( X[a] < 0 || X[a] >= n[a] ) {
                    cbc::type const t = ( X[a] < 0 ) ? lo[a] : up[a];
                    if ( t == cbc::periodic ) X[a] += ( X[a] < 0 ) ? n[a] : -n[a];
                    else if ( t == cbc::pec || t == cbc::pmc ) X[a] = ( X[a] < 0 ) ? -X[a] : 2.0 * n[a] - X[a];
                    else alive = false;   // absorbed / leaves through open boundary
                }
            }
            if ( ! alive ) continue;
            int c0[3]; double w[3];
            for( int a = 0; a < 3; a++ ) { c0[a] = std::floor( X[a] ); w[a] = X[a] - c0[a]; }
            for( int k = 0; k < 2; k++ ) for( int j = 0; j < 2; j++ ) for( int i = 0; i < 2; i++ ) {
                int m[3] = { c0[0] + i, c0[1] + j, c0[2] + k };
                for( int a = 0; a < 3; a++ ) if ( periodic.x * ( a == 0 ) + periodic.y * ( a == 1 ) + periodic.z * ( a == 2 ) ) m[a] %= n[a];
                rho.at( f, m ) += p.q * ( i ? w[0] : 1 - w[0] ) * ( j ? w[1] : 1 - w[1] ) * ( k ? w[2] : 1 - w[2] );
            }
        }
    }

    // Image charges on the wall nodes
    auto image_factor = [&]( int const m[3] ) {
        double f = 1;
        for( int a = 0; a < 3; a++ ) {
            if ( m[a] == 0 && wall( lo[a] ) )    f *= ( lo[a] == cbc::pmc ) ? 2 : 0;
            if ( m[a] == n[a] && wall( up[a] ) ) f *= ( up[a] == cbc::pmc ) ? 2 : 0;
        }
        return f;
    };

    // Nodes checked: open (none) boundaries affect the 2 nearest nodes
    int lo_m[3], hi_m[3];
    for( int a = 0; a < 3; a++ ) {
        lo_m[a] = ( lo[a] == cbc::none ) ? 2 : 0;
        hi_m[a] = ( up[a] == cbc::none ) ? n[a] - 2 : ( up[a] == cbc::periodic ? n[a] - 1 : n[a] );
    }
    auto Jw = [&]( global3 & g, int comp, int m[3] ) {
        int mm[3] = { m[0], m[1], m[2] };
        for( int a = 0; a < 3; a++ ) if ( lo[a] == cbc::periodic ) mm[a] = ( mm[a] + n[a] ) % n[a];
        return g.at( comp, mm );
    };

    double jmax = 1e-30;
    for( double v : G.v ) jmax = std::max( jmax, std::abs( v ) );

    double cont = 0;
    for( int k = lo_m[2]; k <= hi_m[2]; k++ ) for( int j = lo_m[1]; j <= hi_m[1]; j++ ) for( int i = lo_m[0]; i <= hi_m[0]; i++ ) {
        int m[3] = { i, j, k };
        double div = 0;
        for( int a = 0; a < 3; a++ ) {
            int mm[3] = { i, j, k }; mm[a] -= 1;
            div += dt / dxv[a] * ( Jw( G, a, m ) - Jw( G, a, mm ) );
        }
        double const f = image_factor( m );
        double const res = f * ( rho.at( 1, m ) - rho.at( 0, m ) ) + div;
        cont = std::max( cont, std::abs( res ) );
    }

    // Image currents in the guard cells
    global3 Gi = G;
    host_current_images( Gi, bc );
    double img = 0;
    for( size_t i = 0; i < G.v.size(); i++ ) img = std::max( img, std::abs( G.v[i] - Gi.v[i] ) );

    // Gauss's law after one field advance from E = B = 0
    em3d::emf::bc_type ebc;
    auto to_emf = []( cbc::type t ) {
        switch( t ) {
            case cbc::periodic: return em3d::emf::bc::periodic;
            case cbc::pmc:      return em3d::emf::bc::pmc;
            case cbc::pec:
            case cbc::pec_absorbing: return em3d::emf::bc::pec;
            default:            return em3d::emf::bc::none;
        }
    };
    ebc.x.lower = to_emf( lo[0] ); ebc.x.upper = to_emf( up[0] );
    ebc.y.lower = to_emf( lo[1] ); ebc.y.upper = to_emf( up[1] );
    ebc.z.lower = to_emf( lo[2] ); ebc.z.upper = to_emf( up[2] );
    em3d::emf emf( ntiles, tile_dims, box, dt, parallel );
    emf.set_bc( ebc );
    emf.advance( cur );
    global3 E = gather_global( * emf.E, parallel.get_comm() );
    double gauss = 0, emax = 1e-30;
    for( double v : E.v ) emax = std::max( emax, std::abs( v ) );
    for( int k = lo_m[2]; k <= hi_m[2]; k++ ) for( int j = lo_m[1]; j <= hi_m[1]; j++ ) for( int i = lo_m[0]; i <= hi_m[0]; i++ ) {
        int m[3] = { i, j, k };
        double div = 0;
        for( int a = 0; a < 3; a++ ) {
            int mm[3] = { i, j, k }; mm[a] -= 1;
            div += ( Jw( E, a, m ) - Jw( E, a, mm ) ) / dxv[a];
        }
        double const res = div - image_factor( m ) * ( rho.at( 1, m ) - rho.at( 0, m ) );
        gauss = std::max( gauss, std::abs( res ) );
    }

    // Filter (walls / periodic only): compensated filter along x, y, z
    double filt = 0;
    bool const has_open = ( lo[0] == cbc::none || lo[1] == cbc::none || lo[2] == cbc::none ||
                            up[0] == cbc::none || up[1] == cbc::none || up[2] == cbc::none );
    if ( ! has_open ) {
        cur.set_filter( em3d::filter::compensated( em3d::filter::axis::xyz, 1 ) );
        deposit();
        global3 Gf = gather_global( * cur.J, parallel.get_comm() );
        Glast = Gf;

        // Host model: passes along x, y and z (interior and first upper guard
        // cell), then guard cell update (periodic) and image currents
        global3 H = G;
        auto pass = [&]( double ka, double kb, double kc ) {
            for( int a = 0; a < 3; a++ ) {
                global3 T = H;
                for( int k = -1; k <= n[2] + 1; k++ ) for( int j = -1; j <= n[1] + 1; j++ ) for( int i = -1; i <= n[0] + 1; i++ ) {
                    int m[3] = { i, j, k };
                    if ( m[a] < 0 || m[a] > n[a] ) continue;
                    int mm[3] = { i, j, k }, mp[3] = { i, j, k };
                    mm[a]--; mp[a]++;
                    bool ok = true;
                    for( int b = 0; b < 3; b++ ) ok = ok && mm[b] >= -1 && mp[b] <= n[b] + 1;
                    if ( ! ok ) continue;
                    for( int comp = 0; comp < 3; comp++ )
                        T.at( comp, m ) = ka * H.at( comp, mm ) + kb * H.at( comp, m ) + kc * H.at( comp, mp );
                }
                H = T;
            }
            // Periodic guard cells
            for( int a = 0; a < 3; a++ ) {
                if ( lo[a] != cbc::periodic ) continue;
                for( int k = -1; k <= n[2] + 1; k++ ) for( int j = -1; j <= n[1] + 1; j++ ) for( int i = -1; i <= n[0] + 1; i++ ) {
                    int m[3] = { i, j, k };
                    if ( m[a] >= 0 && m[a] < n[a] ) continue;
                    int s[3] = { i, j, k }; s[a] = ( m[a] + n[a] ) % n[a];
                    for( int comp = 0; comp < 3; comp++ ) H.at( comp, m ) = H.at( comp, s );
                }
            }
            host_current_images( H, bc );
        };
        pass( 0.25, 0.5, 0.25 );
        pass( -0.25, 1.5, -0.25 );
        // Compare the cells computed by the filter (not the outermost guard cells)
        for( int k = -1; k <= n[2] + 1; k++ ) for( int j = -1; j <= n[1] + 1; j++ ) for( int i = -1; i <= n[0] + 1; i++ )
            for( int comp = 0; comp < 3; comp++ )
                filt = std::max( filt, std::abs( Gf.at( comp, i, j, k ) - H.at( comp, i, j, k ) ) );
        filt /= jmax;
    }

    // Float accumulation (acc::fp32) must give the same current, up to
    // float roundoff
    double facc = 0;
    {
        deposit( acc::type::fp32 );
        global3 const G32 = gather_global( * cur.J, parallel.get_comm() );
        for( size_t i = 0; i < G32.v.size(); i++ ) facc = std::max( facc, std::abs( G32.v[i] - Glast.v[i] ) );
        facc /= jmax;
    }

    gpu::device::free( d_qnx ); gpu::device::free( d_x1 ); gpu::device::free( d_x0 );
    gpu::device::free( d_cell ); gpu::device::free( d_off );

    cont /= jmax; img /= jmax; gauss /= emax;

    CHECK( cont < 1e-5, "%s: continuity residual %g (pdims %u,%u,%u tile %u,%u,%u)", c.name, cont, pdims.x, pdims.y, pdims.z, tile_dims.x, tile_dims.y, tile_dims.z );
    CHECK( img < 1e-6, "%s: image currents error %g (pdims %u,%u,%u tile %u,%u,%u)", c.name, img, pdims.x, pdims.y, pdims.z, tile_dims.x, tile_dims.y, tile_dims.z );
    CHECK( gauss < 1e-5, "%s: Gauss's law residual %g (pdims %u,%u,%u tile %u,%u,%u)", c.name, gauss, pdims.x, pdims.y, pdims.z, tile_dims.x, tile_dims.y, tile_dims.z );
    CHECK( filt < 1e-5, "%s: filtered current error %g (pdims %u,%u,%u tile %u,%u,%u)", c.name, filt, pdims.x, pdims.y, pdims.z, tile_dims.x, tile_dims.y, tile_dims.z );
    CHECK( facc < 1e-5, "%s: float vs fixed64 deposit difference %g (pdims %u,%u,%u tile %u,%u,%u)", c.name, facc, pdims.x, pdims.y, pdims.z, tile_dims.x, tile_dims.y, tile_dims.z );

    max_cont = std::max( max_cont, cont ); max_img = std::max( max_img, img );
    max_gauss = std::max( max_gauss, gauss ); max_filt = std::max( max_filt, filt );
}

/**
 * @brief Tests the current class: guard cell accumulation, wall folding and
 *        image currents, filtering, and emf::advance( current ), on all
 *        partitions, for several tile sizes
 *
 * @details See test_current_config()
 */
int test_current() {
    test_header( __func__ );
    int nconfig = 0;

    using cbc = em3d::current::bc;
    uint3 const gdims = make_uint3( 24, 16, 24 );
    uint3 const tiles[] = { make_uint3( 4, 4, 4 ), make_uint3( 6, 8, 4 ) };

    auto make_bc = []( cbc::type xl, cbc::type xu, cbc::type yl, cbc::type yu, cbc::type zl, cbc::type zu ) {
        em3d::current::bc_type b;
        b.x.lower = xl; b.x.upper = xu;
        b.y.lower = yl; b.y.upper = yu;
        b.z.lower = zl; b.z.upper = zu;
        return b;
    };

    current_config const configs[] = {
        { "periodic",                          make_bc( cbc::periodic, cbc::periodic, cbc::periodic, cbc::periodic, cbc::periodic, cbc::periodic ) },
        { "x pec, y pmc, z per",               make_bc( cbc::pec, cbc::pec, cbc::pmc, cbc::pmc, cbc::periodic, cbc::periodic ) },
        { "x pmc/pec, y pec/pmc, z pec/pmc",   make_bc( cbc::pmc, cbc::pec, cbc::pec, cbc::pmc, cbc::pec, cbc::pmc ) },
        { "x pec_abs, y per, z pmc",           make_bc( cbc::pec_absorbing, cbc::pec_absorbing, cbc::periodic, cbc::periodic, cbc::pmc, cbc::pmc ) },
        { "x none, y pec/pmc, z per",          make_bc( cbc::none, cbc::none, cbc::pec, cbc::pmc, cbc::periodic, cbc::periodic ) },
    };

    for( auto const & c : configs ) {
        int n = 0;
        double cont = 0, img = 0, gauss = 0, filt = 0;
        for_all_partitions( [&]( uint3 const dims ) {
            for( auto const & td : tiles ) {
                if ( gdims.x / td.x < dims.x || gdims.y / td.y < dims.y || gdims.z / td.z < dims.z ) continue;
                test_current_config( dims, td, gdims, c, cont, img, gauss, filt );
                n++;
            }
        });
        if ( mpi::rank() == 0 ) printf( "  %-34s %3d configs, continuity %.1e, images %.1e, Gauss %.1e, filter %.1e\n", 
            c.name, n, cont, img, gauss, filt );
        nconfig += n;
    }

    return test_result( __func__, nconfig );
}

/*******************************************************************************
 * Species tests (step 4c)
 ******************************************************************************/

/**
 * @brief Host copy of a single particle
 */
struct host_part {
    int gtile;          // Global tile id
    int idx;            // Index inside the tile
    int cell[3];        // Global cell
    float3 x;           // Position inside cell
    float3 u;           // Generalized velocity
    float q = 0;        // Individual charge (part3d_q only, 0 otherwise)
    /// @brief Global position (cell units, node i at i)
    double X( int a ) const {
        float const xa = ( a == 0 ) ? x.x : ( ( a == 1 ) ? x.y : x.z );
        return cell[a] + 0.5 + (double) xa;
    }
};

/**
 * @brief Copies the local particles to the host
 *
 * @note Works with part3d and part3d_q particles (individual charge in
 *       host_part::q)
 */
template< class P >
std::vector<host_part> host_particles( P & p ) {
    auto v = p.view();
    uint3 const nt = p.get_local_ntiles();
    int const nlt  = nt.x * nt.y * nt.z;
    std::vector<int> np( nlt ), off( nlt );
    gpu::device::memcpy_tohost( np.data(), v.tile_np, nlt );
    gpu::device::memcpy_tohost( off.data(), v.tile_offset, nlt );
    size_t size = 0;
    for( int t = 0; t < nlt; t++ ) size = std::max<size_t>( size, off[t] + np[t] );
    std::vector<int3> ix( size ); std::vector<float3> x( size ), u( size );
    std::vector<float> qv;
    if ( size ) {
        gpu::device::memcpy_tohost( ix.data(), v.ix, size );
        gpu::device::memcpy_tohost( x.data(), v.x, size );
        gpu::device::memcpy_tohost( u.data(), v.u, size );
        if constexpr ( em3d::has_charge< decltype( v ) > ) {
            qv.resize( size );
            gpu::device::memcpy_tohost( qv.data(), v.q, size );
        }
    }
    uint3 const ts = p.get_local_tile_start();
    uint3 const td = p.get_tile_dims();
    uint3 const gn = p.get_global_ntiles();
    std::vector<host_part> out;
    for( int t = 0; t < nlt; t++ ) {
        int3 const c = part3d::tile_coords( t, make_int3( nt.x, nt.y, nt.z ) );
        int const g[3] = { (int) ts.x + c.x, (int) ts.y + c.y, (int) ts.z + c.z };
        for( int i = 0; i < np[t]; i++ ) {
            host_part h;
            h.gtile = ( g[2] * (int) gn.y + g[1] ) * (int) gn.x + g[0];
            h.idx = i;
            int3 const q = ix[ off[t] + i ];
            h.cell[0] = g[0] * (int) td.x + q.x;
            h.cell[1] = g[1] * (int) td.y + q.y;
            h.cell[2] = g[2] * (int) td.z + q.z;
            h.x = x[ off[t] + i ];
            h.u = u[ off[t] + i ];
            if constexpr ( em3d::has_charge< decltype( v ) > ) h.q = qv[ off[t] + i ];
            out.push_back( h );
        }
    }
    return out;
}

/**
 * @brief Sets the velocity of all local particles, u = f( particle )
 */
template< class P, class F >
void set_u( P & p, F f ) {
    auto v = p.view();
    uint3 const nt = p.get_local_ntiles();
    int const nlt  = nt.x * nt.y * nt.z;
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
 * @brief Host model of the density profile injection test, see
 *        density.cu (same expressions and types)
 */
struct host_profile {
    int type;           // 0 - uniform, 1 - step, 2 - slab, 3 - sphere
    int dir;
    float a, b;         // step: a = pos; slab: [a,b); sphere: radius = a
    float3 center;
    bool operator()( int const shift[3], int const cell[3], float3 const pos, float3 const dx ) const {
        float const p[3] = { pos.x, pos.y, pos.z };
        float const d[3] = { dx.x, dx.y, dx.z };
        switch( type ) {
        case 1: {
            float const t = ( shift[dir] + cell[dir] ) + ( p[dir] + 0.5 );
            return t >= a / d[dir];
        }
        case 2: {
            float const s = ( shift[dir] + cell[dir] ) + ( p[dir] + 0.5 );
            return ( s >= a / d[dir] ) && ( s < b / d[dir] );
        }
        case 3: {
            float const c[3] = { center.x, center.y, center.z };
            double g[3];
            for( int i = 0; i < 3; i++ )
                g[i] = std::fma( ( shift[i] + cell[i] ) + ( p[i] + 0.5 ), (double) d[i], - (double) c[i] );
            return std::fma( g[0], g[0], std::fma( g[1], g[1], g[2] * g[2] ) ) < (double)( a * a );
        }
        default:
            return true;
        }
    }
};

/// @brief Constant parameters function for udist::relmax_custom
struct test_relmax_const {
    double T, beta;
    __host__ __device__ em3d::udist::relmax_param operator()( double3 const ) const { return { T, beta }; }
};

/**
 * @brief Tests density profile injection (counts, positions and particle
 *        order), the udist distributions, and the partition independence of
 *        the initial particle data
 */
int test_inject() {
    test_header( __func__ );
    int nconfig = 0;

    uint3 const tile_dims = make_uint3( 4, 3, 5 );
    uint3 const ntiles    = make_uint3( 4, 4, 3 );
    uint3 const gdims     = ntiles * tile_dims;
    uint3 const ppc       = make_uint3( 2, 3, 2 );
    float3 const dx       = make_float3( 0.5, 0.4, 0.3 );

    struct pconf { char const * name; host_profile h; std::unique_ptr<em3d::density::profile> p; };
    std::vector<pconf> profiles;
    auto add = [&]( char const * name, host_profile h, std::unique_ptr<em3d::density::profile> p ) {
        profiles.push_back( pconf{ name, h, std::move( p ) } );
    };
    add( "uniform", { 0, 0, 0, 0, {} }, std::make_unique<em3d::density::uniform>( 1.0 ) );
    add( "step x",  { 1, 0, 3.3f, 0, {} }, std::make_unique<em3d::density::step>( coord::cart3d::x, 1.0, 3.3 ) );
    add( "step y",  { 1, 1, 2.1f, 0, {} }, std::make_unique<em3d::density::step>( coord::cart3d::y, 1.0, 2.1 ) );
    add( "step z",  { 1, 2, 1.95f, 0, {} }, std::make_unique<em3d::density::step>( coord::cart3d::z, 1.0, 1.95 ) );
    add( "slab x",  { 2, 0, 1.7f, 5.2f, {} }, std::make_unique<em3d::density::slab>( coord::cart3d::x, 1.0, 1.7, 5.2 ) );
    add( "slab y",  { 2, 1, 0.9f, 3.0f, {} }, std::make_unique<em3d::density::slab>( coord::cart3d::y, 1.0, 0.9, 3.0 ) );
    add( "slab z",  { 2, 2, 1.0f, 3.05f, {} }, std::make_unique<em3d::density::slab>( coord::cart3d::z, 1.0, 1.0, 3.05 ) );
    add( "sphere",  { 3, 0, 2.3f, 0, make_float3( 4.1, 2.5, 2.2 ) },
        std::make_unique<em3d::density::sphere>( 1.0, make_float3( 4.1, 2.5, 2.2 ), 2.3 ) );

    // Injection ranges (global cells, inclusive)
    struct range_conf { char const * name; int lo[3], hi[3]; };
    range_conf const ranges[] = {
        { "full",     { 0, 0, 0 }, { (int) gdims.x - 1, (int) gdims.y - 1, (int) gdims.z - 1 } },
        { "partial",  { 3, 2, 4 }, { 13, 9, 11 } },
        { "x layer",  { (int) gdims.x - 1, 0, 0 }, { (int) gdims.x - 1, (int) gdims.y - 1, (int) gdims.z - 1 } },
    };

    for( auto const & pc : profiles ) for( auto const & rc : ranges ) {
        uint64_t ref_hash = 0;
        bool first = true;
        for_all_partitions( [&]( uint3 const dims ) {
            if ( ntiles.x < dims.x || ntiles.y < dims.y || ntiles.z < dims.z ) return;
            mpi::cart3d parallel( dims, make_int3( 1, 1, 1 ) );
            part3d::particles part( ntiles, tile_dims, 1, parallel );
            uint3 const ln  = part.get_local_ntiles();
            int const nlt   = ln.x * ln.y * ln.z;
            uint3 const ts  = part.get_local_tile_start();
            int const lo3[3] = { (int)( ts.x * tile_dims.x ), (int)( ts.y * tile_dims.y ), (int)( ts.z * tile_dims.z ) };
            int const ld3[3] = { (int)( ln.x * tile_dims.x ), (int)( ln.y * tile_dims.y ), (int)( ln.z * tile_dims.z ) };

            // Local injection range (empty ranges are skipped below)
            int llo[3], lhi[3];
            bool empty = false;
            for( int a = 0; a < 3; a++ ) {
                llo[a] = std::max( rc.lo[a] - lo3[a], 0 );
                lhi[a] = std::min( rc.hi[a] - lo3[a], ld3[a] - 1 );
                empty = empty || ( llo[a] > lhi[a] );
            }
            bounds_3d<unsigned int> range;
            if ( empty ) {
                // Range outside this rank: use an inverted range, nothing is injected
                range.x = bounds<unsigned int>( 1, 0 ); range.y = range.x; range.z = range.x;
            } else {
                range.x = bounds<unsigned int>( llo[0], lhi[0] );
                range.y = bounds<unsigned int>( llo[1], lhi[1] );
                range.z = bounds<unsigned int>( llo[2], lhi[2] );
            }

            // Count and inject
            int * d_np = gpu::device::malloc<int>( nlt );
            pc.p -> np_inject( part, ppc, dx, make_float3( 0, 0, 0 ), range, d_np );
            int const total = gpu::device::exscan_reduce_add( part.get_tile_offset(), d_np, nlt );
            part.grow_buffer( std::max( total, 1 ) );
            pc.p -> inject( part, ppc, dx, make_float3( 0, 0, 0 ), range );
            std::vector<int> np_count( nlt );
            gpu::device::memcpy_tohost( np_count.data(), d_np, nlt );
            gpu::device::free( d_np );

            auto hp = host_particles( part );

            // Host model, tile by tile
            std::vector<host_part> ref;
            std::vector<int> ref_count( nlt, 0 );
            for( int t = 0; t < nlt; t++ ) {
                int3 const c = part3d::tile_coords( t, make_int3( ln.x, ln.y, ln.z ) );
                int const g[3] = { (int) ts.x + c.x, (int) ts.y + c.y, (int) ts.z + c.z };
                int const td[3] = { (int) tile_dims.x, (int) tile_dims.y, (int) tile_dims.z };
                int const shift[3] = { g[0] * td[0], g[1] * td[1], g[2] * td[2] };
                int r0[3], r1[3];
                bool ok = ! empty;
                for( int a = 0; a < 3 && ok; a++ ) {
                    int const tl = ( g[a] - (int)( a == 0 ? ts.x : ( a == 1 ? ts.y : ts.z ) ) ) * td[a];
                    r0[a] = std::max( llo[a] - tl, 0 );
                    r1[a] = std::min( lhi[a] - tl, td[a] - 1 );
                    ok = r0[a] <= r1[a];
                }
                if ( ! ok ) continue;
                int const row = r1[0] - r0[0] + 1, col = r1[1] - r0[1] + 1, lay = r1[2] - r0[2] + 1;
                int const vol = row * col * lay;
                int const npc = ppc.x * ppc.y * ppc.z;
                int k = 0;
                for( int n = 0; n < vol * npc; n++ ) {
                    int const pidx = n / vol, cidx = n % vol;
                    int const i2 = pidx / ( ppc.x * ppc.y ), i1 = ( pidx / ppc.x ) % ppc.y, i0 = pidx % ppc.x;
                    int const cell[3] = { cidx % row + r0[0], ( cidx / row ) % col + r0[1], cidx / ( row * col ) + r0[2] };
                    float3 const pos = make_float3(
                        std::fma( 1.0 / ppc.x, i0 + 0.5, -0.5 ),
                        std::fma( 1.0 / ppc.y, i1 + 0.5, -0.5 ),
                        std::fma( 1.0 / ppc.z, i2 + 0.5, -0.5 ) );
                    if ( ! pc.h( shift, cell, pos, dx ) ) continue;
                    host_part h;
                    h.gtile = ( g[2] * (int) ntiles.y + g[1] ) * (int) ntiles.x + g[0];
                    h.idx = k++;
                    for( int a = 0; a < 3; a++ ) h.cell[a] = shift[a] + cell[a];
                    h.x = pos; h.u = make_float3( 0, 0, 0 );
                    ref.push_back( h );
                }
                ref_count[t] = k;
            }

            CHECK( np_count == ref_count, "%s / %s: np_inject() counts differ from host model", pc.name, rc.name );
            CHECK( hp.size() == ref.size(), "%s / %s: injected %zu particles, expected %zu", pc.name, rc.name, hp.size(), ref.size() );
            if ( hp.size() == ref.size() ) {
                size_t bad = 0;
                for( size_t i = 0; i < hp.size(); i++ ) if ( part_hash( hp[i] ) != part_hash( ref[i] ) ) bad++;
                CHECK( bad == 0, "%s / %s: %zu particles differ from host model", pc.name, rc.name, bad );
            }

            // Partition independence
            uint64_t const h = global_part_hash( hp, parallel.get_comm() );
            if ( first ) { ref_hash = h; first = false; }
            CHECK( h == ref_hash, "%s / %s: particle data depends on partition (%u,%u,%u)", pc.name, rc.name, dims.x, dims.y, dims.z );
            nconfig++;
        });
    }

    // Only particles at rest or cold beams moving forward can be used with a
    // moving window
    {
        float3 const u0 = make_float3( 0, 0, 0 ), u1 = make_float3( 0.1, 0.1, 0.1 );
        using namespace em3d::udist;
        CHECK( none().moving_window() && cold( u0 ).moving_window(), "particles at rest must be allowed with a moving window" );
        CHECK( none().clone() -> moving_window() && cold( u1 ).clone() -> moving_window(), "wrong moving_window() in clones" );
        CHECK( cold( make_float3( 10, 0, 0 ) ).moving_window(), "forward beams must be allowed with a moving window" );
        CHECK( ! cold( make_float3( -0.1, 0, 0 ) ).moving_window(), "backward drifts must not be allowed with a moving window" );
        for( auto const u : { make_float3( 0, 0.1, 0 ), make_float3( 0, 0, 0.1 ) } )
            CHECK( ! cold( u ).moving_window(), "transverse drifts must not be allowed with a moving window" );
        CHECK( ! thermal( u1 ).moving_window() && ! thermal( u1, u1 ).moving_window() && ! thermal_corr( u1, u1 ).moving_window() &&
               ! relmax( 0.1 ).moving_window() && ! relmax_custom( test_relmax_const{ 0.1, 0 } ).moving_window(),
            "thermal distributions must not be allowed with a moving window" );
    }

    // Velocity distributions (full uniform injection)
    {
        uint64_t ref_th = 0;
        std::map< std::pair<int,int>, std::array<float,3> > ref_tc;
        bool first = true;
        double max_mean = 0, max_std = 0, max_cell = 0, max_tc = 0;
        for_all_partitions( [&]( uint3 const dims ) {
            if ( ntiles.x < dims.x || ntiles.y < dims.y || ntiles.z < dims.z ) return;
            mpi::cart3d parallel( dims, make_int3( 1, 1, 1 ) );
            part3d::particles part( ntiles, tile_dims, 1, parallel );
            uint3 const ln = part.get_local_ntiles();
            int const nlt  = ln.x * ln.y * ln.z;
            em3d::density::uniform den( 1.0 );
            int * d_np = gpu::device::malloc<int>( nlt );
            den.np_inject( part, ppc, dx, make_float3( 0, 0, 0 ), part.local_range(), d_np );
            int const total = gpu::device::exscan_reduce_add( part.get_tile_offset(), d_np, nlt );
            part.grow_buffer( total );
            den.inject( part, ppc, dx, make_float3( 0, 0, 0 ), part.local_range() );
            gpu::device::free( d_np );

            float3 const uth = make_float3( 0.1, 0.2, 0.3 );
            float3 const ufl = make_float3( 0.5, -0.25, 0.125 );

            // cold
            em3d::udist::cold( ufl ).set( part, dx, make_float3( 0, 0, 0 ), 7 );
            {
                auto hp = host_particles( part );
                size_t bad = 0;
                for( auto const & h : hp ) bad += ( h.u.x != ufl.x || h.u.y != ufl.y || h.u.z != ufl.z );
                CHECK( bad == 0, "udist::cold: %zu particles with wrong u", bad );
            }

            // thermal: global moments
            em3d::udist::thermal( uth, ufl ).set( part, dx, make_float3( 0, 0, 0 ), 7 );
            auto hp = host_particles( part );
            double m[7] = { 0 };
            for( auto const & h : hp ) {
                m[0] += h.u.x; m[1] += h.u.y; m[2] += h.u.z;
                m[3] += (h.u.x - ufl.x) * (h.u.x - ufl.x); m[4] += (h.u.y - ufl.y) * (h.u.y - ufl.y); m[5] += (h.u.z - ufl.z) * (h.u.z - ufl.z);
                m[6] += 1;
            }
            MPI_Allreduce( MPI_IN_PLACE, m, 7, MPI_DOUBLE, MPI_SUM, parallel.get_comm() );
            double const N = m[6];
            double const mean[3] = { m[0] / N - ufl.x, m[1] / N - ufl.y, m[2] / N - ufl.z };
            double const sd[3] = { std::sqrt( m[3] / N ) / uth.x - 1, std::sqrt( m[4] / N ) / uth.y - 1, std::sqrt( m[5] / N ) / uth.z - 1 };
            double const ut[3] = { uth.x, uth.y, uth.z };
            for( int a = 0; a < 3; a++ ) {
                max_mean = std::max( max_mean, std::abs( mean[a] ) / ut[a] * std::sqrt( N ) );
                max_std  = std::max( max_std, std::abs( sd[a] ) * std::sqrt( 2 * N ) );
            }
            uint64_t const hth = global_part_hash( hp, parallel.get_comm() );

            // thermal_corr: cell fluid velocity is exactly ufl
            em3d::udist::thermal_corr( uth, ufl, 2 ).set( part, dx, make_float3( 0, 0, 0 ), 7 );
            hp = host_particles( part );
            std::map< std::array<int,3>, std::array<double,4> > cells;
            for( auto const & h : hp ) {
                auto & c = cells[ { h.cell[0], h.cell[1], h.cell[2] } ];
                c[0] += h.u.x; c[1] += h.u.y; c[2] += h.u.z; c[3] += 1;
            }
            for( auto const & [key, c] : cells ) {
                max_cell = std::max( { max_cell, std::abs( c[0] / c[3] - ufl.x ), std::abs( c[1] / c[3] - ufl.y ), std::abs( c[2] / c[3] - ufl.z ) } );
            }
            // The cell averages are accumulated with (shared memory) atomics, so
            // thermal_corr values are only reproducible to round-off on the GPU:
            // gather all values (keyed by global tile / index) and compare
            // with the first partition using a tolerance
            std::map< std::pair<int,int>, std::array<float,3> > tc;
            {
                std::vector<float> loc;
                for( auto const & h : hp ) loc.insert( loc.end(), { (float) h.gtile, (float) h.idx, h.u.x, h.u.y, h.u.z } );
                int cnt = loc.size(), size = parallel.get_size();
                std::vector<int> cnts( size ), displ( size, 0 );
                MPI_Allgather( &cnt, 1, MPI_INT, cnts.data(), 1, MPI_INT, parallel.get_comm() );
                for( int r = 1; r < size; r++ ) displ[r] = displ[r-1] + cnts[r-1];
                std::vector<float> all( displ[size-1] + cnts[size-1] );
                MPI_Allgatherv( loc.data(), cnt, MPI_FLOAT, all.data(), cnts.data(), displ.data(), MPI_FLOAT, parallel.get_comm() );
                for( size_t i = 0; i < all.size(); i += 5 )
                    tc[ { (int) all[i], (int) all[i+1] } ] = { all[i+2], all[i+3], all[i+4] };
            }

            if ( first ) { ref_th = hth; ref_tc = tc; first = false; }
            CHECK( hth == ref_th, "udist::thermal depends on partition (%u,%u,%u)", dims.x, dims.y, dims.z );
            CHECK( tc.size() == ref_tc.size(), "udist::thermal_corr number of particles depends on partition (%u,%u,%u)", dims.x, dims.y, dims.z );
            double tc_err = 0;
            for( auto const & [key, v] : tc ) {
                auto const r = ref_tc.find( key );
                if ( r == ref_tc.end() ) { tc_err = 1; break; }
                for( int a = 0; a < 3; a++ ) tc_err = std::max<double>( tc_err, std::abs( v[a] - r -> second[a] ) );
            }
            CHECK( tc_err < 1e-5, "udist::thermal_corr depends on partition (%u,%u,%u), max difference %g", dims.x, dims.y, dims.z, tc_err );
            max_tc = std::max( max_tc, tc_err );
            nconfig++;
        });
        // Moments within 5 sigma
        CHECK( max_mean < 5, "udist::thermal mean deviation %g sigma", max_mean );
        CHECK( max_std < 5, "udist::thermal uth deviation %g sigma", max_std );
        CHECK( max_cell < 1e-6, "udist::thermal_corr cell fluid velocity error %g", max_cell );
        if ( mpi::rank() == 0 ) printf( "  thermal: mean %.2f sigma, uth %.2f sigma, hash %016llx; thermal_corr: cell mean %.1e, partition difference %.1e\n",
            max_mean, max_std, (unsigned long long) ref_th, max_cell, max_tc );
    }

    return test_result( __func__, nconfig );
}

/**
 * @brief Initializes a species with the given momentum distribution
 *
 * @note  Species do not allow a temperature with a moving window. Some tests
 *        use a thermal plasma to exercise the moving window code
 *        (the particles injected by the window are at rest), so in this case
 *        the momenta are set after the initialization. The momenta are the
 *        same as when using set_udist().
 */
template< class S >
void initialize_udist( S & s, em3d::udist::type const & d, float3 const box, uint3 const ntiles, uint3 const tile_dims,
    double const dt, int const id, mpi::cart3d & parallel, bool const mov_window )
{
    if ( ! mov_window ) s.set_udist( d );
    s.initialize( box, ntiles, tile_dims, dt, id, parallel, mov_window );
    if ( mov_window ) {
        uint3 const gdims = ntiles * tile_dims;
        d.set( s.get_particles(), make_float3( box.x / gdims.x, box.y / gdims.y, box.z / gdims.z ), make_float3( 0, 0, 0 ), id );
    }
}

/**
 * @brief Test parameters function for udist::relmax_custom, T in [0.01,1] and
 *        |beta| <= 0.9, both changing along all directions
 */
struct test_relmax_profile {
    __host__ __device__ em3d::udist::relmax_param operator()( double3 const x ) const {
        double const s = 0.5 + 0.5 * sin( 0.7 * x.x + 1.1 * x.y - 0.9 * x.z );
        return { 0.01 + 0.99 * s * s, 0.9 * cos( 1.3 * x.x - 0.8 * x.y + 0.6 * x.z ) };
    }
};

/**
 * @brief Exact marginal distributions of a boosted relativistic Maxwellian, by
 *        numerical integration over the rest frame energy (see relmax.ipynb)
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
    em3d::density::uniform den( 1.0 );
    int * d_np = gpu::device::malloc<int>( nlt );
    den.np_inject( part, ppc, dx, ref, part.local_range(), d_np );
    int const total = gpu::device::exscan_reduce_add( part.get_tile_offset(), d_np, nlt );
    part.grow_buffer( total );
    if constexpr ( em3d::has_charge< decltype( part.view() ) > ) den.inject( part, ppc, dx, ref, part.local_range(), 1.0f );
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
        float3 const r = em3d::udist::detail::relmax_rand( p, h.idx, h.gtile, make_uint2( 12345 + seed, 67890 ) );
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
 *            relmax.ipynb;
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

    // Values from relmax.ipynb (seed = 7). The second particle in each group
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
    // also from relmax.ipynb. This is sensitive to small errors in the energy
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
            em3d::udist::relmax( c.T, c.beta, c.dir ).clone() -> set( part, dx, ref, seed );
            auto const hp = host_particles( part );
            hash.push_back( global_part_hash( hp, parallel.get_comm() ) );

            // Same values for part3d_q and for relmax_custom
            em3d::udist::relmax( c.T, c.beta, c.dir ).set( part_q, dx, ref, seed );
            CHECK( global_part_hash( host_particles( part_q ), parallel.get_comm() ) == hash.back(),
                "relmax: part3d_q momenta differ (config %d)", ic );
            em3d::udist::relmax_custom( test_relmax_const{ c.T, c.beta }, c.dir ).clone() -> set( part, dx, ref, seed );
            CHECK( global_part_hash( host_particles( part ), parallel.get_comm() ) == hash.back(),
                "relmax_custom: momenta differ from relmax for constant parameters (config %d)", ic );
            em3d::udist::relmax_custom( test_relmax_const{ c.T, c.beta }, c.dir ).set( part_q, dx, ref, seed );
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
        em3d::udist::relmax( configs[0].T, configs[0].beta, configs[0].dir ).set( part, dx, ref, seed + 1 );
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
            em3d::udist::relmax_custom( test_relmax_profile{}, dir ).set( part, dx, ref, seed );
            check_profile( "part3d", host_particles( part ), dx, ref, dir, seed );
        }
        em3d::udist::relmax_custom( test_relmax_profile{} ).set( part_q, dx, ref, seed );
        check_profile( "part3d_q", host_particles( part_q ), dx, ref, cart3d::x, seed );

        // species::initialize()
        {
            int const id = 3;
            float3 const box = make_float3( dx.x * gdims.x, dx.y * gdims.y, dx.z * gdims.z );
            float3 const dxs = make_float3( box.x / gdims.x, box.y / gdims.y, box.z / gdims.z );
            em3d::species s( "electrons", -1.0, ppc );
            s.set_udist( em3d::udist::relmax_custom( test_relmax_profile{}, cart3d::y ) );
            s.initialize( box, ntiles, tile_dims, 0.1, id, parallel, false );
            check_profile( "species", host_particles( s.get_particles() ), dxs, make_float3( 0, 0, 0 ), cart3d::y, id );
        }

        // Cold beams, gamma_b = 1000. With a float beta this would be 1024
        {
            double const gamma_b = 1000;
            double const beta = std::sqrt( ( gamma_b - 1 ) * ( gamma_b + 1 ) ) / gamma_b;
            double const u0 = std::sqrt( ( gamma_b - 1 ) * ( gamma_b + 1 ) );
            for( int i = 0; i < 2; i++ ) {
                if ( i == 0 ) em3d::udist::relmax( 0, -beta, cart3d::z ).set( part, dx, ref, seed );
                else em3d::udist::relmax_custom( test_relmax_const{ 0, -beta }, cart3d::z ).set( part, dx, ref, seed );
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
        double n[3] = { 0, 0, 0 };
        if ( phi > 0 ) for( int a = 0; a < 3; a++ ) n[a] = bb[a] / phi;
        double const c = std::cos( phi ), s = std::sin( phi );
        double const ndu = n[0]*ut[0] + n[1]*ut[1] + n[2]*ut[2];
        double const uxn[3] = { ut[1]*n[2] - ut[2]*n[1], ut[2]*n[0] - ut[0]*n[2], ut[0]*n[1] - ut[1]*n[0] };
        for( int a = 0; a < 3; a++ ) u[a] = ut[a] * c + uxn[a] * s + n[a] * ndu * ( 1 - c ) + alpha * e[a];
    }
}

/**
 * @brief Tests field interpolation and the particle pushers
 * 
 * @details E and B are set (on all cells, including guard cells) to linear
 *          functions of the position of each Yee component, which linear
 *          interpolation reproduces exactly. Particle positions are
 *          randomized by free streaming a thermal distribution. The momenta
 *          after a single push_move() (fused push / move / deposit, no tile
 *          sort) are compared with a host (double precision)
 *          version of the pushers, using the analytic field values at the
 *          particle positions. The time centered energy is also checked.
 */
int test_push() {
    test_header( __func__ );
    int nconfig = 0;

    uint3 const tile_dims = make_uint3( 4, 4, 4 );
    uint3 const ntiles    = make_uint3( 4, 3, 2 );
    uint3 const gdims     = ntiles * tile_dims;
    float3 const box      = make_float3( 0.5 * gdims.x, 0.4 * gdims.y, 0.45 * gdims.z );
    double const dt       = 0.1;

    // Yee component positions (cell units), E: [c][a], B: [c][a]
    double const Eoff[3][3] = { { 0.5, 0, 0 }, { 0, 0.5, 0 }, { 0, 0, 0.5 } };
    double const Boff[3][3] = { { 0, 0.5, 0.5 }, { 0.5, 0, 0.5 }, { 0.5, 0.5, 0 } };

    // Linear fields F_c = f0 + sum_a g[a] X_a
    double const Ef0[3] = { 0.3, -0.2, 0.15 };
    double const Eg[3][3] = { { 0.11, -0.07, 0.05 }, { -0.04, 0.09, 0.13 }, { 0.06, 0.03, -0.12 } };
    double const Bf0[3] = { -0.5, 0.8, 0.35 };
    double const Bg[3][3] = { { 0.08, 0.05, -0.06 }, { -0.03, 0.07, 0.04 }, { 0.10, -0.09, 0.02 } };
    auto field = []( double const f0[3], double const g[3][3], int c, double const X[3] ) {
        return f0[c] + g[c][0] * X[0] + g[c][1] * X[1] + g[c][2] * X[2];
    };

    double max_err = 0, max_eerr = 0;

    for_all_partitions( [&]( uint3 const dims ) {
        if ( ntiles.x < dims.x || ntiles.y < dims.y || ntiles.z < dims.z ) return;
        mpi::cart3d parallel( dims, make_int3( 1, 1, 1 ) );

        // case: 0 - E only (boris), 1 - B only (boris), 2 - E and B (boris), 3 - E and B (euler)
        for( int cs = 0; cs < 4; cs++ ) {
            bool const useE = ( cs != 1 ), useB = ( cs != 0 );
            bool const euler = ( cs == 3 );

            em3d::species s( "electrons", -1.0, make_uint3( 2, 1, 2 ) );
            s.set_udist( em3d::udist::thermal( make_float3( 0.4, 0.4, 0.4 ) ) );
            s.push_type = euler ? em3d::species::pusher::euler : em3d::species::pusher::boris;
            s.initialize( box, ntiles, tile_dims, dt, 0, parallel, false );

            // Randomize positions
            for( int i = 0; i < 3; i++ ) s.advance();

            // Set initial velocity
            float3 const u0 = make_float3( 0.3, -0.5, 0.7 );
            set_u( s.get_particles(), [&]( host_part const & h ) {
                // Small variation with position
                return make_float3( u0.x + 0.01f * ( h.cell[0] % 3 ), u0.y, u0.z - 0.02f * ( h.cell[2] % 2 ) );
            } );
            auto hp0 = host_particles( s.get_particles() );

            em3d::emf emf( ntiles, tile_dims, box, dt, parallel );
            fill_all( * emf.E, [&]( int c, int i, int j, int k, bool ) {
                double const X[3] = { i + Eoff[c][0], j + Eoff[c][1], k + Eoff[c][2] };
                return useE ? (float) field( Ef0, Eg, c, X ) : 0.0f;
            } );
            fill_all( * emf.B, [&]( int c, int i, int j, int k, bool ) {
                double const X[3] = { i + Boff[c][0], j + Boff[c][1], k + Boff[c][2] };
                return useB ? (float) field( Bf0, Bg, c, X ) : 0.0f;
            } );

            // Fused push / move / deposit (no tile sort, so the particle
            // order is unchanged)
            em3d::current cur( ntiles, tile_dims, box, dt, parallel );
            cur.zero();
            s.push_move( * emf.E, * emf.B, * cur.J );
            auto hp1 = host_particles( s.get_particles() );

            double const alpha = 0.5 * dt / s.m_q;
            double err = 0, energy = 0;
            CHECK( hp0.size() == hp1.size(), "push changed the number of particles" );
            for( size_t i = 0; i < hp0.size() && i < hp1.size(); i++ ) {
                double X[3] = { hp0[i].X(0), hp0[i].X(1), hp0[i].X(2) };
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

            // Energy: device value is normalized by q m_q dV
            double ene[2] = { s.get_energy(), energy };
            MPI_Allreduce( MPI_IN_PLACE, ene, 2, MPI_DOUBLE, MPI_SUM, parallel.get_comm() );
            float3 const dxv = make_float3( box.x / gdims.x, box.y / gdims.y, box.z / gdims.z );
            double const norm = s.get_q() * s.m_q * dxv.x * dxv.y * dxv.z;
            double const eerr = std::abs( ene[0] / ( norm * ene[1] ) - 1 );

            CHECK( err < 1e-5, "case %d: max velocity error %g (pdims %u,%u,%u)", cs, err, dims.x, dims.y, dims.z );
            CHECK( eerr < 1e-5, "case %d: energy relative error %g (pdims %u,%u,%u)", cs, eerr, dims.x, dims.y, dims.z );
            max_err = std::max( max_err, err );
            max_eerr = std::max( max_eerr, eerr );
            nconfig++;
        }
    });

    if ( mpi::rank() == 0 ) printf( "  max velocity error %.1e, max energy error %.1e\n", max_err, max_eerr );

    return test_result( __func__, nconfig );
}

/**
 * @brief Species run configuration (species, current and emf boundaries)
 */
struct species_config {
    char const * name;
    // per axis: 0 - periodic, 1 - pec walls, 2 - pmc walls, 3 - open; [axis][lower/upper]
    int bnd[3][2];
    // Use a moving window (requires open x boundaries)
    bool mov_window = false;
    // Current accumulation in the move / deposit kernel
    em3d::species::deposit deposit = em3d::species::deposit::fixed64;
    // Maximum number of particles per accumulation set (0 - default)
    int deposit_max_np = 0;
};

/**
 * @brief Number of window moves after `niter` iterations, see
 *        moving_window::needs_move()
 */
unsigned int host_n_move( int const niter, double const dt, double const dx ) {
    unsigned int n = 0;
    for( int it = 1; it <= niter; it++ ) if ( it * dt > dx * ( n + 1 ) ) n++;
    return n;
}

/**
 * @brief Test profile for species_q, f( x ) = fx( x ) fy( y ) in [0.28, 1]
 *
 * @details fx = 0.4 + 0.6 min( x / Lx, 1 ), fy = 0.7 + 0.3 ( y / Ly ),
 *          i.e. linear in x and y inside the box (Lx, Ly box size); f is
 *          above the default threshold everywhere.
 */
struct test_lin_profile {
    float Lx, Ly;
    __host__ __device__ float operator()( float3 const x ) const {
        float const s = ( x.x < Lx ) ? x.x / Lx : 1.0f;
        return ( 0.4f + 0.6f * s ) * ( 0.7f + 0.3f * ( x.y / Ly ) );
    }
};

/**
 * @brief Runs a 2 species thermal plasma with the given boundaries and checks
 *        Gauss's law, charge conservation and the charge deposit
 * 
 * @details Electrons and ions are injected at the same positions, so the
 *          initial charge density and fields are zero. After each iteration
 *          (push, move / deposit, boundaries and tile sort, current and field
 *          advance) div E must equal the charge density of the particles
 *          (with image charges on the wall nodes); nodes near open
 *          boundaries are skipped. The device charge deposit is compared
 *          with a host deposit. After every iteration all particles must be
 *          inside the box and inside their tile (without reflecting
 *          boundaries the tile sort uses the particles leaving their tiles
 *          tracked by the push / move / deposit kernel, see
 *          species::track_exit()).
 * 
 *          With a moving window (`c.mov_window`) the electrons have a small
 *          temperature and a negative x drift, so that particles injected
 *          in the rightmost cell never leave through the upper x edge
 *          before the next window move (the injected electron / ion pairs
 *          are neutral, so Gauss's law then also holds on the injected
 *          layer). The Gauss's law residual must remain small on all nodes
 *          except the open edge margins, which checks that the field, the
 *          particle shift and the current deposit (on unshifted indices)
 *          are kept in sync.
 */
template< class S = em3d::species >
void test_species_config( uint3 const pdims, uint3 const tile_dims, uint3 const gdims,
    species_config const & c, double & max_gauss, double & max_rho )
{
    /// @brief Species with an individual particle charge (and a test_lin_profile density)
    constexpr bool has_q = std::is_same_v< S, em3d::species_q >;

    using sbc = em3d::species::bc;
    using cbc = em3d::current::bc;
    using ebc = em3d::emf::bc;

    em3d::species::bc_type sb;
    em3d::current::bc_type cb;
    em3d::emf::bc_type eb;
    int periodic[3];
    sbc::type sl[3], su[3];
    cbc::type cl[3], cu[3];
    ebc::type el[3], eu[3];
    for( int a = 0; a < 3; a++ ) {
        periodic[a] = ( c.bnd[a][0] == 0 );
        for( int s = 0; s < 2; s++ ) {
            sbc::type st; cbc::type ct; ebc::type et;
            switch( c.bnd[a][s] ) {
                case 0: st = sbc::periodic;   ct = cbc::periodic; et = ebc::periodic; break;
                case 1: st = sbc::reflecting; ct = cbc::pec;      et = ebc::pec; break;
                case 2: st = sbc::reflecting; ct = cbc::pmc;      et = ebc::pmc; break;
                default: st = sbc::open;      ct = cbc::none;     et = ebc::none; break;
            }
            ( s ? su : sl )[a] = st; ( s ? cu : cl )[a] = ct; ( s ? eu : el )[a] = et;
        }
    }
    sb.x = { sl[0], su[0] }; sb.y = { sl[1], su[1] }; sb.z = { sl[2], su[2] };
    cb.x = { cl[0], cu[0] }; cb.y = { cl[1], cu[1] }; cb.z = { cl[2], cu[2] };
    eb.x = { el[0], eu[0] }; eb.y = { el[1], eu[1] }; eb.z = { el[2], eu[2] };

    mpi::cart3d parallel( pdims, make_int3( periodic[0], periodic[1], periodic[2] ) );
    uint3 const ntiles = make_uint3( gdims.x / tile_dims.x, gdims.y / tile_dims.y, gdims.z / tile_dims.z );
    int const n[3] = { (int) gdims.x, (int) gdims.y, (int) gdims.z };
    double const dxv[3] = { 0.5, 0.4, 0.45 };
    float3 const box = make_float3( dxv[0] * n[0], dxv[1] * n[1], dxv[2] * n[2] );
    double const dt = 0.9 / std::sqrt( 1/(dxv[0]*dxv[0]) + 1/(dxv[1]*dxv[1]) + 1/(dxv[2]*dxv[2]) );

    em3d::emf emf( ntiles, tile_dims, box, dt, parallel, c.mov_window );
    emf.set_bc( eb );
    em3d::current cur( ntiles, tile_dims, box, dt, parallel, c.mov_window );
    cur.set_bc( cb );

    S elec( "electrons", -1.0, make_uint3( 1, 2, 1 ) );
    if constexpr ( has_q ) elec.set_density( em3d::density::custom( 1.0f, test_lin_profile{ box.x, box.y } ) );
    em3d::udist::thermal const elec_u = c.mov_window ?
        em3d::udist::thermal( make_float3( 0.05, 0.05, 0.05 ), make_float3( -0.1, 0.05, 0.05 ) ) :
        em3d::udist::thermal( make_float3( 0.3, 0.25, 0.35 ), make_float3( 0.1, -0.05, 0.08 ) );
    elec.set_bc( sb );
    elec.deposit_type = c.deposit;
    if ( c.deposit_max_np > 0 ) elec.deposit_max_np = c.deposit_max_np;
    initialize_udist( elec, elec_u, box, ntiles, tile_dims, dt, 0, parallel, c.mov_window );

    S ions( "ions", 4.0, make_uint3( 1, 2, 1 ) );
    if constexpr ( has_q ) ions.set_density( em3d::density::custom( 1.0f, test_lin_profile{ box.x, box.y } ) );
    ions.set_bc( sb );
    ions.deposit_type = c.deposit;
    if ( c.deposit_max_np > 0 ) ions.deposit_max_np = c.deposit_max_np;
    initialize_udist( ions, em3d::udist::thermal( make_float3( 0.1, 0.1, 0.1 ) ),
        box, ntiles, tile_dims, dt, 1, parallel, c.mov_window );

    // Charge grid
    bounds_3d<unsigned int> const gc( bounds<unsigned int>( 0, 1 ), bounds<unsigned int>( 0, 1 ), bounds<unsigned int>( 0, 1 ) );
    grid::tiled3d<float> charge( ntiles, tile_dims, gc, parallel );

    bool const has_open = ( c.bnd[0][0] == 3 || c.bnd[1][0] == 3 || c.bnd[2][0] == 3 ||
                            c.bnd[0][1] == 3 || c.bnd[1][1] == 3 || c.bnd[2][1] == 3 );
    uint64_t const np0 = elec.global_np( true ) + ions.global_np( true );

    // Nodes checked
    int lo_m[3], hi_m[3];
    for( int a = 0; a < 3; a++ ) {
        lo_m[a] = ( c.bnd[a][0] == 3 ) ? 2 : 0;
        hi_m[a] = ( c.bnd[a][1] == 3 ) ? n[a] - 2 : ( periodic[a] ? n[a] - 1 : n[a] );
    }
    auto image_factor = [&]( int const m[3] ) {
        double f = 1;
        for( int a = 0; a < 3; a++ ) {
            if ( m[a] == 0 && ( c.bnd[a][0] == 1 || c.bnd[a][0] == 2 ) )    f *= ( c.bnd[a][0] == 2 ) ? 2 : 0;
            if ( m[a] == n[a] && ( c.bnd[a][1] == 1 || c.bnd[a][1] == 2 ) ) f *= ( c.bnd[a][1] == 2 ) ? 2 : 0;
        }
        return f;
    };

    int const niter = c.mov_window ? 24 : 8;
    for( int it = 0; it < niter; it++ ) {
        cur.zero();
        elec.advance( emf, cur );
        ions.advance( emf, cur );
        cur.advance();
        emf.advance( cur );

        // Particles inside the simulation box, positions inside cell, and
        // particles inside their tile after the tile sort
        int const gt[3] = { (int) ntiles.x, (int) ntiles.y, (int) ntiles.z };
        int const td[3] = { (int) tile_dims.x, (int) tile_dims.y, (int) tile_dims.z };
        for( auto * sp : { &elec, &ions } ) {
            size_t bad = 0, bad_tile = 0;
            for( auto const & h : host_particles( sp -> get_particles() ) ) {
                float const xv[3] = { h.x.x, h.x.y, h.x.z };
                int const t[3] = { h.gtile % gt[0], ( h.gtile / gt[0] ) % gt[1], h.gtile / ( gt[0] * gt[1] ) };
                for( int a = 0; a < 3; a++ ) {
                    bad += ( h.cell[a] < 0 || h.cell[a] >= n[a] || xv[a] < -0.5f || xv[a] >= 0.5f || ! std::isfinite( xv[a] ) );
                    int const ix = h.cell[a] - t[a] * td[a];
                    bad_tile += ( ix < 0 || ix >= td[a] );
                }
            }
            CHECK( bad == 0, "%s: %s, %zu invalid particle positions (it %d)", c.name, sp -> name.c_str(), bad, it );
            CHECK( bad_tile == 0, "%s: %s, %zu particles outside their tile (it %d)", c.name, sp -> name.c_str(), bad_tile, it );
        }

        if ( it != 2 && it != niter - 1 && ! ( c.mov_window && it % 6 == 5 ) ) continue;

        // Host charge density (all nodes 0..n)
        global3 rho( gdims );
        for( auto * sp : { &elec, &ions } ) {
            for( auto const & h : host_particles( sp -> get_particles() ) ) {
                double const q = has_q ? h.q : sp -> get_q();
                double w[3]; int c0[3];
                for( int a = 0; a < 3; a++ ) { c0[a] = h.cell[a]; w[a] = h.X(a) - c0[a]; }
                for( int k = 0; k < 2; k++ ) for( int j = 0; j < 2; j++ ) for( int i = 0; i < 2; i++ ) {
                    int m[3] = { c0[0] + i, c0[1] + j, c0[2] + k };
                    for( int a = 0; a < 3; a++ ) if ( periodic[a] ) m[a] %= n[a];
                    rho.at( 0, m ) += q * ( i ? w[0] : 1 - w[0] ) * ( j ? w[1] : 1 - w[1] ) * ( k ? w[2] : 1 - w[2] );
                }
            }
        }
        MPI_Allreduce( MPI_IN_PLACE, rho.v.data(), rho.v.size(), MPI_DOUBLE, MPI_SUM, parallel.get_comm() );

        // Device charge density (inner nodes)
        charge.zero();
        elec.deposit_charge( charge );
        ions.deposit_charge( charge );
        charge.add_from_gc();
        {
            uint3 const ld = charge.get_local_dims();
            uint3 const ts = charge.get_local_tile_start();
            size_t const size = (size_t) ld.x * ld.y * ld.z;
            float * d_buf = gpu::device::malloc<float>( size );
            charge.gather( d_buf );
            std::vector<float> h( size );
            gpu::device::memcpy_tohost( h.data(), d_buf, size );
            gpu::device::free( d_buf );
            global3 drho( gdims );
            for( unsigned k = 0; k < ld.z; k++ ) for( unsigned j = 0; j < ld.y; j++ ) for( unsigned i = 0; i < ld.x; i++ )
                drho.at( 0, ts.x * tile_dims.x + i, ts.y * tile_dims.y + j, ts.z * tile_dims.z + k ) = h[ ( k * ld.y + j ) * ld.x + i ];
            MPI_Allreduce( MPI_IN_PLACE, drho.v.data(), drho.v.size(), MPI_DOUBLE, MPI_SUM, parallel.get_comm() );
            double err = 0, rmax = 1e-30;
            for( int k = 0; k < n[2]; k++ ) for( int j = 0; j < n[1]; j++ ) for( int i = 0; i < n[0]; i++ ) {
                rmax = std::max( rmax, std::abs( rho.at( 0, i, j, k ) ) );
                err = std::max( err, std::abs( drho.at( 0, i, j, k ) - rho.at( 0, i, j, k ) ) );
            }
            // Charge per particle is ~1/2, the net charge density is the
            // difference of 2 O(1) values
            err /= std::abs( elec.get_q() );
            CHECK( err < 1e-5, "%s: charge deposit error %g (it %d, pdims %u,%u,%u)", c.name, err, it, pdims.x, pdims.y, pdims.z );
            max_rho = std::max( max_rho, err );
        }

        // Gauss's law
        global3 E = gather_global( * emf.E, parallel.get_comm() );
        auto Ew = [&]( int comp, int m[3] ) {
            int mm[3] = { m[0], m[1], m[2] };
            for( int a = 0; a < 3; a++ ) if ( periodic[a] ) mm[a] = ( mm[a] + n[a] ) % n[a];
            return E.at( comp, mm );
        };
        double gauss = 0, dmax = 1e-30;
        for( int k = lo_m[2]; k <= hi_m[2]; k++ ) for( int j = lo_m[1]; j <= hi_m[1]; j++ ) for( int i = lo_m[0]; i <= hi_m[0]; i++ ) {
            int m[3] = { i, j, k };
            double div = 0;
            for( int a = 0; a < 3; a++ ) {
                int mm[3] = { i, j, k }; mm[a] -= 1;
                div += ( Ew( a, m ) - Ew( a, mm ) ) / dxv[a];
            }
            dmax = std::max( dmax, std::abs( div ) );
            gauss = std::max( gauss, std::abs( div - image_factor( m ) * rho.at( 0, m ) ) );
        }
        gauss /= dmax;
        CHECK( gauss < 1e-4, "%s: Gauss's law residual %g (it %d, pdims %u,%u,%u tile %u,%u,%u)", c.name, gauss, it,
            pdims.x, pdims.y, pdims.z, tile_dims.x, tile_dims.y, tile_dims.z );
        max_gauss = std::max( max_gauss, gauss );
    }

    // Number of particles
    uint64_t const np1 = elec.global_np( true ) + ions.global_np( true );
    if ( c.mov_window ) {
        // All objects moved the window the same number of times
        unsigned int const nm = host_n_move( niter, dt, dxv[0] );
        CHECK( nm > 0, "%s: no window moves", c.name );
        unsigned int const got[4] = { emf.get_moving_window().n_move(), cur.get_moving_window().n_move(),
            elec.get_moving_window().n_move(), ions.get_moving_window().n_move() };
        CHECK( got[0] == nm && got[1] == nm && got[2] == nm && got[3] == nm,
            "%s: window moves emf %u, current %u, electrons %u, ions %u, expected %u",
            c.name, got[0], got[1], got[2], got[3], nm );
    } else if ( has_open ) {
        CHECK( np1 <= np0, "%s: number of particles increased", c.name );
    } else {
        CHECK( np1 == np0, "%s: number of particles changed (%llu -> %llu)", c.name, (unsigned long long) np0, (unsigned long long) np1 );
    }
}

/**
 * @brief Tests species advance with several boundary conditions, see
 *        test_species_config()
 *
 * @note Uses the default current accumulation (species::deposit::fixed64),
 *       and also float accumulation and fixed point accumulation in small
 *       sets (species::deposit_max_np = 7) for some boundary conditions.
 */
int test_species() {
    test_header( __func__ );
    int nconfig = 0;

    uint3 const gdims = make_uint3( 16, 12, 8 );
    uint3 const tiles[] = { make_uint3( 4, 4, 4 ), make_uint3( 8, 4, 4 ) };

    species_config const configs[] = {
        { "periodic",                         { { 0, 0 }, { 0, 0 }, { 0, 0 } } },
        { "x pec, y pmc, z per",              { { 1, 1 }, { 2, 2 }, { 0, 0 } } },
        { "x pmc/pec, y pec/pmc, z pec/pmc",  { { 2, 1 }, { 1, 2 }, { 1, 2 } } },
        { "x open, y per, z pec",             { { 3, 3 }, { 0, 0 }, { 1, 1 } } },
        { "x per, y pmc/open, z open/pec",    { { 0, 0 }, { 2, 3 }, { 3, 1 } } },
        { "x mov. window, y per, z pec",      { { 3, 3 }, { 0, 0 }, { 1, 1 } }, true },
        // Float accumulation, fixed point accumulation in small sets
        { "periodic, float deposit",          { { 0, 0 }, { 0, 0 }, { 0, 0 } }, false, em3d::species::deposit::fp32 },
        { "x pec, y pmc, z per, fixed64 sets of 7", { { 1, 1 }, { 2, 2 }, { 0, 0 } }, false, em3d::species::deposit::fixed64, 7 },
        { "x mov. window, y per, z pec, sets of 7", { { 3, 3 }, { 0, 0 }, { 1, 1 } }, true, em3d::species::deposit::fixed64, 7 },
    };

    for( auto const & c : configs ) {
        int n = 0;
        double gauss = 0, rho = 0;
        for_all_partitions( [&]( uint3 const dims ) {
            for( auto const & td : tiles ) {
                if ( gdims.x / td.x < dims.x || gdims.y / td.y < dims.y || gdims.z / td.z < dims.z ) continue;
                test_species_config( dims, td, gdims, c, gauss, rho );
                n++;
            }
        });
        if ( mpi::rank() == 0 ) printf( "  %-40s %3d configs, Gauss %.1e, charge %.1e\n", c.name, n, gauss, rho );
        nconfig += n;
    }

    return test_result( __func__, nconfig );
}

/**
 * @brief Tests species advance with an individual particle charge
 *        (species_q, test_lin_profile density) with several boundary
 *        conditions, see test_species_config()
 *
 * @details Electrons and ions get the same (non uniform) profile, so the
 *          initial charge density is zero; Gauss's law, charge conservation
 *          and the charge deposit (with the individual charges) are checked
 *          after each iteration. With a moving window the new particles get
 *          their charge from the profile at their (lab frame) position.
 */
int test_species_q() {
    test_header( __func__ );
    int nconfig = 0;

    uint3 const gdims = make_uint3( 16, 12, 8 );
    uint3 const tiles[] = { make_uint3( 4, 4, 4 ), make_uint3( 8, 4, 4 ) };

    species_config const configs[] = {
        { "periodic",                         { { 0, 0 }, { 0, 0 }, { 0, 0 } } },
        { "x pec, y pmc, z per",              { { 1, 1 }, { 2, 2 }, { 0, 0 } } },
        { "x open, y per, z pec",             { { 3, 3 }, { 0, 0 }, { 1, 1 } } },
        { "x mov. window, y per, z pec",      { { 3, 3 }, { 0, 0 }, { 1, 1 } }, true },
        { "periodic, float deposit",          { { 0, 0 }, { 0, 0 }, { 0, 0 } }, false, em3d::species::deposit::fp32 },
        { "x mov. window, y per, z pec, sets of 7", { { 3, 3 }, { 0, 0 }, { 1, 1 } }, true, em3d::species::deposit::fixed64, 7 },
    };

    for( auto const & c : configs ) {
        int n = 0;
        double gauss = 0, rho = 0;
        for_all_partitions( [&]( uint3 const dims ) {
            for( auto const & td : tiles ) {
                if ( gdims.x / td.x < dims.x || gdims.y / td.y < dims.y || gdims.z / td.z < dims.z ) continue;
                test_species_config< em3d::species_q >( dims, td, gdims, c, gauss, rho );
                n++;
            }
        });
        if ( mpi::rank() == 0 ) printf( "  %-40s %3d configs, Gauss %.1e, charge %.1e\n", c.name, n, gauss, rho );
        nconfig += n;
    }

    return test_result( __func__, nconfig );
}

/**
 * @brief Sorted (bitwise) local particle data: global tile, cell, x, u, and
 *        q / q_ref (1 for part3d particles)
 *
 * @note Particles are sorted so that the comparison does not depend on the
 *       particle order inside each tile
 */
template< class S >
std::vector< std::array<uint32_t, 11> > sorted_particles( S & s ) {
    auto bits = []( float f ) { uint32_t b; std::memcpy( &b, &f, 4 ); return b; };
    std::vector< std::array<uint32_t, 11> > out;
    for( auto const & h : host_particles( s.get_particles() ) ) {
        float const w = std::is_same_v< S, em3d::species_q > ? h.q / s.get_q() : 1.0f;
        out.push_back( { (uint32_t) h.gtile, (uint32_t) h.cell[0], (uint32_t) h.cell[1], (uint32_t) h.cell[2],
            bits( h.x.x ), bits( h.x.y ), bits( h.x.z ), bits( h.u.x ), bits( h.u.y ), bits( h.u.z ), bits( w ) } );
    }
    std::sort( out.begin(), out.end() );
    return out;
}

/**
 * @brief Results of a species / species_q equivalence run, see
 *        test_species_q_equiv()
 */
struct equiv_result {
    global3 E, B, J;
    std::vector< std::array<uint32_t, 11> > elec, ions;
    double energy;
    unsigned long long nmove;
};

/**
 * @brief Runs a 2 species plasma (uniform density) using species type S,
 *        see test_species_q_equiv()
 */
template< class S >
equiv_result run_equiv( uint3 const pdims, uint3 const tile_dims, uint3 const gdims,
    species_config const & c, em3d::species::pusher const push )
{
    using sbc = em3d::species::bc;
    using cbc = em3d::current::bc;
    using ebc = em3d::emf::bc;

    em3d::species::bc_type sb;
    em3d::current::bc_type cb;
    em3d::emf::bc_type eb;
    int periodic[3];
    sbc::type sl[3], su[3];
    cbc::type cl[3], cu[3];
    ebc::type el[3], eu[3];
    for( int a = 0; a < 3; a++ ) {
        periodic[a] = ( c.bnd[a][0] == 0 );
        for( int s = 0; s < 2; s++ ) {
            sbc::type st; cbc::type ct; ebc::type et;
            switch( c.bnd[a][s] ) {
                case 0: st = sbc::periodic;   ct = cbc::periodic; et = ebc::periodic; break;
                case 1: st = sbc::reflecting; ct = cbc::pec;      et = ebc::pec; break;
                case 2: st = sbc::reflecting; ct = cbc::pmc;      et = ebc::pmc; break;
                default: st = sbc::open;      ct = cbc::none;     et = ebc::none; break;
            }
            ( s ? su : sl )[a] = st; ( s ? cu : cl )[a] = ct; ( s ? eu : el )[a] = et;
        }
    }
    sb.x = { sl[0], su[0] }; sb.y = { sl[1], su[1] }; sb.z = { sl[2], su[2] };
    cb.x = { cl[0], cu[0] }; cb.y = { cl[1], cu[1] }; cb.z = { cl[2], cu[2] };
    eb.x = { el[0], eu[0] }; eb.y = { el[1], eu[1] }; eb.z = { el[2], eu[2] };

    mpi::cart3d parallel( pdims, make_int3( periodic[0], periodic[1], periodic[2] ) );
    uint3 const ntiles = make_uint3( gdims.x / tile_dims.x, gdims.y / tile_dims.y, gdims.z / tile_dims.z );
    double const dxv[3] = { 0.5, 0.4, 0.45 };
    float3 const box = make_float3( dxv[0] * gdims.x, dxv[1] * gdims.y, dxv[2] * gdims.z );
    double const dt = 0.9 / std::sqrt( 1/(dxv[0]*dxv[0]) + 1/(dxv[1]*dxv[1]) + 1/(dxv[2]*dxv[2]) );

    em3d::emf emf( ntiles, tile_dims, box, dt, parallel, c.mov_window );
    emf.set_bc( eb );
    em3d::current cur( ntiles, tile_dims, box, dt, parallel, c.mov_window );
    cur.set_bc( cb );

    // Electrons drift with respect to the ions, so that fields grow
    S elec( "electrons", -1.0, make_uint3( 1, 1, 1 ) );
    elec.set_bc( sb );
    elec.push_type = push;
    elec.deposit_type = c.deposit;
    if ( c.deposit_max_np > 0 ) elec.deposit_max_np = c.deposit_max_np;
    initialize_udist( elec, em3d::udist::thermal( make_float3( 0.05, 0.05, 0.05 ), make_float3( -0.1, 0.05, 0.05 ) ),
        box, ntiles, tile_dims, dt, 0, parallel, c.mov_window );

    S ions( "ions", 4.0, make_uint3( 1, 1, 1 ) );
    ions.set_bc( sb );
    ions.push_type = push;
    ions.deposit_type = c.deposit;
    if ( c.deposit_max_np > 0 ) ions.deposit_max_np = c.deposit_max_np;
    initialize_udist( ions, em3d::udist::thermal( make_float3( 0.1, 0.1, 0.1 ) ),
        box, ntiles, tile_dims, dt, 1, parallel, c.mov_window );

    double energy = 0;
    int const niter = c.mov_window ? 24 : 10;
    for( int it = 0; it < niter; it++ ) {
        cur.zero();
        elec.advance( emf, cur );
        ions.advance( emf, cur );
        cur.advance();
        emf.advance( cur );
        energy += elec.get_energy() + ions.get_energy();
    }

    return equiv_result{
        gather_global( * emf.E, parallel.get_comm() ),
        gather_global( * emf.B, parallel.get_comm() ),
        gather_global( * cur.J, parallel.get_comm() ),
        sorted_particles( elec ), sorted_particles( ions ),
        energy, elec.get_nmove() + ions.get_nmove() };
}

/**
 * @brief Tests that species_q with a uniform density (all individual charges
 *        equal to the reference charge) reproduces species
 *
 * @details Runs the same plasma with species and species_q (same injection,
 *          same velocity distribution seeds) for several iterations, with
 *          the fixed64 current accumulation (independent of the order of the
 *          atomic operations). The fields, current and particle data (sorted
 *          inside each rank) must be bitwise identical, all individual
 *          charges must be equal to the reference charge, and the energy
 *          must agree to round off (the double precision energy sums are
 *          order dependent).
 *
 * @note The run is only bitwise reproducible if the push / move / deposit
 *       kernel uses a single block per tile: with several blocks per tile
 *       (less than opt_fused_min_blocks = 2048 local tiles, see species.cu)
 *       the block currents are added to the global grid with float atomics,
 *       in a non deterministic order. The grid therefore uses 8192 small
 *       (4^3) tiles, i.e. at least 2048 local tiles for up to 4 ranks, and
 *       the test checks first that 2 species runs are bitwise identical.
 *       Accumulation in small sets (deposit_max_np) is not tested: the
 *       particle order inside each tile after the tile sort is not
 *       deterministic, so the particles in each set, and the round off of
 *       the float sum of the set currents, change between runs.
 */
int test_species_q_equiv() {
    test_header( __func__ );
    int nconfig = 0;

    // 8192 tiles, see note above (pec / pmc walls require tiles of at least
    // 4 cells)
    uint3 const gdims = make_uint3( 128, 64, 64 );
    uint3 const tile_dims = make_uint3( 4, 4, 4 );

    species_config const configs[] = {
        { "periodic",                         { { 0, 0 }, { 0, 0 }, { 0, 0 } } },
        { "x pec, y pmc, z per",              { { 1, 1 }, { 2, 2 }, { 0, 0 } } },
        { "x open, y per, z pec",             { { 3, 3 }, { 0, 0 }, { 1, 1 } } },
        { "x mov. window, y per, z pec",      { { 3, 3 }, { 0, 0 }, { 1, 1 } }, true },
    };
    em3d::species::pusher const pushers[] = { em3d::species::pusher::boris, em3d::species::pusher::euler };

    double max_eerr = 0;
    for( auto const & c : configs ) {
        for( auto const push : pushers ) {
            for_all_partitions( [&]( uint3 const dims ) {
                if ( gdims.x / tile_dims.x < dims.x || gdims.y / tile_dims.y < dims.y || gdims.z / tile_dims.z < dims.z ) return;
                auto const r0 = run_equiv< em3d::species   >( dims, tile_dims, gdims, c, push );
                auto const rb = run_equiv< em3d::species   >( dims, tile_dims, gdims, c, push );
                auto const r1 = run_equiv< em3d::species_q >( dims, tile_dims, gdims, c, push );

                // Test design check: the run must be reproducible
                bool const repro = ( r0.E.v == rb.E.v ) && ( r0.B.v == rb.B.v ) && ( r0.J.v == rb.J.v ) &&
                                   ( r0.elec == rb.elec ) && ( r0.ions == rb.ions );
                CHECK( repro, "%s: species runs are not reproducible, equivalence test is invalid (pdims %u,%u,%u)",
                    c.name, dims.x, dims.y, dims.z );

                CHECK( r0.E.v == r1.E.v, "%s: E differs (pdims %u,%u,%u)", c.name, dims.x, dims.y, dims.z );
                CHECK( r0.B.v == r1.B.v, "%s: B differs (pdims %u,%u,%u)", c.name, dims.x, dims.y, dims.z );
                CHECK( r0.J.v == r1.J.v, "%s: J differs (pdims %u,%u,%u)", c.name, dims.x, dims.y, dims.z );
                CHECK( r0.elec == r1.elec, "%s: electron data differs (pdims %u,%u,%u)", c.name, dims.x, dims.y, dims.z );
                CHECK( r0.ions == r1.ions, "%s: ion data differs (pdims %u,%u,%u)", c.name, dims.x, dims.y, dims.z );
                CHECK( r0.nmove == r1.nmove, "%s: number of particles moved differs", c.name );

                // Fields must not be trivially zero
                double emax = 0;
                for( auto const v : r0.E.v ) emax = std::max( emax, std::abs( v ) );
                CHECK( emax > 0, "%s: zero E field", c.name );

                double const eerr = std::abs( r1.energy / r0.energy - 1 );
                CHECK( eerr < 1e-12, "%s: energy relative difference %g", c.name, eerr );
                max_eerr = std::max( max_eerr, eerr );
                nconfig++;
            });
        }
    }
    if ( mpi::rank() == 0 ) printf( "  max. energy relative difference %.1e\n", max_eerr );

    return test_result( __func__, nconfig );
}

/**
 * @brief Test profile for species_q injection: a linear ramp along x times a
 *        linear function of y
 *
 * @details f = s( x ) ( 0.5 + 0.5 y / Ly ), s = 0 for x < x0, ( x - x0 ) /
 *          ( x1 - x0 ) for x in [x0, x1), 1 for x >= x1; f is in [0,1] for
 *          y in [0, Ly].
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
 *          - the charge deposit, which must be n0 f( x ) on nodes inside
 *            the region where f is linear (linear interpolation of a linear
 *            function on a symmetric particle lattice is exact);
 *          - the time centered energy of a push with E = B = 0, which must
 *            be the sum of the particle energies weighted by q / q_ref;
 *          - with a moving window (particles at rest, zero fields), the
 *            charge and number of the particles after several window moves,
 *            using the lab frame position for the profile.
 */
int test_species_q_inject() {
    test_header( __func__ );
    int nconfig = 0;

    uint3 const tile_dims = make_uint3( 4, 4, 4 );
    uint3 const ntiles    = make_uint3( 6, 3, 2 );
    uint3 const gdims     = ntiles * tile_dims;
    double const dxv[3]   = { 0.5, 0.4, 0.45 };
    float3 const box      = make_float3( dxv[0] * gdims.x, dxv[1] * gdims.y, dxv[2] * gdims.z );
    // Cell size as used by the species / profile (float)
    float const dxf[3]    = { box.x / gdims.x, box.y / gdims.y, box.z / gdims.z };
    double const dt       = 0.1;
    uint3 const ppc       = make_uint3( 2, 2, 1 );
    float const n0        = 1.3f;

    // Ramp from x0 to x1, threshold 0.05; the window moves 3.5 units, so
    // there are candidate particles below the threshold in both cases, and
    // the ramp extends beyond the box (12 units) so that the particles
    // injected by the window moves get position dependent charges
    test_ramp_profile const prof{ 5.27f, 18.1f, box.y };
    float const thr = 0.05f;

    double max_qerr = 0, max_rerr = 0, max_eerr = 0;

    for( int mw = 0; mw < 2; mw++ ) {
        bool const mov_window = ( mw == 1 );

        for_all_partitions( [&]( uint3 const dims ) {
            if ( ntiles.x < dims.x || ntiles.y < dims.y || ntiles.z < dims.z ) return;
            mpi::cart3d parallel( dims, make_int3( ! mov_window, 1, 1 ) );

            em3d::species_q s( "electrons", -1.0, ppc );
            s.set_density( em3d::density::custom( n0, prof, thr ) );
            s.initialize( box, ntiles, tile_dims, dt, 0, parallel, mov_window );
            float const q_ref = s.get_q();
            CHECK( q_ref == -n0 / ( ppc.x * ppc.y * ppc.z ), "invalid reference charge %g", q_ref );

            em3d::emf emf( ntiles, tile_dims, box, dt, parallel, mov_window );
            em3d::current cur( ntiles, tile_dims, box, dt, parallel, mov_window );

            // Moving window: particles at rest, zero fields, move the window
            int const niter = mov_window ? 36 : 0;
            for( int it = 0; it < niter; it++ ) {
                cur.zero();
                s.advance( emf, cur );
                cur.advance();
                emf.advance( cur );
            }
            // Window motion as used by the species (float)
            float const motion = s.get_moving_window().motion();
            if ( mov_window ) CHECK( s.get_moving_window().n_move() > 2, "too few window moves" );

            // Host model of the profile at a particle position (same
            // expressions and types as density::detail::custom_mask)
            auto host_f = [&]( int const cell[3], float const pos[3] ) {
                float const x[3] = {
                    (float) std::fma( cell[0] + ( pos[0] + 0.5 ), (double) dxf[0], (double) motion ),
                    (float) std::fma( cell[1] + ( pos[1] + 0.5 ), (double) dxf[1], 0.0 ),
                    (float) std::fma( cell[2] + ( pos[2] + 0.5 ), (double) dxf[2], 0.0 ) };
                return prof( make_float3( x[0], x[1], x[2] ) );
            };

            // Host model: number of candidate particles inside the window
            // with f >= threshold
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
            MPI_Allreduce( MPI_IN_PLACE, &np, 1, MPI_UINT64_T, MPI_SUM, parallel.get_comm() );
            CHECK( np == host_np, "number of particles %llu, expected %llu (mov. window %d)",
                (unsigned long long) np, (unsigned long long) host_np, mw );
            CHECK( host_np > 0 && host_np < (uint64_t) gdims.x * gdims.y * gdims.z * ppc.x * ppc.y * ppc.z,
                "test profile must inject some, but not all, candidate particles" );

            // Individual charges
            double qerr = 0;
            size_t below = 0;
            for( auto const & h : hp ) {
                int const cell[3] = { h.cell[0], h.cell[1], h.cell[2] };
                float const pos[3] = { h.x.x, h.x.y, h.x.z };
                double const f = host_f( cell, pos );
                qerr = std::max( qerr, std::abs( h.q / q_ref - f ) );
                below += ( h.q / q_ref < thr );
            }
            MPI_Allreduce( MPI_IN_PLACE, &qerr, 1, MPI_DOUBLE, MPI_MAX, parallel.get_comm() );
            CHECK( qerr < 1e-6, "individual charge error %g (mov. window %d)", qerr, mw );
            CHECK( below == 0, "%zu particles below the threshold", below );
            max_qerr = std::max( max_qerr, qerr );

            // Charge deposit vs. n0 f on nodes where f is linear: the 2 x 2 x 2
            // cells around the node must be inside the ramp along x, with all
            // particles above the threshold, and inside the box along y
            {
                bounds_3d<unsigned int> const gc( bounds<unsigned int>( 0, 1 ), bounds<unsigned int>( 0, 1 ), bounds<unsigned int>( 0, 1 ) );
                grid::tiled3d<float> charge( ntiles, tile_dims, gc, parallel );
                charge.zero();
                s.deposit_charge( charge );
                charge.add_from_gc();
                uint3 const ld = charge.get_local_dims();
                uint3 const ts = charge.get_local_tile_start();
                size_t const size = (size_t) ld.x * ld.y * ld.z;
                float * d_buf = gpu::device::malloc<float>( size );
                charge.gather( d_buf );
                std::vector<float> h( size );
                gpu::device::memcpy_tohost( h.data(), d_buf, size );
                gpu::device::free( d_buf );

                double rerr = 0;
                int nchecked = 0;
                for( unsigned k = 0; k < ld.z; k++ ) for( unsigned j = 0; j < ld.y; j++ ) for( unsigned i = 0; i < ld.x; i++ ) {
                    int const m[3] = { (int)( ts.x * tile_dims.x + i ), (int)( ts.y * tile_dims.y + j ), (int)( ts.z * tile_dims.z + k ) };
                    if ( m[0] < 1 || m[0] > (int) gdims.x - 1 ) continue;
                    if ( m[1] < 1 || m[1] > (int) gdims.y - 1 ) continue;
                    double const X = m[0] * dxv[0] + motion, Y = m[1] * dxv[1];
                    double const slo = ( X - dxv[0] - prof.x0 ) / ( prof.x1 - prof.x0 );
                    double const shi = ( X + dxv[0] - prof.x0 ) / ( prof.x1 - prof.x0 );
                    if ( 0.5 * slo < thr + 0.01 || shi >= 1 ) continue;
                    double const f = ( ( X - prof.x0 ) / ( prof.x1 - prof.x0 ) ) * ( 0.5 + 0.5 * Y / prof.Ly );
                    rerr = std::max( rerr, std::abs( h[ ( k * ld.y + j ) * ld.x + i ] - ( - n0 * f ) ) / n0 );
                    nchecked++;
                }
                MPI_Allreduce( MPI_IN_PLACE, &nchecked, 1, MPI_INT, MPI_SUM, parallel.get_comm() );
                MPI_Allreduce( MPI_IN_PLACE, &rerr, 1, MPI_DOUBLE, MPI_MAX, parallel.get_comm() );
                CHECK( nchecked > 0, "no nodes checked for the charge deposit" );
                CHECK( rerr < 1e-5, "charge deposit error %g (mov. window %d)", rerr, mw );
                max_rerr = std::max( max_rerr, rerr );
            }

            // Energy of a push with E = B = 0, weighted by q / q_ref
            if ( ! mov_window ) {
                set_u( s.get_particles(), []( host_part const & h ) {
                    return make_float3( 0.3f + 0.05f * ( h.cell[0] % 4 ), -0.2f * ( h.cell[1] % 3 ), 0.4f );
                } );
                auto hp0 = host_particles( s.get_particles() );
                cur.zero();
                s.push_move( * emf.E, * emf.B, * cur.J );

                double const alpha = 0.5 * dt / s.m_q;
                double const zero[3] = { 0, 0, 0 };
                double energy = 0;
                for( auto const & h : hp0 ) {
                    double u[3] = { h.u.x, h.u.y, h.u.z };
                    double e = 0;
                    host_push( false, alpha, zero, zero, u, e );
                    energy += ( h.q / q_ref ) * e;
                }
                double ene[2] = { s.get_energy(), energy };
                MPI_Allreduce( MPI_IN_PLACE, ene, 2, MPI_DOUBLE, MPI_SUM, parallel.get_comm() );
                double const norm = (double) q_ref * s.m_q * dxf[0] * dxf[1] * dxf[2];
                double const eerr = std::abs( ene[0] / ( norm * ene[1] ) - 1 );
                CHECK( eerr < 1e-5, "energy relative error %g", eerr );
                max_eerr = std::max( max_eerr, eerr );
            }

            nconfig++;
        });
    }

    if ( mpi::rank() == 0 ) printf( "  max. charge error %.1e, max. charge deposit error %.1e, max. energy error %.1e\n",
        max_qerr, max_rerr, max_eerr );

    return test_result( __func__, nconfig );
}

/**
 * @brief Tests the trajectory segment counter
 * 
 * @details Particles on a regular lattice (2 x 2 x 1 per cell, positions
 *          ±0.25) moving 0.3 cells along x and -0.3 cells along y: half of
 *          the particles cross a cell face along x, half along y (a quarter
 *          both), so after 1 iteration there are exactly 2 segments per
 *          particle push. Checked with the move / deposit kernel
 *          ( advance( current ) ) and with the fused push / move / deposit
 *          kernel with zero fields ( advance( emf, current ) ).
 */
int test_seg_count() {
    test_header( __func__ );
    int nconfig = 0;

    uint3 const tile_dims = make_uint3( 4, 4, 4 );
    uint3 const ntiles    = make_uint3( 2, 2, 2 );
    float3 const box      = make_float3( 4, 4, 4 );   // dx = 0.5
    double const dt       = 0.25;

    // v = ( 0.6, -0.6, 0 ), i.e. 0.3 cells / iteration along x and y
    double const v = 0.6;
    float const u = v / std::sqrt( 1 - 2 * v * v );

    {
        for_all_partitions( [&]( uint3 const dims ) {
            if ( ntiles.x < dims.x || ntiles.y < dims.y || ntiles.z < dims.z ) return;
            mpi::cart3d parallel( dims, make_int3( 1, 1, 1 ) );

            // 0 - move / deposit only ( advance( current ) ), 1 - fused push /
            // move / deposit with zero fields ( advance( emf, current ) )
            for( int fused = 0; fused < 2; fused++ ) {
                em3d::current cur( ntiles, tile_dims, box, dt, parallel );
                em3d::species s( "electrons", -1.0, make_uint3( 2, 2, 1 ) );
                s.set_udist( em3d::udist::cold( make_float3( u, -u, 0 ) ) );
                s.count_seg = true;
                s.initialize( box, ntiles, tile_dims, dt, 0, parallel, false );

                cur.zero();
                if ( fused ) {
                    em3d::emf emf( ntiles, tile_dims, box, dt, parallel );
                    emf.E -> zero();
                    emf.B -> zero();
                    s.advance( emf, cur );
                } else {
                    s.advance( cur );
                }

                uint64_t cnt[2] = { s.get_nmove(), s.get_nseg() };
                MPI_Allreduce( MPI_IN_PLACE, cnt, 2, MPI_UINT64_T, MPI_SUM, parallel.get_comm() );
                uint64_t const np = s.global_np( true );
                CHECK( cnt[0] == np, "%llu particles moved, expected %llu (fused %d)",
                    (unsigned long long) cnt[0], (unsigned long long) np, fused );
                CHECK( cnt[1] == 2 * np, "%llu segments, expected %llu (fused %d)",
                    (unsigned long long) cnt[1], (unsigned long long) 2 * np, fused );
                nconfig++;
            }
        });
    }

    return test_result( __func__, nconfig );
}

/**
 * @brief Tests reflecting particle boundaries
 * 
 * @details Free streaming (no fields) particles in a box with reflecting
 *          walls on all faces, with and without current deposition
 *          (`advance( current )` / `advance()`). Each particle has a unique
 *          set of |u| components, and after every iteration the position
 *          and velocity of every particle are compared with the host
 *          solution (the unfolded trajectory X0 + v t folded into [0, L],
 *          with the velocity sign flipped on every reflection).
 */
int test_reflect() {
    test_header( __func__ );
    int nconfig = 0;

    uint3 const tile_dims = make_uint3( 4, 4, 4 );
    uint3 const ntiles    = make_uint3( 2, 3, 2 );
    uint3 const gdims     = ntiles * tile_dims;
    double const dxv[3]   = { 0.5, 0.4, 0.45 };
    float3 const box      = make_float3( dxv[0] * gdims.x, dxv[1] * gdims.y, dxv[2] * gdims.z );
    double const dt       = 0.9 / std::sqrt( 1/(dxv[0]*dxv[0]) + 1/(dxv[1]*dxv[1]) + 1/(dxv[2]*dxv[2]) );
    int const n[3] = { (int) gdims.x, (int) gdims.y, (int) gdims.z };
    int const niter = 40;

    double max_xerr = 0;
    for_all_partitions( [&]( uint3 const dims ) {
        if ( ntiles.x < dims.x || ntiles.y < dims.y || ntiles.z < dims.z ) return;
        for( int deposit = 0; deposit < 2; deposit++ ) {
            mpi::cart3d parallel( dims, make_int3( 0, 0, 0 ) );

            em3d::current cur( ntiles, tile_dims, box, dt, parallel );
            cur.set_bc( em3d::current::bc_type( em3d::current::bc::pec ) );

            em3d::species s( "electrons", -1.0, make_uint3( 1, 1, 1 ) );
            s.set_bc( em3d::species::bc_type( em3d::species::bc::reflecting ) );
            s.initialize( box, ntiles, tile_dims, dt, 0, parallel, false );

            // Unique |u| components, random signs
            set_u( s.get_particles(), [&]( host_part const & h ) {
                uint64_t const k = hash64( ( (uint64_t) h.cell[2] * 1000 + h.cell[1] ) * 1000 + h.cell[0] );
                float u[3];
                for( int a = 0; a < 3; a++ ) {
                    uint64_t const r = hash64( k + a );
                    u[a] = ( 0.05 + 1.5 * ( r >> 40 ) * 0x1p-24 ) * ( ( r & 1 ) ? 1 : -1 );
                }
                return make_float3( u[0], u[1], u[2] );
            } );

            // Initial positions, indexed by |u|
            std::map< std::array<float,3>, std::array<double,6> > init;
            {
                auto hp = host_particles( s.get_particles() );
                std::vector<double> loc;
                for( auto const & h : hp ) {
                    loc.insert( loc.end(), { h.X(0), h.X(1), h.X(2), h.u.x, h.u.y, h.u.z } );
                }
                // All ranks need all particles
                int cnt = loc.size(), size = parallel.get_size();
                std::vector<int> cnts( size ), displ( size, 0 );
                MPI_Allgather( &cnt, 1, MPI_INT, cnts.data(), 1, MPI_INT, parallel.get_comm() );
                for( int r = 1; r < size; r++ ) displ[r] = displ[r-1] + cnts[r-1];
                std::vector<double> all( displ[size-1] + cnts[size-1] );
                MPI_Allgatherv( loc.data(), cnt, MPI_DOUBLE, all.data(), cnts.data(), displ.data(), MPI_DOUBLE, parallel.get_comm() );
                for( size_t i = 0; i < all.size(); i += 6 ) {
                    std::array<float,3> key = { std::abs( (float) all[i+3] ), std::abs( (float) all[i+4] ), std::abs( (float) all[i+5] ) };
                    CHECK( init.count( key ) == 0, "non unique particle velocities" );
                    init[ key ] = { all[i], all[i+1], all[i+2], all[i+3], all[i+4], all[i+5] };
                }
            }
            uint64_t const np0 = s.global_np( true );

            double xerr = 0;
            size_t bad_u = 0, missing = 0;
            for( int it = 1; it <= niter; it++ ) {
                if ( deposit ) {
                    cur.zero();
                    s.advance( cur );
                } else {
                    s.advance();
                }
                for( auto const & h : host_particles( s.get_particles() ) ) {
                    float const uv[3] = { h.u.x, h.u.y, h.u.z };
                    std::array<float,3> const key = { std::abs( uv[0] ), std::abs( uv[1] ), std::abs( uv[2] ) };
                    auto f = init.find( key );
                    if ( f == init.end() ) { missing++; continue; }
                    auto const & p0 = f -> second;
                    double const u0[3] = { p0[3], p0[4], p0[5] };
                    double const rg = 1 / std::sqrt( 1 + u0[0]*u0[0] + u0[1]*u0[1] + u0[2]*u0[2] );
                    for( int a = 0; a < 3; a++ ) {
                        double const L = n[a];
                        double const p = p0[a] + it * ( dt / dxv[a] ) * u0[a] * rg;
                        double const m = p - 2 * L * std::floor( p / ( 2 * L ) );
                        double const X = ( m <= L ) ? m : 2 * L - m;
                        double const sgn = ( m <= L ) ? 1 : -1;
                        // Skip particles too close to a wall
                        if ( std::abs( X ) < 1e-3 || std::abs( X - L ) < 1e-3 ) continue;
                        xerr = std::max( xerr, std::abs( h.X(a) - X ) );
                        bad_u += ( uv[a] != (float)( sgn * u0[a] ) );
                    }
                }
            }
            MPI_Allreduce( MPI_IN_PLACE, &xerr, 1, MPI_DOUBLE, MPI_MAX, parallel.get_comm() );
            CHECK( xerr < 1e-3, "position error %g (deposit %d, pdims %u,%u,%u)", xerr, deposit, dims.x, dims.y, dims.z );
            CHECK( bad_u == 0, "%zu wrong velocity signs (deposit %d, pdims %u,%u,%u)", bad_u, deposit, dims.x, dims.y, dims.z );
            CHECK( missing == 0, "%zu particles not found (deposit %d, pdims %u,%u,%u)", missing, deposit, dims.x, dims.y, dims.z );
            CHECK( s.global_np( true ) == np0, "number of particles changed (deposit %d)", deposit );
            max_xerr = std::max( max_xerr, xerr );
            nconfig++;
        }
    });
    if ( mpi::rank() == 0 ) printf( "  max position error %.1e cells\n", max_xerr );

    return test_result( __func__, nconfig );
}

/**
 * @brief Cold plasma (Langmuir) oscillation along each direction
 * 
 * @details Electrons with a sinusoidal velocity perturbation along `axis`,
 *          heavy ions. The kinetic energy oscillates as cos²(ωp t), and the
 *          plasma frequency (ωp = 1) is measured from the time between the
 *          first 2 minima. Cells are anisotropic, so that mixing up cell
 *          sizes changes the result.
 */
int test_plasma_osc() {
    test_header( __func__ );
    int nconfig = 0;

    double max_err = 0;
    for( int axis = 0; axis < 3; axis++ ) {
        int count = 0;
        for_all_partitions( [&]( uint3 const dims ) {
            if ( count >= 2 ) return;
            uint3 const tile_dims = make_uint3( 4, 4, 4 );
            uint3 gdims = make_uint3( 8, 8, 8 );
            if ( axis == 0 ) gdims.x = 32;
            if ( axis == 1 ) gdims.y = 32;
            if ( axis == 2 ) gdims.z = 32;
            uint3 const ntiles = make_uint3( gdims.x / tile_dims.x, gdims.y / tile_dims.y, gdims.z / tile_dims.z );
            if ( ntiles.x < dims.x || ntiles.y < dims.y || ntiles.z < dims.z ) return;
            count++;

            mpi::cart3d parallel( dims, make_int3( 1, 1, 1 ) );
            double const dxv[3] = { 0.3, 0.25, 0.2 };
            float3 const box = make_float3( dxv[0] * gdims.x, dxv[1] * gdims.y, dxv[2] * gdims.z );
            double const dt = 0.05;
            int const n[3] = { (int) gdims.x, (int) gdims.y, (int) gdims.z };

            em3d::emf emf( ntiles, tile_dims, box, dt, parallel );
            em3d::current cur( ntiles, tile_dims, box, dt, parallel );

            em3d::species elec( "electrons", -1.0, make_uint3( 1, 1, 2 ) );
            elec.initialize( box, ntiles, tile_dims, dt, 0, parallel, false );
            em3d::species ions( "ions", 1000.0, make_uint3( 1, 1, 2 ) );
            ions.initialize( box, ntiles, tile_dims, dt, 1, parallel, false );

            float const A = 1e-3;
            set_u( elec.get_particles(), [&]( host_part const & h ) {
                float const v = A * std::sin( 2 * M_PI * h.X( axis ) / n[axis] );
                return make_float3( axis == 0 ? v : 0, axis == 1 ? v : 0, axis == 2 ? v : 0 );
            } );

            int const niter = 110;
            std::vector<double> ke( niter );
            for( int it = 0; it < niter; it++ ) {
                cur.zero();
                elec.advance( emf, cur );
                ions.advance( emf, cur );
                cur.advance();
                emf.advance( cur );
                double e = elec.get_energy();
                MPI_Allreduce( MPI_IN_PLACE, &e, 1, MPI_DOUBLE, MPI_SUM, parallel.get_comm() );
                ke[it] = e;
            }

            // Kinetic energy minima
            std::vector<double> tmin;
            for( int it = 1; it < niter - 1 && tmin.size() < 2; it++ ) {
                if ( ke[it] < ke[it-1] && ke[it] <= ke[it+1] ) {
                    double const d = ke[it-1] - 2 * ke[it] + ke[it+1];
                    double const s = ( d > 0 ) ? 0.5 * ( ke[it-1] - ke[it+1] ) / d : 0;
                    tmin.push_back( ( it + s ) * dt );
                }
            }
            double err = 1;
            if ( tmin.size() == 2 ) {
                double const w = M_PI / ( tmin[1] - tmin[0] );
                err = std::abs( w - 1 );
                if ( mpi::rank() == 0 && count == 1 ) printf( "  axis %d: wp = %.4f (minima at t = %.3f, %.3f)\n", axis, w, tmin[0], tmin[1] );
            }
            CHECK( err < 0.02, "axis %d: plasma frequency error %g (pdims %u,%u,%u)", axis, err, dims.x, dims.y, dims.z );
            max_err = std::max( max_err, err );
            nconfig++;
        });
    }

    return test_result( __func__, nconfig );
}

/**
 * @brief Tests the energy diagnostic (simulation::advance( true ),
 *        simulation::get_energy())
 *
 * @details Cold plasma (Langmuir) oscillation along x, as in
 *          test_plasma_osc(), advanced with the energy diagnostic on every
 *          iteration. The field energy is computed before the particle
 *          advance, at the same time as the time centered particle energy,
 *          so the total energy is conserved to second order in ω_p Δt; the
 *          variation of the total energy must be much smaller than if the
 *          field energy is taken after the field advance (1 time step after
 *          the particle energy). Also checks that the energy data is only
 *          available after advance( true ).
 */
int test_energy() {
    test_header( __func__ );
    int nconfig = 0;

    int count = 0;
    for_all_partitions( [&]( uint3 const dims ) {
        if ( count >= 2 ) return;
        uint3 const tile_dims = make_uint3( 4, 4, 4 );
        uint3 const gdims = make_uint3( 32, 8, 8 );
        uint3 const ntiles = make_uint3( gdims.x / tile_dims.x, gdims.y / tile_dims.y, gdims.z / tile_dims.z );
        if ( ntiles.x < dims.x || ntiles.y < dims.y || ntiles.z < dims.z ) return;
        count++;

        double const dxv[3] = { 0.3, 0.25, 0.2 };
        float3 const box = make_float3( dxv[0] * gdims.x, dxv[1] * gdims.y, dxv[2] * gdims.z );
        double const dt = 0.05;

        em3d::simulation sim( ntiles, tile_dims, box, dt, dims );

        em3d::species elec( "electrons", -1.0, make_uint3( 1, 1, 2 ) );
        sim.add_species( elec );
        em3d::species ions( "ions", 1000.0, make_uint3( 1, 1, 2 ) );
        sim.add_species( ions );
        sim.init();

        float const A = 1e-2;
        set_u( elec.get_particles(), [&]( host_part const & h ) {
            return make_float3( A * std::sin( 2 * M_PI * h.X( 0 ) / gdims.x ), 0, 0 );
        } );

        CHECK( ! sim.has_energy(), "energy data available before the first iteration" );

        // About 1 plasma period (energy exchanged twice between the
        // particles and the field)
        int const niter = 130;
        std::vector<double> tot( niter ), lag( niter );
        bool iter_ok = true;
        for( int it = 0; it < niter; it++ ) {
            sim.advance( true );
            iter_ok = iter_ok && ( sim.get_energy_iter() == it );

            std::vector<double> pe; double3 eE, eB;
            sim.get_energy( pe, eE, eB );
            double const kin = pe[0] + pe[1];
            tot[it] = kin + eE.x + eE.y + eE.z + eB.x + eB.y + eB.z;

            // Field energy after the field advance (1 time step later)
            double3 fE, fB;
            sim.emf.get_energy( fE, fB );
            double f[6] = { fE.x, fE.y, fE.z, fB.x, fB.y, fB.z };
            MPI_Allreduce( MPI_IN_PLACE, f, 6, MPI_DOUBLE, MPI_SUM, sim.parallel.get_comm() );
            lag[it] = kin + f[0] + f[1] + f[2] + f[3] + f[4] + f[5];
        }
        CHECK( iter_ok, "wrong energy data iteration" );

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
        if ( mpi::root() ) printf( "  pdims %u,%u,%u: total energy variation %.2e (field energy 1 step later: %.2e)\n",
                                   dims.x, dims.y, dims.z, var, var_lag );

        // Leapfrog: second order variation, ~ ( ω_p Δt )^2 = 2.5e-3 (1e-3
        // measured); with the lagged field energy, first order, ~ ω_p Δt
        CHECK( var < 3e-3, "total energy variation %g (pdims %u,%u,%u)", var, dims.x, dims.y, dims.z );
        CHECK( var_lag > 10 * var, "energy variation %g not much smaller than with the lagged field energy %g", var, var_lag );
        nconfig++;
    });

    return test_result( __func__, nconfig );
}

/**
 * @brief Tests the EM field moving window
 * 
 * @details A gaussian laser pulse is launched in a moving window box and in a
 *          static box extending past the final position of the window. Both
 *          use open (none) x boundaries, and the pulse never reaches the x
 *          edges. At several times, the window field at cell i must match
 *          the static box field at cell i + n_move (all components, interior
 *          cells, except for a margin near the window x edges, see below).
 *          Away from the margins the fields are bit-identical (on the
 *          emulator), the tolerance allows for small differences from the
 *          static box upper x edge. The number of window moves is checked
 *          against the host value.
 */
int test_mov_window_emf() {
    test_header( __func__ );
    int nconfig = 0;

    using bc = em3d::emf::bc;
    uint3  const tile_dims = make_uint3( 4, 4, 4 );
    uint3  const gdims     = make_uint3( 32, 12, 12 );
    int    const nmove_max = 24;
    uint3  const sdims     = make_uint3( gdims.x + nmove_max, gdims.y, gdims.z );
    float3 const dx        = make_float3( 0.25, 0.5, 0.5 );
    double const dt        = 0.9 * em3d::emf::courant( dx );
    // Number of iterations, n_move <= nmove_max
    int    const niter     = nmove_max * dx.x / dt;
    // The window lower x edge drops a low amplitude (~1e-2) trailing field,
    // the error from this propagates into the window at (1 - dt/dx) cells
    // per iteration with decreasing amplitude
    int    const margin_lo = 6;
    int    const margin_hi = 2;

    em3d::emf::bc_type eb;
    eb.x.lower = bc::none;     eb.x.upper = bc::none;
    eb.y.lower = bc::pec;      eb.y.upper = bc::pec;
    eb.z.lower = bc::periodic; eb.z.upper = bc::periodic;

    em3d::laser::gaussian laser;
    laser.start  = 6.0;
    laser.fwhm   = 1.5;
    laser.a0     = 1.0;
    laser.omega0 = 4.0;
    laser.W0     = 1.0;
    laser.focus  = 7.0;
    laser.axis   = make_float2( 3.0, 3.0 );
    laser.polarization = 0.3;

    double max_err = 0;
    for_all_partitions( [&]( uint3 const dims ) {
        if ( gdims.x / tile_dims.x < dims.x || gdims.y / tile_dims.y < dims.y || gdims.z / tile_dims.z < dims.z ) return;

        mpi::cart3d parallel( dims, make_int3( 0, 0, 1 ) );

        // Moving window
        uint3  const wtiles = gdims / tile_dims;
        float3 const wbox   = make_float3( dx.x * gdims.x, dx.y * gdims.y, dx.z * gdims.z );
        em3d::emf win( wtiles, tile_dims, wbox, dt, parallel, true );
        win.set_bc( eb );
        laser.add( win );

        // Static box
        uint3  const stiles = sdims / tile_dims;
        float3 const sbox   = make_float3( dx.x * sdims.x, dx.y * sdims.y, dx.z * sdims.z );
        em3d::emf sta( stiles, tile_dims, sbox, dt, parallel );
        sta.set_bc( eb );
        laser.add( sta );

        double err = 0;
        int ncheck = 0;
        for( int it = 1; it <= niter; it++ ) {
            win.advance();
            sta.advance();
            if ( it != niter / 3 && it != ( 2 * niter ) / 3 && it != niter ) continue;

            int const nm = win.get_moving_window().n_move();
            for( int q = 0; q < 2; q++ ) {
                global3 W = gather_global( q ? * win.B : * win.E, parallel.get_comm() );
                global3 S = gather_global( q ? * sta.B : * sta.E, parallel.get_comm() );
                double fmax = 1e-30, e = 0;
                for( int k = 0; k < (int) gdims.z; k++ ) for( int j = 0; j < (int) gdims.y; j++ )
                for( int i = margin_lo; i < (int) gdims.x - margin_hi; i++ ) {
                    for( int a = 0; a < 3; a++ ) {
                        fmax = std::max( fmax, std::abs( S.at( a, i + nm, j, k ) ) );
                        e = std::max( e, std::abs( W.at( a, i, j, k ) - S.at( a, i + nm, j, k ) ) );
                    }
                }
                err = std::max( err, e / fmax );
            }
            ncheck++;
        }

        unsigned int const nm = host_n_move( niter, dt, dx.x );
        CHECK( win.get_moving_window().n_move() == nm, "%u window moves, expected %u (pdims %u,%u,%u)",
            win.get_moving_window().n_move(), nm, dims.x, dims.y, dims.z );
        CHECK( nm > nmove_max / 2, "too few window moves (%u)", nm );
        CHECK( ncheck == 3, "%d checks, expected 3", ncheck );
        CHECK( err < 1e-5, "window / static box rel. difference %g (pdims %u,%u,%u)", err, dims.x, dims.y, dims.z );
        max_err = std::max( max_err, err );
        nconfig++;
    });
    if ( mpi::rank() == 0 ) printf( "  %d iterations, max. rel. difference %.2e\n", niter, max_err );

    return test_result( __func__, nconfig );
}

/**
 * @brief Tests particle injection and removal with a moving window
 * 
 * @details Cold (u = 0) particles, zero fields, density step / slab along x
 *          with edges inside the cells (so that only some of the particles
 *          in that cell are injected). The window moves through the
 *          profile: particles leaving through the lower x edge are removed,
 *          new particles are injected in the rightmost cell layer. After
 *          every iteration all particles must be on their lattice positions,
 *          inside the profile (in lab frame coordinates), and stored in the
 *          correct tile; there must be no duplicates and the total number of
 *          particles must match the number of lattice positions inside the
 *          profile and the window.
 */
int test_mov_window_inj() {
    test_header( __func__ );
    int nconfig = 0;

    uint3  const tile_dims = make_uint3( 4, 4, 4 );
    uint3  const gdims     = make_uint3( 16, 8, 8 );
    uint3  const ntiles    = gdims / tile_dims;
    uint3  const ppc       = make_uint3( 4, 2, 1 );
    double const dxv[3]    = { 0.5, 0.4, 0.45 };
    float3 const box       = make_float3( dxv[0] * gdims.x, dxv[1] * gdims.y, dxv[2] * gdims.z );
    double const dt        = 0.24;
    int    const niter     = 75;

    struct pconf { char const * name; double a, b; std::unique_ptr<em3d::density::profile> p; };
    std::vector<pconf> profiles;
    // Profile edges are 0.025 cells from the nearest lattice position
    profiles.push_back( pconf{ "step x 10.3", 10.3, 1e30,
        std::make_unique<em3d::density::step>( coord::cart3d::x, 1.0, 10.3 ) } );
    profiles.push_back( pconf{ "slab x [3.3,12.7)", 3.3, 12.7,
        std::make_unique<em3d::density::slab>( coord::cart3d::x, 1.0, 3.3, 12.7 ) } );

    // Lattice positions (cell units, relative to the cell center)
    auto lattice = []( unsigned n, float x, int & idx ) {
        for( unsigned i = 0; i < n; i++ ) {
            if ( std::abs( x - ( ( i + 0.5 ) / n - 0.5 ) ) < 1e-6 ) { idx = i; return true; }
        }
        return false;
    };

    for( auto const & prof : profiles ) {
        int n = 0;
        for_all_partitions( [&]( uint3 const dims ) {
            if ( ntiles.x < dims.x || ntiles.y < dims.y || ntiles.z < dims.z ) return;

            mpi::cart3d parallel( dims, make_int3( 0, 1, 0 ) );
            em3d::emf emf( ntiles, tile_dims, box, dt, parallel, true );
            em3d::current cur( ntiles, tile_dims, box, dt, parallel, true );

            em3d::species s( "electrons", -1.0, ppc );
            s.set_density( * prof.p );
            s.initialize( box, ntiles, tile_dims, dt, 0, parallel, true );

            uint3 const gn = s.get_particles().get_global_ntiles();
            size_t bad_pos = 0, bad_prof = 0, bad_tile = 0, dup = 0, bad_np = 0;
            for( int it = 0; it <= niter; it++ ) {
                if ( it > 0 ) {
                    cur.zero();
                    s.advance( emf, cur );
                }
                int const nm = s.get_moving_window().n_move();

                // Check local particles
                std::vector<uint64_t> keys;
                for( auto const & h : host_particles( s.get_particles() ) ) {
                    int const g[3] = { h.gtile % (int) gn.x, ( h.gtile / (int) gn.x ) % (int) gn.y, h.gtile / (int)( gn.x * gn.y ) };
                    int const td[3] = { (int) tile_dims.x, (int) tile_dims.y, (int) tile_dims.z };
                    for( int a = 0; a < 3; a++ ) {
                        int const q = h.cell[a] - g[a] * td[a];
                        bad_tile += ( q < 0 || q >= td[a] );
                    }
                    int ix, iy, iz;
                    if ( ! lattice( ppc.x, h.x.x, ix ) || ! lattice( ppc.y, h.x.y, iy ) || ! lattice( ppc.z, h.x.z, iz ) ) {
                        bad_pos++; continue;
                    }
                    // Lab frame position (cell units)
                    double const X = nm + h.X(0);
                    bad_prof += ( X < prof.a / dxv[0] || X >= prof.b / dxv[0] || h.cell[0] < 0 || h.cell[0] >= (int) gdims.x );
                    uint64_t const lab = nm + h.cell[0];
                    keys.push_back( ( ( ( ( lab * gdims.y + h.cell[1] ) * gdims.z + h.cell[2] ) * ppc.x + ix ) * ppc.y + iy ) * ppc.z + iz );
                }
                std::sort( keys.begin(), keys.end() );
                dup += keys.size() - ( std::unique( keys.begin(), keys.end() ) - keys.begin() );

                // Expected number of particles
                uint64_t np = 0;
                for( int c = nm; c < nm + (int) gdims.x; c++ ) for( unsigned i = 0; i < ppc.x; i++ ) {
                    double const X = c + ( i + 0.5 ) / ppc.x;
                    np += ( X >= prof.a / dxv[0] && X < prof.b / dxv[0] );
                }
                np *= (uint64_t) gdims.y * gdims.z * ppc.y * ppc.z;
                bad_np += ( s.global_np( true ) != np );
            }

            size_t cnt[5] = { bad_pos, bad_prof, bad_tile, dup, bad_np };
            MPI_Allreduce( MPI_IN_PLACE, cnt, 5, MPI_UNSIGNED_LONG, MPI_SUM, parallel.get_comm() );
            CHECK( cnt[0] + cnt[1] + cnt[2] + cnt[3] + cnt[4] == 0,
                "%s: %zu off lattice, %zu outside profile, %zu wrong tile, %zu duplicates, %zu wrong counts (pdims %u,%u,%u)",
                prof.name, cnt[0], cnt[1], cnt[2], cnt[3], cnt[4], dims.x, dims.y, dims.z );
            unsigned int const nm = host_n_move( niter, dt, dxv[0] );
            CHECK( s.get_moving_window().n_move() == nm, "%s: %u window moves, expected %u",
                prof.name, s.get_moving_window().n_move(), nm );
            n++;
        });
        if ( mpi::rank() == 0 ) printf( "  %-20s %3d configurations, %u window moves\n", prof.name, n, host_n_move( niter, dt, dxv[0] ) );
        nconfig += n;
    }

    return test_result( __func__, nconfig );
}

/**
 * @brief Checks that the particle buffer regions of the local tiles,
 *        [ tile_offset, tile_offset + tile_np ), do not overlap
 */
bool tiles_disjoint( part3d::particles & p ) {
    auto v = p.view();
    uint3 const nt = p.get_local_ntiles();
    int const nlt  = nt.x * nt.y * nt.z;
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
 * @brief Tests cathode injection (particle counts and positions)
 * 
 * @details Two cathodes, advanced with `advance( current )` (no fields):
 *          - lower wall, ufl = 2, starting inside a time step, with a y / z
 *            temperature (particles move across tiles / ranks along y and z,
 *            but never back to the wall)
 *          - upper wall, ufl = 1, cold, preloaded (start < 0) and stopping
 *            inside a time step
 *          After every iteration the global number of particles of each
 *          cathode must match the host value (initial particles plus
 *          N(t) stream particles times the number of particle rows), the
 *          tile buffer regions must not overlap, all particles must be
 *          inside the box and in the correct tile, and the
 *          injected particles of the cold cathode must be at the stream
 *          positions (distance from the wall D(t) - (k + 0.5)/ppc.x, k < N)
 *          and on the y / z lattice.
 */
int test_cathode_inj() {
    test_header( __func__ );
    int nconfig = 0;

    uint3  const tile_dims = make_uint3( 4, 4, 4 );
    uint3  const gdims     = make_uint3( 64, 8, 8 );
    uint3  const ntiles    = gdims / tile_dims;
    uint3  const ppc       = make_uint3( 4, 2, 2 );
    double const dxv[3]    = { 0.2, 0.4, 0.45 };
    float3 const dx        = make_float3( dxv[0], dxv[1], dxv[2] );
    float3 const box       = make_float3( dxv[0] * gdims.x, dxv[1] * gdims.y, dxv[2] * gdims.z );
    double const dt        = 0.9 * em3d::emf::courant( dx );
    int const n[3] = { (int) gdims.x, (int) gdims.y, (int) gdims.z };

    // Stop before any beam front reaches 80% of the box
    int const niter = 10.0 / dt;

    // Number of particle rows (global)
    uint64_t const rows = (uint64_t) gdims.y * gdims.z * ppc.y * ppc.z;

    auto velocity = []( float ufl ) { return ufl / std::sqrt( 1.0 + (double) ufl * ufl ); };

    // Number of stream particles that crossed the wall by time t
    auto n_crossed = [&]( em3d::cathode const & c, double const t ) -> uint64_t {
        double const t_on = std::max( c.start, 0.0 );
        double const D    = velocity( c.ufl ) * ( std::min( t, c.end ) - t_on ) / dxv[0];
        return ( D > 0 ) ? static_cast<uint64_t>( std::floor( D * ppc.x + 0.5 ) ) : 0;
    };

    double max_kerr = 0;
    for_all_partitions( [&]( uint3 const dims ) {
        if ( ntiles.x < dims.x || ntiles.y < dims.y || ntiles.z < dims.z ) return;

        mpi::cart3d parallel( dims, make_int3( 0, 1, 1 ) );

        em3d::cathode lower( "cathode-lower", -1.0f, ppc, edge::lower, 2.0f );
        lower.start = 1.234;
        lower.uth   = make_float3( 0, 0.05, 0.05 );

        em3d::cathode upper( "cathode-upper", -1.0f, ppc, edge::upper, 1.0f );
        upper.start = -3.0;
        upper.end   = 7.3;

        lower.initialize( box, ntiles, tile_dims, dt, 0, parallel, false );
        upper.initialize( box, ntiles, tile_dims, dt, 1, parallel, false );

        em3d::current cur( ntiles, tile_dims, box, dt, parallel );

        uint64_t const np0[2] = { lower.global_np( true ), upper.global_np( true ) };

        size_t bad_np = 0, bad_cell = 0, bad_tile = 0, bad_lat = 0;
        double kerr = 0;
        for( int it = 0; it < niter; it++ ) {
            cur.zero();
            lower.advance( cur );
            upper.advance( cur );
            cur.advance();

            double const t = ( it + 1 ) * dt;

            // Number of particles
            bad_np += ( lower.global_np( true ) != np0[0] + n_crossed( lower, t ) * rows );
            bad_np += ( upper.global_np( true ) != np0[1] + n_crossed( upper, t ) * rows );

            for( int s = 0; s < 2; s++ ) {
                em3d::cathode & c = s ? upper : lower;
                bad_tile += ! tiles_disjoint( c.get_particles() );
                uint3 const gn = c.get_particles().get_global_ntiles();
                double const vel  = velocity( c.ufl );
                double const t_on = std::max( c.start, 0.0 );
                double const D    = vel * ( t - t_on ) / dxv[0];
                uint64_t const N  = n_crossed( c, t );
                for( auto const & h : host_particles( c.get_particles() ) ) {
                    int const g[3]  = { h.gtile % (int) gn.x, ( h.gtile / (int) gn.x ) % (int) gn.y, h.gtile / (int)( gn.x * gn.y ) };
                    int const td[3] = { (int) tile_dims.x, (int) tile_dims.y, (int) tile_dims.z };
                    float const xv[3] = { h.x.x, h.x.y, h.x.z };
                    for( int a = 0; a < 3; a++ ) {
                        int const q = h.cell[a] - g[a] * td[a];
                        bad_tile += ( q < 0 || q >= td[a] );
                        bad_cell += ( h.cell[a] < 0 || h.cell[a] >= n[a] || xv[a] < -0.5f || xv[a] >= 0.5f );
                    }

                    // Stream positions of the injected particles (cold cathode)
                    if ( s == 1 ) {
                        double const d = n[0] - h.X(0);
                        if ( d < vel * ( t - t_on ) / dxv[0] - 0.5 / ppc.x + 1e-3 ) {
                            double const k = ( D - d ) * ppc.x - 0.5;
                            double const e = std::abs( k - std::round( k ) );
                            kerr = std::max( kerr, e );
                            bad_lat += ( e > 1e-3 || std::round( k ) < 0 || std::round( k ) >= (double) N );
                            for( int a = 1; a < 3; a++ ) {
                                unsigned const np = ( a == 1 ) ? ppc.y : ppc.z;
                                double const p = ( xv[a] + 0.5 ) * np - 0.5;
                                bad_lat += ( std::abs( p - std::round( p ) ) > 1e-5 );
                            }
                        }
                    }
                }
            }
        }

        size_t cnt[4] = { bad_np, bad_cell, bad_tile, bad_lat };
        MPI_Allreduce( MPI_IN_PLACE, cnt, 4, MPI_UNSIGNED_LONG, MPI_SUM, parallel.get_comm() );
        MPI_Allreduce( MPI_IN_PLACE, &kerr, 1, MPI_DOUBLE, MPI_MAX, parallel.get_comm() );
        CHECK( cnt[0] + cnt[1] + cnt[2] + cnt[3] == 0,
            "%zu wrong counts, %zu outside box, %zu wrong tile, %zu off stream / lattice (pdims %u,%u,%u)",
            cnt[0], cnt[1], cnt[2], cnt[3], dims.x, dims.y, dims.z );

        // Sanity check: both cathodes injected particles, upper stopped
        CHECK( n_crossed( lower, niter * dt ) > 0 && n_crossed( upper, niter * dt ) == n_crossed( upper, upper.end ),
            "invalid test setup" );
        max_kerr = std::max( max_kerr, kerr );
        nconfig++;
    });
    if ( mpi::rank() == 0 ) printf( "  %d iterations, max. stream position error %.1e (particle spacing)\n", niter, max_kerr );

    return test_result( __func__, nconfig );
}

/**
 * @brief Cathode beam uniform along y and z, compared with the exact E_x
 * 
 * @details A cold, low density beam is injected from `wall`. With no y / z
 *          dependence there are no transverse fields, so E_x only evolves
 *          through Ampere's law, dE_x/dt = -J_x, giving (d = distance from
 *          the injection wall):
 * 
 *              E_x(d,t) = ± n0 max( 0, vel t - d )   (+ lower wall, - upper)
 * 
 *          i.e. a linear ramp from the wall to the beam front. This must hold
 *          all the way to the wall for both open (none) and conducting
 *          (pec_absorbing) cathode walls, as long as the current of the
 *          injected particles is deposited.
 * 
 * @return  Maximum E_x error normalized to the E_x value at the wall (same
 *          value on all ranks)
 */
double test_cathode_emf_config( uint3 const pdims, edge::pos const wall,
    em3d::current::bc::type const wall_bc, bool const inj_current ) {

    uint3  const tile_dims = make_uint3( 8, 4, 4 );
    uint3  const gdims     = make_uint3( 128, 8, 8 );
    uint3  const ntiles    = gdims / tile_dims;
    float3 const dx        = make_float3( 0.1, 0.4, 0.4 );
    float3 const box       = make_float3( dx.x * gdims.x, dx.y * gdims.y, dx.z * gdims.z );
    double const dt        = 0.99 * em3d::emf::courant( dx );

    em3d::simulation sim( ntiles, tile_dims, box, dt, pdims,
        { .x = axis_type::bounded, .y = axis_type::periodic, .z = axis_type::periodic } );

    // Boundary conditions at the injection wall
    {
        auto ebc = sim.emf.get_bc();
        auto jbc = sim.current.get_bc();
        auto & ew = ( wall == edge::lower ) ? ebc.x.lower : ebc.x.upper;
        auto & jw = ( wall == edge::lower ) ? jbc.x.lower : jbc.x.upper;
        ew = ( wall_bc == em3d::current::bc::none ) ? em3d::emf::bc::none : em3d::emf::bc::pec;
        jw = wall_bc;
        sim.emf.set_bc( ebc );
        sim.current.set_bc( jbc );
    }

    // Cold, low density beam: deceleration by its own space charge is ~1%
    // of ufl over the run, so the constant velocity solution holds
    float const ufl = 2.0f;
    em3d::cathode beam( "beam", -1.0f, make_uint3( 8, 1, 1 ), wall, ufl );
    beam.n0 = 1.e-4;
    beam.inj_current = inj_current;
    sim.add_species( beam );
    sim.init();

    // Stop before the beam front reaches the opposite wall
    double const tmax = 0.8 * box.x;
    while( sim.get_t() < tmax ) sim.advance();

    double const t     = sim.get_t();
    double const vel   = ufl / std::sqrt( 1.0 + (double) ufl * ufl );
    double const front = vel * t;
    double const e0    = beam.n0 * front;
    double const sign  = ( wall == edge::lower ) ? 1.0 : -1.0;

    global3 E = gather_global( * sim.emf.E, sim.parallel.get_comm() );
    double err = 0;
    for( int k = 0; k < (int) gdims.z; k++ ) for( int j = 0; j < (int) gdims.y; j++ )
    for( int i = 0; i < (int) gdims.x; i++ ) {
        // E_x is defined at (i+1/2) dx
        double const x = ( i + 0.5 ) * dx.x;
        double const d = ( wall == edge::lower ) ? x : box.x - x;
        if ( std::abs( d - front ) < 2 * dx.x ) continue;
        double const exact = sign * beam.n0 * std::max( 0.0, front - d );
        err = std::max( err, std::abs( E.at( 0, i, j, k ) - exact ) / e0 );
        // No transverse fields
        err = std::max( err, std::abs( E.at( 1, i, j, k ) ) / e0 );
        err = std::max( err, std::abs( E.at( 2, i, j, k ) ) / e0 );
    }
    return err;
}

/**
 * @brief Tests cathode injection from both walls with open (none) and
 *        conducting (pec_absorbing) boundaries, see test_cathode_emf_config()
 * 
 * @details All 4 configurations must reproduce the exact E_x within 1%. As a
 *          control, a run without the injection current must fail the same
 *          check (error concentrated near the wall). Runs on (up to) 2
 *          partitions.
 */
int test_cathode_emf() {
    test_header( __func__ );
    int nconfig = 0;
    double const tol = 1e-2;

    std::vector<uint3> parts;
    for_all_partitions( [&]( uint3 const dims ) {
        if ( dims.x <= 16 && dims.y <= 2 && dims.z <= 2 && parts.size() < 2 ) parts.push_back( dims );
    });

    for( auto const & dims : parts ) {
        for( auto wall : edge::all ) {
            for( auto bc : { em3d::current::bc::none, em3d::current::bc::pec_absorbing } ) {
                double const err = test_cathode_emf_config( dims, wall, bc, true );
                if ( mpi::rank() == 0 ) printf( "  pdims %u,%u,%u, wall %-5s, %-13s: max. rel. E error %.2e\n",
                    dims.x, dims.y, dims.z, edge::name( wall ).c_str(), em3d::current::bc::name( bc ).c_str(), err );
                CHECK( err < tol, "wall %s, bc %s: E_x error %g (pdims %u,%u,%u)", edge::name( wall ).c_str(),
                    em3d::current::bc::name( bc ).c_str(), err, dims.x, dims.y, dims.z );
                nconfig++;
            }
        }
    }

    // Control: without the injection current E_x is wrong near the wall
    double const err = test_cathode_emf_config( parts[0], edge::lower, em3d::current::bc::none, false );
    if ( mpi::rank() == 0 ) printf( "  control (no injection current): max. rel. E error %.2e\n", err );
    CHECK( err > tol, "control run (no injection current) did not fail, error %g", err );
    nconfig++;

    return test_result( __func__, nconfig );
}

/**
 * @brief Gauss's law with thermal cathodes
 * 
 * @details Thermal cathodes injecting from both x walls (lower: open, upper:
 *          conducting, pec_absorbing), with y / z lattice positions and a
 *          temperature along all directions, periodic y and z. After every
 *          iteration div E must equal the charge density of the particles on
 *          all nodes except the 2 wall nodes. This checks the current of the
 *          injected particles node by node (including the y / z weights);
 *          as a control, the check must fail without it.
 * 
 * @param inj_current   Deposit the current of injected particles
 * @return              Max. Gauss's law residual (normalized)
 */
double test_cathode_gauss_config( uint3 const pdims, bool const inj_current ) {

    uint3  const tile_dims = make_uint3( 4, 4, 4 );
    uint3  const gdims     = make_uint3( 32, 8, 8 );
    uint3  const ntiles    = gdims / tile_dims;
    double const dxv[3]    = { 0.2, 0.4, 0.45 };
    float3 const dx        = make_float3( dxv[0], dxv[1], dxv[2] );
    float3 const box       = make_float3( dxv[0] * gdims.x, dxv[1] * gdims.y, dxv[2] * gdims.z );
    double const dt        = 0.9 * em3d::emf::courant( dx );
    int const n[3] = { (int) gdims.x, (int) gdims.y, (int) gdims.z };

    em3d::simulation sim( ntiles, tile_dims, box, dt, pdims,
        { .x = axis_type::bounded, .y = axis_type::periodic, .z = axis_type::periodic } );
    {
        auto ebc = sim.emf.get_bc();
        auto jbc = sim.current.get_bc();
        ebc.x.upper = em3d::emf::bc::pec;
        jbc.x.upper = em3d::current::bc::pec_absorbing;
        sim.emf.set_bc( ebc );
        sim.current.set_bc( jbc );
    }

    em3d::cathode lower( "lower", -1.0f, make_uint3( 2, 2, 2 ), edge::lower, 1.0f );
    lower.uth = make_float3( 0.1, 0.1, 0.1 );
    lower.inj_current = inj_current;
    sim.add_species( lower );

    em3d::cathode upper( "upper", 2.0f, make_uint3( 4, 2, 1 ), edge::upper, 0.5f );
    upper.uth   = make_float3( 0.05, 0.1, 0.08 );
    upper.start = 0.33;
    upper.inj_current = inj_current;
    sim.add_species( upper );

    sim.init();

    double gauss = 0;
    for( int it = 0; it < 24; it++ ) {
        sim.advance();
        if ( it % 4 != 3 ) continue;

        // Host charge density
        global3 rho( gdims );
        for( auto * sp : { &lower, &upper } ) {
            double const q = sp -> get_q();
            for( auto const & h : host_particles( sp -> get_particles() ) ) {
                double w[3]; int c0[3];
                for( int a = 0; a < 3; a++ ) { c0[a] = h.cell[a]; w[a] = h.X(a) - c0[a]; }
                for( int k = 0; k < 2; k++ ) for( int j = 0; j < 2; j++ ) for( int i = 0; i < 2; i++ ) {
                    int m[3] = { c0[0] + i, ( c0[1] + j ) % n[1], ( c0[2] + k ) % n[2] };
                    rho.at( 0, m ) += q * ( i ? w[0] : 1 - w[0] ) * ( j ? w[1] : 1 - w[1] ) * ( k ? w[2] : 1 - w[2] );
                }
            }
        }
        MPI_Allreduce( MPI_IN_PLACE, rho.v.data(), rho.v.size(), MPI_DOUBLE, MPI_SUM, sim.parallel.get_comm() );

        global3 E = gather_global( * sim.emf.E, sim.parallel.get_comm() );
        double res = 0, dmax = 1e-30;
        for( int k = 0; k < n[2]; k++ ) for( int j = 0; j < n[1]; j++ ) for( int i = 1; i < n[0]; i++ ) {
            int const m[3] = { i, j, k };
            double div = 0;
            for( int a = 0; a < 3; a++ ) {
                int mm[3] = { i, j, k }; mm[a] -= 1;
                if ( a > 0 ) mm[a] = ( mm[a] + n[a] ) % n[a];
                div += ( E.at( a, m ) - E.at( a, mm ) ) / dxv[a];
            }
            dmax = std::max( dmax, std::abs( div ) );
            res  = std::max( res, std::abs( div - rho.at( 0, m ) ) );
        }
        gauss = std::max( gauss, res / dmax );
    }
    return gauss;
}

/**
 * @brief Tests Gauss's law with thermal cathodes, see
 *        test_cathode_gauss_config()
 */
int test_cathode_gauss() {
    test_header( __func__ );
    int nconfig = 0;

    uint3 ctrl{ 0, 0, 0 };
    double max_gauss = 0;
    for_all_partitions( [&]( uint3 const dims ) {
        if ( dims.x > 8 || dims.y > 2 || dims.z > 2 ) return;
        double const g = test_cathode_gauss_config( dims, true );
        CHECK( g < 1e-4, "Gauss's law residual %g (pdims %u,%u,%u)", g, dims.x, dims.y, dims.z );
        max_gauss = std::max( max_gauss, g );
        if ( ctrl.x == 0 ) ctrl = dims;
        nconfig++;
    });

    // Control: without the injection current Gauss's law fails near the walls
    double const g = test_cathode_gauss_config( ctrl, false );
    CHECK( g > 1e-2, "control run (no injection current) did not fail, residual %g", g );
    nconfig++;

    if ( mpi::rank() == 0 ) printf( "  max. Gauss's law residual %.1e (control: %.1e)\n", max_gauss, g );

    return test_result( __func__, nconfig );
}

/**
 * @brief Species used by the diagnostic tests
 * 
 * @details Thermal plasma (with a fluid velocity) in a 16 x 8 x 12 cell box
 *          (4^3 tiles, anisotropic cells), using a moving window, advanced
 *          with zero fields for `niter` iterations, so that the particles
 *          are spread across tiles / ranks and the window has moved.
 *          species_q uses a non uniform density profile (test_lin_profile),
 *          so the particles have different charges.
 *
 * @tparam S    Species type (species or species_q)
 */
template< class S = em3d::species >
struct diag_setup {
    static constexpr bool has_q = std::is_same_v< S, em3d::species_q >;

    uint3  const tile_dims = make_uint3( 4, 4, 4 );
    uint3  const gdims     = make_uint3( 16, 8, 12 );
    uint3  const ntiles    = gdims / tile_dims;
    float3 const dx        = make_float3( 0.5, 0.4, 0.45 );
    float3 const box       = make_float3( dx.x * gdims.x, dx.y * gdims.y, dx.z * gdims.z );
    double const dt        = 0.24;

    mpi::cart3d parallel;
    em3d::emf emf;
    em3d::current cur;
    S s;

    diag_setup( uint3 const pdims, int const niter ) :
        parallel( pdims, make_int3( 0, 1, 1 ) ),
        emf( ntiles, tile_dims, box, dt, parallel, true ),
        cur( ntiles, tile_dims, box, dt, parallel, true ),
        s( has_q ? "electrons_q" : "electrons", -1.0f, make_uint3( 2, 1, 2 ) )
    {
        if constexpr ( has_q ) s.set_density( em3d::density::custom( 1.0f, test_lin_profile{ box.x, box.y } ) );
        initialize_udist( s, em3d::udist::thermal( make_float3( 0.1, 0.2, 0.15 ), make_float3( -0.05, 0.1, 0.02 ) ),
            box, ntiles, tile_dims, dt, 0, parallel, true );
        for( int i = 0; i < niter; i++ ) {
            cur.zero();
            s.advance( emf, cur );
        }
    }

    /// @brief Window motion
    double motion() const { return s.get_moving_window().motion(); }

    /// @brief Checks if a parallel partition fits the (4,2,3) tiles
    static bool fits( uint3 const pdims ) { return pdims.x <= 4 && pdims.y <= 2 && pdims.z <= 3; }
};

/**
 * @brief Tests species::gather()
 * 
 * @details For all quantities (positions scaled as in species::save(): cell
 *          size, and the window motion for x) the gathered value of every
 *          particle (at its particle buffer position) must match the host
 *          particle data. The charge must be the individual particle charge
 *          for species_q (non uniform profile), and the reference charge for
 *          species. Also checks that the particle buffer is compact
 *          (required by save()).
 */
template< class S >
void test_gather_species( int & nconfig ) {
    for_all_partitions( [&]( uint3 const dims ) {
        if ( ! diag_setup<>::fits( dims ) ) return;
        diag_setup<S> d( dims, 10 );

        auto & p = d.s.get_particles();
        auto v = p.view();
        uint3 const nt = p.get_local_ntiles();
        int const nlt  = nt.x * nt.y * nt.z;
        std::vector<int> np( nlt ), off( nlt );
        gpu::device::memcpy_tohost( np.data(), v.tile_np, nlt );
        gpu::device::memcpy_tohost( off.data(), v.tile_offset, nlt );

        // Compact buffer
        uint64_t const local = d.s.local_np();
        size_t end = 0;
        for( int t = 0; t < nlt; t++ ) end = std::max<size_t>( end, off[t] + np[t] );
        CHECK( end == local, "particle buffer not compact (%zu, %lu particles)", end, (unsigned long) local );

        float * d_data = gpu::device::malloc<float>( std::max<size_t>( end, 1 ) );
        std::vector<float> g[7];
        float2 const scale[7] = {
            make_float2( d.dx.x, d.motion() ), make_float2( d.dx.y, 0 ), make_float2( d.dx.z, 0 ),
            make_float2( 1, 0 ), make_float2( 1, 0 ), make_float2( 1, 0 ), make_float2( 1, 0 )
        };
        part3d::quantity const quant[7] = { part3d::quantity::x, part3d::quantity::y, part3d::quantity::z,
            part3d::quantity::ux, part3d::quantity::uy, part3d::quantity::uz, part3d::quantity::q };
        for( int q = 0; q < 7; q++ ) {
            g[q].resize( end );
            d.s.gather( quant[q], d_data, scale[q] );
            if ( end ) gpu::device::memcpy_tohost( g[q].data(), d_data, end );
        }
        gpu::device::free( d_data );

        uint3 const ts = p.get_local_tile_start();
        uint3 const gn = p.get_global_ntiles();
        size_t bad = 0;
        float qmin = std::numeric_limits<float>::max(), qmax = std::numeric_limits<float>::lowest();
        double const dxv[3] = { d.dx.x, d.dx.y, d.dx.z };
        for( auto const & h : host_particles( p ) ) {
            int const gt[3] = { h.gtile % (int) gn.x, ( h.gtile / (int) gn.x ) % (int) gn.y, h.gtile / (int)( gn.x * gn.y ) };
            int const t = ( ( gt[2] - (int) ts.z ) * (int) nt.y + ( gt[1] - (int) ts.y ) ) * (int) nt.x + ( gt[0] - (int) ts.x );
            size_t const i = off[t] + h.idx;
            for( int a = 0; a < 3; a++ ) {
                double const ex = dxv[a] * h.X(a) + ( a == 0 ? d.motion() : 0 );
                bad += std::abs( g[a][i] - ex ) > 1e-5 * ( 1 + std::abs( ex ) );
            }
            bad += ( g[3][i] != h.u.x ) + ( g[4][i] != h.u.y ) + ( g[5][i] != h.u.z );
            bad += ( g[6][i] != ( d.has_q ? h.q : d.s.get_q() ) );
            qmin = std::min( qmin, g[6][i] ); qmax = std::max( qmax, g[6][i] );
        }

        size_t cnt[2] = { bad, (size_t) ( d.motion() > 0 ) };
        MPI_Allreduce( MPI_IN_PLACE, cnt, 2, MPI_UNSIGNED_LONG, MPI_SUM, d.parallel.get_comm() );
        MPI_Allreduce( MPI_IN_PLACE, &qmin, 1, MPI_FLOAT, MPI_MIN, d.parallel.get_comm() );
        MPI_Allreduce( MPI_IN_PLACE, &qmax, 1, MPI_FLOAT, MPI_MAX, d.parallel.get_comm() );
        CHECK( cnt[0] == 0, "%s: %zu wrong gathered values (pdims %u,%u,%u)", d.s.name.c_str(), cnt[0], dims.x, dims.y, dims.z );
        CHECK( cnt[1] > 0, "window did not move" );
        // Test design check: species_q particles must have different charges
        CHECK( d.has_q == ( qmin < qmax ), "%s: charge range [%g, %g]", d.s.name.c_str(), qmin, qmax );
        nconfig++;
    });
}

int test_gather() {
    test_header( __func__ );
    int nconfig = 0;
    test_gather_species< em3d::species   >( nconfig );
    test_gather_species< em3d::species_q >( nconfig );
    return test_result( __func__, nconfig );
}

/**
 * @brief Host phasespace value of a particle (spatial quantities in cell
 *        units, relative to the window)
 */
double host_pha_value( host_part const & h, em3d::phasespace::quantity q ) {
    switch( q ) {
    case em3d::phasespace::quantity::x  : return h.X(0);
    case em3d::phasespace::quantity::y  : return h.X(1);
    case em3d::phasespace::quantity::z  : return h.X(2);
    case em3d::phasespace::quantity::ux : return h.u.x;
    case em3d::phasespace::quantity::uy : return h.u.y;
    case em3d::phasespace::quantity::uz : return h.u.z;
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
    using Q = em3d::phasespace::quantity;

    struct p1 { Q q; float2 range; int size; };
    struct p2 { Q q0; float2 r0; int n0; Q q1; float2 r1; int n1; };

    for_all_partitions( [&]( uint3 const dims ) {
        if ( ! diag_setup<>::fits( dims ) ) return;
        diag_setup<S> d( dims, 10 );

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
            MPI_Allreduce( MPI_IN_PLACE, dev.data(), dev.size(), MPI_FLOAT, MPI_SUM, d.parallel.get_comm() );
            MPI_Allreduce( MPI_IN_PLACE, host.data(), host.size(), MPI_DOUBLE, MPI_SUM, d.parallel.get_comm() );
            double hmax = 0, err = 0;
            for( size_t i = 0; i < host.size(); i++ ) {
                hmax = std::max( hmax, std::abs( host[i] ) );
                err  = std::max( err, std::abs( dev[i] - host[i] ) );
            }
            CHECK( hmax > 0, "%s %s: empty phasespace", d.s.name.c_str(), what );
            CHECK( err <= 1e-4 * hmax, "%s %s: max. difference %g (max. value %g, pdims %u,%u,%u)",
                d.s.name.c_str(), what, err, hmax, dims.x, dims.y, dims.z );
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
            std::string qn, ql, qu; em3d::phasespace::qinfo( c.q, qn, ql, qu );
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
            em3d::phasespace::qinfo( c.q0, qn0, ql, qu );
            em3d::phasespace::qinfo( c.q1, qn1, ql, qu );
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
    });
}

int test_phasespace() {
    test_header( __func__ );
    int nconfig = 0;
    double max_err = 0;
    test_phasespace_species< em3d::species   >( nconfig, max_err );
    test_phasespace_species< em3d::species_q >( nconfig, max_err );
    if ( mpi::rank() == 0 ) printf( "  max. rel. difference %.1e\n", max_err );

    return test_result( __func__, nconfig );
}

/**
 * @brief Writes the species diagnostics (charge, particles, 1D / 2D
 *        phasespaces), together with the field / current diagnostics, after
 *        the moving window has moved, and checks that the files exist, for
 *        species ("electrons") and species_q ("electrons_q", whose particle
 *        files also hold the individual charges q)
 * 
 * @note Run on the full partition (all ranks). The file contents can be
 *       checked with the zdf Python module, e.g. the total charge
 *       (sum of electrons-charge * dx.x dx.y dx.z) must equal -box.x box.y
 *       box.z, and the particle x positions must lie inside the window
 *       (axis min / max of the charge file).
 */
int test_diag_save() {
    test_header( __func__ );
    int nconfig = 0;
    using Q = em3d::phasespace::quantity;

    // Use the largest partition that fits
    uint3 dims = make_uint3( 0, 0, 0 );
    for_all_partitions( [&]( uint3 const pd ) {
        if ( diag_setup<>::fits( pd ) && dims.x == 0 ) dims = pd;
    });
    if ( dims.x == 0 ) return test_result( __func__, nconfig );

    auto run = [&]( auto & d ) {
        d.s.save_charge();
        d.s.save();
        d.s.save_phasespace( Q::x, make_float2( 0, d.box.x ), 32 );
        d.s.save_phasespace( Q::x, make_float2( 0, d.box.x ), 32, Q::ux, make_float2( -0.5, 0.5 ), 24 );
        d.s.save_phasespace( Q::y, make_float2( 0, d.box.y ), 16, Q::z, make_float2( 0, d.box.z ), 24 );

        if ( mpi::root() ) {
            char it[16]; snprintf( it, sizeof(it), "%06d", d.s.get_iter() );
            std::string const n = d.s.name;
            std::string const files[] = {
                "CHARGE/" + n + "/" + n + "-charge-" + it + ".zdf",
                "PARTICLES/" + n + "/particles-" + n + "-" + it + ".zdf",
                "PHASESPACE/" + n + "/" + n + "-x-" + it + ".zdf",
                "PHASESPACE/" + n + "/" + n + "-xux-" + it + ".zdf",
                "PHASESPACE/" + n + "/" + n + "-yz-" + it + ".zdf",
            };
            for( auto const & f : files ) {
                CHECK( std::filesystem::exists( f ), "file %s not found", f.c_str() );
            }
            printf( "  %s: pdims %u,%u,%u, window motion %g, wrote CHARGE/, PARTICLES/ and PHASESPACE/ files\n",
                n.c_str(), dims.x, dims.y, dims.z, d.motion() );
        }
        nconfig++;
    };

    { diag_setup< em3d::species   > d( dims, 10 ); run( d ); }
    { diag_setup< em3d::species_q > d( dims, 10 ); run( d ); }

    return test_result( __func__, nconfig );
}

/**
 * @brief Tests the implementation of the filter along x
 *        (current::apply_filter())
 *
 * @details Two identical currents (random raw deposit in all tile values,
 *          including guard cells) advanced with current::advance() (guard
 *          cell sums, fold, guard cells / images, filter), with the filter
 *          applied one pass at a time with all guard cells and images
 *          updated after every pass (current::filter_by_pass, reference)
 *          and with the default implementation (fused kernel, or one kernel
 *          per pass updating only the x guard cells between passes), must
 *          give identical results (all tile values, including guard cells).
 *          Periodic x, open x, and pec / pmc x walls, periodic / pec / pmc
 *          y and z boundaries, and the geometries / filters:
 *          - 4 x 2 x 2 tiles of 8 x 4 x 4: compensated order 4 (5 passes),
 *            binomial order 1 (1 pass)
 *          - 3 x 2 x 2 tiles of 4 x 4 x 4: compensated order 2 (3 passes,
 *            the largest fused filter for 4 cell tiles), binomial order 2,
 *            and compensated order 4 (5 passes, never fused)
 *          - 1 x 2 x 2 tiles of 8 x 4 x 4 (a single tile along x):
 *            compensated order 4
 *          The fused kernel must be used if and only if there is a single
 *          rank along x and fewer passes than the tile size along x.
 */
int test_filter_x() {
    test_header( __func__ );

    using bc = em3d::current::bc;
    struct fx_config { bc::type x, y, z; char const * name; };
    fx_config const configs[] = {
        { bc::periodic, bc::periodic, bc::periodic, "periodic x, y, z" },
        { bc::periodic, bc::pec     , bc::pmc     , "periodic x, pec y, pmc z" },
        { bc::none    , bc::pmc     , bc::periodic, "open x, pmc y, periodic z" },
        { bc::none    , bc::periodic, bc::periodic, "open x, periodic y, z" },
        { bc::pec     , bc::pmc     , bc::pec     , "pec x, pmc y, pec z" },
        { bc::pmc     , bc::pec     , bc::pmc     , "pmc x, pec y, pmc z" },
    };

    using ax = em3d::filter::axis;
    struct flt_config { em3d::filter::digital f; char const * name; };
    struct geometry { uint3 tile_dims, ntiles; std::vector< flt_config > filters; };
    std::vector< geometry > const geometries = {
        { make_uint3( 8, 4, 4 ), make_uint3( 4, 2, 2 ), {
            { em3d::filter::compensated( ax::x, 4 ), "compensated x, order 4" },
            { em3d::filter::binomial( ax::x, 1 ), "binomial x, order 1" } } },
        { make_uint3( 4, 4, 4 ), make_uint3( 3, 2, 2 ), {
            { em3d::filter::compensated( ax::x, 2 ), "compensated x, order 2" },
            { em3d::filter::binomial( ax::x, 2 ), "binomial x, order 2" },
            { em3d::filter::compensated( ax::x, 4 ), "compensated x, order 4" } } },
        { make_uint3( 8, 4, 4 ), make_uint3( 1, 2, 2 ), {
            { em3d::filter::compensated( ax::x, 4 ), "compensated x, order 4" } } },
    };

    // All tile values of a grid (host copy, raw bytes)
    auto values = []( grid::tiled3d_vec3<float> const & g ) {
        uint3 const nt = g.get_local_ntiles();
        size_t const n = g.tile_vol * nt.x * nt.y * nt.z;
        std::vector<float3> h( n );
        gpu::device::memcpy_tohost( h.data(), g.buffer(), n );
        std::vector< uint8_t > b( n * sizeof( float3 ) );
        std::memcpy( b.data(), h.data(), b.size() );
        return b;
    };
    // Random values on all local tile values (including guard cells)
    auto fill_random = []( grid::tiled3d_vec3<float> & g, std::mt19937 & gen ) {
        std::uniform_real_distribution<float> dist( -1.0f, 1.0f );
        uint3 const nt = g.get_local_ntiles();
        size_t const n = g.tile_vol * nt.x * nt.y * nt.z;
        std::vector<float3> h( n );
        for( auto & v : h ) v = make_float3( dist( gen ), dist( gen ), dist( gen ) );
        gpu::device::memcpy_todevice( g.buffer(), h.data(), n );
    };

    int nconfig = 0;
    for( auto const & geo : geometries ) {
        uint3 const tile_dims = geo.tile_dims;
        uint3 const ntiles    = geo.ntiles;
        uint3 const gdims     = make_uint3( ntiles.x * tile_dims.x, ntiles.y * tile_dims.y, ntiles.z * tile_dims.z );
        float3 const dx       = make_float3( 0.25f, 0.2f, 0.2f );
        float3 const box      = make_float3( dx.x * gdims.x, dx.y * gdims.y, dx.z * gdims.z );
        float const dt        = 0.95f * em3d::emf::courant( dx );

        for( auto const & c : configs ) {
            for( auto const & fc : geo.filters ) {
                for_all_partitions( [&]( uint3 const partition ) {
                    if ( ntiles.x < partition.x || ntiles.y < partition.y || ntiles.z < partition.z ) return;

                    mpi::cart3d parallel( partition,
                        make_int3( c.x == bc::periodic, c.y == bc::periodic, c.z == bc::periodic ) );
                    em3d::current jr( ntiles, tile_dims, box, dt, parallel );
                    em3d::current jd( ntiles, tile_dims, box, dt, parallel );
                    jr.filter_by_pass = true;

                    for( auto * j : { &jr, &jd } ) {
                        auto b = j -> get_bc();
                        b.x.lower = b.x.upper = c.x;
                        b.y.lower = b.y.upper = c.y;
                        b.z.lower = b.z.upper = c.z;
                        j -> set_bc( b );
                        j -> set_filter( fc.f );

                        // Identical random raw deposit
                        std::mt19937 gen( 2024 + mpi::rank() );
                        fill_random( * j -> J, gen );
                    }
                    auto const raw = values( * jr.J );

                    bool const fused = jd.filter_fused();
                    bool const expect = ( partition.x == 1 ) && ( fc.f.get_passes().size() < tile_dims.x );
                    CHECK( fused == expect, "filter_fused() %d with partition %u,%u,%u, %s (expected %d)",
                        fused, partition.x, partition.y, partition.z, fc.name, expect );
                    CHECK( ! jr.filter_fused(), "filter_fused() true with filter_by_pass" );

                    for( auto * j : { &jr, &jd } ) j -> advance();

                    auto const ref = values( * jr.J );
                    int ok = ( values( * jd.J ) == ref );
                    MPI_Allreduce( MPI_IN_PLACE, &ok, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD );

                    if ( mpi::root() && partition.x == 1 && partition.y == 1 && partition.z == 1 )
                        printf( "  %u x %u x %u tiles of %u x %u x %u, %s, %s: %s, %s\n",
                            ntiles.x, ntiles.y, ntiles.z, tile_dims.x, tile_dims.y, tile_dims.z, c.name, fc.name,
                            fused ? "fused" : "one kernel per pass", ok ? "identical" : "different" );
                    CHECK( ok, "%u x %u x %u tiles, %s, %s, partition %u,%u,%u: results differ from the reference",
                        ntiles.x, ntiles.y, ntiles.z, c.name, fc.name, partition.x, partition.y, partition.z );
                    CHECK( ref != raw, "current not modified" );
                    nconfig++;
                });
            }
        }
    }

    return test_result( __func__, nconfig );
}

/**
 * @brief Tests the moving window shift of E and B in the Yee kernels
 *        (emf::yee_shift)
 *
 * @details Pairs of identical simulations with a moving window (3 upper x
 *          guard cells), one with the shift in the Yee kernels and one with
 *          x_shift_left(), are advanced until the window moved ~4 cells,
 *          starting from random E and B (all values, including guard
 *          cells). The E and B values (all tile values) are compared:
 *          1. Fields only: emf::advance( current ) with a fixed random
 *             current (guard cells updated), and emf::advance() (no
 *             current). Deterministic, the values must be identical.
 *          2. Electrons with random velocities (fixed64 deposit), full
 *             simulation advance: the values must agree to roundoff, since
 *             the current deposit is not deterministic on the GPU (float
 *             atomics when several blocks process a tile, particle order).
 *             With and without the current filter.
 *          Periodic, pec and pmc y and z boundaries.
 */
int test_window_shift() {
    test_header( __func__ );

    uint3 const tile_dims = make_uint3( 8, 4, 4 );
    uint3 const ntiles    = make_uint3( 4, 2, 2 );
    uint3 const gdims     = make_uint3( ntiles.x * tile_dims.x, ntiles.y * tile_dims.y, ntiles.z * tile_dims.z );
    float3 const dx       = make_float3( 0.25f, 0.2f, 0.2f );
    float3 const box      = make_float3( dx.x * gdims.x, dx.y * gdims.y, dx.z * gdims.z );
    float const dt        = 0.95f * em3d::emf::courant( dx );
    int const niter       = std::ceil( 4.5 * dx.x / dt );

    using ebc = em3d::emf::bc;
    using cbc = em3d::current::bc;
    struct y_config { ebc::type e; cbc::type c; char const * name; };
    y_config const ybcs[] = {
        { ebc::periodic, cbc::periodic, "periodic y, z" },
        { ebc::pec , cbc::pec , "pec y, z" },
        { ebc::pmc , cbc::pmc , "pmc y, z" },
    };

    // All local tile values (including guard cells) of a grid
    auto values = []( grid::tiled3d_vec3<float> const & g, std::vector<float> & out ) {
        uint3 const nt = g.get_local_ntiles();
        size_t const n = g.tile_vol * nt.x * nt.y * nt.z;
        std::vector<float3> h( n );
        gpu::device::memcpy_tohost( h.data(), g.buffer(), n );
        for( auto const & v : h ) { out.push_back( v.x ); out.push_back( v.y ); out.push_back( v.z ); }
    };
    auto all_values = [&]( em3d::simulation & sim ) {
        std::vector<float> out;
        values( * sim.emf.E, out );
        values( * sim.emf.B, out );
        return out;
    };
    // Random values on all local tile values (including guard cells)
    auto fill_random = []( grid::tiled3d_vec3<float> & g, std::mt19937 & gen, float const a ) {
        std::uniform_real_distribution<float> dist( -a, a );
        uint3 const nt = g.get_local_ntiles();
        size_t const n = g.tile_vol * nt.x * nt.y * nt.z;
        std::vector<float3> h( n );
        for( auto & v : h ) v = make_float3( dist( gen ), dist( gen ), dist( gen ) );
        gpu::device::memcpy_todevice( g.buffer(), h.data(), n );
    };

    // Simulation with a moving window, y boundaries and random fields
    auto make_sim = [&]( uint3 const partition, y_config const & yb ) {
        bool const periodic = ( yb.e == ebc::periodic );
        auto const t = periodic ? axis_type::periodic : axis_type::bounded;
        auto sim = std::make_unique<em3d::simulation>( ntiles, tile_dims, box, dt, partition,
            axes3{ .x = axis_type::moving_window, .y = t, .z = t } );
        if ( ! periodic ) {
            auto eb = sim -> emf.get_bc();
            eb.y.lower = eb.y.upper = eb.z.lower = eb.z.upper = yb.e;
            sim -> emf.set_bc( eb );
            auto cb = sim -> current.get_bc();
            cb.y.lower = cb.y.upper = cb.z.lower = cb.z.upper = yb.c;
            sim -> current.set_bc( cb );
        }
        std::mt19937 gen( 4321 + mpi::rank() );
        fill_random( * sim -> emf.E, gen, 0.5f );
        fill_random( * sim -> emf.B, gen, 0.5f );
        sim -> emf.update_gc();
        return sim;
    };

    int nconfig = 0;

    // 1. Fields only, identical results
    for( auto const & yb : ybcs ) {
        for( int with_j = 0; with_j < 2; with_j++ ) {
            for_all_partitions( [&]( uint3 const partition ) {
                if ( ntiles.x < partition.x || ntiles.y < partition.y || ntiles.z < partition.z ) return;

                unsigned gcu[2];
                std::vector<float> res[2];
                for( int k = 0; k < 2; k++ ) {
                    auto sim = make_sim( partition, yb );
                    sim -> emf.yee_shift = ( k == 0 );
                    gcu[k] = sim -> emf.E -> gc.x.upper;

                    if ( with_j ) {
                        // Fixed random current (same in both runs)
                        std::mt19937 gen( 999 + mpi::rank() );
                        fill_random( * sim -> current.J, gen, 0.5f );
                        // Valid guard cells, as after current::advance() (see kernel::yee_store())
                        sim -> current.J -> copy_to_gc();
                        for( int i = 0; i < niter; i++ ) sim -> emf.advance( sim -> current );
                    } else {
                        for( int i = 0; i < niter; i++ ) sim -> emf.advance();
                    }
                    res[k] = all_values( * sim );
                }

                // == comparison, +0 and -0 are equal (see kernel::yee_store())
                bool same = ( res[0].size() == res[1].size() );
                for( size_t i = 0; same && i < res[0].size(); i++ ) same = ( res[0][i] == res[1][i] );
                int ok = same;
                MPI_Allreduce( MPI_IN_PLACE, &ok, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD );

                if ( mpi::root() && partition.x == 1 && partition.y == 1 && partition.z == 1 )
                    printf( "  fields only, %s, %s: %d iterations, upper x gc %u / %u, %s\n",
                        with_j ? "current" : "no current", yb.name, niter, gcu[0], gcu[1],
                        ok ? "identical" : "different" );

                CHECK( gcu[0] == 3 && gcu[1] == 3, "upper x guard cells %u / %u (expected 3 / 3)", gcu[0], gcu[1] );
                CHECK( same, "fields only, %s, %s, partition %u,%u,%u: results differ",
                    with_j ? "current" : "no current", yb.name, partition.x, partition.y, partition.z );
                nconfig++;
            });
        }
    }

    // 2. With particles, results agree to roundoff
    double const tol = 1e-5;
    for( auto const & yb : ybcs ) {
        for( int filter = 0; filter < 2; filter++ ) {
            for_all_partitions( [&]( uint3 const partition ) {
                if ( ntiles.x < partition.x || ntiles.y < partition.y || ntiles.z < partition.z ) return;

                uint64_t np[2];
                std::vector<float> res[2];
                for( int k = 0; k < 2; k++ ) {
                    auto sim = make_sim( partition, yb );
                    sim -> emf.yee_shift = ( k == 0 );
                    if ( filter ) sim -> current.set_filter( em3d::filter::compensated( em3d::filter::axis::x, 2 ) );

                    em3d::species sp( "electrons", -1.0f, make_uint3( 2, 1, 1 ) );
                    sp.deposit_type = em3d::species::deposit::fixed64;
                    if ( yb.e != ebc::periodic ) {
                        auto sbc = sp.get_bc();
                        sbc.y.lower = sbc.y.upper = sbc.z.lower = sbc.z.upper = em3d::species::bc::reflecting;
                        sp.set_bc( sbc );
                    }
                    sim -> add_species( sp );
                    sim -> init();

                    set_u( sp.get_particles(), [&]( host_part const & p ) {
                        uint64_t const h = part_hash( p );
                        auto U = [&]( int const i ) {
                            return float( 0.5 * ( 2 * ( ( hash64( h + i ) >> 11 ) * 0x1.0p-53 ) - 1 ) );
                        };
                        return make_float3( U(0), U(1), U(2) );
                    });

                    for( int i = 0; i < niter; i++ ) sim -> advance();

                    res[k] = all_values( * sim );
                    np[k] = sp.global_np( true );
                }

                double fmax = 0, dmax = 0;
                bool const sizes = ( res[0].size() == res[1].size() );
                for( size_t i = 0; sizes && i < res[0].size(); i++ ) {
                    fmax = std::max( fmax, (double) std::abs( res[0][i] ) );
                    dmax = std::max( dmax, (double) std::abs( res[0][i] - res[1][i] ) );
                }
                MPI_Allreduce( MPI_IN_PLACE, &fmax, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD );
                MPI_Allreduce( MPI_IN_PLACE, &dmax, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD );
                double const rel = ( fmax > 0 ) ? dmax / fmax : dmax;

                if ( mpi::root() && partition.x == 1 && partition.y == 1 && partition.z == 1 )
                    printf( "  particles, %s, %s: %d iterations, particles %lu / %lu, max. rel. difference %.1e\n",
                        filter ? "filter" : "no filter", yb.name, niter,
                        (unsigned long) np[0], (unsigned long) np[1], rel );

                CHECK( sizes && rel < tol, "particles, %s, %s, partition %u,%u,%u: max. rel. difference %g",
                    filter ? "filter" : "no filter", yb.name, partition.x, partition.y, partition.z, rel );
                CHECK( np[0] == np[1], "particles, %s, %s, partition %u,%u,%u: particles %lu / %lu",
                    filter ? "filter" : "no filter", yb.name, partition.x, partition.y, partition.z,
                    (unsigned long) np[0], (unsigned long) np[1] );
                nconfig++;
            });
        }
    }

    return test_result( __func__, nconfig );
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

    for_all_partitions( [&]( uint3 const dims ) {
        uint3 const tile_dims = make_uint3( 4, 4, 4 );
        uint3 const ntiles    = make_uint3( 4, 4, 4 );
        if ( ntiles.x < dims.x || ntiles.y < dims.y || ntiles.z < dims.z ) return;

        float3 const box = make_float3( 3.2, 3.2, 3.2 );
        double const dt  = 0.05;
        uint3 const ppc  = make_uint3( 2, 1, 1 );
        em3d::density::step const density( coord::cart3d::x, 0.5, 1.0 );
        em3d::udist::thermal const udist( make_float3( 0.1, 0.2, 0.3 ), make_float3( 0, 0, 0.5 ) );

        em3d::simulation sim( ntiles, tile_dims, box, dt, dims );
        em3d::species a( "a", -1.0f, ppc ), b( "b", -1.0f, ppc );
        sim.add_species( a );
        a.set_density( density );
        a.set_udist( udist );
        b.set_density( density );
        b.set_udist( udist );
        sim.add_species( b );

        CHECK( ! sim.is_initialized(), "simulation initialized before init()" );
        sim.init();
        CHECK( sim.is_initialized(), "simulation not initialized after init()" );

        em3d::species ref_a( "ref_a", -1.0f, ppc ), ref_b( "ref_b", -1.0f, ppc );
        ref_a.set_density( density );
        ref_a.set_udist( udist );
        ref_b.set_density( density );
        ref_b.set_udist( udist );
        ref_a.initialize( box, ntiles, tile_dims, dt, 1, sim.parallel, false );
        ref_b.initialize( box, ntiles, tile_dims, dt, 2, sim.parallel, false );

        // Local momenta, in the order of the particle buffer
        auto momenta = []( em3d::species const & s ) {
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
        uint64_t const all = 2ull * 16 * 16 * 16;
        CHECK( np > all / 2 && np < all, "wrong number of particles %lu (set_density() ignored?)", np );

        auto const ua = momenta( a ), ub = momenta( b );
        CHECK( ua == momenta( ref_a ), "species a differs from the reference (id 1)" );
        CHECK( ub == momenta( ref_b ), "species b differs from the reference (id 2)" );
        CHECK( ua.empty() || ua != ub, "both species have the same momenta" );
        CHECK( a.get_q() == ref_a.get_q(), "wrong reference charge %g / %g", a.get_q(), ref_a.get_q() );
        nconfig++;
    });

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
    void (*run)( em3d::simulation &, em3d::species &, em3d::species & );
};

/**
 * @brief Calls in the wrong order, before / after simulation::init()
 *
 * @note util::fatal() aborts the parallel job, so each case needs a separate
 *       run (`./zpic_test -e name`), see the `test_errors` script
 */
#define ERROR_CASE( name, msg, ... ) { name, msg, \
    []( [[maybe_unused]] em3d::simulation & sim, [[maybe_unused]] em3d::species & s, \
        [[maybe_unused]] em3d::species & s2 ) { __VA_ARGS__; } }

error_case const error_cases[] = {
    ERROR_CASE( "advance", "init() must be called before the first iteration", sim.advance() ),
    ERROR_CASE( "init_twice", "can only be called once", sim.init(); sim.init() ),
    ERROR_CASE( "add_species", "must be added before calling simulation::init()", sim.init(); sim.add_species( s2 ) ),
    // Both the boundaries and the species are invalid, the boundaries must
    // be checked before initializing any species
    ERROR_CASE( "init_bc", "boundary types do not match",
        em3d::simulation sim2( sim.global_ntiles, sim.tile_dims, sim.box, sim.dt, make_uint3( mpi::size(), 1, 1 ),
            { .x = axis_type::moving_window, .y = axis_type::bounded, .z = axis_type::periodic } );
        auto bc = sim2.emf.get_bc();
        bc.y.lower = em3d::emf::bc::pec;
        sim2.emf.set_bc( bc );
        s2.set_udist( em3d::udist::thermal( make_float3( 0.1, 0.1, 0.1 ), make_float3( 0, 0, 0 ) ) );
        sim2.add_species( s2 );
        sim2.init() ),
    ERROR_CASE( "set_density", "set_density() called after", sim.init(); s.set_density( em3d::density::uniform( 2.0 ) ) ),
    ERROR_CASE( "set_udist", "set_udist() called after", sim.init(); s.set_udist( em3d::udist::none() ) ),
    ERROR_CASE( "set_bc_species", "set_bc() called after", sim.init(); s.set_bc( s.get_bc() ) ),
    ERROR_CASE( "set_bc_emf", "emf::set_bc() must be called before", sim.init(); sim.emf.set_bc( sim.emf.get_bc() ) ),
    ERROR_CASE( "set_bc_current", "current::set_bc() must be called before",
        sim.init(); sim.current.set_bc( sim.current.get_bc() ) ),
    ERROR_CASE( "get_q", "get_q() called before", s.get_q() ),
    ERROR_CASE( "global_np", "global_np() called before", s.global_np() ),
    ERROR_CASE( "local_np", "local_np() called before", s.local_np() ),
    ERROR_CASE( "tile_np_max", "tile_np_max() called before", s.tile_np_max() ),
    ERROR_CASE( "get_particles", "get_particles() called before", s.get_particles() ),
    ERROR_CASE( "get_energy", "get_energy() called before", s.get_energy() ),
    ERROR_CASE( "get_nmove", "get_nmove() called before", sim.get_nmove() ),
    ERROR_CASE( "get_nseg", "get_nseg() called before", sim.get_nseg() ),
    ERROR_CASE( "save", "save() called before", s.save() ),
    ERROR_CASE( "save_charge", "save_charge() called before", s.save_charge() ),
    ERROR_CASE( "save_phasespace_1d", "save_phasespace() called before",
        s.save_phasespace( em3d::phasespace::quantity::ux, make_float2( -1, 1 ), 16 ) ),
    ERROR_CASE( "save_phasespace_2d", "save_phasespace() called before",
        s.save_phasespace( em3d::phasespace::quantity::x, make_float2( 0, 1 ), 16,
            em3d::phasespace::quantity::ux, make_float2( -1, 1 ), 16 ) ),
    ERROR_CASE( "dep_phasespace_1d", "dep_phasespace() called before",
        s.dep_phasespace( nullptr, em3d::phasespace::quantity::ux, make_float2( -1, 1 ), 16 ) ),
    ERROR_CASE( "dep_phasespace_2d", "dep_phasespace() called before",
        s.dep_phasespace( nullptr, em3d::phasespace::quantity::x, make_float2( 0, 1 ), 16,
            em3d::phasespace::quantity::ux, make_float2( -1, 1 ), 16 ) ),
    ERROR_CASE( "gather", "gather() called before", s.gather( part3d::quantity::ux, nullptr ) ),
    ERROR_CASE( "deposit_charge", "deposit_charge() called before",
        bounds_3d<unsigned int> gc;
        gc.x = {0,1}; gc.y = {0,1}; gc.z = {0,1};
        grid::tiled3d<float> rho( sim.global_ntiles, sim.tile_dims, gc, sim.parallel );
        s.deposit_charge( rho ) ),
};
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
        em3d::simulation sim( n, n, make_float3( 3.2, 3.2, 3.2 ), 0.05, make_uint3( mpi::size(), 1, 1 ) );
        em3d::species s( "electrons", -1.0f, make_uint3( 1, 1, 1 ) ), s2( "other", -1.0f, make_uint3( 1, 1, 1 ) );
        sim.add_species( s );
        c.run( sim, s, s2 );
        if ( mpi::root() ) std::cout << "error case " << name << ": the code did not stop\n";
        return 1;
    }
    if ( mpi::root() ) std::cout << "unknown error case " << name << '\n';
    return 1;
}

/**
 * @brief Tests the run parameters (zpic::parameters): types, conversions,
 *        command line values, error messages of parse() and output
 *
 * The errors that abort the code are tested separately, see startup_cases.
 */
int test_param() {
    test_header( __func__ );

    auto const setup = []( zpic::parameters & p ) {
        p.add( "a0", 2.0, "Laser amplitude" );
        p.add( "w", 0.1f, "Float default" );
        p.add( "nmax", 100, "Iterations" );
        p.add( "np", 8u, "Unsigned" );
        p.add( "diag", true, "Diagnostics" );
        p.add( "name", "run", "Run name" );
        p.add( "path", std::string( "out" ), "Path" );
    };

    // Default values, converted by assignment, get<T>() and as an argument
    {
        zpic::parameters p;
        setup( p );
        CHECK( p.parse( {} ).empty(), "error with no arguments" );
        float const a0 = p.get( "a0" );
        double const w = p.get( "w" );
        float const wf = p.get( "w" );
        int const nmax = p.get( "nmax" );
        double const nmaxd = p.get( "nmax" );
        unsigned int const np = p.get( "np" );
        bool const diag = p.get( "diag" );
        std::string const name = p.get( "name" );
        std::string path;
        path = p.get( "path" );
        CHECK( a0 == 2.0f && w == 0.1 && wf == 0.1f, "wrong real values %g %.17g %g", a0, w, wf );
        CHECK( nmax == 100 && nmaxd == 100.0 && np == 8, "wrong integers %d %g %u", nmax, nmaxd, np );
        CHECK( diag, "wrong logical value" );
        CHECK( name == "run" && path == "out", "wrong text %s %s", name.c_str(), path.c_str() );
        CHECK( 2 * p.get<float>( "a0" ) == 4.0f, "wrong get<float>()" );
        float3 const v = make_float3( p.get( "a0" ), 0, 0 );
        CHECK( v.x == 2.0f, "wrong value as function argument" );
    }

    // Values from the command line
    {
        zpic::parameters p;
        setup( p );
        auto const msg = p.parse( { "a0=-4.5e-1", "nmax=-7", "np=12", "diag=false", "name=a=b c", "path=" } );
        CHECK( msg.empty(), "unexpected error: %s", msg.c_str() );
        CHECK( p.get<double>( "a0" ) == -0.45, "wrong a0" );
        CHECK( p.get<float>( "w" ) == 0.1f, "w changed" );
        CHECK( p.get<int>( "nmax" ) == -7 && p.get<unsigned int>( "np" ) == 12, "wrong integers" );
        CHECK( ! p.get<bool>( "diag" ), "wrong diag" );
        CHECK( p.get<std::string>( "name" ) == "a=b c" && p.get<std::string>( "path" ).empty(), "wrong text" );

        std::ostringstream out, help, val;
        p.print( out );
        p.help( help );
        val << p.get( "a0" ) << ' ' << p.get( "diag" );
        CHECK( out.str() == "Parameters:\n"
            "  a0   = -0.45 (default 2)\n  w    = 0.1\n  nmax = -7 (default 100)\n"
            "  np   = 12 (default 8)\n  diag = false (default true)\n"
            "  name = a=b c (default run)\n  path =  (default out)\n", "wrong print():\n%s", out.str().c_str() );
        CHECK( help.str().find( "  a0    Laser amplitude (real, default 2)\n" ) != std::string::npos &&
               help.str().find( "  nmax  Iterations (integer, default 100)\n" ) != std::string::npos &&
               help.str().find( "  diag  Diagnostics (true/false, default true)\n" ) != std::string::npos,
               "wrong help():\n%s", help.str().c_str() );
        CHECK( val.str() == "-0.45 false", "wrong output of get(): %s", val.str().c_str() );
    }

    // Other forms of valid values
    {
        zpic::parameters p;
        setup( p );
        CHECK( p.parse( { "a0=3", "diag=1" } ).empty() && p.get<float>( "a0" ) == 3.0f && p.get<bool>( "diag" ),
            "wrong a0=3 or diag=1" );
        zpic::parameters q;
        setup( q );
        CHECK( q.parse( { "diag=0" } ).empty() && ! q.get<bool>( "diag" ), "wrong diag=0" );
    }

    // Invalid arguments
    std::vector< std::pair< std::vector< std::string >, std::string > > const invalid = {
        { { "a0" },               "invalid argument 'a0'" },
        { { "b0=1" },             "unknown parameter 'b0'" },
        { { "=1" },               "unknown parameter ''" },
        { { "a0=1", "a0=1" },     "a0 was set more than once" },
        { { "a0=" },              "invalid value '' for parameter a0 (real)" },
        { { "a0=2x" },            "invalid value '2x' for parameter a0 (real)" },
        { { "a0=1,5" },           "invalid value '1,5' for parameter a0 (real)" },
        { { "a0=nan" },           "invalid value 'nan' for parameter a0 (real)" },
        { { "a0=inf" },           "invalid value 'inf' for parameter a0 (real)" },
        { { "a0=1e999" },         "invalid value '1e999' for parameter a0 (real)" },
        { { "nmax=2.5" },         "invalid value '2.5' for parameter nmax (integer)" },
        { { "nmax=99999999999999999999" }, "invalid value '99999999999999999999' for parameter nmax" },
        { { "diag=yes" },         "invalid value 'yes' for parameter diag (true/false)" }
    };
    for ( auto const & [ args, expected ] : invalid ) {
        zpic::parameters p;
        setup( p );
        auto const msg = p.parse( args );
        CHECK( msg.find( expected ) != std::string::npos, "wrong error message for %s: '%s'",
            args.back().c_str(), msg.c_str() );
    }

    return test_result( __func__, 3 + invalid.size() );
}

/**
 * @brief Tests the command line options and the parallel partition
 */
int test_options() {
    test_header( __func__ );
    using strings = std::vector< std::string >;

    // Arguments, number of processes, partition, other arguments
    struct { strings args; int nproc; std::vector< unsigned int > partition; bool silent, help; strings other; }
    const valid[] = {
        { {},                                    4, {},          false, false, {} },
        { { "-s", "a0=-4", "-p", "2,1,3", "b=" }, 6, { 2, 1, 3 }, true,  false, { "a0=-4", "b=" } },
        { { "-p", "1,4" },                       4, { 1, 4 },    false, false, {} },
        { { "bad", "-x", "-h" },                 1, {},          false, true,  { "bad", "-x", "-h" } },
        { { "--help" },                          1, {},          false, true,  { "--help" } }
    };
    int n = 0;
    for ( auto const & t : valid ) {
        zpic::detail::options opt;
        strings args = t.args;
        auto const msg = opt.parse( args, t.nproc );
        CHECK( msg.empty(), "case %d, unexpected error: %s", n, msg.c_str() );
        CHECK( opt.partition == t.partition && opt.silent == t.silent && opt.help == t.help,
            "case %d, wrong options", n );
        CHECK( args == t.other, "case %d, wrong remaining arguments", n );
        n++;
    }

    struct { strings args; int nproc; std::string msg; } const invalid[] = {
        { { "-x" },               1, "unknown option '-x'" },
        { { "-p" },               1, "option -p requires a value" },
        { { "-p", "1" },          1, "invalid parallel partition '1'" },
        { { "-p", "" },           1, "invalid parallel partition ''" },
        { { "-p", "1,0,1" },      1, "invalid parallel partition" },
        { { "-p", "1,-1" },       1, "invalid parallel partition" },
        { { "-p", "1,1," },       1, "invalid parallel partition" },
        { { "-p", "1,1,1,1" },    1, "invalid parallel partition" },
        { { "-p", "2,2" },        2, "does not match the number of MPI processes (2)" },
        // (the product is 2^64 + 1944160904)
        { { "-p", "4779374,927324,4162145" }, 1944160904, "does not match the number of MPI processes" }
    };
    for ( auto const & t : invalid ) {
        zpic::detail::options opt;
        strings args = t.args;
        auto const msg = opt.parse( args, t.nproc );
        CHECK( msg.find( t.msg ) != std::string::npos, "wrong error message for %s: '%s'",
            t.args.back().c_str(), msg.c_str() );
        n++;
    }

    // Codes that set the parallel partition (spectral) do not have option -p
    for ( bool const fixed : { false, true } ) {
        zpic::detail::options opt;
        opt.fixed_partition = fixed;
        strings args = { "-s", "-p", "1,1,1" };
        auto const msg = opt.parse( args, 1 );
        CHECK( fixed ? msg.starts_with( "option -p is not available" ) : msg.empty(),
            "fixed partition %d, wrong error message: '%s'", fixed, msg.c_str() );
        std::ostringstream help;
        opt.print_help( help );
        CHECK( ( help.str().find( "-p" ) == std::string::npos ) == fixed,
            "fixed partition %d, wrong help", fixed );
        n++;
    }

    // Conversion to the partition types
    auto const here = std::source_location::current();
    uint2 const p2 = zpic::partition_type( 6, { 1, 6 }, here );
    uint3 const p3 = zpic::partition_type( 6, { 1, 2, 3 }, here );
    CHECK( p2.x == 1 && p2.y == 6, "wrong 2D partition" );
    CHECK( p3.x == 1 && p3.y == 2 && p3.z == 3, "wrong 3D partition" );
    uint2 const a2 = zpic::partition_type( 6, {}, here );
    uint3 const a3 = zpic::partition_type( 12, {}, here );
    CHECK( a2.x == 3 && a2.y == 2, "wrong automatic 2D partition %u,%u", a2.x, a2.y );
    CHECK( a3.x == 3 && a3.y == 2 && a3.z == 2, "wrong automatic 3D partition %u,%u,%u", a3.x, a3.y, a3.z );

    // main() called zpic::init() with -s ntest=3
    CHECK( zpic::param.get<int>( "ntest" ) == 3, "parameter not set by zpic::init()" );
    CHECK( zpic::detail::run_options.silent, "options not set by zpic::init()" );
    uint3 const tiles = make_uint3( 8, 8, 8 );
    em3d::simulation sim( tiles, make_uint3( 4, 4, 4 ), make_float3( 1, 1, 1 ), 0.01, zpic::partition() );
    CHECK( static_cast<int>( sim.parallel.dims.x * sim.parallel.dims.y * sim.parallel.dims.z ) == mpi::size(),
        "wrong partition of the simulation" );

    return test_result( __func__, n + 5 );
}

/**
 * @brief Test case for a fatal error in the startup code (zpic.hpp)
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

#define STARTUP_CASE( name, msg, ... ) { name, msg, []() { __VA_ARGS__; } }

startup_case const startup_cases[] = {
    STARTUP_CASE( "param_name", "invalid parameter name 'a 0'", zpic::param.add( "a 0", 1, "" ) ),
    STARTUP_CASE( "param_name_empty", "invalid parameter name ''", zpic::param.add( "", 1, "" ) ),
    STARTUP_CASE( "param_name_digit", "invalid parameter name '0a'", zpic::param.add( "0a", 1, "" ) ),
    STARTUP_CASE( "param_twice", "parameter a0 was already added",
        zpic::param.add( "a0", 1.0, "" ); zpic::param.add( "a0", 1.0, "" ) ),
    STARTUP_CASE( "param_late", "must be added before calling zpic::init()",
        startup( {} ); zpic::param.add( "a0", 1.0, "" ) ),
    STARTUP_CASE( "param_early", "a0 can only be used after calling zpic::init()",
        zpic::param.add( "a0", 1.0, "" ); float const a0 = zpic::param.get( "a0" ); std::cout << a0 ),
    STARTUP_CASE( "param_unknown", "unknown parameter a1", startup( {} ); zpic::param.get( "a1" ) ),
    STARTUP_CASE( "param_real_int", "n is real, it cannot be used as integer",
        zpic::param.add( "n", 1.0, "" ); startup( {} ); zpic::param.get<int>( "n" ) ),
    STARTUP_CASE( "param_int_bool", "n is integer, it cannot be used as true/false",
        zpic::param.add( "n", 1, "" ); startup( {} ); zpic::param.get<bool>( "n" ) ),
    STARTUP_CASE( "param_bool_int", "n is true/false, it cannot be used as integer",
        zpic::param.add( "n", true, "" ); startup( {} ); zpic::param.get<int>( "n" ) ),
    STARTUP_CASE( "param_text_real", "n is text, it cannot be used as real",
        zpic::param.add( "n", "1", "" ); startup( {} ); zpic::param.get<float>( "n" ) ),
    STARTUP_CASE( "param_real_text", "n is real, it cannot be used as text",
        zpic::param.add( "n", 1.0, "" ); startup( {} ); zpic::param.get<std::string>( "n" ) ),
    STARTUP_CASE( "param_negative", "n = -1 is out of range",
        zpic::param.add( "n", 1, "" ); startup( { "n=-1" } ); zpic::param.get<unsigned int>( "n" ) ),
    STARTUP_CASE( "param_range", "x = 1e+50 is out of range",
        zpic::param.add( "x", 1.0, "" ); startup( { "x=1e50" } ); zpic::param.get<float>( "x" ) ),
    STARTUP_CASE( "startup_param", "unknown parameter 'a0', use -h for help", startup( { "a0=1" } ) ),
    STARTUP_CASE( "startup_option", "unknown option '-x', use -h for help", startup( { "-x" } ) ),
    STARTUP_CASE( "startup_twice", "zpic::init() can only be called once", startup( {} ); startup( {} ) ),
    STARTUP_CASE( "partition_early", "zpic::partition() can only be used after", zpic::partition() ),
    STARTUP_CASE( "partition_dims", "must have 3 values for this simulation, not 2",
        startup( { "-p", "1," + std::string( getenv( "OMPI_COMM_WORLD_SIZE" ) ? getenv( "OMPI_COMM_WORLD_SIZE" ) : "1" ) } );
        uint3 const p = zpic::partition(); std::cout << p )
};
#undef STARTUP_CASE

/// @brief Checks that MPI was finalized when the program ends, see zpic::init()
void check_finalized() {
    int finalized = 0;
    MPI_Finalized( & finalized );
    if ( ! finalized ) {
        std::cerr << "FAIL: MPI was not finalized at the end of the program" << std::endl;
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

    // Initialize MPI and the gpu device. (functions registered by atexit()
    // run in reverse order, check_finalized() is the last one)
    std::atexit( check_finalized );
    zpic::param.add( "ntest", 1, "Test parameter" );
    startup( { "-s", "ntest=3" } );

    // Single error test case
    if ( argc == 3 && std::string( argv[1] ) == "-e" ) {
        return run_error_case( argv[2] );
    }

    int errors = 0;
    errors += test_param();
    errors += test_options();
    errors += test_cart3d();
    errors += test_tiled3d();
    test_save();
    test_tiled_grid();
    errors += test_part_counts();
    errors += test_tile_sort();
    errors += test_yee();
    errors += test_yee_bc();
    errors += test_filter();
    errors += test_filter_x();
    errors += test_laser();
    errors += test_gaussian();
    errors += test_field();
    errors += test_vector_potential();
    errors += test_dep_current();
    errors += test_current();
    errors += test_inject();
    errors += test_relmax();
    errors += test_push();
    errors += test_species();
    errors += test_species_q();
    errors += test_species_q_equiv();
    errors += test_species_q_inject();
    errors += test_reflect();
    errors += test_seg_count();
    errors += test_plasma_osc();
    errors += test_energy();
    errors += test_init();
    errors += test_mov_window_emf();
    errors += test_window_shift();
    errors += test_mov_window_inj();
    errors += test_cathode_inj();
    errors += test_cathode_emf();
    errors += test_cathode_gauss();
    errors += test_gather();
    errors += test_phasespace();
    errors += test_diag_save();

    if ( mpi::root() ) {
        std::cout << ansi::bold << ( errors ? ansi::red + "Some tests failed" : ansi::green + "All tests passed" )
                  << ansi::reset << std::endl;
    }

    // (MPI is finalized automatically)
    return errors != 0;
}
