/**
 * @file main.cu
 * @brief em3d tests
 *
 * @note Step 1 (3D partition and grids). Each test runs on every 3D
 *       partition of the number of MPI processes (e.g. with 4 processes:
 *       4x1x1, 2x2x1, 1x2x2, ...), for all combinations of periodic
 *       boundaries and for several tile / guard cell layouts. Run with e.g.
 *
 *          ./mpgrun 8 ./zpic
 */

#include <iostream>
#include <cstdio>
#include <cstdint>
#include <vector>
#include <string>
#include <algorithm>

#include "core/gpu.cuh"
#include "parallel/mpi.hpp"
#include "parallel/partition.hpp"
#include "util/term.hpp"

#include "core/bounds.hpp"
#include "core/vec_types.cuh"
#include "grid/tiled3d.cuh"
#include "grid/tiled3d_vec3.cuh"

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
 *          gather( x, y, z ) and copy_to_gc()
 *       Also checks kernel3_x / y / z() (when there are guard cells on all
 *       sides) and x_shift_left() (up to gc.x.upper cells), comparing every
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
            float const exp_y = map( T, i, j, k, gx ) ? -2.0f * cell_value( gx, G ) : 0;
            CHECK( buf[ ( k * E.y + j ) * E.x + i ].y == exp_y, "tiled3d_vec3 copy_to_gc" );
        }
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

int main( int argc, char *argv[] ) {

    // Initialize the MPI environment
    mpi::init( & argc, & argv );

    // Initialize the gpu device
    gpu::parallel_init( MPI_COMM_WORLD );

    int errors = 0;
    errors += test_cart3d();
    errors += test_tiled3d();
    test_save();
    test_tiled_grid();

    if ( mpi::root() ) {
        std::cout << ansi::bold << ( errors ? ansi::red + "Some tests failed" : ansi::green + "All tests passed" )
                  << ansi::reset << std::endl;
    }

    // Finalize the MPI environment
    mpi::finalize();

    return errors != 0;
}
