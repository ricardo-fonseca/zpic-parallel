/**
 * @file test.cu
 * @brief em2d unit tests (built with `make test`)
 *
 * @note Each test runs on every 2D partition of the number of MPI processes
 *       (e.g. with 4 processes: 1x4, 2x2 and 4x1), for all combinations of
 *       periodic boundaries and for several tile / guard cell layouts. Run
 *       with e.g.
 *
 *          ./mpgrun 4 ./zpic_test
 *
 * @note Modelled on cuda-mpi/em3d/test.cu
 */

#include <iostream>
#include <cstdio>
#include <cstdint>
#include <vector>
#include <array>
#include <string>
#include <algorithm>
#include <cmath>
#include <cstring>
#include <memory>
#include <functional>
#include <map>
#include <filesystem>
#include <random>

#include "core/gpu.cuh"
#include "parallel/mpi.hpp"
#include "parallel/partition.hpp"
#include "util/term.hpp"

#include "core/bounds.hpp"
#include "core/vec_types.cuh"
#include "grid/tiled2d.cuh"
#include "grid/tiled2d_vec3.cuh"

#include "emf.hpp"
#include "filter.hpp"
#include "laser.hpp"
#include "current.hpp"
#include "part2d/particles.hpp"
#include "species.hpp"
#include "em2d.hpp"
#include "cathode.hpp"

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
 * @brief Calls f( dims ) for all 2D partitions of the MPI world size
 */
template< class F >
void for_all_partitions( F f ) {
    int const size = mpi::size();
    for( int dx = 1; dx <= size; dx++ ) {
        if ( size % dx ) continue;
        f( make_uint2( dx, size / dx ) );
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
 * @brief Tests mpi::cart2d
 *
 * @note Checks coordinates / rank ordering, all 8 neighbors, on_edge(),
 *       that grid_local() splits a grid exactly over all nodes and (1D
 *       partitions) the transposed partition
 */
int test_cart2d() {
    test_header( __func__ );
    int nconfig = 0;

    for_all_partitions( [&]( uint2 const dims ) {
    for( int p = 0; p < 4; p++ ) {
        int2 const per = make_int2( p & 1, (p >> 1) & 1 );
        mpi::cart2d part( dims, per );
        int2 const c  = part.get_coords();
        int const rank = part.get_rank();
        nconfig++;

        CHECK( part.coords_id() == rank, "coords_id %d, rank %d", part.coords_id(), rank );
        CHECK( part.get_rank_coords( c ) == rank, "get_rank_coords" );
        CHECK( rank == (int)( c.x * dims.y + c.y ), "row-major ordering" );

        for( int dy = -1; dy <= 1; dy++ ) for( int dx = -1; dx <= 1; dx++ ) {
            int const ex = wrap( c.x + dx, dims.x, per.x );
            int const ey = wrap( c.y + dy, dims.y, per.y );
            int const n  = part.get_neighbor( dx, dy );
            if ( ex < 0 || ey < 0 ) {
                CHECK( n == -1, "neighbor (%d,%d) should be -1, got %d", dx, dy, n );
            } else {
                CHECK( n >= 0 && part.get_coords_rank( n ) == make_int2( ex, ey ),
                       "neighbor (%d,%d) = %d", dx, dy, n );
            }
        }

        CHECK( part.on_edge( coord::cart2d::x, edge::lower ) == ( c.x == 0 ), "on_edge x lower" );
        CHECK( part.on_edge( coord::cart2d::x, edge::upper ) == ( c.x == (int) dims.x - 1 ), "on_edge x upper" );
        CHECK( part.on_edge( coord::cart2d::y, edge::lower ) == ( c.y == 0 ), "on_edge y lower" );
        CHECK( part.on_edge( coord::cart2d::y, edge::upper ) == ( c.y == (int) dims.y - 1 ), "on_edge y upper" );

        // grid_local(): every global cell must belong to exactly one node
        uint2 const g = make_uint2( dims.x + 3, dims.y + 2 );
        uint2 ls, lo;
        part.grid_local( g, ls, lo );
        std::vector<int> owned( (size_t) g.x * g.y, 0 );
        for( unsigned j = lo.y; j < lo.y + ls.y; j++ )
        for( unsigned i = lo.x; i < lo.x + ls.x; i++ )
            owned[ j * g.x + i ] = 1;
        MPI_Allreduce( MPI_IN_PLACE, owned.data(), static_cast<int>( owned.size() ), MPI_INT, MPI_SUM, part.get_comm() );
        bool exact = true;
        for( auto o : owned ) exact = exact && ( o == 1 );
        CHECK( exact, "grid_local does not split the grid exactly" );

        // Transposed partition (1D partitions only, used by the FFT code)
        if ( dims.x == 1 || dims.y == 1 ) {
            mpi::cart2d tpart( part, mpi::cart2d::transpose_t{} );
            int2 const tc = tpart.get_coords();
            CHECK( tpart.get_rank() == rank, "transposed rank" );
            CHECK( tc.x == c.y && tc.y == c.x, "transposed coordinates" );
            CHECK( tpart.dims.x == dims.y && tpart.dims.y == dims.x, "transposed dims" );
            CHECK( tpart.periodic.x == per.y && tpart.periodic.y == per.x, "transposed periodic" );
            CHECK( tpart.get_neighbor( 1, 0 ) == part.get_neighbor( 0, 1 ) &&
                   tpart.get_neighbor( 0, -1 ) == part.get_neighbor( -1, 0 ), "transposed neighbors" );
        }
    }});

    return test_result( __func__, nconfig );
}

/**
 * @brief Test configuration for tiled grids
 */
struct grid_config {
    uint2 pdims;                    ///< Partition dimensions
    int2 periodic;                  ///< Periodic boundaries
    uint2 ntiles;                   ///< Global number of tiles
    uint2 tile_dims;                ///< Tile dimensions
    bounds_2d<unsigned int> gc;     ///< Guard cells
};

/// @brief Value of global cell g on a G grid (unique, > 0)
int64_t cell_value( int2 const g, uint2 const G ) {
    return 1 + g.x + (int64_t) G.x * g.y;
}

/// @brief Distinct value for buffer position p of global tile t
int64_t buffer_value( int64_t const t, int64_t const p ) {
    return ( ( t * 7919 + p * 104729 ) % 1000003 ) + 1;
}

/**
 * @brief Model of a global grid extended with the guard cells beyond the
 *        global non-periodic edges, used by test_tiled2d_config()
 *
 * @note Along periodic directions there are no cells beyond the edges
 *       (coordinates are wrapped); along non-periodic directions the grid
 *       spans [-gc.lower, G + gc.upper), i.e. every tile buffer cell maps to
 *       exactly one cell of this grid. Reading a cell outside the extended
 *       grid returns 0.
 */
struct ext_grid {
    int n[2], lo[2], hi[2], per[2];
    std::vector<int64_t> v;

    ext_grid( uint2 const G, bounds_2d<unsigned int> const gc, int2 const periodic ) :
        n{ (int) G.x, (int) G.y },
        lo{ periodic.x ? 0 : (int) gc.x.lower, periodic.y ? 0 : (int) gc.y.lower },
        hi{ periodic.x ? 0 : (int) gc.x.upper, periodic.y ? 0 : (int) gc.y.upper },
        per{ periodic.x, periodic.y },
        v( (size_t) ( lo[0] + n[0] + hi[0] ) * ( lo[1] + n[1] + hi[1] ), 0 ) {}

    /// @brief Wraps (periodic) coordinate c along a, false if outside the extended grid
    bool canon( int & c, int const a ) const {
        if ( per[a] ) { c %= n[a]; if ( c < 0 ) c += n[a]; return true; }
        return c >= -lo[a] && c < n[a] + hi[a];
    }
    /// @brief true if (i,j) (wrapped) is inside the global grid
    bool inside( int i, int j ) const {
        return canon( i, 0 ) && canon( j, 1 ) && i >= 0 && i < n[0] && j >= 0 && j < n[1];
    }
    int64_t & at( int i, int j ) {
        canon( i, 0 ); canon( j, 1 );
        return v[ (size_t) ( j + lo[1] ) * ( lo[0] + n[0] + hi[0] ) + ( i + lo[0] ) ];
    }
    int64_t get( int i, int j ) const {
        if ( ! canon( i, 0 ) || ! canon( j, 1 ) ) return 0;
        return v[ (size_t) ( j + lo[1] ) * ( lo[0] + n[0] + hi[0] ) + ( i + lo[0] ) ];
    }
    /// @brief Calls f(i,j) for all cells of the extended grid
    template< class F > void for_all( F f ) const {
        for( int j = -lo[1]; j < n[1] + hi[1]; j++ ) for( int i = -lo[0]; i < n[0] + hi[0]; i++ ) f( i, j );
    }
};

/**
 * @brief Tests grid::tiled2d / grid::tiled2d_vec3 for one configuration
 *
 * @note Checks:
 *       1. scatter() + copy_to_gc(): every cell of every tile buffer (guard
 *          cells included) holds the value of the global cell it maps to
 *          (unchanged for guard cells outside a non-periodic boundary), and
 *          gather() returns the scattered data; also with an arbitrary
 *          (transposed) stride and a scale factor
 *       2. kernel3_x / y() [1,2,1], kernel3_xy() [2,1,-1] (asymmetric, to
 *          catch direction errors) and their upper_ext versions (which also
 *          compute the first upper guard column / row beyond non-periodic
 *          edges, where wall nodes are stored), comparing every cell of
 *          every tile buffer with a model of the global grid extended with
 *          the guard cells beyond the non-periodic edges
 *       3. x_shift_left(), by 1 up to gc.x.upper cells (guard cells outside
 *          non-periodic edges are not checked, see grid::tiled2d)
 *       4. add_from_gc(): with every buffer cell set to a distinct value,
 *          each cell ends up with the sum of all buffer cells (in all tiles,
 *          on all nodes) that map to it. This is also checked for the guard
 *          cells beyond non-periodic edges, on the tile that owns them (the
 *          tile at that edge whose interior contains the cell along the
 *          other direction, or the corner tile), since the current boundary
 *          conditions fold these values back into the domain
 *       5. tiled2d_vec3 scatter( x, y, z, scale ), gather( fc ),
 *          gather( x, y, z ), copy_to_gc() and add_from_gc() (all 3
 *          components)
 */
void test_tiled2d_config( grid_config const & c ) {
    mpi::cart2d part( c.pdims, c.periodic );
    grid::tiled2d<int64_t> g( c.ntiles, c.tile_dims, c.gc, part );

    uint2 const G  = g.get_global_dims();
    uint2 const L  = g.get_local_dims();
    uint2 const lt = g.get_local_ntiles();
    uint2 const ts = g.get_local_tile_start();
    uint2 const E  = g.tile_ext_dims;
    uint2 const GT = c.ntiles;
    int2 const gl  = make_int2( c.gc.x.lower, c.gc.y.lower );
    int2 const l0  = make_int2( ts.x * c.tile_dims.x, ts.y * c.tile_dims.y );
    size_t const tile_vol = g.tile_vol;

    // Extended global cell (wrapped) that position (i,j) of the buffer of global tile T maps to
    auto map = [&]( uint2 const T, int const i, int const j ) {
        int2 m = make_int2( (int)( T.x * c.tile_dims.x ) + i - gl.x, (int)( T.y * c.tile_dims.y ) + j - gl.y );
        if ( c.periodic.x ) m.x = wrap( m.x, G.x, 1 );
        if ( c.periodic.y ) m.y = wrap( m.y, G.y, 1 );
        return m;
    };

    // Tile T owns buffer position (i,j): interior, or beyond a non-periodic
    // global edge on the tile at that edge
    auto owned = [&]( uint2 const T, int const i, int const j ) {
        auto own = []( int l, int gcl, int dim, unsigned t, unsigned nt, int per ) {
            if ( l >= gcl && l < gcl + dim ) return true;
            if ( per ) return false;
            return ( l < gcl && t == 0 ) || ( l >= gcl + dim && t == nt - 1 );
        };
        return own( i, gl.x, c.tile_dims.x, T.x, GT.x, c.periodic.x ) &&
               own( j, gl.y, c.tile_dims.y, T.y, GT.y, c.periodic.y );
    };

    // Host copy of the tiled grid buffer
    std::vector<int64_t> h_buffer( g.buffer_size() );
    auto local_tid = [&]( unsigned tx, unsigned ty ) {
        return ty * (size_t) lt.x + tx;
    };

    // Model of the grid values
    ext_grid cur( G, c.gc, c.periodic );

    // Checks every cell of every local tile buffer (guard cells included)
    // against the model. If `outside` is false, guard cells outside a
    // non-periodic boundary are not checked
    auto check_buffer = [&]( char const * what, bool const outside = true ) {
        gpu::device::memcpy_tohost( h_buffer.data(), g.buffer(), h_buffer.size() );
        int fails = 0;
        for( unsigned ty = 0; ty < lt.y; ty++ ) for( unsigned tx = 0; tx < lt.x; tx++ ) {
            int64_t const * buf = & h_buffer[ local_tid( tx, ty ) * tile_vol ];
            uint2 const T = make_uint2( ts.x + tx, ts.y + ty );
            for( unsigned j = 0; j < E.y; j++ ) for( unsigned i = 0; i < E.x; i++ ) {
                int2 const m = map( T, i, j );
                if ( ! outside && ! cur.inside( m.x, m.y ) ) continue;
                int64_t const v = buf[ j * E.x + i ];
                int64_t const expected = cur.get( m.x, m.y );
                if ( v != expected ) {
                    if ( fails < 3 ) CHECK( false, "%s: tile (%u,%u) pos (%u,%u) global (%d,%d): %ld, expected %ld",
                        what, T.x, T.y, i, j, m.x, m.y, (long) v, (long) expected );
                    fails++;
                }
            }
        }
        CHECK( fails == 0, "%s: %d cells differ", what, fails );
    };

    // --- 1. scatter + copy_to_gc, gather ---
    size_t const ncells = (size_t) L.x * L.y;
    std::vector<int64_t> h_in( ncells ), h_out( ncells ), h_t( ncells );
    for( unsigned j = 0; j < L.y; j++ ) for( unsigned i = 0; i < L.x; i++ ) {
        h_in[ j * L.x + i ] = cell_value( make_int2( l0.x + i, l0.y + j ), G );
        h_t [ i * L.y + j ] = h_in[ j * L.x + i ];      // transposed layout
    }
    cur.for_all( [&]( int i, int j ) {
        cur.at( i, j ) = cur.inside( i, j ) ? cell_value( make_int2( i, j ), G ) : 0;
    });

    int64_t * d_data = gpu::device::malloc<int64_t>( ncells );
    int64_t * d_t    = gpu::device::malloc<int64_t>( ncells );
    gpu::host::memcpy_todevice( d_data, h_in.data(), ncells );
    gpu::host::memcpy_todevice( d_t, h_t.data(), ncells );

    g.zero();
    CHECK( g.scatter( d_data ) == ncells, "scatter size" );
    check_buffer( "scatter / copy_to_gc" );

    g.gather( d_data );
    gpu::device::memcpy_tohost( h_out.data(), d_data, ncells );
    CHECK( h_out == h_in, "gather" );

    // Arbitrary stride (transposed layout) and scale factor
    uint2 const tstride = make_uint2( L.y, 1 );
    {
        ext_grid const ref = cur;
        cur.for_all( [&]( int i, int j ) { cur.at( i, j ) = 3 * ref.get( i, j ); } );
        g.scatter( d_t, int64_t(3), tstride );
        check_buffer( "scatter( scale, stride )" );

        cur = ref;
        g.scatter( d_t, tstride );
        check_buffer( "scatter( stride )" );

        gpu::device::zero( d_t, ncells );
        g.gather( d_t, tstride );
        gpu::device::memcpy_tohost( h_out.data(), d_t, ncells );
        CHECK( h_out == h_t, "gather( stride )" );
    }

    // --- 2. Filters ---
    bool const has_x = c.gc.x.lower > 0 && c.gc.x.upper > 0;
    bool const has_y = c.gc.y.lower > 0 && c.gc.y.upper > 0;

    // Applies a 3 point kernel w = [a,b,c] along x (mask 1), y (mask 2) or
    // both (mask 3, separable) to the model, on the interior cells and, with
    // `ext`, on the first upper column / row beyond non-periodic edges
    auto model_kernel3 = [&]( unsigned const mask, int64_t const a, int64_t const b, int64_t const cc, bool const ext ) {
        int64_t const w[3] = { a, b, cc };
        int const nx = G.x + ( ( ext && ! c.periodic.x ) ? 1 : 0 );
        int const ny = G.y + ( ( ext && ! c.periodic.y ) ? 1 : 0 );
        ext_grid const ref = cur;
        for( int j = 0; j < ny; j++ ) for( int i = 0; i < nx; i++ ) {
            int64_t s = 0;
            for( int q = -1; q <= 1; q++ ) for( int p = -1; p <= 1; p++ ) {
                if ( ! ( mask & 1 ) && p != 0 ) continue;
                if ( ! ( mask & 2 ) && q != 0 ) continue;
                int64_t const wx = ( mask & 1 ) ? w[ p + 1 ] : 1;
                int64_t const wy = ( mask & 2 ) ? w[ q + 1 ] : 1;
                s += wx * wy * ref.get( i + p, j + q );
            }
            cur.at( i, j ) = s;
        }
    };

    if ( has_x ) {
        g.kernel3_x( 1, 2, 1 );
        model_kernel3( 1, 1, 2, 1, false );
        check_buffer( "kernel3_x" );
    }
    if ( has_y ) {
        g.kernel3_y( 1, 2, 1 );
        model_kernel3( 2, 1, 2, 1, false );
        check_buffer( "kernel3_y" );
    }
    if ( has_x && has_y ) {
        g.kernel3_xy( 2, 1, -1 );
        model_kernel3( 3, 2, 1, -1, false );
        check_buffer( "kernel3_xy" );
    }

    // upper_ext versions
    if ( has_x && c.gc.x.upper >= 2 && c.gc.y.upper >= 1 ) {
        g.kernel3_x( 2, 1, -1, true );
        model_kernel3( 1, 2, 1, -1, true );
        check_buffer( "kernel3_x( upper_ext )" );
    }
    if ( has_y && c.gc.y.upper >= 2 && c.gc.x.upper >= 1 ) {
        g.kernel3_y( -1, 1, 2, true );
        model_kernel3( 2, -1, 1, 2, true );
        check_buffer( "kernel3_y( upper_ext )" );
    }
    if ( has_x && has_y && c.gc.x.upper >= 2 && c.gc.y.upper >= 2 ) {
        g.kernel3_xy( 1, -1, 2, true );
        model_kernel3( 3, 1, -1, 2, true );
        check_buffer( "kernel3_xy( upper_ext )" );
    }

    // --- 3. Left shifts along x, by 1 up to gc.x.upper cells ---
    for( unsigned shift = 1; shift <= c.gc.x.upper; shift++ ) {
        g.x_shift_left( shift );
        ext_grid const ref = cur;
        cur.for_all( [&]( int i, int j ) { cur.at( i, j ) = ref.get( i + shift, j ); } );
        check_buffer( "x_shift_left", false );
    }

    // --- 4. add_from_gc ---
    // Expected values: sum over all global tiles / buffer positions mapping
    // to each cell of the extended grid
    ext_grid sum( G, c.gc, c.periodic );
    for( unsigned ty = 0; ty < GT.y; ty++ ) for( unsigned tx = 0; tx < GT.x; tx++ ) {
        int64_t const tid = ty * GT.x + tx;
        for( unsigned j = 0; j < E.y; j++ ) for( unsigned i = 0; i < E.x; i++ ) {
            int2 const m = map( make_uint2( tx, ty ), i, j );
            sum.at( m.x, m.y ) += buffer_value( tid, j * E.x + i );
        }
    }

    for( unsigned ty = 0; ty < lt.y; ty++ ) for( unsigned tx = 0; tx < lt.x; tx++ ) {
        int64_t * buf = & h_buffer[ local_tid( tx, ty ) * tile_vol ];
        int64_t const tid = ( ts.y + ty ) * GT.x + ts.x + tx;
        for( unsigned p = 0; p < E.x * E.y; p++ ) buf[p] = buffer_value( tid, p );
    }
    gpu::host::memcpy_todevice( g.buffer(), h_buffer.data(), h_buffer.size() );

    g.add_from_gc();

    // Owned buffer positions (interior and beyond non-periodic edges)
    {
        gpu::device::memcpy_tohost( h_buffer.data(), g.buffer(), h_buffer.size() );
        int fails = 0;
        for( unsigned ty = 0; ty < lt.y; ty++ ) for( unsigned tx = 0; tx < lt.x; tx++ ) {
            int64_t const * buf = & h_buffer[ local_tid( tx, ty ) * tile_vol ];
            uint2 const T = make_uint2( ts.x + tx, ts.y + ty );
            for( unsigned j = 0; j < E.y; j++ ) for( unsigned i = 0; i < E.x; i++ ) {
                if ( ! owned( T, i, j ) ) continue;
                int2 const m = map( T, i, j );
                int64_t const v = buf[ j * E.x + i ];
                if ( v != sum.get( m.x, m.y ) ) {
                    if ( fails < 3 ) CHECK( false, "add_from_gc: tile (%u,%u) pos (%u,%u) global (%d,%d): %ld, expected %ld",
                        T.x, T.y, i, j, m.x, m.y, (long) v, (long) sum.get( m.x, m.y ) );
                    fails++;
                }
            }
        }
        CHECK( fails == 0, "add_from_gc: %d cells differ", fails );
    }

    g.gather( d_data );
    gpu::device::memcpy_tohost( h_out.data(), d_data, ncells );
    {
        size_t bad = 0;
        for( unsigned j = 0; j < L.y; j++ ) for( unsigned i = 0; i < L.x; i++ )
            bad += h_out[ j * L.x + i ] != sum.get( l0.x + i, l0.y + j );
        CHECK( bad == 0, "add_from_gc / gather: %zu cells differ", bad );
    }

    gpu::device::free( d_t );
    gpu::device::free( d_data );

    // --- 5. tiled2d_vec3 ---
    grid::tiled2d_vec3<float> v( c.ntiles, c.tile_dims, c.gc, part );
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
    CHECK( ok, "tiled2d_vec3 scatter / gather" );

    // Guard cells of the vec3 grid (all components)
    std::vector<float3> h_vbuffer( v.buffer_size() );
    gpu::device::memcpy_tohost( h_vbuffer.data(), v.buffer(), h_vbuffer.size() );
    {
        size_t bad = 0;
        for( unsigned ty = 0; ty < lt.y; ty++ ) for( unsigned tx = 0; tx < lt.x; tx++ ) {
            float3 const * buf = & h_vbuffer[ local_tid( tx, ty ) * v.tile_vol ];
            uint2 const T = make_uint2( ts.x + tx, ts.y + ty );
            for( unsigned j = 0; j < E.y; j++ ) for( unsigned i = 0; i < E.x; i++ ) {
                int2 const m = map( T, i, j );
                float const cv = cur.inside( m.x, m.y ) ? cell_value( m, G ) : 0;
                float3 const val = buf[ j * E.x + i ];
                bad += ! ( val.x == 2.0f * cv && val.y == -2.0f * cv && val.z == cv );
            }
        }
        CHECK( bad == 0, "tiled2d_vec3 copy_to_gc: %zu cells differ", bad );
    }

    // add_from_gc of the vec3 grid (distinct values on every component of
    // every buffer cell; all sums are exact in single precision)
    {
        auto comp_value = []( int64_t const bv, int const fc ) -> int64_t {
            return ( fc == 0 ) ? bv : ( ( fc == 1 ) ? -bv : ( bv * 3 ) % 1001 + 1 );
        };

        for( unsigned ty = 0; ty < lt.y; ty++ ) for( unsigned tx = 0; tx < lt.x; tx++ ) {
            float3 * buf = & h_vbuffer[ local_tid( tx, ty ) * v.tile_vol ];
            int64_t const tid = ( ts.y + ty ) * GT.x + ts.x + tx;
            for( unsigned p = 0; p < E.x * E.y; p++ ) {
                int64_t const bv = buffer_value( tid, p );
                buf[p] = make_float3( comp_value( bv, 0 ), comp_value( bv, 1 ), comp_value( bv, 2 ) );
            }
        }
        gpu::host::memcpy_todevice( v.buffer(), h_vbuffer.data(), h_vbuffer.size() );

        // Expected values, per component
        std::array< ext_grid, 3 > vsum{ ext_grid( G, c.gc, c.periodic ), ext_grid( G, c.gc, c.periodic ), ext_grid( G, c.gc, c.periodic ) };
        for( unsigned ty = 0; ty < GT.y; ty++ ) for( unsigned tx = 0; tx < GT.x; tx++ ) {
            int64_t const tid = ty * GT.x + tx;
            for( unsigned j = 0; j < E.y; j++ ) for( unsigned i = 0; i < E.x; i++ ) {
                int2 const m = map( make_uint2( tx, ty ), i, j );
                int64_t const bv = buffer_value( tid, j * E.x + i );
                for( int fc = 0; fc < 3; fc++ ) vsum[fc].at( m.x, m.y ) += comp_value( bv, fc );
            }
        }

        v.add_from_gc();

        gpu::device::memcpy_tohost( h_vbuffer.data(), v.buffer(), h_vbuffer.size() );
        size_t bad = 0;
        for( unsigned ty = 0; ty < lt.y; ty++ ) for( unsigned tx = 0; tx < lt.x; tx++ ) {
            float3 const * buf = & h_vbuffer[ local_tid( tx, ty ) * v.tile_vol ];
            uint2 const T = make_uint2( ts.x + tx, ts.y + ty );
            for( unsigned j = 0; j < E.y; j++ ) for( unsigned i = 0; i < E.x; i++ ) {
                if ( ! owned( T, i, j ) ) continue;
                int2 const m = map( T, i, j );
                float3 const val = buf[ j * E.x + i ];
                bad += ( val.x != vsum[0].get( m.x, m.y ) ) || ( val.y != vsum[1].get( m.x, m.y ) ) ||
                       ( val.z != vsum[2].get( m.x, m.y ) );
            }
        }
        CHECK( bad == 0, "tiled2d_vec3 add_from_gc: %zu cells differ", bad );
    }

    gpu::device::free( d_z );
    gpu::device::free( d_y );
    gpu::device::free( d_x );
}

/**
 * @brief Tests grid::tiled2d / grid::tiled2d_vec3 on all partitions,
 *        periodic boundaries and several tile / guard cell layouts
 *
 * @note Two tile counts are used: an uneven number of tiles per node (at
 *       least 1), and exactly 1 tile per node (with a single node along a
 *       periodic direction the tile is its own neighbor)
 */
int test_tiled2d() {
    test_header( __func__ );

    // Guard cells (lower + upper must not exceed the tile size)
    struct layout { uint2 dims; bounds_2d<unsigned int> gc; };
    layout const layouts[] = {
        { make_uint2( 4, 3 ), bounds_2d<unsigned int>( { 1, 2 }, { 1, 2 } ) },  // em2d Yee layout, all upper_ext filters
        { make_uint2( 3, 5 ), bounds_2d<unsigned int>( { 2, 1 }, { 1, 3 } ) },  // kernel3_y upper_ext only
        { make_uint2( 3, 2 ), bounds_2d<unsigned int>( { 0, 1 }, { 1, 0 } ) },  // no filters
        { make_uint2( 2, 2 ), bounds_2d<unsigned int>( 0 ) },
    };

    int nconfig = 0;
    for_all_partitions( [&]( uint2 const dims ) {
        for( int p = 0; p < 4; p++ ) for( auto const & l : layouts ) for( int nt = 0; nt < 2; nt++ ) {
            grid_config c;
            c.pdims     = dims;
            c.periodic  = make_int2( p & 1, (p >> 1) & 1 );
            c.ntiles    = nt ? make_uint2( dims.x, dims.y ) : make_uint2( dims.x + 2, dims.y + 1 );
            c.tile_dims = l.dims;
            c.gc        = l.gc;
            test_tiled2d_config( c );
            nconfig++;
        }
    });

    return test_result( __func__, nconfig );
}

/**
 * @brief Saves a tiled2d grid and one component of a tiled2d_vec3 grid
 *
 * @note Writes "test2d.zdf" and "vec2d-y-000000.zdf", on a partition split
 *       along x and y (MPI_Dims_create()) with an uneven number of tiles per
 *       node. Both hold 1 + i + nx * j (the vec3 file with a minus sign),
 *       see check_save.py
 */
void test_save() {
    test_header( __func__ );

    int pd[2] = { 0, 0 };
    MPI_Dims_create( mpi::size(), 2, pd );
    uint2 const pdims = make_uint2( pd[0], pd[1] );

    mpi::cart2d part( pdims );
    bounds_2d<unsigned int> gc; gc.x = {1,2}; gc.y = {1,2};
    uint2 const ntiles    = make_uint2( pdims.x + 1, pdims.y + 2 );
    uint2 const tile_dims = make_uint2( 4, 3 );

    grid::tiled2d<float> g( ntiles, tile_dims, gc, part );
    uint2 const L  = g.get_local_dims(), G = g.get_global_dims();
    uint2 const l0 = make_uint2( g.get_local_tile_start().x * tile_dims.x, g.get_local_tile_start().y * tile_dims.y );

    size_t const ncells = (size_t) L.x * L.y;
    std::vector<float> h_in( ncells );
    for( unsigned j = 0; j < L.y; j++ ) for( unsigned i = 0; i < L.x; i++ )
        h_in[ j * L.x + i ] = 1 + ( l0.x + i ) + G.x * ( l0.y + j );
    float * d_in = gpu::device::malloc<float>( ncells );
    gpu::host::memcpy_todevice( d_in, h_in.data(), ncells );

    g.scatter( d_in );
    g.name = "test2d";
    g.save( "test2d.zdf" );

    grid::tiled2d_vec3<float> v( ntiles, tile_dims, gc, part );
    v.scatter( d_in, d_in, d_in, -1.0f );

    zdf::grid_axis axis[2];
    char const * names[] = { "x", "y" };
    for( int i = 0; i < 2; i++ ) {
        axis[i] = zdf::grid_axis {
            .name  = (char *) names[i],
            .min   = 0.0,
            .max   = 1.0 * ( i == 0 ? G.x : G.y ),
            .label = (char *) names[i],
            .units = (char *) "c/\\omega_n"
        };
    }
    zdf::grid_info info = {
        .name  = (char *) "vec2d-y",
        .label = (char *) "V_y",
        .units = (char *) "a.u.",
        .axis  = axis
    };
    zdf::iteration iter = { .n = 0, .t = 0, .time_units = (char *) "1/\\omega_n" };
    v.save( fcomp::y, info, iter, "." );

    gpu::device::free( d_in );

    if ( mpi::root() ) std::cout << "  partition " << pdims << ", wrote test2d.zdf and vec2d-y-000000.zdf\n";
}

// -----------------------------------------------------------------------------
// Particles: tile counts and tile sort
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
 * @note About 7/16 of the particles have moved out of the tile (cell index
 *       -1 or tile_dims along some direction), so that all 9 directions
 *       occur. u holds a unique particle id (u.x), the global tile id (u.y)
 *       and `j` (u.z)
 */
part2d::particle_t test_particle( int const gtid, int const j, uint2 const tile_dims ) {
    uint32_t const h0 = hash32( 0x9e3779b9U * ( gtid + 1 ) + 3 * j );
    uint32_t const h1 = hash32( h0 ^ 0x5bd1e995U );
    auto coord = [&]( uint32_t h, unsigned n ) -> int {
        // ~ 1/4 of the particles leave the tile along each direction
        if ( h & 3 ) return h % n;
        return ( h & 4 ) ? int(n) : -1;
    };
    part2d::particle_t p;
    p.ix = make_int2( coord( h0, tile_dims.x ), coord( h1, tile_dims.y ) );
    p.x  = make_float2( ( ( h0 >> 20 ) & 0xff ) / 256.f - 0.5f,
                        ( ( h1 >> 20 ) & 0xff ) / 256.f - 0.5f );
    p.u  = make_float3( float( gtid * 1024 + j ), float( gtid ), float( j ) );
    return p;
}

/**
 * @brief Expected edge tile layout (independent of part_tiles2d.cuh)
 *
 * @note Edge tiles are grouped by direction (dir = (dy+1)*3 + (dx+1), local
 *       direction 4 excluded) and indexed by the tile coordinate along the
 *       direction with no shift (corners have a single tile)
 */
struct test_edge_layout {
    int start[9];
    int size[9];
    int total;
    int2 n;

    test_edge_layout( uint2 const ntiles ) : n( make_int2( ntiles.x, ntiles.y ) ) {
        total = 0;
        for( int dir = 0; dir < 9; dir++ ) {
            int const d[2] = { dir % 3 - 1, dir / 3 - 1 };
            int sz = 1;
            if ( d[0] == 0 ) sz *= n.x;
            if ( d[1] == 0 ) sz *= n.y;
            if ( dir == 4 ) sz = 0;
            start[dir] = total; size[dir] = sz; total += sz;
        }
    }

    /// @brief Edge tile index (relative to the first edge tile) for local tile coordinates c and node shift s
    int index( int2 const c, int2 const s ) const {
        int const dir = ( s.y + 1 ) * 3 + ( s.x + 1 );
        int k = 0;
        if ( s.x == 0 ) k = c.x;
        if ( s.y == 0 ) k = c.y;
        return start[ dir ] + k;
    }
};

/**
 * @brief Global tile ownership (all nodes)
 */
struct test_tile_owner {
    std::vector<int> all_info;      // per rank: local tile start (x,y), local ntiles (x,y)
    std::vector<int> owner, owner_lid;
    std::vector<int2> owner_lc;
    int gn[2];

    test_tile_owner( mpi::cart2d & parallel, uint2 const global_ntiles, uint2 & lnt, uint2 & lstart ) {
        int const size = parallel.get_size();
        parallel.grid_local( global_ntiles, lnt, lstart );
        all_info.resize( 4 * size );
        int const info[4] = { (int) lstart.x, (int) lstart.y, (int) lnt.x, (int) lnt.y };
        MPI_Allgather( info, 4, MPI_INT, all_info.data(), 4, MPI_INT, parallel.get_comm() );

        gn[0] = global_ntiles.x; gn[1] = global_ntiles.y;
        int const G = gn[0] * gn[1];
        owner.resize( G ); owner_lid.resize( G ); owner_lc.resize( G );
        for( int r = 0; r < size; r++ ) {
            int const * in = &all_info[ 4 * r ];
            for( int j = 0; j < in[3]; j++ ) for( int i = 0; i < in[2]; i++ ) {
                int const t = gtid( make_int2( in[0] + i, in[1] + j ) );
                owner[t] = r;
                owner_lc[t] = make_int2( i, j );
                owner_lid[t] = j * in[2] + i;
            }
        }
    }

    int gtid( int2 const g ) const { return g.y * gn[0] + g.x; }
    /// @brief Local number of tiles of rank r along axis a
    int lnt( int const r, int const a ) const { return all_info[ 4 * r + 2 + a ]; }
};

/**
 * @brief Tests the first stage of the 2D tile sort for a single configuration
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
void test_part_counts_config( uint2 const pdims, int2 const pperiodic, int2 const periodic,
    uint2 const global_ntiles, uint2 const tile_dims ) {

    mpi::cart2d parallel( pdims, pperiodic );
    int const rank = parallel.get_rank();

    uint2 lnt, lstart;
    test_tile_owner const own( parallel, global_ntiles, lnt, lstart );
    int const G = global_ntiles.x * global_ntiles.y;

    int const nlocal = lnt.x * lnt.y;
    test_edge_layout const edge( lnt );
    int const nall = nlocal + edge.total;

    CHECK( part2d::local_tiles( lnt ) == nlocal, "local_tiles" );
    CHECK( part2d::msg_tiles( lnt ) == edge.total, "msg_tiles %d, expected %d", part2d::msg_tiles( lnt ), edge.total );
    for( int dir = 0; dir < 9; dir++ ) {
        int2 const n = make_int2( lnt.x, lnt.y );
        CHECK( part2d::edge_ntiles( dir, n ) == edge.size[dir], "edge_ntiles( %d )", dir );
        CHECK( part2d::edge_tile_start( dir, n ) == edge.start[dir], "edge_tile_start( %d )", dir );
    }

    // Local particle data
    std::vector<int> h_np( nall, 0 ), h_off( nall, 0 );
    std::vector< part2d::particle_t > h_part;
    for( int lid = 0; lid < nlocal; lid++ ) {
        int const t = own.gtid( make_int2( lstart.x + lid % lnt.x, lstart.y + lid / lnt.x ) );
        h_off[lid] = h_part.size();
        h_np[lid]  = test_tile_np( t );
        for( int j = 0; j < h_np[lid]; j++ ) h_part.push_back( test_particle( t, j, tile_dims ) );
    }
    int const np_local = h_part.size();
    for( int i = nlocal; i < nall; i++ ) h_off[i] = np_local;

    // Expected values
    std::vector<int> exp_npt( 9 * nlocal, 0 ), exp_nidx( nlocal, 0 );
    std::vector< std::vector<int> > exp_idx( nlocal );
    std::vector<int> exp_new_np( nall, 0 );     // particles from this node only
    std::vector<int> exp_final( nlocal, 0 );    // particles from all nodes
    int exp_send[9] = {0}, exp_recv[9] = {0};
    int exp_max = 0;
    uint64_t exp_global = 0;

    int const gn[2]  = { (int) global_ntiles.x, (int) global_ntiles.y };
    int const pd[2]  = { (int) pdims.x, (int) pdims.y };
    int const per[2] = { periodic.x, periodic.y };
    int const td[2]  = { (int) tile_dims.x, (int) tile_dims.y };

    for( int t = 0; t < G; t++ ) {
        int const g[2] = { t % gn[0], t / gn[0] };
        int const o = own.owner[t];
        int const np = test_tile_np( t );
        exp_global += np;
        if ( o == rank && np > exp_max ) exp_max = np;

        for( int j = 0; j < np; j++ ) {
            part2d::particle_t const p = test_particle( t, j, tile_dims );
            int const ix[2] = { p.ix.x, p.ix.y };
            int s[2], dg[2];
            bool dropped = false;
            for( int a = 0; a < 2; a++ ) {
                s[a] = ( ix[a] >= td[a] ) - ( ix[a] < 0 );
                dg[a] = g[a] + s[a];
                if ( dg[a] < 0 || dg[a] >= gn[a] ) {
                    if ( per[a] ) dg[a] = ( dg[a] + gn[a] ) % gn[a];
                    else dropped = true;
                }
            }
            int const dir = ( s[1] + 1 ) * 3 + ( s[0] + 1 );

            if ( o == rank ) {
                int const lid = own.owner_lid[t];
                exp_npt[ 9 * lid + dir ]++;
                if ( dir != 4 ) { exp_nidx[lid]++; exp_idx[lid].push_back( j ); }
            }
            if ( dropped ) continue;

            int const dt = own.gtid( make_int2( dg[0], dg[1] ) );
            if ( own.owner[dt] == rank ) exp_final[ own.owner_lid[dt] ]++;

            if ( o == rank ) {
                if ( own.owner[dt] == rank ) {
                    exp_new_np[ own.owner_lid[dt] ]++;
                } else {
                    // Node shift and local coordinates (on the source node)
                    int const c[2] = { own.owner_lc[t].x, own.owner_lc[t].y };
                    int rs[2], dc[2];
                    for( int a = 0; a < 2; a++ ) {
                        int const n = own.lnt( o, a );
                        dc[a] = c[a] + s[a];
                        if ( pd[a] == 1 ) { dc[a] = ( dc[a] + n ) % n; rs[a] = 0; }
                        else rs[a] = ( dc[a] >= n ) - ( dc[a] < 0 );
                    }
                    int const rdir = ( rs[1] + 1 ) * 3 + ( rs[0] + 1 );
                    CHECK( rdir != 4, "particle leaving node with no node shift" );
                    exp_new_np[ nlocal + edge.index( make_int2( dc[0], dc[1] ), make_int2( rs[0], rs[1] ) ) ]++;
                    exp_send[ rdir ]++;
                }
            } else if ( own.owner[dt] == rank ) {
                // Incoming particle, direction seen from the destination node
                int const c[2] = { own.owner_lc[dt].x, own.owner_lc[dt].y };
                int rs[2];
                for( int a = 0; a < 2; a++ ) {
                    int const n = own.lnt( rank, a );
                    int const sc = c[a] - s[a];
                    rs[a] = ( pd[a] == 1 ) ? 0 : ( sc >= n ) - ( sc < 0 );
                }
                exp_recv[ ( rs[1] + 1 ) * 3 + ( rs[0] + 1 ) ]++;
            }
        }
    }

    // Particle buffer
    uint32_t const max_part = np_local + 64;
    part2d::particles part( global_ntiles, tile_dims, max_part, parallel, periodic );
    CHECK( part.get_local_ntiles() == lnt, "local ntiles" );
    CHECK( part.get_local_tile_start() == lstart, "local tile start" );

    {
        auto v = part.view();
        std::vector<int2> h_ix( np_local );
        std::vector<float2> h_x( np_local );
        std::vector<float3> h_u( np_local );
        for( int i = 0; i < np_local; i++ ) { h_ix[i] = h_part[i].ix; h_x[i] = h_part[i].x; h_u[i] = h_part[i].u; }
        if ( np_local > 0 ) {
            gpu::host::memcpy_todevice( v.ix, h_ix.data(), np_local );
            gpu::host::memcpy_todevice( v.x,  h_x.data(),  np_local );
            gpu::host::memcpy_todevice( v.u,  h_u.data(),  np_local );
        }
        gpu::host::memcpy_todevice( v.tile_np, h_np.data(), nall );
        gpu::host::memcpy_todevice( v.tile_offset, h_off.data(), nall );
    }

    // Local boundaries
    {
        auto const bnd = part.get_local_bnd();
        int2 const c = parallel.get_coords();
        int const cc[2] = { c.x, c.y };
        part2d::bnd_t::type const lo[2] = { bnd.x.lower, bnd.y.lower };
        part2d::bnd_t::type const up[2] = { bnd.x.upper, bnd.y.upper };
        for( int a = 0; a < 2; a++ ) {
            part2d::bnd_t::type el, eu;
            if ( pd[a] == 1 ) {
                el = eu = per[a] ? part2d::bnd_t::periodic : part2d::bnd_t::none;
            } else {
                el = ( per[a] || cc[a] > 0 ) ? part2d::bnd_t::comm : part2d::bnd_t::none;
                eu = ( per[a] || cc[a] < pd[a] - 1 ) ? part2d::bnd_t::comm : part2d::bnd_t::none;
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
    part2d::particle_sort sort( lnt, max_part, parallel, periodic );
    for( int dir = 0; dir < 9; dir++ ) {
        int sx, sy;
        part2d::edge_shift_dir( dir, sx, sy );
        CHECK( part2d::edge_dir_shift( sx, sy ) == dir, "edge_dir_shift / edge_shift_dir" );
    }

    sort.reset();
    part2d::bnd_check( part.view(), sort.view(), part.get_local_bnd() );
    sort.exchange_np();

    // Check bnd_check() / exchange_np() results
    {
        auto sv = sort.view();
        std::vector<int> h_npt( 9 * nlocal ), h_nidx( nlocal ), h_new_np( nall ), h_idx( np_local + 1 );
        gpu::device::memcpy_tohost( h_npt.data(), sv.npt, 9 * nlocal );
        gpu::device::memcpy_tohost( h_nidx.data(), sv.nidx, nlocal );
        gpu::device::memcpy_tohost( h_new_np.data(), sv.new_np, nall );
        if ( np_local > 0 ) gpu::device::memcpy_tohost( h_idx.data(), sv.idx, np_local );

        int bad_npt = 0, bad_idx = 0, bad_new = 0;
        for( int i = 0; i < 9 * nlocal; i++ ) bad_npt += ( h_npt[i] != exp_npt[i] );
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

        int h_send[9], h_recv[9];
        gpu::device::memcpy_tohost( h_send, sort.send.d_msg_np, 9 );
        gpu::device::memcpy_tohost( h_recv, sort.recv.d_msg_np, 9 );
        for( int dir = 0; dir < 9; dir++ ) {
            CHECK( h_send[dir] == exp_send[dir], "send msg_np[%d] = %d, expected %d", dir, h_send[dir], exp_send[dir] );
            CHECK( h_recv[dir] == exp_recv[dir], "recv msg_np[%d] = %d, expected %d", dir, h_recv[dir], exp_recv[dir] );
        }
    }

    // Check update_tile_info(), without and with extra space
    part2d::particles tmp( global_ntiles, tile_dims, max_part, parallel, periodic );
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
        uint32_t const total = part2d::update_tile_info( tmp.view(), sort, dev_np, scan_tmp, scan_bytes, use_extra ? d_extra : nullptr );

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
        if ( periodic.x && periodic.y )
            CHECK( fin == exp_global, "particles not conserved (%lu, %lu)", (unsigned long) fin, (unsigned long) exp_global );
    }

    gpu::device::free( d_extra );
}

/**
 * @brief Tests the first stage of the 2D tile sort (bnd_check(),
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

    uint2 const tile_dims = make_uint2( 3, 2 );

    for_all_partitions( [&]( uint2 const dims ) {
        for( int p = 0; p < 4; p++ ) for( int q = 0; q < 2; q++ ) for( int g = 0; g < 2; g++ ) {
            int2 const per  = make_int2( p & 1, (p >> 1) & 1 );
            int2 const pper = q ? make_int2( 1, 1 ) : per;
            uint2 const ntiles = g ? make_uint2( 2 * dims.x + 1, dims.y ) :
                                     make_uint2( dims.x + 2, dims.y + 1 );
            test_part_counts_config( dims, pper, per, ntiles, tile_dims );
            nconfig++;
        }
    });

    return test_result( __func__, nconfig );
}

/**
 * @brief New cell index of particle `id` for test iteration `iter`
 *
 * @note About 7/16 of the particles leave their tile, in all 9 directions
 */
__host__ __device__
int2 test_move_ix( int const id, int const iter, uint2 const tile_dims ) {
    uint32_t const h0 = hash32( 0x85ebca6bU * ( id + 1 ) + 0xc2b2ae35U * iter );
    uint32_t const h1 = hash32( h0 ^ 0x27d4eb2fU );
    auto coord = [&]( uint32_t h, unsigned n ) -> int {
        if ( h & 3 ) return h % n;
        return ( h & 4 ) ? int(n) : -1;
    };
    return make_int2( coord( h0, tile_dims.x ), coord( h1, tile_dims.y ) );
}

namespace kernel {

/**
 * @brief Moves all particles to a new cell (see test_move_ix())
 *
 * @note Launch with grid( local tiles )
 */
__global__
void test_move( part2d::particles_view part, int const iter ) {
    const int tile_id = blockIdx.x;
    const int offset  = part.tile_offset[ tile_id ];
    const int np      = part.tile_np[ tile_id ];
    for( int i = gpu::block::thread_rank(); i < np; i += gpu::block::num_threads() ) {
        part2d::particle_t p = part.load( offset + i );
        p.ix = test_move_ix( (int) p.u.x, iter, part.tile_dims );
        part.store( offset + i, p );
    }
}

} // namespace kernel

/**
 * @brief Test particle state (host model)
 */
struct test_part {
    int2 g;             // global tile
    int2 ix;            // cell inside tile
    part2d::particle_t p;
    bool alive;
};

/**
 * @brief Reads the particles of one tile of a particle buffer (host)
 *
 * @return Particles sorted by id (u.x)
 */
std::vector< part2d::particle_t > test_read_tile( part2d::particles & part, int const tid ) {
    int np, off;
    gpu::device::memcpy_tohost( &np,  &part.get_tile_np()[ tid ], 1 );
    gpu::device::memcpy_tohost( &off, &part.get_tile_offset()[ tid ], 1 );
    std::vector< part2d::particle_t > out( np );
    if ( np > 0 ) {
        auto v = part.view();
        std::vector<int2> ix( np );
        std::vector<float2> x( np );
        std::vector<float3> u( np );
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
bool test_same( std::vector< part2d::particle_t > const & a, std::vector< part2d::particle_t > const & b ) {
    if ( a.size() != b.size() ) return false;
    for( size_t i = 0; i < a.size(); i++ ) {
        if ( a[i].ix.x != b[i].ix.x || a[i].ix.y != b[i].ix.y ) return false;
        if ( memcmp( &a[i].x, &b[i].x, sizeof(float2) ) || memcmp( &a[i].u, &b[i].u, sizeof(float3) ) ) return false;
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
 *          destination node (up to 8 neighbors), with all their data.
 */
void test_tile_sort_config( uint2 const pdims, int2 const pperiodic, int2 const periodic,
    uint2 const global_ntiles, uint2 const tile_dims, bool const small_tmp ) {

    mpi::cart2d parallel( pdims, pperiodic );
    int const rank = parallel.get_rank();

    uint2 lnt, lstart;
    test_tile_owner const own( parallel, global_ntiles, lnt, lstart );
    int const G = global_ntiles.x * global_ntiles.y;
    int const gn[2]  = { (int) global_ntiles.x, (int) global_ntiles.y };
    int const pd[2]  = { (int) pdims.x, (int) pdims.y };
    int const per[2] = { periodic.x, periodic.y };
    int const td[2]  = { (int) tile_dims.x, (int) tile_dims.y };
    int const nlocal = lnt.x * lnt.y;
    test_edge_layout const edge( lnt );

    // Host model (all particles, all nodes)
    std::vector< test_part > model;
    for( int t = 0; t < G; t++ ) {
        int2 const g = make_int2( t % gn[0], t / gn[0] );
        for( int j = 0; j < test_tile_np( t ); j++ ) {
            test_part m;
            m.g = g; m.p = test_particle( t, j, tile_dims ); m.ix = m.p.ix; m.alive = true;
            model.push_back( m );
        }
    }

    // Initial (local) particle buffer
    uint32_t np_local = 0;
    for( auto & m : model ) if ( own.owner[ own.gtid( m.g ) ] == rank ) np_local++;
    uint32_t const max_part = np_local + 128;

    part2d::particles part( global_ntiles, tile_dims, max_part, parallel, periodic );
    {
        std::vector<int> h_np( nlocal, 0 ), h_off( nlocal + 1, 0 );
        std::vector< std::vector< part2d::particle_t > > tiles( nlocal );
        for( auto & m : model ) if ( own.owner[ own.gtid( m.g ) ] == rank ) tiles[ own.owner_lid[ own.gtid( m.g ) ] ].push_back( m.p );
        std::vector<int2> ix; std::vector<float2> x; std::vector<float3> u;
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
    part2d::particles tmp( global_ntiles, tile_dims, small_tmp ? max_part / 2 + 1 : max_part, parallel, periodic );
    part2d::particle_sort sort( lnt, max_part, parallel, periodic );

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
        std::vector< std::vector< part2d::particle_t > > exp_tile( nlocal ), exp_edge( edge.total );
        for( auto & m : model ) {
            if ( ! m.alive ) continue;
            int const t0 = own.gtid( m.g );
            int const o  = own.owner[ t0 ];
            int const g[2]  = { m.g.x, m.g.y };
            int const ix[2] = { m.ix.x, m.ix.y };
            int s[2], dg[2];
            bool dropped = false;
            for( int a = 0; a < 2; a++ ) {
                s[a] = ( ix[a] >= td[a] ) - ( ix[a] < 0 );
                dg[a] = g[a] + s[a];
                if ( dg[a] < 0 || dg[a] >= gn[a] ) {
                    if ( per[a] ) dg[a] = ( dg[a] + gn[a] ) % gn[a];
                    else dropped = true;
                }
            }
            if ( dropped ) { m.alive = false; continue; }

            part2d::particle_t q = m.p;
            q.ix = make_int2( ix[0] - s[0] * td[0], ix[1] - s[1] * td[1] );
            int const t1 = own.gtid( make_int2( dg[0], dg[1] ) );

            // Particle moves to the destination tile (on this or another node)
            m.g = make_int2( dg[0], dg[1] ); m.ix = q.ix; m.p = q;
            if ( own.owner[t1] == rank ) exp_tile[ own.owner_lid[t1] ].push_back( q );

            if ( own.owner[t1] != o && o == rank ) {
                // Leaving the node: goes through an edge tile of the source node
                int const c[2] = { own.owner_lc[t0].x, own.owner_lc[t0].y };
                int rs[2], dc[2];
                for( int a = 0; a < 2; a++ ) {
                    int const n = own.lnt( o, a );
                    dc[a] = c[a] + s[a];
                    if ( pd[a] == 1 ) { dc[a] = ( dc[a] + n ) % n; rs[a] = 0; }
                    else rs[a] = ( dc[a] >= n ) - ( dc[a] < 0 );
                }
                exp_edge[ edge.index( make_int2( dc[0], dc[1] ), make_int2( rs[0], rs[1] ) ) ].push_back( q );
            }
        }
        uint64_t total = 0;
        for( int i = 0; i < nlocal; i++ ) total += exp_tile[i].size() + h_extra[i];
        for( auto & e : exp_edge ) total += e.size();
        bool const exp_sorted_path = ( total > part.get_max_part() ) || ( total > tmp.get_max_part() );

        // Sort
        int2 * const ix_before = part.view().ix;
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
            part2d::particles & e = sorted_path ? part : tmp;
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

    uint2 const tile_dims = make_uint2( 3, 2 );

    for_all_partitions( [&]( uint2 const dims ) {
        for( int p = 0; p < 4; p++ ) for( int q = 0; q < 2; q++ ) for( int g = 0; g < 2; g++ ) {
            int2 const per  = make_int2( p & 1, (p >> 1) & 1 );
            int2 const pper = q ? make_int2( 1, 1 ) : per;
            uint2 const ntiles = g ? make_uint2( 2 * dims.x + 1, dims.y ) :
                                     make_uint2( dims.x + 2, dims.y + 1 );
            test_tile_sort_config( dims, pper, per, ntiles, tile_dims, g == 1 );
            nconfig++;
        }
    });

    return test_result( __func__, nconfig );
}

// -----------------------------------------------------------------------------
// Fields
// -----------------------------------------------------------------------------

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
 * @brief Adds value v (quantity q) of global cell gidx to an order
 *        independent checksum (bit pattern of the float value)
 */
void checksum_add( uint64_t & cs, uint64_t const gidx, int const q, float const v ) {
    uint32_t bits; std::memcpy( &bits, &v, 4 );
    cs ^= hash64( ( gidx * 8 + q ) ^ ( static_cast<uint64_t>( bits ) << 40 ) ^ ( static_cast<uint64_t>( bits ) * 0x2545F4914F6CDD1DULL ) );
}

/**
 * @brief Exact plane wave eigenmode of the 2D Yee scheme (periodic box)
 *
 * @details For a plane wave exp(i(k.r - w t)) in the x-y plane, with each
 *          field component evaluated at its staggered position (E.x at
 *          (i+½,j), E.y at (i,j+½), E.z at (i,j), B.x at (i,j+½), B.y at
 *          (i+½,j), B.z at (i+½,j+½)), the Yee curl operator is i kappa x,
 *          with kappa_i = 2 sin( k_i dx_i / 2 ) / dx_i (kappa_z = 0), and the
 *          leapfrog time step gives 2 sin( w dt / 2 ) / dt = |kappa|. The
 *          mode is then
 *
 *              E = E0 cos( k.r_E - w t ),  E0 . kappa = 0
 *              B = cB B0 cos( k.r_B - w t ), B0 = kappa^ x E0
 *
 *          with cB = cos( w dt / 2 ) (E and B are stored at integer times).
 *          E0 has both in-plane and out of plane (E.z) components. The Yee
 *          solver advances this mode exactly, apart from round-off.
 */
struct yee_mode {
    double k[2];        // wavevector
    double E0[3];       // E amplitude
    double B0[3];       // B amplitude (including cB)
    double w;           // numerical frequency
    double dx[2];       // cell size

    yee_mode( int2 const m, double2 const box, uint2 const gdims, double const dt, double3 const a ) {
        double const L[2]  = { box.x, box.y };
        int    const mm[2] = { m.x, m.y };
        unsigned const n[2] = { gdims.x, gdims.y };
        double kappa[3] = { 0, 0, 0 }, k2 = 0;
        for( int i = 0; i < 2; i++ ) {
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
        double const kh[3] = { kappa[0] / kn, kappa[1] / kn, 0 };
        B0[0] = cB * ( kh[1] * E0[2] - kh[2] * E0[1] );
        B0[1] = cB * ( kh[2] * E0[0] - kh[0] * E0[2] );
        B0[2] = cB * ( kh[0] * E0[1] - kh[1] * E0[0] );
    }

    /// @brief Phase k.r for global cell (i,j) with offsets (in cells) o
    double phase( int const i, int const j, double const ox, double const oy ) const {
        return k[0] * ( i + ox ) * dx[0] + k[1] * ( j + oy ) * dx[1];
    }

    /// @brief E component c at global cell (i,j), time t
    double E( int const c, int const i, int const j, double const t ) const {
        double const o[3][2] = { { 0.5, 0 }, { 0, 0.5 }, { 0, 0 } };
        return E0[c] * std::cos( phase( i, j, o[c][0], o[c][1] ) - w * t );
    }

    /// @brief B component c at global cell (i,j), time t
    double B( int const c, int const i, int const j, double const t ) const {
        double const o[3][2] = { { 0, 0.5 }, { 0.5, 0 }, { 0.5, 0.5 } };
        return B0[c] * std::cos( phase( i, j, o[c][0], o[c][1] ) - w * t );
    }
};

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
uint64_t test_yee_config( uint2 const pdims, uint2 const tile_dims, uint2 const gdims,
    double2 const box, int const niter, bool const save ) {

    mpi::cart2d parallel( pdims );
    uint2 const ntiles = make_uint2( gdims.x / tile_dims.x, gdims.y / tile_dims.y );

    float2 const fbox = make_float2( box.x, box.y );
    float2 const dx   = make_float2( box.x / gdims.x, box.y / gdims.y );
    double const dt   = 0.95 * em2d::emf::courant( dx );

    em2d::emf emf( ntiles, tile_dims, fbox, dt, parallel );

    yee_mode const mode( make_int2( 1, -2 ), box, gdims, dt, make_double3( 0.3, -1.0, 0.7 ) );

    // Local grid
    uint2 const ldims  = emf.E -> get_local_dims();
    uint2 const lstart = emf.E -> get_local_tile_start() * tile_dims;
    size_t const ncells = static_cast<size_t>( ldims.x ) * ldims.y;

    std::vector<float> h[6];
    for( auto & v : h ) v.resize( ncells );
    float * d[6];
    for( auto & p : d ) p = gpu::device::malloc<float>( ncells );

    // Initial fields
    for( unsigned j = 0; j < ldims.y; j++ ) for( unsigned i = 0; i < ldims.x; i++ ) {
        size_t const idx = static_cast<size_t>( j ) * ldims.x + i;
        int const gi = lstart.x + i, gj = lstart.y + j;
        for( int c = 0; c < 3; c++ ) {
            h[c][idx]   = mode.E( c, gi, gj, 0 );
            h[3+c][idx] = mode.B( c, gi, gj, 0 );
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
        emf.save( em2d::emf::quantity::e, fcomp::z );
        emf.save( em2d::emf::quantity::b, fcomp::y );
    }

    // Compare with analytic solution
    emf.E -> gather( d[0], d[1], d[2] );
    emf.B -> gather( d[3], d[4], d[5] );
    for( int q = 0; q < 6; q++ ) gpu::device::memcpy_tohost( h[q].data(), d[q], ncells );

    double const t = niter * dt;
    double err = 0;
    uint64_t checksum = 0;
    for( unsigned j = 0; j < ldims.y; j++ ) for( unsigned i = 0; i < ldims.x; i++ ) {
        size_t const idx = static_cast<size_t>( j ) * ldims.x + i;
        int const gi = lstart.x + i, gj = lstart.y + j;
        uint64_t const gidx = static_cast<uint64_t>( gj ) * gdims.x + gi;
        for( int c = 0; c < 3; c++ ) {
            err = std::max( err, std::abs( h[c][idx]   - mode.E( c, gi, gj, t ) ) );
            err = std::max( err, std::abs( h[3+c][idx] - mode.B( c, gi, gj, t ) ) );
        }
        for( int q = 0; q < 6; q++ ) checksum_add( checksum, gidx, q, h[q][idx] );
    }
    MPI_Allreduce( MPI_IN_PLACE, &err, 1, MPI_DOUBLE, MPI_MAX, parallel.get_comm() );
    MPI_Allreduce( MPI_IN_PLACE, &checksum, 1, MPI_UINT64_T, MPI_BXOR, parallel.get_comm() );

    // Amplitude is 1; round-off only
    CHECK( err < 1e-5, "max. error vs. analytic solution %g (pdims %u,%u tile %u,%u)",
        err, pdims.x, pdims.y, tile_dims.x, tile_dims.y );

    // Energy: constant for a single traveling mode, B energy = cB^2 E energy
    double3 eneE, eneB;
    emf.get_energy( eneE, eneB );
    double ene[4] = { eneE0.x + eneE0.y + eneE0.z, eneB0.x + eneB0.y + eneB0.z,
                      eneE.x + eneE.y + eneE.z, eneB.x + eneB.y + eneB.z };
    MPI_Allreduce( MPI_IN_PLACE, ene, 4, MPI_DOUBLE, MPI_SUM, parallel.get_comm() );
    double const cB = std::cos( mode.w * dt / 2 );
    double const vol = box.x * box.y;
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

/// @brief Tile sizes used by the field tests (>= 3 along each direction, 1
///        lower + 2 upper guard cells, and PEC / PMC walls require 3 cells)
uint2 const field_tiles[] = { make_uint2( 4, 3 ), make_uint2( 3, 4 ), make_uint2( 6, 4 ), make_uint2( 9, 6 ) };

/// @brief true if a grid with gdims cells and tile_dims tiles has at least
///        one tile per node along each direction for partition pdims
bool tiles_fit( uint2 const gdims, uint2 const tile_dims, uint2 const pdims ) {
    return ( gdims.x % tile_dims.x == 0 ) && ( gdims.y % tile_dims.y == 0 ) &&
           gdims.x / tile_dims.x >= pdims.x && gdims.y / tile_dims.y >= pdims.y;
}

/**
 * @brief Tests the 2D Yee solver (periodic boundaries) on all partitions,
 *        for several tile sizes
 *
 * @note The final fields must be bit-identical for all configurations. A
 *       single tile covering the whole grid (1 process only) is also tested,
 *       where the tile is its own neighbor along both directions.
 */
int test_yee() {
    test_header( __func__ );
    int nconfig = 0;

    uint2   const gdims = make_uint2( 36, 24 );
    double2 const box   = make_double2( 3.6, 2.0 );
    int     const niter = 20;

    std::vector<uint2> tiles( std::begin( field_tiles ), std::end( field_tiles ) );
    tiles.push_back( gdims );

    uint64_t ref = 0;
    bool have_ref = false;

    for_all_partitions( [&]( uint2 const dims ) {
        for( auto const & td : tiles ) {
            if ( ! tiles_fit( gdims, td, dims ) ) continue;

            uint64_t const cs = test_yee_config( dims, td, gdims, box, niter, ! have_ref );
            if ( ! have_ref ) { ref = cs; have_ref = true; }
            CHECK( cs == ref, "fields not bit-identical to the first configuration (pdims %u,%u tile %u,%u)",
                dims.x, dims.y, td.x, td.y );
            nconfig++;
        }
    });

    return test_result( __func__, nconfig );
}

/**
 * @brief Exact standing wave (cavity) eigenmode of the 2D Yee scheme
 *
 * @details Same discrete dispersion relation as yee_mode, with standing
 *          waves along x and y (uniform along z):
 *
 *              E_c = E0_c prod_a f_ca( k_a x_a + phi_a ) cos( w t )
 *              B_c = cB B0_c prod_a g_ca( k_a x_a + phi_a ) sin( w t )
 *
 *          for a = x, y, with f_ca = cos if a == c (sin otherwise),
 *          g_ca = sin if a == c (cos otherwise), E0 . kappa = 0,
 *          B0 = - kappa^ x E0 and cB = cos( w dt / 2 ) (the 3D mode of
 *          em3d/test.cu without the z factors). With phi_a = 0 tangential E
 *          and normal B vanish on the nodes where k_a x_a = n pi (PEC wall),
 *          and with phi_a = pi/2 the pattern is shifted by a quarter
 *          wavelength (PMC wall). The wave numbers / phases for each pair of
 *          walls are:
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
    double k[2], phi[2];
    double E0[3], B0[3];
    double w;
    double dx[2];

    yee_standing( int2 const m, em2d::emf::bc_type const bc, double2 const box, uint2 const gdims,
        double const dt, double3 const a ) {
        double const L[2]  = { box.x, box.y };
        int    const mm[2] = { m.x, m.y };
        unsigned const n[2] = { gdims.x, gdims.y };
        em2d::emf::bc::type const lo[2] = { bc.x.lower, bc.y.lower };
        em2d::emf::bc::type const up[2] = { bc.x.upper, bc.y.upper };

        double kappa[3] = { 0, 0, 0 }, k2 = 0;
        for( int i = 0; i < 2; i++ ) {
            dx[i] = L[i] / n[i];
            bool const wall_lo = ( lo[i] == em2d::emf::bc::pec || lo[i] == em2d::emf::bc::pmc );
            if ( wall_lo ) {
                double const half = ( lo[i] != up[i] ) ? 0.5 : 0.0;
                k[i]   = ( mm[i] + half ) * M_PI / L[i];
                phi[i] = ( lo[i] == em2d::emf::bc::pmc ) ? M_PI / 2 : 0.0;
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
        double const kh[3] = { kappa[0] / kn, kappa[1] / kn, 0 };
        B0[0] = - cB * ( kh[1] * E0[2] - kh[2] * E0[1] );
        B0[1] = - cB * ( kh[2] * E0[0] - kh[0] * E0[2] );
        B0[2] = - cB * ( kh[0] * E0[1] - kh[1] * E0[0] );
    }

    /// @brief Spatial shape: cos along axes where cosaxis[a] is true, sin otherwise
    double shape( int const g[2], double const o[2], bool const cosaxis[2] ) const {
        double v = 1;
        for( int a = 0; a < 2; a++ ) {
            double const arg = k[a] * ( g[a] + o[a] ) * dx[a] + phi[a];
            v *= cosaxis[a] ? std::cos( arg ) : std::sin( arg );
        }
        return v;
    }

    double E( int const c, int const i, int const j, double const t ) const {
        int const g[2] = { i, j };
        double o[2] = { 0, 0 }; if ( c < 2 ) o[c] = 0.5;
        bool ca[2] = { false, false }; if ( c < 2 ) ca[c] = true;
        return E0[c] * shape( g, o, ca ) * std::cos( w * t );
    }

    double B( int const c, int const i, int const j, double const t ) const {
        int const g[2] = { i, j };
        double o[2] = { 0.5, 0.5 }; if ( c < 2 ) o[c] = 0;
        bool ca[2] = { true, true }; if ( c < 2 ) ca[c] = false;
        return B0[c] * shape( g, o, ca ) * std::sin( w * t );
    }
};

/**
 * @brief Sets all values of a tiled vector grid, including guard cells
 *
 * @param g     Tiled grid
 * @param f     Function f( c, i, j, inner ) returning component c at global
 *              cell (i,j); `inner` is true for cells inside the tile (not
 *              guard cells)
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
            bool const inner = ( i >= v.gc.x.lower && i < v.gc.x.lower + v.tile_dims.x ) &&
                               ( j >= v.gc.y.lower && j < v.gc.y.lower + v.tile_dims.y );
            float3 & val = h[ t0 + j * ext.x + i ];
            int const gi = ox + (int) i, gj = oy + (int) j;
            val.x = f( 0, gi, gj, inner );
            val.y = f( 1, gi, gj, inner );
            val.z = f( 2, gi, gj, inner );
        }
    }
    gpu::host::memcpy_todevice( v.d_buffer, h.data(), h.size() );
}

/**
 * @brief Visits all values of a tiled vector grid, including guard cells
 *
 * @param g     Tiled grid
 * @param f     Function f( v, i, j, inner ) called with the value v at global
 *              cell (i,j); `inner` is true for cells inside the tile (not
 *              guard cells)
 */
template< class F >
void visit_all( grid::tiled2d_vec3<float> & g, F f ) {
    auto v = g.view();
    std::vector<float3> h( v.buffer_size() );
    gpu::device::memcpy_tohost( h.data(), v.d_buffer, h.size() );
    uint2 const ext = v.tile_ext_dims;
    for( unsigned ty = 0; ty < v.local_ntiles.y; ty++ )
    for( unsigned tx = 0; tx < v.local_ntiles.x; tx++ ) {
        size_t const t0 = ( static_cast<size_t>( ty ) * v.local_ntiles.x + tx ) * v.tile_vol;
        int const ox = ( v.local_tile_start.x + tx ) * v.tile_dims.x - v.gc.x.lower;
        int const oy = ( v.local_tile_start.y + ty ) * v.tile_dims.y - v.gc.y.lower;
        for( unsigned j = 0; j < ext.y; j++ ) for( unsigned i = 0; i < ext.x; i++ ) {
            bool const inner = ( i >= v.gc.x.lower && i < v.gc.x.lower + v.tile_dims.x ) &&
                               ( j >= v.gc.y.lower && j < v.gc.y.lower + v.tile_dims.y );
            f( h[ t0 + j * ext.x + i ], ox + (int) i, oy + (int) j, inner );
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
void set_mode_fields( em2d::emf & emf, yee_standing const & mode, em2d::emf::bc_type const bc,
    uint2 const gdims, double const t ) {
    int const gd[2] = { (int) gdims.x, (int) gdims.y };
    em2d::emf::bc::type const lo[2] = { bc.x.lower, bc.y.lower };
    em2d::emf::bc::type const up[2] = { bc.x.upper, bc.y.upper };
    auto init = [&]( bool isE, int c, int gi, int gj, bool inner ) -> float {
        int const g[2] = { gi, gj };
        // `wall_node` is true if the cell is outside the global grid only
        // along axes where it is on an upper PMC wall node
        bool open_out = false, wall_node = true;
        for( int a = 0; a < 2; a++ ) {
            if ( g[a] < 0 && lo[a] == em2d::emf::bc::none ) open_out = true;
            if ( g[a] >= gd[a] && up[a] == em2d::emf::bc::none ) open_out = true;
            if ( ( g[a] < 0 || g[a] >= gd[a] ) &&
                ! ( g[a] == gd[a] && up[a] == em2d::emf::bc::pmc ) ) wall_node = false;
        }
        if ( inner || wall_node )
            return isE ? mode.E( c, gi, gj, t ) : mode.B( c, gi, gj, t );
        if ( open_out ) return 0;
        return 1e30f;
    };
    fill_all( * emf.E, [&]( int c, int i, int j, bool inner ) { return init( true,  c, i, j, inner ); } );
    fill_all( * emf.B, [&]( int c, int i, int j, bool inner ) { return init( false, c, i, j, inner ); } );
    emf.update_gc();
}

/// @brief Builds an emf::bc_type
em2d::emf::bc_type make_emf_bc( em2d::emf::bc::type xl, em2d::emf::bc::type xu,
    em2d::emf::bc::type yl, em2d::emf::bc::type yu ) {
    em2d::emf::bc_type b;
    b.x.lower = xl; b.x.upper = xu;
    b.y.lower = yl; b.y.upper = yu;
    return b;
}

/// @brief Partition periodicity for a set of field boundary conditions
int2 emf_periodic( em2d::emf::bc_type const bc ) {
    return make_int2( bc.x.lower == em2d::emf::bc::periodic, bc.y.lower == em2d::emf::bc::periodic );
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
uint64_t test_yee_bc_config( uint2 const pdims, uint2 const tile_dims, uint2 const gdims,
    double2 const box, int const niter, em2d::emf::bc_type const bc, int2 const m,
    unsigned const xmin, unsigned const xmax, double & max_err ) {

    mpi::cart2d parallel( pdims, emf_periodic( bc ) );
    uint2 const ntiles = make_uint2( gdims.x / tile_dims.x, gdims.y / tile_dims.y );

    float2 const fbox = make_float2( box.x, box.y );
    float2 const dx   = make_float2( box.x / gdims.x, box.y / gdims.y );
    double const dt   = 0.95 * em2d::emf::courant( dx );

    em2d::emf emf( ntiles, tile_dims, fbox, dt, parallel );
    emf.set_bc( bc );

    yee_standing const mode( m, bc, box, gdims, dt, make_double3( 0.3, -1.0, 0.7 ) );

    // Initial fields (all guard cells are set by emf::update_gc())
    set_mode_fields( emf, mode, bc, gdims, 0 );

    for( int n = 0; n < niter; n++ ) emf.advance();

    // Compare all values, including guard cells, with the analytic solution
    // (outside conducting walls the cavity mode gives the image values)
    double const t = niter * dt;
    double err = 0;
    uint64_t checksum = 0;
    for( int q = 0; q < 2; q++ ) {
        visit_all( q == 0 ? * emf.E : * emf.B, [&]( float3 const & val, int gi, int gj, bool inner ) {
            float const v3[3] = { val.x, val.y, val.z };
            if ( gi >= (int) xmin && gi < (int) xmax ) {
                for( int c = 0; c < 3; c++ ) {
                    double const ref = ( q == 0 ) ? mode.E( c, gi, gj, t ) : mode.B( c, gi, gj, t );
                    err = std::max( err, std::abs( v3[c] - ref ) );
                }
            }
            // Checksum of the cells inside tiles only (each global cell once)
            if ( inner ) {
                uint64_t const gidx = static_cast<uint64_t>( gj ) * gdims.x + gi;
                for( int c = 0; c < 3; c++ ) checksum_add( checksum, gidx, 3 * q + c, v3[c] );
            }
        });
    }
    MPI_Allreduce( MPI_IN_PLACE, &err, 1, MPI_DOUBLE, MPI_MAX, parallel.get_comm() );
    MPI_Allreduce( MPI_IN_PLACE, &checksum, 1, MPI_UINT64_T, MPI_BXOR, parallel.get_comm() );

    CHECK( err < 1e-5, "max. error vs. analytic solution %g (pdims %u,%u tile %u,%u)",
        err, pdims.x, pdims.y, tile_dims.x, tile_dims.y );
    max_err = std::max( max_err, err );

    return checksum;
}

/**
 * @brief Tests the 2D Yee solver with PEC / PMC / open boundaries on all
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

    using bc = em2d::emf::bc;
    uint2   const gdims = make_uint2( 36, 24 );
    double2 const box   = make_double2( 3.6, 2.0 );

    struct bc_config {
        const char * name;
        em2d::emf::bc_type bc;
        int niter;
        unsigned xmin, xmax;
    };

    bc_config const configs[] = {
        { "pec (all faces)",         make_emf_bc( bc::pec, bc::pec, bc::pec, bc::pec ), 20, 0, gdims.x },
        { "pmc (all faces)",         make_emf_bc( bc::pmc, bc::pmc, bc::pmc, bc::pmc ), 20, 0, gdims.x },
        { "x pec/pmc, y pmc/pec",    make_emf_bc( bc::pec, bc::pmc, bc::pmc, bc::pec ), 20, 0, gdims.x },
        { "x per, y pec",            make_emf_bc( bc::periodic, bc::periodic, bc::pec, bc::pec ), 20, 0, gdims.x },
        { "x pmc, y per",            make_emf_bc( bc::pmc, bc::pmc, bc::periodic, bc::periodic ), 20, 0, gdims.x },
        { "x none, y pmc/pec",       make_emf_bc( bc::none, bc::none, bc::pmc, bc::pec ), 5, 12, gdims.x - 12 },
    };

    for( auto const & c : configs ) {
        uint64_t ref = 0;
        bool have_ref = false;
        int n = 0;
        double max_err = 0;
        for_all_partitions( [&]( uint2 const dims ) {
            for( auto const & td : field_tiles ) {
                if ( ! tiles_fit( gdims, td, dims ) ) continue;

                uint64_t const cs = test_yee_bc_config( dims, td, gdims, box, c.niter, c.bc,
                    make_int2( 1, 2 ), c.xmin, c.xmax, max_err );
                if ( ! have_ref ) { ref = cs; have_ref = true; }
                CHECK( cs == ref, "%s: fields not bit-identical to the first configuration (pdims %u,%u tile %u,%u)",
                    c.name, dims.x, dims.y, td.x, td.y );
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
    em2d::filter::axis dirs;
    unsigned order;

    em2d::filter::digital make() const {
        if ( compensated ) return em2d::filter::compensated( dirs, order );
        return em2d::filter::binomial( dirs, order );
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
uint64_t test_filter_config( uint2 const pdims, uint2 const tile_dims, uint2 const gdims,
    double2 const box, em2d::emf::bc_type const bc, int2 const m, filter_config const & fc,
    unsigned const xmin, unsigned const xmax, double & max_err ) {

    mpi::cart2d parallel( pdims, emf_periodic( bc ) );
    uint2 const ntiles = make_uint2( gdims.x / tile_dims.x, gdims.y / tile_dims.y );

    float2 const fbox = make_float2( box.x, box.y );
    float2 const dx   = make_float2( box.x / gdims.x, box.y / gdims.y );
    double const dt   = 0.95 * em2d::emf::courant( dx );

    em2d::emf emf( ntiles, tile_dims, fbox, dt, parallel );
    emf.set_bc( bc );

    yee_standing const mode( m, bc, box, gdims, dt, make_double3( 0.3, -1.0, 0.7 ) );

    // Time at which both E and B are non-zero
    double const t = 0.3 / mode.w;
    set_mode_fields( emf, mode, bc, gdims, t );

    auto cond = []( em2d::emf::bc::type const t ) { return t == em2d::emf::bc::pec || t == em2d::emf::bc::pmc; };
    bool const walls = cond( bc.x.lower ) || cond( bc.x.upper ) || cond( bc.y.lower ) || cond( bc.y.upper );
    em2d::filter::digital::hook post_pass;
    if ( walls ) post_pass = [ &emf ]() { emf.update_gc(); };

    auto const filter = fc.make();
    filter.apply( * emf.E, true, post_pass );
    filter.apply( * emf.B, true, post_pass );

    double factor = 1;
    for( int a = 0; a < 2; a++ ) factor *= fc.transfer( a, mode.k[a] * mode.dx[a] );

    double err = 0;
    uint64_t checksum = 0;
    for( int q = 0; q < 2; q++ ) {
        visit_all( q == 0 ? * emf.E : * emf.B, [&]( float3 const & val, int gi, int gj, bool inner ) {
            float const v3[3] = { val.x, val.y, val.z };
            if ( gi >= (int) xmin && gi < (int) xmax ) {
                for( int c = 0; c < 3; c++ ) {
                    double const ref = factor * ( ( q == 0 ) ? mode.E( c, gi, gj, t ) : mode.B( c, gi, gj, t ) );
                    err = std::max( err, std::abs( v3[c] - ref ) );
                }
            }
            if ( inner ) {
                uint64_t const gidx = static_cast<uint64_t>( gj ) * gdims.x + gi;
                for( int c = 0; c < 3; c++ ) checksum_add( checksum, gidx, 3 * q + c, v3[c] );
            }
        });
    }
    MPI_Allreduce( MPI_IN_PLACE, &err, 1, MPI_DOUBLE, MPI_MAX, parallel.get_comm() );
    MPI_Allreduce( MPI_IN_PLACE, &checksum, 1, MPI_UINT64_T, MPI_BXOR, parallel.get_comm() );

    CHECK( err < 1e-5, "%s: max. error vs. analytic solution %g (pdims %u,%u tile %u,%u)",
        fc.name, err, pdims.x, pdims.y, tile_dims.x, tile_dims.y );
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

    using bc = em2d::emf::bc;
    using ax = em2d::filter::axis;
    uint2   const gdims = make_uint2( 36, 24 );
    double2 const box   = make_double2( 3.6, 2.0 );
    uint2   const tiles[] = { make_uint2( 4, 3 ), make_uint2( 6, 4 ) };

    struct bc_config {
        const char * name;
        em2d::emf::bc_type bc;
        unsigned xmin, xmax;
    };

    bc_config const bcs[] = {
        { "periodic",                make_emf_bc( bc::periodic, bc::periodic, bc::periodic, bc::periodic ), 0, gdims.x },
        { "pec (all faces)",         make_emf_bc( bc::pec, bc::pec, bc::pec, bc::pec ), 0, gdims.x },
        { "pmc (all faces)",         make_emf_bc( bc::pmc, bc::pmc, bc::pmc, bc::pmc ), 0, gdims.x },
        { "x pec/pmc, y pmc/pec",    make_emf_bc( bc::pec, bc::pmc, bc::pmc, bc::pec ), 0, gdims.x },
        { "x none, y pec",           make_emf_bc( bc::none, bc::none, bc::pec, bc::pec ), 6, gdims.x - 6 },
    };

    filter_config const filters[] = {
        { "binomial x 1",      false, ax::x,  1 },
        { "compensated x 2",   true,  ax::x,  2 },
        { "binomial y 2",      false, ax::y,  2 },
        { "compensated y 1",   true,  ax::y,  1 },
        { "binomial xy 1",     false, ax::xy, 1 },
        { "binomial xy 3",     false, ax::xy, 3 },
        { "compensated xy 2",  true,  ax::xy, 2 },
    };

    for( auto const & b : bcs ) {
        int n = 0;
        double max_err = 0;
        for( auto const & f : filters ) {
            uint64_t ref = 0;
            bool have_ref = false;
            for_all_partitions( [&]( uint2 const dims ) {
                for( auto const & td : tiles ) {
                    if ( ! tiles_fit( gdims, td, dims ) ) continue;

                    uint64_t const cs = test_filter_config( dims, td, gdims, box, b.bc,
                        make_int2( 3, 2 ), f, b.xmin, b.xmax, max_err );
                    if ( ! have_ref ) { ref = cs; have_ref = true; }
                    CHECK( cs == ref, "%s, %s: fields not bit-identical to the first configuration (pdims %u,%u tile %u,%u)",
                        b.name, f.name, dims.x, dims.y, td.x, td.y );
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
 * @details A plane wave along x, uniform in y, is an exact solution of the
 *          2D Yee scheme that reduces to the 1D scheme for the pair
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
    em2d::emf::bc::type lo, up;
    std::vector<double> Et, Bt;     // index i + 2, i in [-2, n+1]

    double & e( int i ) { return Et[ i + 2 ]; }
    double & b( int i ) { return Bt[ i + 2 ]; }

    bool periodic() const { return lo == em2d::emf::bc::periodic; }

    /// @brief Guard cell update and boundary conditions (emf::update_gc())
    void update_gc() {
        using bc = em2d::emf::bc;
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
    static double env( em2d::laser::envelope const & p, double const x ) {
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
    laser_line( int const n, em2d::emf::bc::type const lo, em2d::emf::bc::type const up,
        em2d::laser::pulse const & laser, double const dx ) :
        n( n ), lo( lo ), up( up ), Et( n + 4, 0. ), Bt( n + 4, 0. ) {

        em2d::laser::envelope const p = laser.get_envelope();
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
        using bc = em2d::emf::bc;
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
    em2d::emf::bc_type bc;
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
uint64_t test_laser_config( uint2 const pdims, uint2 const tile_dims, uint2 const gdims,
    double2 const box, laser_config const & c, double & max_err ) {

    mpi::cart2d parallel( pdims, emf_periodic( c.bc ) );
    uint2 const ntiles = make_uint2( gdims.x / tile_dims.x, gdims.y / tile_dims.y );

    float2 const fbox = make_float2( box.x, box.y );
    float2 const dx   = make_float2( box.x / gdims.x, box.y / gdims.y );
    double const dt   = 0.95 * em2d::emf::courant( dx );

    em2d::emf emf( ntiles, tile_dims, fbox, dt, parallel );
    emf.set_bc( c.bc );

    em2d::laser::plane_wave laser;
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
            visit_all( q == 0 ? * emf.E : * emf.B, [&]( float3 const & val, int gi, int gj, bool inner ) {
                double ref[3];
                if ( q == 0 ) { double const f = line.e( gi ); ref[0] = 0; ref[1] = pol.x * f; ref[2] =   pol.y * f; }
                else          { double const f = line.b( gi ); ref[0] = 0; ref[1] = - pol.y * f; ref[2] = pol.x * f; }
                float const v3[3] = { val.x, val.y, val.z };
                for( int k = 0; k < 3; k++ ) err = std::max( err, std::abs( v3[k] - ref[k] ) / amp );
                if ( final && inner ) {
                    uint64_t const gidx = static_cast<uint64_t>( gj ) * gdims.x + gi;
                    for( int k = 0; k < 3; k++ ) checksum_add( checksum, gidx, 3 * q + k, v3[k] );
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
    CHECK( err < 1e-5, "%s: max. error vs. host model %g (after add() %g) (pdims %u,%u tile %u,%u)",
        c.name, err, e0, pdims.x, pdims.y, tile_dims.x, tile_dims.y );
    max_err = std::max( max_err, err );

    return checksum;
}

/**
 * @brief Tests the plane wave laser on all partitions, for several tile
 *        sizes
 *
 * @details See test_laser_config(). Configurations include periodic
 *          boundaries (with the pulse wrapping around), PEC / PMC walls along
 *          y (with a polarization compatible with the walls, so that the
 *          plane wave is still an exact solution), PEC / PMC walls along x
 *          (with the pulse overlapping the upper wall when added, and
 *          reflecting from it) and open x boundaries; filter levels 0, 1 and
 *          2, and the polarization given by angle or by cos / sin. The final
 *          fields must be bit-identical for all partitions and tile sizes.
 */
int test_laser() {
    test_header( __func__ );
    int nconfig = 0;

    using bc = em2d::emf::bc;
    uint2   const gdims = make_uint2( 48, 12 );
    double2 const box   = make_double2( 4.8, 1.2 );
    uint2   const tiles[] = { make_uint2( 4, 3 ), make_uint2( 6, 4 ) };

    laser_config const configs[] = {
        { "periodic, pol. 0.3",       make_emf_bc( bc::periodic, bc::periodic, bc::periodic, bc::periodic ),
            3.6, 1.2, 0, 0, 0.3, 1, 40 },
        { "y pec, pol. y",            make_emf_bc( bc::periodic, bc::periodic, bc::pec, bc::pec ),
            3.6, 1.2, 0, 0, 0.0, 0, 40 },
        { "y pmc, pol. z",            make_emf_bc( bc::periodic, bc::periodic, bc::pmc, bc::pmc ),
            3.6, 1.2, 0, 1, 0.0, 2, 40 },
        { "x pec/pmc, pol. 0.3",      make_emf_bc( bc::pec, bc::pmc, bc::periodic, bc::periodic ),
            5.0, 1.2, 0, 0, 0.3, 1, 40 },
        { "x pmc/pec, pol. 0.3",      make_emf_bc( bc::pmc, bc::pec, bc::periodic, bc::periodic ),
            5.0, 1.2, 0, 0, 0.3, 2, 40 },
        { "x none, pol. 0.3",         make_emf_bc( bc::none, bc::none, bc::periodic, bc::periodic ),
            3.0, 1.0, 0, 0, 0.3, 1, 10 },
    };

    for( auto const & c : configs ) {
        uint64_t ref = 0;
        bool have_ref = false;
        int n = 0;
        double max_err = 0;
        for_all_partitions( [&]( uint2 const dims ) {
            for( auto const & td : tiles ) {
                if ( ! tiles_fit( gdims, td, dims ) ) continue;
                uint64_t const cs = test_laser_config( dims, td, gdims, box, c, max_err );
                if ( ! have_ref ) { ref = cs; have_ref = true; }
                CHECK( cs == ref, "%s: fields not bit-identical to the first configuration (pdims %u,%u tile %u,%u)",
                    c.name, dims.x, dims.y, td.x, td.y );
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
 *          E component (lon_x(), on all rows including the first upper y
 *          guard cell), and the compensated filter along x with the upper
 *          guard cell extension.
 */
struct gaussian_model {
    int n[2];
    bool periodic[2];
    std::vector<double> f[6];   // Ex, Ey, Ez, Bx, By, Bz; index -1 .. n+1 on each axis

    size_t id( int i, int j ) const {
        return ( j + 1 ) * (size_t) ( n[0] + 3 ) + ( i + 1 );
    }
    double & at( int c, int i, int j ) { return f[c][ id( i, j ) ]; }

    /// @brief Guard cell update along periodic directions (copy_to_gc())
    void wrap() {
        for( int a = 0; a < 2; a++ ) {
            if ( ! periodic[a] ) continue;
            for( int c = 0; c < 6; c++ )
            for( int j = -1; j <= n[1] + 1; j++ ) for( int i = -1; i <= n[0] + 1; i++ ) {
                int g[2] = { i, j };
                if ( g[a] >= 0 && g[a] < n[a] ) continue;
                int s[2] = { i, j };
                s[a] = ( g[a] + n[a] ) % n[a];
                at( c, i, j ) = at( c, s[0], s[1] );
            }
        }
    }

    /// @brief Vector potential profile (2D slab beam, without polarization)
    static double gauss_A( em2d::laser::gaussian const & p, double const x, double const y ) {
        double const r2   = ( y - p.axis ) * ( y - p.axis );
        double const zf   = x - p.focus;
        double const z0   = p.omega0 * p.W0 * p.W0 / 2;
        double const curv = 0.5 * r2 * zf / ( z0*z0 + zf*zf );
        double const rWl2 = z0*z0 / ( z0*z0 + zf*zf );
        return p.a0 * laser_line::env( p.get_envelope(), x ) *
               std::sqrt( std::sqrt( rWl2 ) ) * std::exp( - r2 * rWl2 / ( p.W0 * p.W0 ) ) *
               std::sin( p.omega0 * ( zf + curv ) - 0.5 * std::atan2( zf, z0 ) );
    }

    void kernel3_x( double const a, double const b, double const c ) {
        for( int q : { 0, 1, 2, 3, 4, 5 } ) {
            std::vector<double> g( f[q] );
            for( int j = 0; j <= n[1]; j++ ) for( int i = 0; i <= n[0]; i++ )
                g[ id( i, j ) ] = a * at( q, i-1, j ) + b * at( q, i, j ) + c * at( q, i+1, j );
            f[q] = g;
        }
        wrap();
    }

    gaussian_model( uint2 const gdims, int2 const per, em2d::laser::gaussian const & p, double2 const dx ) {
        n[0] = gdims.x; n[1] = gdims.y;
        periodic[0] = per.x; periodic[1] = per.y;
        for( auto & v : f ) v.assign( (size_t) ( n[0] + 3 ) * ( n[1] + 3 ), 0. );

        float2 const pol = p.get_polarization();

        // Vector potential at grid position (i,j) (cell units)
        auto Ay = [&]( double i, double j ) { return gauss_A( p, i * dx.x, j * dx.y ) * pol.x; };
        auto Az = [&]( double i, double j ) { return gauss_A( p, i * dx.x, j * dx.y ) * pol.y; };

        // Transverse E and all B components, interior and first upper guard cell
        for( int j = 0; j <= n[1]; j++ ) for( int i = 0; i <= n[0]; i++ ) {
            at( 1, i, j ) =   ( Ay( i + 0.5, j + 0.5 ) - Ay( i - 0.5, j + 0.5 ) ) / dx.x;
            at( 2, i, j ) =   ( Az( i + 0.5, j ) - Az( i - 0.5, j ) ) / dx.x;
            at( 3, i, j ) =   ( Az( i, j + 1 ) - Az( i, j ) ) / dx.y;
            at( 4, i, j ) = - ( Az( i + 1, j ) - Az( i, j ) ) / dx.x;
            at( 5, i, j ) =   ( Ay( i + 1, j + 0.5 ) - Ay( i, j + 0.5 ) ) / dx.x;
        }
        wrap();

        // Longitudinal E component
        double const dx_dy = dx.x / dx.y;
        for( int j = 0; j <= n[1]; j++ ) {
            double sE = 0;
            for( int i = n[0] - 1; i >= 0; i-- ) {
                sE += dx_dy * ( at( 1, i+1, j ) - at( 1, i+1, j-1 ) );
                at( 0, i, j ) = sE;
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
    em2d::emf::bc_type bc;
    float start, fwhm, W0, focus, axis;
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
void test_gaussian_config( uint2 const pdims, uint2 const tile_dims, uint2 const gdims,
    double2 const box, gaussian_config const & c, double & max_err, double & max_div, double & max_tail ) {

    int2 const periodic = emf_periodic( c.bc );
    mpi::cart2d parallel( pdims, periodic );
    uint2 const ntiles = make_uint2( gdims.x / tile_dims.x, gdims.y / tile_dims.y );

    float2 const fbox = make_float2( box.x, box.y );
    float2 const dx   = make_float2( box.x / gdims.x, box.y / gdims.y );
    double const dt   = 0.95 * em2d::emf::courant( dx );

    em2d::emf emf( ntiles, tile_dims, fbox, dt, parallel );
    emf.set_bc( c.bc );

    em2d::laser::gaussian laser;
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

    gaussian_model model( gdims, periodic, laser, make_double2( dx.x, dx.y ) );
    double const amp = laser.omega0 * laser.a0;

    using bc = em2d::emf::bc;
    int const gd[2] = { (int) gdims.x, (int) gdims.y };
    bc::type const lo[2] = { c.bc.x.lower, c.bc.y.lower };
    bc::type const up[2] = { c.bc.x.upper, c.bc.y.upper };
    auto wall = []( bc::type t ) { return t == bc::pec || t == bc::pmc; };

    // Expected value of component c of field q (0 - E, 1 - B) at global cell
    // g, returns false if the value is not checked (guard cells other than
    // wall nodes, image values)
    auto expected = [&]( int const q, int const comp, int const g[2], double & val ) {
        bool zero = false;
        for( int a = 0; a < 2; a++ ) {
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
        val = zero ? 0 : model.at( 3 * q + comp, g[0], g[1] );
        return true;
    };

    double err = 0;
    for( int q = 0; q < 2; q++ ) {
        visit_all( q == 0 ? * emf.E : * emf.B, [&]( float3 const & v, int gi, int gj, bool ) {
            int const g[2] = { gi, gj };
            float const v3[3] = { v.x, v.y, v.z };
            for( int comp = 0; comp < 3; comp++ ) {
                double ref;
                if ( expected( q, comp, g, ref ) ) err = std::max( err, std::abs( v3[comp] - ref ) / amp );
            }
        });
    }

    // Discrete divergence (global fields, gathered on all ranks)
    size_t const ncell = (size_t) gd[0] * gd[1];
    std::vector<double> glob( 6 * ncell );
    auto div = [&]( ) {
        std::fill( glob.begin(), glob.end(), 0. );
        for( int q = 0; q < 2; q++ ) {
            visit_all( q == 0 ? * emf.E : * emf.B, [&]( float3 const & v, int gi, int gj, bool inner ) {
                if ( ! inner ) return;
                size_t const id = (size_t) gj * gd[0] + gi;
                glob[ ( 3 * q + 0 ) * ncell + id ] = v.x;
                glob[ ( 3 * q + 1 ) * ncell + id ] = v.y;
                glob[ ( 3 * q + 2 ) * ncell + id ] = v.z;
            });
        }
        MPI_Allreduce( MPI_IN_PLACE, glob.data(), glob.size(), MPI_DOUBLE, MPI_SUM, parallel.get_comm() );
        auto F = [&]( int q, int i, int j ) { return glob[ q * ncell + (size_t) j * gd[0] + i ]; };
        // Cells next to lower walls are skipped (div B there uses the normal
        // B on the wall, set to 0 on PEC walls)
        double d = 0;
        for( int j = 2; j < gd[1] - 1; j++ ) for( int i = 2; i < gd[0] - 1; i++ ) {
            // div E at node (i,j), div B at cell center (i-1/2, j-1/2)
            double const dE = ( F(0,i,j) - F(0,i-1,j) ) / dx.x + ( F(1,i,j) - F(1,i,j-1) ) / dx.y;
            double const dB = ( F(3,i,j-1) - F(3,i-1,j-1) ) / dx.x + ( F(4,i-1,j) - F(4,i-1,j-1) ) / dx.y;
            d = std::max( d, std::max( std::abs( dE ), std::abs( dB ) ) * dx.x / amp );
        }
        return d;
    };

    double dv = div();

    // No static tail: all fields must be 0 behind the pulse (allowing for
    // the cells reached by the filter)
    double tail = 0;
    {
        em2d::laser::envelope const env = laser.get_envelope();
        double const back = env.start - ( env.rise + env.flat + env.fall );
        int const imax = std::floor( back / dx.x ) - 2 - (int) c.filter;
        for( int q = 0; q < 2; q++ ) {
            visit_all( q == 0 ? * emf.E : * emf.B, [&]( float3 const & v, int gi, int, bool inner ) {
                if ( inner && gi < imax )
                    tail = std::max( tail, std::max( std::abs( v.x ), std::max( std::abs( v.y ), std::abs( v.z ) ) ) / amp );
            });
        }
        MPI_Allreduce( MPI_IN_PLACE, &tail, 1, MPI_DOUBLE, MPI_MAX, parallel.get_comm() );
    }

    for( int n = 0; n < c.niter; n++ ) emf.advance();
    dv = std::max( dv, div() );

    MPI_Allreduce( MPI_IN_PLACE, &err, 1, MPI_DOUBLE, MPI_MAX, parallel.get_comm() );

    CHECK( err < 1e-5, "%s: max. error vs. host model %g (pdims %u,%u tile %u,%u)",
        c.name, err, pdims.x, pdims.y, tile_dims.x, tile_dims.y );
    CHECK( dv < 1e-5, "%s: max. divergence %g (pdims %u,%u tile %u,%u)",
        c.name, dv, pdims.x, pdims.y, tile_dims.x, tile_dims.y );
    CHECK( tail < 1e-6, "%s: max. field behind the pulse %g (pdims %u,%u tile %u,%u)",
        c.name, tail, pdims.x, pdims.y, tile_dims.x, tile_dims.y );
    max_err = std::max( max_err, err );
    max_div = std::max( max_div, dv );
    max_tail = std::max( max_tail, tail );
}

/**
 * @brief Tests the Gaussian laser on all partitions, for several tile sizes
 *
 * @details See test_gaussian_config(). Configurations include open and
 *          periodic boundaries, and PEC / PMC walls along x and y with the
 *          beam close to the upper y wall (and overlapping the upper x wall
 *          when added); filter levels 0 to 2 and the polarization given by
 *          angle or by cos / sin.
 */
int test_gaussian() {
    test_header( __func__ );
    int nconfig = 0;

    using bc = em2d::emf::bc;
    uint2   const gdims = make_uint2( 48, 24 );
    double2 const box   = make_double2( 4.8, 2.4 );
    // The 48 cell tile has more than 1 warp-sized chunk along x in lon_x()
    uint2   const tiles[] = { make_uint2( 4, 3 ), make_uint2( 6, 4 ), make_uint2( 48, 4 ) };

    gaussian_config const configs[] = {
        { "x none, y per., pol. 0.3",   make_emf_bc( bc::none, bc::none, bc::periodic, bc::periodic ),
            3.6, 1.2, 0.6, 2.4, 1.2, 0, 0, 0.3, 1, 10 },
        { "x per., y pmc, pol. y",      make_emf_bc( bc::periodic, bc::periodic, bc::pmc, bc::pmc ),
            3.6, 1.2, 0.8, 3.0, 1.8, 0, 0, 0.0, 0, 10 },
        { "x pec/pmc, y pec/pmc",       make_emf_bc( bc::pec, bc::pmc, bc::pec, bc::pmc ),
            4.7, 1.2, 0.8, 4.0, 1.8, 0, 0, 0.3, 2, 10 },
        { "x none, y pmc/pec, pol. z",  make_emf_bc( bc::none, bc::none, bc::pmc, bc::pec ),
            3.6, 1.2, 0.8, 2.0, 1.6, 0, 1, 0.0, 1, 10 },
    };

    for( auto const & c : configs ) {
        int n = 0;
        double max_err = 0, max_div = 0, max_tail = 0;
        for_all_partitions( [&]( uint2 const dims ) {
            for( auto const & td : tiles ) {
                if ( ! tiles_fit( gdims, td, dims ) ) continue;
                test_gaussian_config( dims, td, gdims, box, c, max_err, max_div, max_tail );
                n++;
            }
        });
        if ( mpi::rank() == 0 ) printf( "  %-30s %3d configs, max. rel. error %.2e, div %.2e, tail %.2e\n", c.name, n, max_err, max_div, max_tail );
        nconfig += n;
    }

    return test_result( __func__, nconfig );
}

// -----------------------------------------------------------------------------
// Current deposit
// -----------------------------------------------------------------------------

/**
 * @brief Host reference trajectory split (port of the OSIRIS split2D
 *        routine, x first, then y), in double precision
 *
 * @param xo    Initial position, cell (0,0)
 * @param xn    Final position (x0 + Δ, not corrected for the cell crossing)
 * @return      Segments: x0[2], x1[2] (cell coordinates), cell c[2]
 */
struct ref_segment { double x0[2], x1[2]; int c[2]; };

std::vector<ref_segment> ref_split( double const xo[2], double const xn[2] ) {
    double x0[3], x1[3], y0[3], y1[3];
    int ix[3], iy[3];
    int const dix = ( xn[0] >= 0.5 ) - ( xn[0] < -0.5 );
    int const diy = ( xn[1] >= 0.5 ) - ( xn[1] < -0.5 );

    x0[0] = xo[0]; y0[0] = xo[1];
    x1[0] = xn[0]; y1[0] = xn[1];
    ix[0] = iy[0] = 0;

    int const k = 0;
    int np = 1;
    double xint, yint, xint2, yint2, delta;
    int const cross = abs( dix ) + 2 * abs( diy );

    switch( cross ) {
    case 0: break;
    case 1:
        xint = 0.5 * dix; delta = ( xint - x0[k] ) / ( x1[k] - x0[k] );
        yint = y0[k] + ( y1[k] - y0[k] ) * delta;
        x0[np] = -xint; x1[np] = x1[k] - dix; y0[np] = yint; y1[np] = y1[k];
        ix[np] = ix[k] + dix; iy[np] = iy[k]; np++;
        x1[k] = xint; y1[k] = yint;
        break;
    case 2:
        yint = 0.5 * diy; delta = ( yint - y0[k] ) / ( y1[k] - y0[k] );
        xint = x0[k] + ( x1[k] - x0[k] ) * delta;
        x0[np] = xint; x1[np] = x1[k]; y0[np] = -yint; y1[np] = y1[k] - diy;
        ix[np] = ix[k]; iy[np] = iy[k] + diy; np++;
        x1[k] = xint; y1[k] = yint;
        break;
    case 3:
        xint = 0.5 * dix; delta = ( xint - x0[k] ) / ( x1[k] - x0[k] );
        yint = y0[k] + ( y1[k] - y0[k] ) * delta;
        if ( yint >= -0.5 && yint < 0.5 ) {
            yint2 = 0.5 * diy; delta = ( yint2 - yint ) / ( y1[k] - yint );
            xint2 = -xint + ( x1[k] - xint ) * delta;
            x0[np] = -xint; x1[np] = xint2; y0[np] = yint; y1[np] = yint2;
            ix[np] = ix[k] + dix; iy[np] = iy[k]; np++;
            x0[np] = xint2; x1[np] = x1[k] - dix; y0[np] = -yint2; y1[np] = y1[k] - diy;
            ix[np] = ix[k] + dix; iy[np] = iy[k] + diy; np++;
            x1[k] = xint; y1[k] = yint;
        } else {
            yint2 = 0.5 * diy; delta = ( yint2 - y0[k] ) / ( yint - y0[k] );
            xint2 = x0[k] + ( xint - x0[k] ) * delta;
            x0[np] = xint2; x1[np] = xint; y0[np] = -yint2; y1[np] = yint - diy;
            ix[np] = ix[k]; iy[np] = iy[k] + diy; np++;
            x0[np] = -xint; x1[np] = x1[k] - dix; y0[np] = yint - diy; y1[np] = y1[k] - diy;
            ix[np] = ix[k] + dix; iy[np] = iy[k] + diy; np++;
            x1[k] = xint2; y1[k] = yint2;
        }
        break;
    }

    std::vector<ref_segment> seg( np );
    for( int i = 0; i < np; i++ ) {
        seg[i] = ref_segment{ { x0[i], y0[i] }, { x1[i], y1[i] }, { ix[i], iy[i] } };
    }
    return seg;
}

/**
 * @brief Host reference current deposit of a particle trajectory (double
 *        precision), see em2d::dep
 *
 * @details In plane current: Villasenor-Buneman deposit of each segment of
 *          the reference split (ref_split()). Out of plane current: q vz
 *          times the fraction of the time step spent on the segment (from
 *          the segment displacement along the direction of largest motion)
 *          times the time average of the bilinear shape along the segment,
 *          (S0x S0y + S1x S1y)/3 + (S0x S1y + S1x S0y)/6.
 *
 * @param xo    Initial position, cell (0,0)
 * @param xn    Final position (not corrected for the cell crossing)
 * @param qnx   q Δx_i / Δt
 * @param qvz   q vz
 * @param f     Function f( comp, i, j, value ) called for every contribution
 * @return      Number of segments
 */
template< class F >
int ref_deposit( double const xo[2], double const xn[2], double const qnx[2], double const qvz, F f ) {
    auto seg = ref_split( xo, xn );
    double const dtot[2] = { xn[0] - xo[0], xn[1] - xo[1] };
    int const a = ( std::abs( dtot[0] ) >= std::abs( dtot[1] ) ) ? 0 : 1;
    for( auto & s : seg ) {
        double d[2], m[2], w[2][2], S0[2][2], S1[2][2];
        for( int c = 0; c < 2; c++ ) {
            d[c] = s.x1[c] - s.x0[c]; m[c] = 0.5 * ( s.x0[c] + s.x1[c] );
            w[c][0]  = 0.5 - m[c];       w[c][1]  = 0.5 + m[c];
            S0[c][0] = 0.5 - s.x0[c];    S0[c][1] = 0.5 + s.x0[c];
            S1[c][0] = 0.5 - s.x1[c];    S1[c][1] = 0.5 + s.x1[c];
        }
        double const frac = ( dtot[a] != 0 ) ? d[a] / dtot[a] : 1.0;
        for( int u = 0; u < 2; u++ ) {
            // Jx at (i+½, j+u), Jy at (i+u, j+½)
            f( 0, s.c[0],     s.c[1] + u, qnx[0] * d[0] * w[1][u] );
            f( 1, s.c[0] + u, s.c[1],     qnx[1] * d[1] * w[0][u] );
        }
        for( int v = 0; v < 2; v++ ) for( int u = 0; u < 2; u++ ) {
            double const wz = ( S0[0][u] * S0[1][v] + S1[0][u] * S1[1][v] ) / 3 +
                              ( S0[0][u] * S1[1][v] + S1[0][u] * S0[1][v] ) / 6;
            f( 2, s.c[0] + u, s.c[1] + v, qvz * frac * wz );
        }
    }
    return seg.size();
}

/// @brief Local grid used by test_dep_current(): 4 x 4 nodes, cell (0,0) at node (1,1)
constexpr int dep_n = 4;
inline int dep_idx( int i, int j ) { return ( j + 1 ) * dep_n + ( i + 1 ); }

/// @brief Deposits the current of particle trajectories on a set of grids (species.cu)
namespace em2d { namespace dep {
void test_deposit( acc::type type, int ngrids, int const * off, int2 const * cell,
    float2 const * x0, float2 const * x1, float2 const * qnx, float const * qvz, float qref,
    float3 * J, int grid_stride, int offset, int ystride );
} }

/// @brief Current accumulators tested by test_dep_current() / test_current()
struct { acc::type type; char const * name; } const dep_accumulators[] = {
    { acc::type::fixed64, "fixed64" }, { acc::type::fp32, "float" }
};

/**
 * @brief Tests the 2D charge conserving current deposition (em2d::dep)
 *
 * @details Deposits the current of random and special case trajectories
 *          (all cell crossing combinations, both directions, y crossing
 *          before x, crossings at the same time, trajectories starting /
 *          ending on cell faces, zero displacements, |Δ| close to 1), each
 *          particle on its own local grid, and checks:
 *          - the discrete continuity equation, (ρ1 - ρ0) + Σ_i Δt/Δx_i
 *            ( J_i(n) - J_i(n - e_i) ) = 0 on every node, with ρ the linear
 *            (CIC) charge density of the initial and final positions
 *          - the deposited current, including the out of plane Jz, against
 *            a double precision host reference (ref_deposit())
 *          - that all accumulators give the same current, up to
 *            round-off
 *
 *          Repeated for all accumulators (acc::type).
 */
int test_dep_current() {
    test_header( __func__ );

    std::vector<float2> x0, x1, qnx;
    std::vector<float> q, vz, qvz;

    // Cell size and time step (non uniform, to check the normalization)
    double const dx[2] = { 0.5, 0.8 };
    double const dt    = 0.3;

    auto add = [&]( float2 a, float2 d, float qp, float v ) {
        x0.push_back( a );
        x1.push_back( make_float2( a.x + d.x, a.y + d.y ) );
        q.push_back( qp );
        vz.push_back( v );
        qnx.push_back( make_float2( qp * dx[0] / dt, qp * dx[1] / dt ) );
        qvz.push_back( qp * v * ( 1.0f / 3.0f ) );
    };

    // Special cases
    add( make_float2( 0.1f, -0.2f ), make_float2( 0, 0 ), 1, 0.7f );            // no motion
    add( make_float2( 0.1f, 0.1f ), make_float2( 0.8f, 0.8f ), 1, 0.3f );       // x, y cross at the same time
    add( make_float2( -0.1f, -0.1f ), make_float2( -0.8f, -0.8f ), -1, -0.5f ); // same, negative
    add( make_float2( 0.3f, -0.3f ), make_float2( 0.4f, -0.4f ), 1, 0.2f );     // x, y at the same time (corner)
    add( make_float2( -0.5f, 0.0f ), make_float2( -0.3f, 0.2f ), 1, 0.4f );     // starts on face, leaves through it
    add( make_float2( 0.25f, 0.25f ), make_float2( 0.25f, 0.25f ), 1, -0.6f );  // ends on (x, y) faces
    add( make_float2( 0.0f, 0.0f ), make_float2( 0.999f, -0.999f ), 2, 0.9f );  // large displacement
    add( make_float2( 0.49f, -0.5f ), make_float2( 0.02f, -0.3f ), 1, 0.1f );
    add( make_float2( 0.0f, 0.4f ), make_float2( 0.6f, 0.3f ), 1, 0.8f );       // y crossing before x
    add( make_float2( 0.4f, 0.0f ), make_float2( 0.3f, -0.6f ), -1, 0.5f );     // x crossing before y
    // All crossing combinations, both directions
    for( int c = 1; c < 4; c++ ) for( int s = -1; s <= 1; s += 2 ) {
        float2 d = make_float2( ( c & 1 ) ? 0.7f * s : 0.1f * s, ( c & 2 ) ? 0.6f * s : -0.05f * s );
        add( make_float2( 0.2f * s, 0.3f * s ), d, s, 0.3f * s );
    }

    // Random trajectories
    uint64_t state = 12345;
    auto rnd = [&]() {
        state = state * 6364136223846793005ULL + 1442695040888963407ULL;
        return static_cast<float>( ( state >> 40 ) * ( 1.0 / 16777216.0 ) );
    };
    for( int i = 0; i < 20000; i++ ) {
        float2 a = make_float2( rnd() - 0.5f, rnd() - 0.5f );
        // Mix of small and large displacements, some components 0
        float2 d;
        float * const dd = &d.x;
        for( int c = 0; c < 2; c++ ) {
            float const r = rnd();
            dd[c] = ( r < 0.1f ) ? 0.0f : 0.998f * ( 2 * rnd() - 1 ) * ( ( r < 0.5f ) ? 1.0f : 0.3f );
        }
        float const v = ( rnd() < 0.1f ) ? 0.0f : 2 * rnd() - 1;
        add( a, d, 2 * rnd() - 1, v );
    }

    int const np = x0.size();
    int const nloc = dep_n * dep_n;

    float2 * d_x0  = gpu::device::malloc<float2>( np );
    float2 * d_x1  = gpu::device::malloc<float2>( np );
    float2 * d_qnx = gpu::device::malloc<float2>( np );
    float  * d_qvz = gpu::device::malloc<float>( np );
    float3 * d_J   = gpu::device::malloc<float3>( np * nloc );
    gpu::device::memcpy_todevice( d_x0, x0.data(), np );
    gpu::device::memcpy_todevice( d_x1, x1.data(), np );
    gpu::device::memcpy_todevice( d_qnx, qnx.data(), np );
    gpu::device::memcpy_todevice( d_qvz, qvz.data(), np );

    // 1 particle per grid, starting in cell (0,0)
    int  * d_off  = gpu::device::malloc<int>( np + 1 );
    int2 * d_cell = gpu::device::malloc<int2>( np );
    {
        std::vector<int> off( np + 1 );
        for( int p = 0; p <= np; p++ ) off[p] = p;
        std::vector<int2> cell( np, make_int2( 0, 0 ) );
        gpu::device::memcpy_todevice( d_off, off.data(), np + 1 );
        gpu::device::memcpy_todevice( d_cell, cell.data(), np );
    }

    int nseg[4] = {0};
    std::vector<float3> Jfirst;

    // Maximum particle charge (reference charge for the accumulators)
    float const qref = 2;

    for( auto const & ac : dep_accumulators ) {
        gpu::device::zero( d_J, np * nloc );
        em2d::dep::test_deposit( ac.type, np, d_off, d_cell, d_x0, d_x1, d_qnx, d_qvz, qref, d_J, nloc, dep_idx( 0, 0 ), dep_n );

        std::vector<float3> J( np * nloc );
        gpu::device::memcpy_tohost( J.data(), d_J, J.size() );

        double max_cont = 0, max_ref = 0, max_jz = 0, max_split = 0;
        bool const first = ( &ac == &dep_accumulators[0] );
        std::string const name = ac.name;

        for( int p = 0; p < np; p++ ) {
            double const xo[2] = { x0[p].x, x0[p].y };
            double const xn[2] = { x1[p].x, x1[p].y };
            int di[2];
            for( int c = 0; c < 2; c++ ) di[c] = ( xn[c] >= 0.5 ) - ( xn[c] < -0.5 );

            // Linear (CIC) charge density of the initial and final positions
            double rho0[ dep_n * dep_n ] = {0}, rho1[ dep_n * dep_n ] = {0};
            for( int a = 0; a < 2; a++ ) for( int b = 0; b < 2; b++ ) {
                auto w = []( double x, int s ) { return s ? 0.5 + x : 0.5 - x; };
                // Final position in the final cell (same float operations as the particle push)
                double const xf[2] = { (double)( x1[p].x - di[0] ), (double)( x1[p].y - di[1] ) };
                rho0[ dep_idx( a, b ) ] += q[p] * w( xo[0], a ) * w( xo[1], b );
                rho1[ dep_idx( di[0] + a, di[1] + b ) ] += q[p] * w( xf[0], a ) * w( xf[1], b );
            }

            // Continuity equation on all nodes
            float3 const * Jp = & J[ p * nloc ];
            auto Jc = [&]( int c, int i, int j ) -> double {
                if ( i < -1 || i >= dep_n - 1 || j < -1 || j >= dep_n - 1 ) return 0;
                float3 const v = Jp[ dep_idx( i, j ) ];
                return ( c == 0 ) ? v.x : ( ( c == 1 ) ? v.y : v.z );
            };
            for( int j = -1; j < dep_n - 1; j++ ) for( int i = -1; i < dep_n - 1; i++ ) {
                double const div = dt / dx[0] * ( Jc( 0, i, j ) - Jc( 0, i-1, j ) ) +
                                   dt / dx[1] * ( Jc( 1, i, j ) - Jc( 1, i, j-1 ) );
                double const res = rho1[ dep_idx( i, j ) ] - rho0[ dep_idx( i, j ) ] + div;
                max_cont = std::max( max_cont, std::abs( res ) / std::max( 1e-3, (double) std::abs( q[p] ) ) );
            }

            // Host reference
            double Jr[ 3 * dep_n * dep_n ] = {0};
            double const qn[2] = { q[p] * dx[0] / dt, q[p] * dx[1] / dt };
            int const ns = ref_deposit( xo, xn, qn, (double) q[p] * vz[p], [&]( int c, int i, int j, double v ) {
                Jr[ 3 * dep_idx( i, j ) + c ] += v;
            });
            if ( first ) nseg[ ns ]++;
            double const jnorm = std::max( 1e-3, std::abs( q[p] ) * 4.0 );
            for( int i = 0; i < nloc; i++ ) {
                float const * v = &Jp[i].x;
                for( int c = 0; c < 3; c++ ) {
                    double const e = std::abs( v[c] - Jr[ 3 * i + c ] ) / jnorm;
                    max_ref = std::max( max_ref, e );
                    if ( c == 2 ) max_jz = std::max( max_jz, e );
                }
            }
        }

        // Accumulators must agree (up to round-off)
        if ( first ) Jfirst = J;
        else {
            for( int p = 0; p < np; p++ ) {
                double const jnorm = std::max( 1e-3, std::abs( q[p] ) * 4.0 );
                for( int i = 0; i < nloc; i++ ) {
                    float3 const a = J[ p * nloc + i ], b = Jfirst[ p * nloc + i ];
                    max_split = std::max( max_split, std::max( std::abs( a.x - b.x ),
                        std::max( std::abs( a.y - b.y ), std::abs( a.z - b.z ) ) ) / jnorm );
                }
            }
        }

        if ( mpi::root() ) {
            if ( first ) printf( "  %d trajectories (%d / %d / %d with 1 / 2 / 3 segments)\n",
                                 np, nseg[1], nseg[2], nseg[3] );
            printf( "  %-15s max. continuity residual %.2e, max. difference vs. reference %.2e (Jz %.2e)",
                    name.c_str(), max_cont, max_ref, max_jz );
            if ( ! first ) printf( ", vs. %s %.2e", dep_accumulators[0].name, max_split );
            printf( "\n" );
        }

        CHECK( max_cont < 1e-6, "%s: continuity equation residual %g", name.c_str(), max_cont );
        CHECK( max_ref  < 1e-6, "%s: difference vs. reference deposit %g", name.c_str(), max_ref );
        CHECK( max_split < 1e-6, "%s: difference vs. %s %g", name.c_str(), dep_accumulators[0].name, max_split );
    }

    gpu::device::free( d_cell ); gpu::device::free( d_off );
    gpu::device::free( d_J ); gpu::device::free( d_qvz ); gpu::device::free( d_qnx );
    gpu::device::free( d_x1 ); gpu::device::free( d_x0 );

    return test_result( __func__, np );
}

/**
 * @brief Global grid (including 1 lower and 2 upper guard cells) gathered
 *        from a tiled vector grid on all ranks, see gather_global()
 */
struct global2 {
    int n[2];
    std::vector<double> v;      // 3 components per cell
    global2( uint2 const g ) : n{ (int) g.x, (int) g.y }, v( 3 * (size_t) ( g.x + 3 ) * ( g.y + 3 ), 0. ) {}
    size_t id( int i, int j ) const {
        return (size_t) ( j + 1 ) * ( n[0] + 3 ) + ( i + 1 );
    }
    double & at( int c, int i, int j ) { return v[ 3 * id( i, j ) + c ]; }
    double & at( int c, int const m[2] ) { return at( c, m[0], m[1] ); }
    double & at( int c, std::array<int,2> const & m ) { return at( c, m[0], m[1] ); }
};

/**
 * @brief Gathers a tiled vector grid (all ranks) into a global grid with
 *        guard cells, on all ranks
 *
 * @note Each global position is written by a single tile: the tile holding
 *       it inside, or, for positions outside the global grid, the edge tile
 *       along those directions
 */
global2 gather_global( grid::tiled2d_vec3<float> & g, MPI_Comm comm ) {
    global2 out( g.get_global_dims() );
    auto v = g.view();
    std::vector<float3> h( v.buffer_size() );
    gpu::device::memcpy_tohost( h.data(), v.d_buffer, h.size() );

    uint2 const ext = v.tile_ext_dims;
    int const gnt[2]  = { (int) g.global_ntiles.x, (int) g.global_ntiles.y };
    int const dims[2] = { (int) v.tile_dims.x, (int) v.tile_dims.y };
    int const gcl[2]  = { (int) v.gc.x.lower, (int) v.gc.y.lower };
    int const ex[2]   = { (int) ext.x, (int) ext.y };

    for( unsigned ty = 0; ty < v.local_ntiles.y; ty++ )
    for( unsigned tx = 0; tx < v.local_ntiles.x; tx++ ) {
        int const t[2] = { (int)( v.local_tile_start.x + tx ), (int)( v.local_tile_start.y + ty ) };
        size_t const t0 = ( static_cast<size_t>( ty ) * v.local_ntiles.x + tx ) * v.tile_vol;
        for( int j = 0; j < ex[1]; j++ ) for( int i = 0; i < ex[0]; i++ ) {
            int const l[2] = { i, j };
            int m[2];
            bool owned = true;
            for( int a = 0; a < 2; a++ ) {
                m[a] = t[a] * dims[a] + l[a] - gcl[a];
                bool const inner = ( l[a] >= gcl[a] && l[a] < gcl[a] + dims[a] );
                bool const low   = ( m[a] < 0 && t[a] == 0 );
                bool const high  = ( m[a] >= out.n[a] && t[a] == gnt[a] - 1 );
                owned = owned && ( inner || low || high ) && m[a] >= -1 && m[a] <= out.n[a] + 1;
            }
            if ( ! owned ) continue;
            float3 const val = h[ t0 + j * ext.x + i ];
            out.at( 0, m ) = val.x; out.at( 1, m ) = val.y; out.at( 2, m ) = val.z;
        }
    }
    MPI_Allreduce( MPI_IN_PLACE, out.v.data(), out.v.size(), MPI_DOUBLE, MPI_SUM, comm );
    return out;
}

/// @brief Current test configuration (see test_current())
struct current_config {
    char const * name;
    em2d::current::bc_type bc;
};

/**
 * @brief Host model of current::process_bc( false ) (image currents) on a
 *        global grid: sets the guard cells (and the tangential current on
 *        pec wall nodes) of all wall faces, directions processed in order
 *
 * @note The tangential components for walls normal to axis a are the other
 *       in plane component and Jz
 */
void host_current_images( global2 & G, em2d::current::bc_type const bc ) {
    using cbc = em2d::current::bc;
    cbc::type const lo[2] = { bc.x.lower, bc.y.lower };
    cbc::type const up[2] = { bc.x.upper, bc.y.upper };
    auto wall = []( cbc::type t ) { return t == cbc::pec || t == cbc::pmc || t == cbc::pec_absorbing; };
    for( int a = 0; a < 2; a++ ) {
        int const a1 = 1 - a, a2 = 2, n = G.n[a];
        for( int side = 0; side < 2; side++ ) {
            cbc::type const t = side ? up[a] : lo[a];
            if ( ! wall( t ) ) continue;
            bool const pec = ( t != cbc::pmc );
            double const pn = pec ? 1 : -1, pt = -pn;
            for( int u = -1; u <= G.n[a1] + 1; u++ ) {
                auto P = [&]( int w ) { std::array<int,2> m; m[a] = w; m[a1] = u; return m; };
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
 *          domain boundaries, with random vz) on the tiled grid, calls
 *          current::advance() and checks:
 *          - the discrete continuity equation on every node not affected by
 *            open boundaries, for the charge density of the real particles
 *            plus their images (pec: opposite sign, pmc: same sign), with
 *            the final positions reflected on pec / pmc walls, removed on
 *            pec_absorbing walls and wrapped on periodic boundaries
 *          - all 3 components (Jz is not constrained by the continuity
 *            equation in 2D) against a host reference: reference deposit of
 *            every trajectory on a global grid, with the current beyond walls
 *            mirrored back into the domain, wall node rules and images
 *          - that the guard cells beyond walls hold the image currents (all
 *            3 components)
 *          - Gauss's law after one field advance from E = B = 0,
 *            emf::advance( current ): div E = Δρ
 *          - (walls / periodic only) that the filtered current matches a
 *            host model of the filter passes with image refresh
 *          The current is deposited with the default (fixed64) accumulator;
 *          a final deposit with the float accumulator must give the same
 *          current up to roundoff.
 */
void test_current_config( uint2 const pdims, uint2 const tile_dims, uint2 const gdims,
    current_config const & c, double & max_cont, double & max_img, double & max_gauss, double & max_filt,
    double & max_ref, double & max_acc ) {

    using cbc = em2d::current::bc;
    em2d::current::bc_type const bc = c.bc;
    cbc::type const lo[2] = { bc.x.lower, bc.y.lower };
    cbc::type const up[2] = { bc.x.upper, bc.y.upper };

    int2 const periodic = make_int2( lo[0] == cbc::periodic, lo[1] == cbc::periodic );
    mpi::cart2d parallel( pdims, periodic );
    uint2 const ntiles = make_uint2( gdims.x / tile_dims.x, gdims.y / tile_dims.y );
    int const n[2] = { (int) gdims.x, (int) gdims.y };
    int const per[2] = { periodic.x, periodic.y };

    double const dxv[2] = { 0.5, 0.8 };
    float2 const dx  = make_float2( dxv[0], dxv[1] );
    float2 const box = make_float2( dx.x * gdims.x, dx.y * gdims.y );
    double const dt  = 0.3;

    // Particles (same on all ranks): global cell coordinates X ∈ [0, n)
    struct particle { double X0[2], d[2], q, vz; };
    std::vector<particle> part;
    uint64_t state = 987654321;
    auto rnd = [&]() {
        state = state * 6364136223846793005ULL + 1442695040888963407ULL;
        return ( state >> 11 ) * ( 1.0 / 9007199254740992.0 );
    };
    for( int i = 0; i < 3000; i++ ) {
        particle p;
        for( int a = 0; a < 2; a++ ) {
            p.X0[a] = rnd() * n[a];
            p.d[a]  = 0.95 * ( 2 * rnd() - 1 );
        }
        // 40% close to a face
        if ( rnd() < 0.4 ) {
            int const a = std::min( 1, (int)( 2 * rnd() ) );
            p.X0[a] = ( rnd() < 0.5 ) ? rnd() * 0.999 : n[a] - 1e-3 - rnd() * 0.998;
        }
        // float positions are used on the device
        for( int a = 0; a < 2; a++ ) {
            int const c0 = std::floor( p.X0[a] );
            float const xf = (float)( p.X0[a] - c0 - 0.5 );
            p.X0[a] = c0 + 0.5 + xf;
            p.d[a] = (float) p.d[a];
        }
        p.q  = 2 * rnd() - 1;
        p.vz = 2 * rnd() - 1;
        part.push_back( p );
    }

    em2d::current cur( ntiles, tile_dims, box, dt, parallel );
    cur.set_bc( bc );

    // Sort particles by local tile
    uint2 const ts = cur.J -> get_local_tile_start();
    uint2 const ln = cur.J -> get_local_ntiles();
    int const nlt = ln.x * ln.y;
    std::vector< std::vector<int> > lists( nlt );
    for( int i = 0; i < (int) part.size(); i++ ) {
        int t[2];
        bool local = true;
        int const tsv[2] = { (int) ts.x, (int) ts.y }, lnv[2] = { (int) ln.x, (int) ln.y };
        int const td[2] = { (int) tile_dims.x, (int) tile_dims.y };
        for( int a = 0; a < 2; a++ ) {
            t[a] = (int) std::floor( part[i].X0[a] ) / td[a] - tsv[a];
            local = local && t[a] >= 0 && t[a] < lnv[a];
        }
        if ( local ) lists[ t[1] * ln.x + t[0] ].push_back( i );
    }
    std::vector<int> off( nlt + 1, 0 );
    std::vector<int2> cell; std::vector<float2> x0, x1, qnx; std::vector<float> qvz;
    for( int t = 0; t < nlt; t++ ) {
        off[t] = cell.size();
        for( int i : lists[t] ) {
            auto const & p = part[i];
            int c0[2]; float xs[2];
            for( int a = 0; a < 2; a++ ) { c0[a] = std::floor( p.X0[a] ); xs[a] = (float)( p.X0[a] - c0[a] - 0.5 ); }
            cell.push_back( make_int2( c0[0] % tile_dims.x, c0[1] % tile_dims.y ) );
            x0.push_back( make_float2( xs[0], xs[1] ) );
            x1.push_back( make_float2( xs[0] + (float) p.d[0], xs[1] + (float) p.d[1] ) );
            qnx.push_back( make_float2( p.q * dxv[0] / dt, p.q * dxv[1] / dt ) );
            qvz.push_back( p.q * p.vz / 3 );
        }
    }
    off[nlt] = cell.size();
    int const np = std::max<int>( 1, cell.size() );

    int * d_off = gpu::device::malloc<int>( nlt + 1 );
    int2 * d_cell = gpu::device::malloc<int2>( np );
    float2 * d_x0 = gpu::device::malloc<float2>( np );
    float2 * d_x1 = gpu::device::malloc<float2>( np );
    float2 * d_qnx = gpu::device::malloc<float2>( np );
    float * d_qvz = gpu::device::malloc<float>( np );
    gpu::device::memcpy_todevice( d_off, off.data(), nlt + 1 );
    if ( cell.size() ) {
        gpu::device::memcpy_todevice( d_cell, cell.data(), cell.size() );
        gpu::device::memcpy_todevice( d_x0, x0.data(), cell.size() );
        gpu::device::memcpy_todevice( d_x1, x1.data(), cell.size() );
        gpu::device::memcpy_todevice( d_qnx, qnx.data(), cell.size() );
        gpu::device::memcpy_todevice( d_qvz, qvz.data(), cell.size() );
    }

    auto deposit = [&]( acc::type const type = acc::type::fixed64 ) {
        cur.zero();
        auto const Jv = cur.J -> view();
        // Particle charges are in [-1, 1]
        em2d::dep::test_deposit( type, nlt, d_off, d_cell, d_x0, d_x1, d_qnx, d_qvz, 1.0f,
            Jv.tile_buffer( 0u ), Jv.tile_vol, Jv.inner_offset, Jv.tile_ystride() );
        cur.advance();
    };

    deposit();
    global2 G = gather_global( * cur.J, parallel.get_comm() );

    // Last fixed64 deposit (compared with the float accumulator deposit below)
    global2 Glast = G;

    // Charge density (real + image charges) of the initial and final positions
    auto wall = []( cbc::type t ) { return t == cbc::pec || t == cbc::pmc || t == cbc::pec_absorbing; };
    global2 rho( gdims );     // component 0: initial, component 1: final
    for( auto const & p : part ) {
        for( int f = 0; f < 2; f++ ) {
            double X[2];
            bool alive = true;
            for( int a = 0; a < 2; a++ ) {
                X[a] = p.X0[a] + ( f ? p.d[a] : 0 );
                if ( X[a] < 0 || X[a] >= n[a] ) {
                    cbc::type const t = ( X[a] < 0 ) ? lo[a] : up[a];
                    if ( t == cbc::periodic ) X[a] += ( X[a] < 0 ) ? n[a] : -n[a];
                    else if ( t == cbc::pec || t == cbc::pmc ) X[a] = ( X[a] < 0 ) ? -X[a] : 2.0 * n[a] - X[a];
                    else alive = false;   // absorbed / leaves through open boundary
                }
            }
            if ( ! alive ) continue;
            int c0[2]; double w[2];
            for( int a = 0; a < 2; a++ ) { c0[a] = std::floor( X[a] ); w[a] = X[a] - c0[a]; }
            for( int j = 0; j < 2; j++ ) for( int i = 0; i < 2; i++ ) {
                int m[2] = { c0[0] + i, c0[1] + j };
                for( int a = 0; a < 2; a++ ) if ( per[a] ) m[a] %= n[a];
                rho.at( f, m ) += p.q * ( i ? w[0] : 1 - w[0] ) * ( j ? w[1] : 1 - w[1] );
            }
        }
    }

    // Image charges on the wall nodes
    auto image_factor = [&]( int const m[2] ) {
        double f = 1;
        for( int a = 0; a < 2; a++ ) {
            if ( m[a] == 0 && wall( lo[a] ) )    f *= ( lo[a] == cbc::pmc ) ? 2 : 0;
            if ( m[a] == n[a] && wall( up[a] ) ) f *= ( up[a] == cbc::pmc ) ? 2 : 0;
        }
        return f;
    };

    // Nodes checked: open (none) boundaries affect the 2 nearest nodes
    int lo_m[2], hi_m[2];
    for( int a = 0; a < 2; a++ ) {
        lo_m[a] = ( lo[a] == cbc::none ) ? 2 : 0;
        hi_m[a] = ( up[a] == cbc::none ) ? n[a] - 2 : ( up[a] == cbc::periodic ? n[a] - 1 : n[a] );
    }
    auto Jw = [&]( global2 & g, int comp, int m[2] ) {
        int mm[2] = { m[0], m[1] };
        for( int a = 0; a < 2; a++ ) if ( lo[a] == cbc::periodic ) mm[a] = ( mm[a] + n[a] ) % n[a];
        return g.at( comp, mm );
    };

    double jmax = 1e-30;
    for( double v : G.v ) jmax = std::max( jmax, std::abs( v ) );

    double cont = 0;
    for( int j = lo_m[1]; j <= hi_m[1]; j++ ) for( int i = lo_m[0]; i <= hi_m[0]; i++ ) {
        int m[2] = { i, j };
        double div = 0;
        for( int a = 0; a < 2; a++ ) {
            int mm[2] = { i, j }; mm[a] -= 1;
            div += dt / dxv[a] * ( Jw( G, a, m ) - Jw( G, a, mm ) );
        }
        double const f = image_factor( m );
        double const res = f * ( rho.at( 1, m ) - rho.at( 0, m ) ) + div;
        cont = std::max( cont, std::abs( res ) );
    }

    // Image currents in the guard cells
    global2 Gi = G;
    host_current_images( Gi, bc );
    double img = 0;
    for( size_t i = 0; i < G.v.size(); i++ ) img = std::max( img, std::abs( G.v[i] - Gi.v[i] ) );

    // Host reference of all 3 components (Jz is not constrained by the
    // continuity equation in 2D): reference deposit of every trajectory on a
    // global grid, with the current deposited beyond a wall mirrored back
    // into the domain (reflected particles; normal component reversed,
    // dropped on pec_absorbing walls), wrapped on periodic boundaries, then
    // the wall nodes (tangential current doubled on pmc walls, 0 on pec
    // walls) and the image currents
    double ref = 0;
    {
        global2 R( gdims );
        for( auto const & p : part ) {
            int c0[2]; double xo[2], xn[2];
            for( int a = 0; a < 2; a++ ) {
                c0[a] = std::floor( p.X0[a] );
                float const xs = (float)( p.X0[a] - c0[a] - 0.5 );
                xo[a] = xs;
                xn[a] = (double)( xs + (float) p.d[a] );   // same float sum as the device positions
            }
            double const qn[2] = { p.q * dxv[0] / dt, p.q * dxv[1] / dt };
            ref_deposit( xo, xn, qn, (double)(float)( p.q * p.vz / 3 ) * 3, [&]( int comp, int i, int j, double v ) {
                int m[2] = { c0[0] + i, c0[1] + j };
                for( int a = 0; a < 2; a++ ) {
                    bool const normal = ( comp == a );      // half integer position along a
                    if ( per[a] ) { m[a] = ( m[a] + n[a] ) % n[a]; continue; }
                    // Lower wall: positions < 0, upper wall: positions > n
                    bool const below = ( m[a] < 0 );
                    bool const above = normal ? ( m[a] >= n[a] ) : ( m[a] > n[a] );
                    cbc::type const t = below ? lo[a] : up[a];
                    if ( ( below || above ) && wall( t ) ) {
                        if ( t == cbc::pec_absorbing ) return;
                        if ( normal ) { m[a] = below ? -m[a] - 1 : 2 * n[a] - m[a] - 1; v = -v; }
                        else          { m[a] = below ? -m[a]     : 2 * n[a] - m[a]; }
                    }
                }
                R.at( comp, m ) += v;
            });
        }
        // Wall nodes (tangential components)
        for( int a = 0; a < 2; a++ ) {
            int const a1 = 1 - a;
            for( int side = 0; side < 2; side++ ) {
                cbc::type const t = side ? up[a] : lo[a];
                if ( ! wall( t ) ) continue;
                double const f = ( t == cbc::pmc ) ? 2 : 0;
                for( int u = -1; u <= n[a1] + 1; u++ ) {
                    std::array<int,2> m; m[a] = side ? n[a] : 0; m[a1] = u;
                    R.at( a1, m ) *= f;
                    R.at( 2,  m ) *= f;
                }
            }
        }
        host_current_images( R, bc );

        // Compare all components: periodic directions [0,n), walls [-1,n+1]
        // (images included), open boundaries away from the 2 nearest nodes
        int rlo[2], rhi[2];
        for( int a = 0; a < 2; a++ ) {
            rlo[a] = per[a] ? 0 : ( lo[a] == cbc::none ? 2 : -1 );
            rhi[a] = per[a] ? n[a] - 1 : ( up[a] == cbc::none ? n[a] - 2 : n[a] + 1 );
        }
        for( int j = rlo[1]; j <= rhi[1]; j++ ) for( int i = rlo[0]; i <= rhi[0]; i++ )
            for( int comp = 0; comp < 3; comp++ )
                ref = std::max( ref, std::abs( G.at( comp, i, j ) - R.at( comp, i, j ) ) );
    }

    // Gauss's law after one field advance from E = B = 0
    em2d::emf::bc_type ebc;
    auto to_emf = []( cbc::type t ) {
        switch( t ) {
            case cbc::periodic: return em2d::emf::bc::periodic;
            case cbc::pmc:      return em2d::emf::bc::pmc;
            case cbc::pec:
            case cbc::pec_absorbing: return em2d::emf::bc::pec;
            default:            return em2d::emf::bc::none;
        }
    };
    ebc.x.lower = to_emf( lo[0] ); ebc.x.upper = to_emf( up[0] );
    ebc.y.lower = to_emf( lo[1] ); ebc.y.upper = to_emf( up[1] );
    em2d::emf emf( ntiles, tile_dims, box, dt, parallel );
    emf.set_bc( ebc );
    emf.advance( cur );
    global2 E = gather_global( * emf.E, parallel.get_comm() );
    double gauss = 0, emax = 1e-30;
    for( double v : E.v ) emax = std::max( emax, std::abs( v ) );
    for( int j = lo_m[1]; j <= hi_m[1]; j++ ) for( int i = lo_m[0]; i <= hi_m[0]; i++ ) {
        int m[2] = { i, j };
        double div = 0;
        for( int a = 0; a < 2; a++ ) {
            int mm[2] = { i, j }; mm[a] -= 1;
            div += ( Jw( E, a, m ) - Jw( E, a, mm ) ) / dxv[a];
        }
        double const res = div - image_factor( m ) * ( rho.at( 1, m ) - rho.at( 0, m ) );
        gauss = std::max( gauss, std::abs( res ) );
    }

    // Filter (walls / periodic only): compensated filter along x and y
    double filt = 0;
    bool const has_open = ( lo[0] == cbc::none || lo[1] == cbc::none ||
                            up[0] == cbc::none || up[1] == cbc::none );
    if ( ! has_open ) {
        cur.set_filter( em2d::filter::compensated( em2d::filter::axis::xy, 1 ) );
        deposit();
        global2 Gf = gather_global( * cur.J, parallel.get_comm() );
        Glast = Gf;

        // Host model: passes along x and y (interior and first upper guard
        // cell), then guard cell update (periodic) and image currents
        global2 H = G;
        auto pass = [&]( double ka, double kb, double kc ) {
            for( int a = 0; a < 2; a++ ) {
                global2 T = H;
                for( int j = -1; j <= n[1] + 1; j++ ) for( int i = -1; i <= n[0] + 1; i++ ) {
                    int m[2] = { i, j };
                    if ( m[a] < 0 || m[a] > n[a] ) continue;
                    int mm[2] = { i, j }, mp[2] = { i, j };
                    mm[a]--; mp[a]++;
                    bool ok = true;
                    for( int b = 0; b < 2; b++ ) ok = ok && mm[b] >= -1 && mp[b] <= n[b] + 1;
                    if ( ! ok ) continue;
                    for( int comp = 0; comp < 3; comp++ )
                        T.at( comp, m ) = ka * H.at( comp, mm ) + kb * H.at( comp, m ) + kc * H.at( comp, mp );
                }
                H = T;
            }
            // Periodic guard cells
            for( int a = 0; a < 2; a++ ) {
                if ( lo[a] != cbc::periodic ) continue;
                for( int j = -1; j <= n[1] + 1; j++ ) for( int i = -1; i <= n[0] + 1; i++ ) {
                    int m[2] = { i, j };
                    if ( m[a] >= 0 && m[a] < n[a] ) continue;
                    int s[2] = { i, j }; s[a] = ( m[a] + n[a] ) % n[a];
                    for( int comp = 0; comp < 3; comp++ ) H.at( comp, m ) = H.at( comp, s );
                }
            }
            host_current_images( H, bc );
        };
        pass( 0.25, 0.5, 0.25 );
        pass( -0.25, 1.5, -0.25 );
        for( int j = -1; j <= n[1] + 1; j++ ) for( int i = -1; i <= n[0] + 1; i++ )
            for( int comp = 0; comp < 3; comp++ )
                filt = std::max( filt, std::abs( Gf.at( comp, i, j ) - H.at( comp, i, j ) ) );
        filt /= jmax;
    }

    // The float accumulator must give the same current, up to float roundoff
    double accd = 0;
    {
        deposit( acc::type::fp32 );
        global2 const Gf = gather_global( * cur.J, parallel.get_comm() );
        for( size_t i = 0; i < Gf.v.size(); i++ ) accd = std::max( accd, std::abs( Gf.v[i] - Glast.v[i] ) );
        accd /= jmax;
    }

    gpu::device::free( d_qvz ); gpu::device::free( d_qnx ); gpu::device::free( d_x1 ); gpu::device::free( d_x0 );
    gpu::device::free( d_cell ); gpu::device::free( d_off );

    cont /= jmax; img /= jmax; gauss /= emax; ref /= jmax;

    CHECK( cont < 1e-5, "%s: continuity residual %g (pdims %u,%u tile %u,%u)", c.name, cont, pdims.x, pdims.y, tile_dims.x, tile_dims.y );
    CHECK( ref < 1e-5, "%s: difference vs. host reference current %g (pdims %u,%u tile %u,%u)", c.name, ref, pdims.x, pdims.y, tile_dims.x, tile_dims.y );
    CHECK( img < 1e-6, "%s: image currents error %g (pdims %u,%u tile %u,%u)", c.name, img, pdims.x, pdims.y, tile_dims.x, tile_dims.y );
    CHECK( gauss < 1e-5, "%s: Gauss's law residual %g (pdims %u,%u tile %u,%u)", c.name, gauss, pdims.x, pdims.y, tile_dims.x, tile_dims.y );
    CHECK( filt < 1e-5, "%s: filtered current error %g (pdims %u,%u tile %u,%u)", c.name, filt, pdims.x, pdims.y, tile_dims.x, tile_dims.y );
    CHECK( accd < 1e-5, "%s: float vs fixed64 accumulator difference %g (pdims %u,%u tile %u,%u)", c.name, accd, pdims.x, pdims.y, tile_dims.x, tile_dims.y );

    max_cont = std::max( max_cont, cont ); max_img = std::max( max_img, img );
    max_gauss = std::max( max_gauss, gauss ); max_filt = std::max( max_filt, filt );
    max_ref = std::max( max_ref, ref );
    max_acc = std::max( max_acc, accd );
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

    using cbc = em2d::current::bc;
    uint2 const gdims = make_uint2( 24, 16 );
    // Walls require tile_dims >= 4
    uint2 const tiles[] = { make_uint2( 4, 4 ), make_uint2( 6, 8 ) };

    auto make_bc = []( cbc::type xl, cbc::type xu, cbc::type yl, cbc::type yu ) {
        em2d::current::bc_type b;
        b.x.lower = xl; b.x.upper = xu;
        b.y.lower = yl; b.y.upper = yu;
        return b;
    };

    current_config const configs[] = {
        { "periodic",               make_bc( cbc::periodic, cbc::periodic, cbc::periodic, cbc::periodic ) },
        { "x pec, y pmc",           make_bc( cbc::pec, cbc::pec, cbc::pmc, cbc::pmc ) },
        { "x pmc/pec, y pec/pmc",   make_bc( cbc::pmc, cbc::pec, cbc::pec, cbc::pmc ) },
        { "x pec_abs, y per",       make_bc( cbc::pec_absorbing, cbc::pec_absorbing, cbc::periodic, cbc::periodic ) },
        { "x per, y pec/pec_abs",   make_bc( cbc::periodic, cbc::periodic, cbc::pec, cbc::pec_absorbing ) },
        { "x none, y pec/pmc",      make_bc( cbc::none, cbc::none, cbc::pec, cbc::pmc ) },
    };

    for( auto const & c : configs ) {
        int n = 0;
        double cont = 0, img = 0, gauss = 0, filt = 0, ref = 0, accd = 0;
        for_all_partitions( [&]( uint2 const dims ) {
            for( auto const & td : tiles ) {
                if ( ! tiles_fit( gdims, td, dims ) ) continue;
                test_current_config( dims, td, gdims, c, cont, img, gauss, filt, ref, accd );
                n++;
            }
        });
        if ( mpi::rank() == 0 ) printf( "  %-24s %3d configs, continuity %.1e, reference %.1e, images %.1e, Gauss %.1e, filter %.1e, float %.1e\n",
            c.name, n, cont, ref, img, gauss, filt, accd );
        nconfig += n;
    }

    return test_result( __func__, nconfig );
}

// -----------------------------------------------------------------------------
// Species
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
 * @brief Order dependent hash of a particle (tile, index, cell, x, u)
 */
uint64_t part_hash( host_part const & h ) {
    auto bits = []( float f ) { uint32_t b; std::memcpy( &b, &f, 4 ); return (uint64_t) b; };
    uint64_t s = hash64( ( (uint64_t) h.gtile << 32 ) | (uint32_t) h.idx );
    for( int a = 0; a < 2; a++ ) s = hash64( s ^ (uint64_t)(uint32_t) h.cell[a] );
    s = hash64( s ^ bits( h.x.x ) ); s = hash64( s ^ bits( h.x.y ) );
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
    float2 center;
    bool operator()( int const shift[2], int const cell[2], float2 const pos, float2 const dx ) const {
        float const p[2] = { pos.x, pos.y };
        float const d[2] = { dx.x, dx.y };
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
            float const c[2] = { center.x, center.y };
            double g[2];
            for( int i = 0; i < 2; i++ )
                g[i] = std::fma( ( shift[i] + cell[i] ) + ( p[i] + 0.5 ), (double) d[i], - (double) c[i] );
            return std::fma( g[0], g[0], g[1] * g[1] ) < (double)( a * a );
        }
        default:
            return true;
        }
    }
};

/**
 * @brief Tests density profile injection (counts, positions and particle
 *        order), the udist distributions, and the partition independence of
 *        the initial particle data
 */
int test_inject() {
    test_header( __func__ );
    int nconfig = 0;

    uint2 const tile_dims = make_uint2( 4, 3 );
    uint2 const ntiles    = make_uint2( 4, 4 );
    uint2 const gdims     = make_uint2( ntiles.x * tile_dims.x, ntiles.y * tile_dims.y );
    uint2 const ppc       = make_uint2( 2, 3 );
    float2 const dx       = make_float2( 0.5, 0.4 );

    struct pconf { char const * name; host_profile h; std::unique_ptr<em2d::density::profile> p; };
    std::vector<pconf> profiles;
    auto add = [&]( char const * name, host_profile h, std::unique_ptr<em2d::density::profile> p ) {
        profiles.push_back( pconf{ name, h, std::move( p ) } );
    };
    add( "uniform", { 0, 0, 0, 0, {} }, std::make_unique<em2d::density::uniform>( 1.0 ) );
    add( "step x",  { 1, 0, 3.3f, 0, {} }, std::make_unique<em2d::density::step>( coord::cart2d::x, 1.0, 3.3 ) );
    add( "step y",  { 1, 1, 2.1f, 0, {} }, std::make_unique<em2d::density::step>( coord::cart2d::y, 1.0, 2.1 ) );
    add( "slab x",  { 2, 0, 1.7f, 5.2f, {} }, std::make_unique<em2d::density::slab>( coord::cart2d::x, 1.0, 1.7, 5.2 ) );
    add( "slab y",  { 2, 1, 0.9f, 3.0f, {} }, std::make_unique<em2d::density::slab>( coord::cart2d::y, 1.0, 0.9, 3.0 ) );
    add( "sphere",  { 3, 0, 2.3f, 0, make_float2( 4.1, 2.5 ) },
        std::make_unique<em2d::density::sphere>( 1.0, make_float2( 4.1, 2.5 ), 2.3 ) );

    // Injection ranges (global cells, inclusive)
    struct range_conf { char const * name; int lo[2], hi[2]; };
    range_conf const ranges[] = {
        { "full",     { 0, 0 }, { (int) gdims.x - 1, (int) gdims.y - 1 } },
        { "partial",  { 3, 2 }, { 13, 9 } },
        { "x layer",  { (int) gdims.x - 1, 0 }, { (int) gdims.x - 1, (int) gdims.y - 1 } },
    };

    for( auto const & pc : profiles ) for( auto const & rc : ranges ) {
        uint64_t ref_hash = 0;
        bool first = true;
        for_all_partitions( [&]( uint2 const dims ) {
            if ( ntiles.x < dims.x || ntiles.y < dims.y ) return;
            mpi::cart2d parallel( dims, make_int2( 1, 1 ) );
            part2d::particles part( ntiles, tile_dims, 1, parallel );
            uint2 const ln  = part.get_local_ntiles();
            int const nlt   = ln.x * ln.y;
            uint2 const ts  = part.get_local_tile_start();
            int const lo2[2] = { (int)( ts.x * tile_dims.x ), (int)( ts.y * tile_dims.y ) };
            int const ld2[2] = { (int)( ln.x * tile_dims.x ), (int)( ln.y * tile_dims.y ) };

            // Local injection range (empty ranges are skipped below)
            int llo[2], lhi[2];
            bool empty = false;
            for( int a = 0; a < 2; a++ ) {
                llo[a] = std::max( rc.lo[a] - lo2[a], 0 );
                lhi[a] = std::min( rc.hi[a] - lo2[a], ld2[a] - 1 );
                empty = empty || ( llo[a] > lhi[a] );
            }
            bounds_2d<unsigned int> range;
            if ( empty ) {
                // Range outside this rank: use an inverted range, nothing is injected
                range.x = bounds<unsigned int>( 1, 0 ); range.y = range.x;
            } else {
                range.x = bounds<unsigned int>( llo[0], lhi[0] );
                range.y = bounds<unsigned int>( llo[1], lhi[1] );
            }

            // Count and inject
            int * d_np = gpu::device::malloc<int>( nlt );
            pc.p -> np_inject( part, ppc, dx, make_float2( 0, 0 ), range, d_np );
            int const total = gpu::device::exscan_reduce_add( part.get_tile_offset(), d_np, nlt );
            part.grow_buffer( std::max( total, 1 ) );
            pc.p -> inject( part, ppc, dx, make_float2( 0, 0 ), range );
            std::vector<int> np_count( nlt );
            gpu::device::memcpy_tohost( np_count.data(), d_np, nlt );
            gpu::device::free( d_np );

            auto hp = host_particles( part );

            // Host model, tile by tile
            std::vector<host_part> ref;
            std::vector<int> ref_count( nlt, 0 );
            for( int t = 0; t < nlt; t++ ) {
                int const c[2]  = { t % (int) ln.x, t / (int) ln.x };
                int const g[2]  = { (int) ts.x + c[0], (int) ts.y + c[1] };
                int const td[2] = { (int) tile_dims.x, (int) tile_dims.y };
                int const shift[2] = { g[0] * td[0], g[1] * td[1] };
                int r0[2], r1[2];
                bool ok = ! empty;
                for( int a = 0; a < 2 && ok; a++ ) {
                    int const tl = c[a] * td[a];
                    r0[a] = std::max( llo[a] - tl, 0 );
                    r1[a] = std::min( lhi[a] - tl, td[a] - 1 );
                    ok = r0[a] <= r1[a];
                }
                if ( ! ok ) continue;
                int const row = r1[0] - r0[0] + 1, col = r1[1] - r0[1] + 1;
                int const vol = row * col;
                int const npc = ppc.x * ppc.y;
                int k = 0;
                for( int n = 0; n < vol * npc; n++ ) {
                    int const pidx = n / vol, cidx = n % vol;
                    int const i1 = pidx / ppc.x, i0 = pidx % ppc.x;
                    int const cell[2] = { cidx % row + r0[0], cidx / row + r0[1] };
                    float2 const pos = make_float2(
                        std::fma( 1.0 / ppc.x, i0 + 0.5, -0.5 ),
                        std::fma( 1.0 / ppc.y, i1 + 0.5, -0.5 ) );
                    if ( ! pc.h( shift, cell, pos, dx ) ) continue;
                    host_part h;
                    h.gtile = g[1] * (int) ntiles.x + g[0];
                    h.idx = k++;
                    for( int a = 0; a < 2; a++ ) h.cell[a] = shift[a] + cell[a];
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
            CHECK( h == ref_hash, "%s / %s: particle data depends on partition (%u,%u)", pc.name, rc.name, dims.x, dims.y );
            nconfig++;
        });
    }

    // Velocity distributions (full uniform injection)
    {
        uint64_t ref_th = 0;
        std::map< std::pair<int,int>, std::array<float,3> > ref_tc;
        bool first = true;
        double max_mean = 0, max_std = 0, max_cell = 0, max_tc = 0;
        for_all_partitions( [&]( uint2 const dims ) {
            if ( ntiles.x < dims.x || ntiles.y < dims.y ) return;
            mpi::cart2d parallel( dims, make_int2( 1, 1 ) );
            part2d::particles part( ntiles, tile_dims, 1, parallel );
            uint2 const ln = part.get_local_ntiles();
            int const nlt  = ln.x * ln.y;
            em2d::density::uniform den( 1.0 );
            int * d_np = gpu::device::malloc<int>( nlt );
            den.np_inject( part, ppc, dx, make_float2( 0, 0 ), part.local_range(), d_np );
            int const total = gpu::device::exscan_reduce_add( part.get_tile_offset(), d_np, nlt );
            part.grow_buffer( total );
            den.inject( part, ppc, dx, make_float2( 0, 0 ), part.local_range() );
            gpu::device::free( d_np );

            float3 const uth = make_float3( 0.1, 0.2, 0.3 );
            float3 const ufl = make_float3( 0.5, -0.25, 0.125 );

            // cold
            em2d::udist::cold( ufl ).set( part, 7 );
            {
                auto hp = host_particles( part );
                size_t bad = 0;
                for( auto const & h : hp ) bad += ( h.u.x != ufl.x || h.u.y != ufl.y || h.u.z != ufl.z );
                CHECK( bad == 0, "udist::cold: %zu particles with wrong u", bad );
            }

            // thermal: global moments
            em2d::udist::thermal( uth, ufl ).set( part, 7 );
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
            em2d::udist::thermal_corr( uth, ufl, 2 ).set( part, 7 );
            hp = host_particles( part );
            std::map< std::array<int,2>, std::array<double,4> > cells;
            for( auto const & h : hp ) {
                auto & c = cells[ { h.cell[0], h.cell[1] } ];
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
            CHECK( hth == ref_th, "udist::thermal depends on partition (%u,%u)", dims.x, dims.y );
            CHECK( tc.size() == ref_tc.size(), "udist::thermal_corr number of particles depends on partition (%u,%u)", dims.x, dims.y );
            double tc_err = 0;
            for( auto const & [key, v] : tc ) {
                auto const r = ref_tc.find( key );
                if ( r == ref_tc.end() ) { tc_err = 1; break; }
                for( int a = 0; a < 3; a++ ) tc_err = std::max<double>( tc_err, std::abs( v[a] - r -> second[a] ) );
            }
            CHECK( tc_err < 1e-5, "udist::thermal_corr depends on partition (%u,%u), max difference %g", dims.x, dims.y, tc_err );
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

    // Only particles at rest or cold beams moving forward can be used with a
    // moving window
    {
        float3 const u0 = make_float3( 0, 0, 0 ), u1 = make_float3( 0.1, 0.1, 0.1 );
        using namespace em2d::udist;
        CHECK( none().moving_window() && cold( u0 ).moving_window(), "particles at rest must be allowed with a moving window" );
        CHECK( none().clone() -> moving_window() && cold( u1 ).clone() -> moving_window(), "wrong moving_window() in clones" );
        CHECK( cold( make_float3( 10, 0, 0 ) ).moving_window(), "forward beams must be allowed with a moving window" );
        CHECK( ! cold( make_float3( -0.1, 0, 0 ) ).moving_window(), "backward drifts must not be allowed with a moving window" );
        for( auto const u : { make_float3( 0, 0.1, 0 ), make_float3( 0, 0, 0.1 ) } )
            CHECK( ! cold( u ).moving_window(), "transverse drifts must not be allowed with a moving window" );
        CHECK( ! thermal( u1 ).moving_window() && ! thermal( u1, u1 ).moving_window() && ! thermal_corr( u1, u1 ).moving_window(),
            "thermal distributions must not be allowed with a moving window" );
    }

    return test_result( __func__, nconfig );
}

/**
 * @brief Initializes a species with the given momentum distribution
 *
 * @note  Species do not allow a temperature with a moving window. Some tests
 *        use a thermal plasma to exercise the moving window code (the
 *        particles injected by the window are at rest), so in this case the
 *        momenta are set after the initialization. The momenta are the same as
 *        when using set_udist().
 */
void initialize_udist( em2d::species & s, em2d::udist::type const & d, float2 const box, uint2 const ntiles, uint2 const tile_dims,
    double const dt, int const id, mpi::cart2d & parallel, bool const mov_window )
{
    if ( ! mov_window ) s.set_udist( d );
    s.initialize( box, ntiles, tile_dims, dt, id, parallel, mov_window );
    if ( mov_window ) d.set( s.get_particles(), id );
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
 *          functions of the position of each Yee component, which bilinear
 *          interpolation reproduces exactly. Particle positions are
 *          randomized by free streaming a thermal distribution. The momenta
 *          after a single push_move() (fused push / move / deposit, no tile
 *          sort, so the particle order is unchanged) are compared with a
 *          host (double precision) version of the pushers, using the
 *          analytic field values at the particle positions. The time
 *          centered energy is also checked, and the particles must have
 *          moved with the new momenta.
 */
int test_push() {
    test_header( __func__ );
    int nconfig = 0;

    uint2 const tile_dims = make_uint2( 4, 4 );
    uint2 const ntiles    = make_uint2( 4, 3 );
    uint2 const gdims     = make_uint2( ntiles.x * tile_dims.x, ntiles.y * tile_dims.y );
    float2 const box      = make_float2( 0.5 * gdims.x, 0.4 * gdims.y );
    double const dt       = 0.1;

    // Yee component positions (cell units), E: [c][a], B: [c][a]
    double const Eoff[3][2] = { { 0.5, 0 }, { 0, 0.5 }, { 0, 0 } };
    double const Boff[3][2] = { { 0, 0.5 }, { 0.5, 0 }, { 0.5, 0.5 } };

    // Linear fields F_c = f0 + sum_a g[a] X_a
    double const Ef0[3] = { 0.3, -0.2, 0.15 };
    double const Eg[3][2] = { { 0.11, -0.07 }, { -0.04, 0.09 }, { 0.06, 0.03 } };
    double const Bf0[3] = { -0.5, 0.8, 0.35 };
    double const Bg[3][2] = { { 0.08, 0.05 }, { -0.03, 0.07 }, { 0.10, -0.09 } };
    auto field = []( double const f0[3], double const g[3][2], int c, double const X[2] ) {
        return f0[c] + g[c][0] * X[0] + g[c][1] * X[1];
    };

    double max_err = 0, max_eerr = 0, max_xerr = 0;

    for_all_partitions( [&]( uint2 const dims ) {
        if ( ntiles.x < dims.x || ntiles.y < dims.y ) return;
        mpi::cart2d parallel( dims, make_int2( 1, 1 ) );

        // case: 0 - E only (boris), 1 - B only (boris), 2 - E and B (boris), 3 - E and B (euler)
        for( int cs = 0; cs < 4; cs++ ) {
            bool const useE = ( cs != 1 ), useB = ( cs != 0 );
            bool const euler = ( cs == 3 );

            em2d::species s( "electrons", -1.0, make_uint2( 2, 2 ) );
            s.set_udist( em2d::udist::thermal( make_float3( 0.4, 0.4, 0.4 ) ) );
            s.push_type = euler ? em2d::species::pusher::euler : em2d::species::pusher::boris;
            s.initialize( box, ntiles, tile_dims, dt, 0, parallel, false );

            // Randomize positions
            for( int i = 0; i < 3; i++ ) s.advance();

            // Set initial velocity
            float3 const u0 = make_float3( 0.3, -0.5, 0.7 );
            set_u( s.get_particles(), [&]( host_part const & h ) {
                // Small variation with position
                return make_float3( u0.x + 0.01f * ( h.cell[0] % 3 ), u0.y, u0.z - 0.02f * ( h.cell[1] % 2 ) );
            } );
            auto hp0 = host_particles( s.get_particles() );

            em2d::emf emf( ntiles, tile_dims, box, dt, parallel );
            fill_all( * emf.E, [&]( int c, int i, int j, bool ) {
                double const X[2] = { i + Eoff[c][0], j + Eoff[c][1] };
                return useE ? (float) field( Ef0, Eg, c, X ) : 0.0f;
            } );
            fill_all( * emf.B, [&]( int c, int i, int j, bool ) {
                double const X[2] = { i + Boff[c][0], j + Boff[c][1] };
                return useB ? (float) field( Bf0, Bg, c, X ) : 0.0f;
            } );

            // Fused push / move / deposit (no tile sort, so the particle
            // order is unchanged)
            em2d::current cur( ntiles, tile_dims, box, dt, parallel );
            cur.zero();
            s.push_move( * emf.E, * emf.B, * cur.J );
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

            CHECK( err < 1e-5, "case %d: max velocity error %g (pdims %u,%u)", cs, err, dims.x, dims.y );
            CHECK( eerr < 1e-5, "case %d: energy relative error %g (pdims %u,%u)", cs, eerr, dims.x, dims.y );
            CHECK( xerr < 1e-5, "case %d: max position error %g (pdims %u,%u)", cs, xerr, dims.x, dims.y );
            max_err = std::max( max_err, err );
            max_eerr = std::max( max_eerr, eerr );
            max_xerr = std::max( max_xerr, xerr );
            nconfig++;
        }
    });

    if ( mpi::rank() == 0 ) printf( "  max velocity error %.1e, max energy error %.1e, max position error %.1e\n",
        max_err, max_eerr, max_xerr );

    return test_result( __func__, nconfig );
}

/**
 * @brief Species run configuration (species, current and emf boundaries)
 */
struct species_config {
    char const * name;
    // per axis: 0 - periodic, 1 - pec walls, 2 - pmc walls, 3 - open; [axis][lower/upper]
    int bnd[2][2];
    // Use a moving window (requires open x boundaries)
    bool mov_window = false;
    // Current accumulation in the move / deposit kernel
    em2d::species::deposit deposit = em2d::species::deposit::fixed64;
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
void test_species_config( uint2 const pdims, uint2 const tile_dims, uint2 const gdims,
    species_config const & c, double & max_gauss, double & max_rho )
{
    using sbc = em2d::species::bc;
    using cbc = em2d::current::bc;
    using ebc = em2d::emf::bc;

    em2d::species::bc_type sb;
    em2d::current::bc_type cb;
    em2d::emf::bc_type eb;
    int periodic[2];
    sbc::type sl[2], su[2];
    cbc::type cl[2], cu[2];
    ebc::type el[2], eu[2];
    for( int a = 0; a < 2; a++ ) {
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
    sb.x = { sl[0], su[0] }; sb.y = { sl[1], su[1] };
    cb.x = { cl[0], cu[0] }; cb.y = { cl[1], cu[1] };
    eb.x = { el[0], eu[0] }; eb.y = { el[1], eu[1] };

    mpi::cart2d parallel( pdims, make_int2( periodic[0], periodic[1] ) );
    uint2 const ntiles = make_uint2( gdims.x / tile_dims.x, gdims.y / tile_dims.y );
    int const n[2] = { (int) gdims.x, (int) gdims.y };
    double const dxv[2] = { 0.5, 0.4 };
    float2 const box = make_float2( dxv[0] * n[0], dxv[1] * n[1] );
    double const dt = 0.9 / std::sqrt( 1/(dxv[0]*dxv[0]) + 1/(dxv[1]*dxv[1]) );

    em2d::emf emf( ntiles, tile_dims, box, dt, parallel, c.mov_window );
    emf.set_bc( eb );
    em2d::current cur( ntiles, tile_dims, box, dt, parallel, c.mov_window );
    cur.set_bc( cb );

    em2d::species elec( "electrons", -1.0, make_uint2( 1, 2 ) );
    em2d::udist::thermal const elec_u = c.mov_window ?
        em2d::udist::thermal( make_float3( 0.05, 0.05, 0.05 ), make_float3( -0.1, 0.05, 0.05 ) ) :
        em2d::udist::thermal( make_float3( 0.3, 0.25, 0.35 ), make_float3( 0.1, -0.05, 0.08 ) );
    elec.set_bc( sb );
    elec.deposit_type = c.deposit;
    if ( c.deposit_max_np > 0 ) elec.deposit_max_np = c.deposit_max_np;
    initialize_udist( elec, elec_u, box, ntiles, tile_dims, dt, 0, parallel, c.mov_window );

    em2d::species ions( "ions", 4.0, make_uint2( 1, 2 ) );
    ions.set_bc( sb );
    ions.deposit_type = c.deposit;
    if ( c.deposit_max_np > 0 ) ions.deposit_max_np = c.deposit_max_np;
    initialize_udist( ions, em2d::udist::thermal( make_float3( 0.1, 0.1, 0.1 ) ),
        box, ntiles, tile_dims, dt, 1, parallel, c.mov_window );

    // Charge grid
    bounds_2d<unsigned int> gc;
    gc.x = { 0, 1 }; gc.y = { 0, 1 };
    grid::tiled2d<float> charge( ntiles, tile_dims, gc, parallel );

    bool const has_open = ( c.bnd[0][0] == 3 || c.bnd[1][0] == 3 || c.bnd[0][1] == 3 || c.bnd[1][1] == 3 );
    uint64_t const np0 = elec.global_np( true ) + ions.global_np( true );

    // Nodes checked
    int lo_m[2], hi_m[2];
    for( int a = 0; a < 2; a++ ) {
        lo_m[a] = ( c.bnd[a][0] == 3 ) ? 2 : 0;
        hi_m[a] = ( c.bnd[a][1] == 3 ) ? n[a] - 2 : ( periodic[a] ? n[a] - 1 : n[a] );
    }
    auto image_factor = [&]( int const m[2] ) {
        double f = 1;
        for( int a = 0; a < 2; a++ ) {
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
        int const gt[2] = { (int) ntiles.x, (int) ntiles.y };
        int const td[2] = { (int) tile_dims.x, (int) tile_dims.y };
        for( auto * sp : { &elec, &ions } ) {
            size_t bad = 0, bad_tile = 0;
            for( auto const & h : host_particles( sp -> get_particles() ) ) {
                float const xv[2] = { h.x.x, h.x.y };
                int const t[2] = { h.gtile % gt[0], h.gtile / gt[0] };
                for( int a = 0; a < 2; a++ ) {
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
        global2 rho( gdims );
        for( auto * sp : { &elec, &ions } ) {
            double const q = sp -> get_q();
            for( auto const & h : host_particles( sp -> get_particles() ) ) {
                double w[2]; int c0[2];
                for( int a = 0; a < 2; a++ ) { c0[a] = h.cell[a]; w[a] = h.X(a) - c0[a]; }
                for( int j = 0; j < 2; j++ ) for( int i = 0; i < 2; i++ ) {
                    int m[2] = { c0[0] + i, c0[1] + j };
                    for( int a = 0; a < 2; a++ ) if ( periodic[a] ) m[a] %= n[a];
                    rho.at( 0, m ) += q * ( i ? w[0] : 1 - w[0] ) * ( j ? w[1] : 1 - w[1] );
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
            uint2 const ld = charge.get_local_dims();
            uint2 const ts = charge.get_local_tile_start();
            size_t const size = (size_t) ld.x * ld.y;
            float * d_buf = gpu::device::malloc<float>( size );
            charge.gather( d_buf );
            std::vector<float> h( size );
            gpu::device::memcpy_tohost( h.data(), d_buf, size );
            gpu::device::free( d_buf );
            global2 drho( gdims );
            for( unsigned j = 0; j < ld.y; j++ ) for( unsigned i = 0; i < ld.x; i++ )
                drho.at( 0, ts.x * tile_dims.x + i, ts.y * tile_dims.y + j ) = h[ j * ld.x + i ];
            MPI_Allreduce( MPI_IN_PLACE, drho.v.data(), drho.v.size(), MPI_DOUBLE, MPI_SUM, parallel.get_comm() );
            double err = 0;
            for( int j = 0; j < n[1]; j++ ) for( int i = 0; i < n[0]; i++ ) {
                err = std::max( err, std::abs( drho.at( 0, i, j ) - rho.at( 0, i, j ) ) );
            }
            // The net charge density is the difference of 2 O(1) values
            err /= std::abs( elec.get_q() );
            CHECK( err < 1e-5, "%s: charge deposit error %g (it %d, pdims %u,%u)", c.name, err, it, pdims.x, pdims.y );
            max_rho = std::max( max_rho, err );
        }

        // Gauss's law
        global2 E = gather_global( * emf.E, parallel.get_comm() );
        auto Ew = [&]( int comp, int m[2] ) {
            int mm[2] = { m[0], m[1] };
            for( int a = 0; a < 2; a++ ) if ( periodic[a] ) mm[a] = ( mm[a] + n[a] ) % n[a];
            return E.at( comp, mm );
        };
        double gauss = 0, dmax = 1e-30;
        for( int j = lo_m[1]; j <= hi_m[1]; j++ ) for( int i = lo_m[0]; i <= hi_m[0]; i++ ) {
            int m[2] = { i, j };
            double div = 0;
            for( int a = 0; a < 2; a++ ) {
                int mm[2] = { i, j }; mm[a] -= 1;
                div += ( Ew( a, m ) - Ew( a, mm ) ) / dxv[a];
            }
            dmax = std::max( dmax, std::abs( div ) );
            gauss = std::max( gauss, std::abs( div - image_factor( m ) * rho.at( 0, m ) ) );
        }
        gauss /= dmax;
        CHECK( gauss < 1e-4, "%s: Gauss's law residual %g (it %d, pdims %u,%u tile %u,%u)", c.name, gauss, it,
            pdims.x, pdims.y, tile_dims.x, tile_dims.y );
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

    uint2 const gdims = make_uint2( 16, 12 );
    uint2 const tiles[] = { make_uint2( 4, 4 ), make_uint2( 8, 4 ) };

    species_config const configs[] = {
        { "periodic",                   { { 0, 0 }, { 0, 0 } } },
        { "x pec, y pmc",               { { 1, 1 }, { 2, 2 } } },
        { "x pmc/pec, y pec/pmc",       { { 2, 1 }, { 1, 2 } } },
        { "x open, y pec",              { { 3, 3 }, { 1, 1 } } },
        { "x per, y pmc/open",          { { 0, 0 }, { 2, 3 } } },
        { "x mov. window, y per",       { { 3, 3 }, { 0, 0 } }, true },
        { "x mov. window, y pec",       { { 3, 3 }, { 1, 1 } }, true },
        // Float accumulation, fixed point accumulation in small sets
        { "periodic, float deposit",    { { 0, 0 }, { 0, 0 } }, false, em2d::species::deposit::fp32 },
        { "x pec, y pmc, sets of 7",    { { 1, 1 }, { 2, 2 } }, false, em2d::species::deposit::fixed64, 7 },
        { "x mov. window, y pec, sets of 7", { { 3, 3 }, { 1, 1 } }, true, em2d::species::deposit::fixed64, 7 },
    };

    for( auto const & c : configs ) {
        int n = 0;
        double gauss = 0, rho = 0;
        for_all_partitions( [&]( uint2 const dims ) {
            for( auto const & td : tiles ) {
                if ( gdims.x / td.x < dims.x || gdims.y / td.y < dims.y ) continue;
                test_species_config( dims, td, gdims, c, gauss, rho );
                n++;
            }
        });
        if ( mpi::rank() == 0 ) printf( "  %-34s %3d configs, Gauss %.1e, charge %.1e\n", c.name, n, gauss, rho );
        nconfig += n;
    }

    return test_result( __func__, nconfig );
}

/**
 * @brief Tests reflecting particle boundaries
 * 
 * @details Free streaming (no fields) particles in a box with reflecting
 *          walls on all sides, with and without current deposition
 *          (`advance( current )` / `advance()`). Each particle has a unique
 *          set of |u| components, and after every iteration the position
 *          and velocity of every particle are compared with the host
 *          solution (the unfolded trajectory X0 + v t folded into [0, L],
 *          with the velocity sign flipped on every reflection).
 */
int test_reflect() {
    test_header( __func__ );
    int nconfig = 0;

    uint2 const tile_dims = make_uint2( 4, 4 );
    uint2 const ntiles    = make_uint2( 2, 3 );
    uint2 const gdims     = make_uint2( ntiles.x * tile_dims.x, ntiles.y * tile_dims.y );
    double const dxv[2]   = { 0.5, 0.4 };
    float2 const box      = make_float2( dxv[0] * gdims.x, dxv[1] * gdims.y );
    double const dt       = 0.9 / std::sqrt( 1/(dxv[0]*dxv[0]) + 1/(dxv[1]*dxv[1]) );
    int const n[2] = { (int) gdims.x, (int) gdims.y };
    int const niter = 40;

    double max_xerr = 0;
    for_all_partitions( [&]( uint2 const dims ) {
        if ( ntiles.x < dims.x || ntiles.y < dims.y ) return;
        for( int deposit = 0; deposit < 2; deposit++ ) {
            mpi::cart2d parallel( dims, make_int2( 0, 0 ) );

            em2d::current cur( ntiles, tile_dims, box, dt, parallel );
            cur.set_bc( em2d::current::bc_type( em2d::current::bc::pec ) );

            em2d::species s( "electrons", -1.0, make_uint2( 1, 1 ) );
            s.set_bc( em2d::species::bc_type( em2d::species::bc::reflecting ) );
            s.initialize( box, ntiles, tile_dims, dt, 0, parallel, false );

            // Unique |u| components, random signs
            set_u( s.get_particles(), [&]( host_part const & h ) {
                uint64_t const k = hash64( (uint64_t) h.cell[1] * 1000 + h.cell[0] );
                float u[3];
                for( int a = 0; a < 3; a++ ) {
                    uint64_t const r = hash64( k + a );
                    u[a] = ( 0.05 + 1.5 * ( r >> 40 ) * 0x1p-24 ) * ( ( r & 1 ) ? 1 : -1 );
                }
                return make_float3( u[0], u[1], u[2] );
            } );

            // Initial positions, indexed by |u|
            std::map< std::array<float,3>, std::array<double,5> > init;
            {
                auto hp = host_particles( s.get_particles() );
                std::vector<double> loc;
                for( auto const & h : hp ) {
                    loc.insert( loc.end(), { h.X(0), h.X(1), h.u.x, h.u.y, h.u.z } );
                }
                // All ranks need all particles
                int cnt = loc.size(), size = parallel.get_size();
                std::vector<int> cnts( size ), displ( size, 0 );
                MPI_Allgather( &cnt, 1, MPI_INT, cnts.data(), 1, MPI_INT, parallel.get_comm() );
                for( int r = 1; r < size; r++ ) displ[r] = displ[r-1] + cnts[r-1];
                std::vector<double> all( displ[size-1] + cnts[size-1] );
                MPI_Allgatherv( loc.data(), cnt, MPI_DOUBLE, all.data(), cnts.data(), displ.data(), MPI_DOUBLE, parallel.get_comm() );
                for( size_t i = 0; i < all.size(); i += 5 ) {
                    std::array<float,3> key = { std::abs( (float) all[i+2] ), std::abs( (float) all[i+3] ), std::abs( (float) all[i+4] ) };
                    CHECK( init.count( key ) == 0, "non unique particle velocities" );
                    init[ key ] = { all[i], all[i+1], all[i+2], all[i+3], all[i+4] };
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
                    double const u0[3] = { p0[2], p0[3], p0[4] };
                    double const rg = 1 / std::sqrt( 1 + u0[0]*u0[0] + u0[1]*u0[1] + u0[2]*u0[2] );
                    for( int a = 0; a < 2; a++ ) {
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
                    // The out of plane velocity is never reflected
                    bad_u += ( uv[2] != (float) u0[2] );
                }
            }
            MPI_Allreduce( MPI_IN_PLACE, &xerr, 1, MPI_DOUBLE, MPI_MAX, parallel.get_comm() );
            CHECK( xerr < 1e-3, "position error %g (deposit %d, pdims %u,%u)", xerr, deposit, dims.x, dims.y );
            CHECK( bad_u == 0, "%zu wrong velocity signs (deposit %d, pdims %u,%u)", bad_u, deposit, dims.x, dims.y );
            CHECK( missing == 0, "%zu particles not found (deposit %d, pdims %u,%u)", missing, deposit, dims.x, dims.y );
            CHECK( s.global_np( true ) == np0, "number of particles changed (deposit %d)", deposit );
            max_xerr = std::max( max_xerr, xerr );
            nconfig++;
        }
    });
    if ( mpi::rank() == 0 ) printf( "  max position error %.1e cells\n", max_xerr );

    return test_result( __func__, nconfig );
}

/**
 * @brief Tests the moving window with the field solver
 * 
 * @details A Gaussian laser pulse is propagated in a moving window and in a
 *          static box extending past the final position of the window. Both
 *          use open (none) x boundaries, and the pulse never reaches the x
 *          edges. At several times, the window field at cell i must match
 *          the static box field at cell i + n_move (all components, interior
 *          cells, except for a margin near the window x edges, see below).
 *          The number of window moves is checked against the host value.
 */
int test_mov_window_emf() {
    test_header( __func__ );
    int nconfig = 0;

    using bc = em2d::emf::bc;
    uint2  const tile_dims = make_uint2( 4, 4 );
    uint2  const gdims     = make_uint2( 32, 12 );
    int    const nmove_max = 24;
    uint2  const sdims     = make_uint2( gdims.x + nmove_max, gdims.y );
    float2 const dx        = make_float2( 0.25, 0.5 );
    double const dt        = 0.9 * em2d::emf::courant( dx );
    // Number of iterations, n_move <= nmove_max
    int    const niter     = nmove_max * dx.x / dt;
    // The window lower x edge drops a low amplitude trailing field, the
    // error from this propagates into the window at (1 - dt/dx) cells per
    // iteration with decreasing amplitude
    int    const margin_lo = 6;
    int    const margin_hi = 2;

    em2d::emf::bc_type eb;
    eb.x.lower = bc::none;     eb.x.upper = bc::none;
    eb.y.lower = bc::pec;      eb.y.upper = bc::pec;

    em2d::laser::gaussian laser;
    laser.start  = 6.0;
    laser.fwhm   = 1.5;
    laser.a0     = 1.0;
    laser.omega0 = 4.0;
    laser.W0     = 1.0;
    laser.focus  = 7.0;
    laser.axis   = 3.0;
    laser.polarization = 0.3;

    double max_err = 0;
    for_all_partitions( [&]( uint2 const dims ) {
        if ( gdims.x / tile_dims.x < dims.x || gdims.y / tile_dims.y < dims.y ) return;

        mpi::cart2d parallel( dims, make_int2( 0, 0 ) );

        // Moving window
        uint2  const wtiles = make_uint2( gdims.x / tile_dims.x, gdims.y / tile_dims.y );
        float2 const wbox   = make_float2( dx.x * gdims.x, dx.y * gdims.y );
        em2d::emf win( wtiles, tile_dims, wbox, dt, parallel, true );
        win.set_bc( eb );
        laser.add( win );

        // Static box
        uint2  const stiles = make_uint2( sdims.x / tile_dims.x, sdims.y / tile_dims.y );
        float2 const sbox   = make_float2( dx.x * sdims.x, dx.y * sdims.y );
        em2d::emf sta( stiles, tile_dims, sbox, dt, parallel );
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
                global2 W = gather_global( q ? * win.B : * win.E, parallel.get_comm() );
                global2 S = gather_global( q ? * sta.B : * sta.E, parallel.get_comm() );
                double fmax = 1e-30, e = 0;
                for( int j = 0; j < (int) gdims.y; j++ )
                for( int i = margin_lo; i < (int) gdims.x - margin_hi; i++ ) {
                    for( int a = 0; a < 3; a++ ) {
                        fmax = std::max( fmax, std::abs( S.at( a, i + nm, j ) ) );
                        e = std::max( e, std::abs( W.at( a, i, j ) - S.at( a, i + nm, j ) ) );
                    }
                }
                err = std::max( err, e / fmax );
            }
            ncheck++;
        }

        unsigned int const nm = host_n_move( niter, dt, dx.x );
        CHECK( win.get_moving_window().n_move() == nm, "%u window moves, expected %u (pdims %u,%u)",
            win.get_moving_window().n_move(), nm, dims.x, dims.y );
        CHECK( nm > nmove_max / 2, "too few window moves (%u)", nm );
        CHECK( ncheck == 3, "%d checks, expected 3", ncheck );
        CHECK( err < 1e-5, "window / static box rel. difference %g (pdims %u,%u)", err, dims.x, dims.y );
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

    uint2  const tile_dims = make_uint2( 4, 4 );
    uint2  const gdims     = make_uint2( 16, 8 );
    uint2  const ntiles    = make_uint2( gdims.x / tile_dims.x, gdims.y / tile_dims.y );
    uint2  const ppc       = make_uint2( 4, 2 );
    double const dxv[2]    = { 0.5, 0.4 };
    float2 const box       = make_float2( dxv[0] * gdims.x, dxv[1] * gdims.y );
    double const dt        = 0.24;
    int    const niter     = 75;

    struct pconf { char const * name; double a, b; std::unique_ptr<em2d::density::profile> p; };
    std::vector<pconf> profiles;
    // Profile edges are 0.025 cells from the nearest lattice position
    profiles.push_back( pconf{ "step x 10.3", 10.3, 1e30,
        std::make_unique<em2d::density::step>( coord::cart2d::x, 1.0, 10.3 ) } );
    profiles.push_back( pconf{ "slab x [3.3,12.7)", 3.3, 12.7,
        std::make_unique<em2d::density::slab>( coord::cart2d::x, 1.0, 3.3, 12.7 ) } );

    // Lattice positions (cell units, relative to the cell center)
    auto lattice = []( unsigned n, float x, int & idx ) {
        for( unsigned i = 0; i < n; i++ ) {
            if ( std::abs( x - ( ( i + 0.5 ) / n - 0.5 ) ) < 1e-6 ) { idx = i; return true; }
        }
        return false;
    };

    for( auto const & prof : profiles ) {
        int n = 0;
        for_all_partitions( [&]( uint2 const dims ) {
            if ( ntiles.x < dims.x || ntiles.y < dims.y ) return;

            mpi::cart2d parallel( dims, make_int2( 0, 1 ) );
            em2d::emf emf( ntiles, tile_dims, box, dt, parallel, true );
            em2d::current cur( ntiles, tile_dims, box, dt, parallel, true );

            em2d::species s( "electrons", -1.0, ppc );
            s.set_density( * prof.p );
            s.initialize( box, ntiles, tile_dims, dt, 0, parallel, true );

            uint2 const gn = s.get_particles().get_global_ntiles();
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
                    int const g[2] = { h.gtile % (int) gn.x, h.gtile / (int) gn.x };
                    int const td[2] = { (int) tile_dims.x, (int) tile_dims.y };
                    for( int a = 0; a < 2; a++ ) {
                        int const q = h.cell[a] - g[a] * td[a];
                        bad_tile += ( q < 0 || q >= td[a] );
                    }
                    int ix, iy;
                    if ( ! lattice( ppc.x, h.x.x, ix ) || ! lattice( ppc.y, h.x.y, iy ) ) {
                        bad_pos++; continue;
                    }
                    // Lab frame position (cell units)
                    double const X = nm + h.X(0);
                    bad_prof += ( X < prof.a / dxv[0] || X >= prof.b / dxv[0] || h.cell[0] < 0 || h.cell[0] >= (int) gdims.x );
                    uint64_t const lab = nm + h.cell[0];
                    keys.push_back( ( ( lab * gdims.y + h.cell[1] ) * ppc.x + ix ) * ppc.y + iy );
                }
                std::sort( keys.begin(), keys.end() );
                dup += keys.size() - ( std::unique( keys.begin(), keys.end() ) - keys.begin() );

                // Expected number of particles
                uint64_t np = 0;
                for( int c = nm; c < nm + (int) gdims.x; c++ ) for( unsigned i = 0; i < ppc.x; i++ ) {
                    double const X = c + ( i + 0.5 ) / ppc.x;
                    np += ( X >= prof.a / dxv[0] && X < prof.b / dxv[0] );
                }
                np *= (uint64_t) gdims.y * ppc.y;
                bad_np += ( s.global_np( true ) != np );
            }

            size_t cnt[5] = { bad_pos, bad_prof, bad_tile, dup, bad_np };
            MPI_Allreduce( MPI_IN_PLACE, cnt, 5, MPI_UNSIGNED_LONG, MPI_SUM, parallel.get_comm() );
            CHECK( cnt[0] + cnt[1] + cnt[2] + cnt[3] + cnt[4] == 0,
                "%s: %zu off lattice, %zu outside profile, %zu wrong tile, %zu duplicates, %zu wrong counts (pdims %u,%u)",
                prof.name, cnt[0], cnt[1], cnt[2], cnt[3], cnt[4], dims.x, dims.y );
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
 * @brief Tests cathode injection (particle counts and positions)
 * 
 * @details Two cathodes, advanced with `advance( current )` (no fields):
 *          - lower wall, ufl = 2, starting inside a time step, with a y / z
 *            temperature (particles move across tiles / ranks along y, but
 *            never back to the wall)
 *          - upper wall, ufl = 1, cold, preloaded (start < 0) and stopping
 *            inside a time step
 *          After every iteration the global number of particles of each
 *          cathode must match the host value (initial particles plus
 *          N(t) stream particles times the number of particle rows), the
 *          tile buffer regions must not overlap, all particles must be
 *          inside the box and in the correct tile, and the
 *          injected particles of the cold cathode must be at the stream
 *          positions (distance from the wall D(t) - (k + 0.5)/ppc.x, k < N)
 *          and on the y lattice.
 */
int test_cathode_inj() {
    test_header( __func__ );
    int nconfig = 0;

    uint2  const tile_dims = make_uint2( 4, 4 );
    uint2  const gdims     = make_uint2( 64, 8 );
    uint2  const ntiles    = make_uint2( gdims.x / tile_dims.x, gdims.y / tile_dims.y );
    uint2  const ppc       = make_uint2( 4, 2 );
    double const dxv[2]    = { 0.2, 0.4 };
    float2 const dx        = make_float2( dxv[0], dxv[1] );
    float2 const box       = make_float2( dxv[0] * gdims.x, dxv[1] * gdims.y );
    double const dt        = 0.9 * em2d::emf::courant( dx );
    int const n[2] = { (int) gdims.x, (int) gdims.y };

    // Stop before any beam front reaches 80% of the box
    int const niter = 10.0 / dt;

    // Number of particle rows (global)
    uint64_t const rows = (uint64_t) gdims.y * ppc.y;

    auto velocity = []( float ufl ) { return ufl / std::sqrt( 1.0 + (double) ufl * ufl ); };

    // Number of stream particles that crossed the wall by time t
    auto n_crossed = [&]( em2d::cathode const & c, double const t ) -> uint64_t {
        double const t_on = std::max( c.start, 0.0 );
        double const D    = velocity( c.ufl ) * ( std::min( t, c.end ) - t_on ) / dxv[0];
        return ( D > 0 ) ? static_cast<uint64_t>( std::floor( D * ppc.x + 0.5 ) ) : 0;
    };

    double max_kerr = 0;
    for_all_partitions( [&]( uint2 const dims ) {
        if ( ntiles.x < dims.x || ntiles.y < dims.y ) return;

        mpi::cart2d parallel( dims, make_int2( 0, 1 ) );

        em2d::cathode lower( "cathode-lower", -1.0f, ppc, edge::lower, 2.0f );
        lower.start = 1.234;
        lower.uth   = make_float3( 0, 0.05, 0.05 );

        em2d::cathode upper( "cathode-upper", -1.0f, ppc, edge::upper, 1.0f );
        upper.start = -3.0;
        upper.end   = 7.3;

        lower.initialize( box, ntiles, tile_dims, dt, 0, parallel, false );
        upper.initialize( box, ntiles, tile_dims, dt, 1, parallel, false );

        em2d::current cur( ntiles, tile_dims, box, dt, parallel );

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
                em2d::cathode & c = s ? upper : lower;
                bad_tile += ! tiles_disjoint( c.get_particles() );
                uint2 const gn = c.get_particles().get_global_ntiles();
                double const vel  = velocity( c.ufl );
                double const t_on = std::max( c.start, 0.0 );
                double const D    = vel * ( t - t_on ) / dxv[0];
                uint64_t const N  = n_crossed( c, t );
                for( auto const & h : host_particles( c.get_particles() ) ) {
                    int const g[2]  = { h.gtile % (int) gn.x, h.gtile / (int) gn.x };
                    int const td[2] = { (int) tile_dims.x, (int) tile_dims.y };
                    float const xv[2] = { h.x.x, h.x.y };
                    for( int a = 0; a < 2; a++ ) {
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
                            double const p = ( xv[1] + 0.5 ) * ppc.y - 0.5;
                            bad_lat += ( std::abs( p - std::round( p ) ) > 1e-5 );
                        }
                    }
                }
            }
        }

        size_t cnt[4] = { bad_np, bad_cell, bad_tile, bad_lat };
        MPI_Allreduce( MPI_IN_PLACE, cnt, 4, MPI_UNSIGNED_LONG, MPI_SUM, parallel.get_comm() );
        MPI_Allreduce( MPI_IN_PLACE, &kerr, 1, MPI_DOUBLE, MPI_MAX, parallel.get_comm() );
        CHECK( cnt[0] + cnt[1] + cnt[2] + cnt[3] == 0,
            "%zu wrong counts, %zu outside box, %zu wrong tile, %zu off stream / lattice (pdims %u,%u)",
            cnt[0], cnt[1], cnt[2], cnt[3], dims.x, dims.y );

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
 * @brief Tests the particle push of the cathode advance with fields,
 *        cathode::advance( emf, current )
 *
 * @details Cold cathodes (u_y = 0 at injection) on both x walls, advanced
 *          for `niter` iterations in a constant, uniform E_y field (B = 0,
 *          the fields are not advanced). Each push adds exactly
 *          du = Δt E_y / (m/q) to u_y and leaves u_x unchanged, so every
 *          particle must have u_y = k du, with k the (integer) number of
 *          pushes since injection, 0 <= k <= niter, and u_x = ufl. The
 *          first particles are injected after the push of the first
 *          iteration, so they must have been pushed exactly niter - 1
 *          times.
 */
int test_cathode_push() {
    test_header( __func__ );
    int nconfig = 0;

    uint2  const tile_dims = make_uint2( 4, 4 );
    uint2  const gdims     = make_uint2( 32, 8 );
    uint2  const ntiles    = make_uint2( gdims.x / tile_dims.x, gdims.y / tile_dims.y );
    float2 const dx        = make_float2( 0.2, 0.4 );
    float2 const box       = make_float2( dx.x * gdims.x, dx.y * gdims.y );
    double const dt        = 0.9 * em2d::emf::courant( dx );
    int    const niter     = 12;
    float  const Ey        = 0.25f;

    double max_kerr = 0;
    for_all_partitions( [&]( uint2 const dims ) {
        if ( ntiles.x < dims.x || ntiles.y < dims.y || nconfig >= 3 ) return;

        mpi::cart2d parallel( dims, make_int2( 0, 1 ) );

        em2d::cathode lower( "cathode-lower", -1.0f, make_uint2( 2, 2 ), edge::lower, 1.5f );
        em2d::cathode upper( "cathode-upper",  2.0f, make_uint2( 2, 3 ), edge::upper, 0.8f );
        lower.initialize( box, ntiles, tile_dims, dt, 0, parallel, false );
        upper.initialize( box, ntiles, tile_dims, dt, 1, parallel, false );

        em2d::emf emf( ntiles, tile_dims, box, dt, parallel );
        fill_all( * emf.E, [&]( int c, int, int, bool ) { return ( c == 1 ) ? Ey : 0.0f; } );
        fill_all( * emf.B, [&]( int, int, int, bool ) { return 0.0f; } );
        em2d::current cur( ntiles, tile_dims, box, dt, parallel );

        for( int it = 0; it < niter; it++ ) {
            cur.zero();
            lower.advance( emf, cur );
            upper.advance( emf, cur );
        }

        // [0] bad u_y, [1] bad u_x, [2] particles (summed); kmax: max. k
        long long res[2][3] = {};
        long long kmax[2] = { -1, -1 };
        double kerr = 0;
        for( int c = 0; c < 2; c++ ) {
            em2d::cathode & cat = c ? upper : lower;
            double const du  = dt * Ey / cat.m_q;
            // ufl is the fluid velocity towards the box interior
            double const ufl = c ? -cat.ufl : cat.ufl;
            for( auto const & h : host_particles( cat.get_particles() ) ) {
                double const k = h.u.y / du;
                double const e = std::abs( k - std::round( k ) );
                kerr = std::max( kerr, e );
                res[c][0] += ( e > 1e-4 || std::round( k ) < 0 || std::round( k ) > niter );
                res[c][1] += ( std::abs( h.u.x - ufl ) > 1e-6 * std::abs( ufl ) );
                res[c][2]++;
                kmax[c] = std::max<long long>( kmax[c], std::llround( k ) );
            }
        }
        MPI_Allreduce( MPI_IN_PLACE, res, 6, MPI_LONG_LONG, MPI_SUM, parallel.get_comm() );
        MPI_Allreduce( MPI_IN_PLACE, kmax, 2, MPI_LONG_LONG, MPI_MAX, parallel.get_comm() );

        for( int c = 0; c < 2; c++ ) {
            CHECK( res[c][2] > 0, "cathode %d: no particles injected (pdims %u,%u)", c, dims.x, dims.y );
            CHECK( res[c][0] == 0, "cathode %d: %lld particles with u_y not a multiple of the push (pdims %u,%u)",
                c, res[c][0], dims.x, dims.y );
            CHECK( res[c][1] == 0, "cathode %d: %lld particles with u_x != ufl (pdims %u,%u)",
                c, res[c][1], dims.x, dims.y );
            CHECK( kmax[c] == niter - 1, "cathode %d: max. number of pushes %lld, expected %d (pdims %u,%u)",
                c, kmax[c], niter - 1, dims.x, dims.y );
        }
        max_kerr = std::max( max_kerr, kerr );
        if ( mpi::rank() == 0 && nconfig == 0 )
            printf( "  %lld / %lld particles, max. pushes %lld / %lld\n", res[0][2], res[1][2], kmax[0], kmax[1] );
        nconfig++;
    });

    if ( mpi::rank() == 0 ) printf( "  max. u_y error %.1e (push units)\n", max_kerr );

    return test_result( __func__, nconfig );
}

/**
 * @brief Cathode beam uniform along y, compared with the exact E_x
 * 
 * @details A cold, low density beam is injected from `wall`. With no y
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
double test_cathode_emf_config( uint2 const pdims, edge::pos const wall,
    em2d::current::bc::type const wall_bc, bool const inj_current ) {

    uint2  const tile_dims = make_uint2( 8, 4 );
    uint2  const gdims     = make_uint2( 128, 8 );
    uint2  const ntiles    = make_uint2( gdims.x / tile_dims.x, gdims.y / tile_dims.y );
    float2 const dx        = make_float2( 0.1, 0.4 );
    float2 const box       = make_float2( dx.x * gdims.x, dx.y * gdims.y );
    double const dt        = 0.99 * em2d::emf::courant( dx );

    em2d::simulation sim( ntiles, tile_dims, box, dt, pdims,
        { .x = axis_type::bounded, .y = axis_type::periodic } );

    // Boundary conditions at the injection wall
    {
        auto ebc = sim.emf.get_bc();
        auto jbc = sim.current.get_bc();
        auto & ew = ( wall == edge::lower ) ? ebc.x.lower : ebc.x.upper;
        auto & jw = ( wall == edge::lower ) ? jbc.x.lower : jbc.x.upper;
        ew = ( wall_bc == em2d::current::bc::none ) ? em2d::emf::bc::none : em2d::emf::bc::pec;
        jw = wall_bc;
        sim.emf.set_bc( ebc );
        sim.current.set_bc( jbc );
    }

    // Cold, low density beam: deceleration by its own space charge is ~1%
    // of ufl over the run, so the constant velocity solution holds
    float const ufl = 2.0f;
    em2d::cathode beam( "beam", -1.0f, make_uint2( 8, 1 ), wall, ufl );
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

    global2 E = gather_global( * sim.emf.E, sim.parallel.get_comm() );
    double err = 0;
    for( int j = 0; j < (int) gdims.y; j++ )
    for( int i = 0; i < (int) gdims.x; i++ ) {
        // E_x is defined at (i+1/2) dx
        double const x = ( i + 0.5 ) * dx.x;
        double const d = ( wall == edge::lower ) ? x : box.x - x;
        if ( std::abs( d - front ) < 2 * dx.x ) continue;
        double const exact = sign * beam.n0 * std::max( 0.0, front - d );
        err = std::max( err, std::abs( E.at( 0, i, j ) - exact ) / e0 );
        // No transverse fields
        err = std::max( err, std::abs( E.at( 1, i, j ) ) / e0 );
        err = std::max( err, std::abs( E.at( 2, i, j ) ) / e0 );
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

    std::vector<uint2> parts;
    for_all_partitions( [&]( uint2 const dims ) {
        if ( dims.x <= 16 && dims.y <= 2 && parts.size() < 2 ) parts.push_back( dims );
    });

    for( auto const & dims : parts ) {
        for( auto wall : edge::all ) {
            for( auto bc : { em2d::current::bc::none, em2d::current::bc::pec_absorbing } ) {
                double const err = test_cathode_emf_config( dims, wall, bc, true );
                if ( mpi::rank() == 0 ) printf( "  pdims %u,%u, wall %-5s, %-13s: max. rel. E error %.2e\n",
                    dims.x, dims.y, edge::name( wall ).c_str(), em2d::current::bc::name( bc ).c_str(), err );
                CHECK( err < tol, "wall %s, bc %s: E_x error %g (pdims %u,%u)", edge::name( wall ).c_str(),
                    em2d::current::bc::name( bc ).c_str(), err, dims.x, dims.y );
                nconfig++;
            }
        }
    }

    // Control: without the injection current E_x is wrong near the wall
    double const err = test_cathode_emf_config( parts[0], edge::lower, em2d::current::bc::none, false );
    if ( mpi::rank() == 0 ) printf( "  control (no injection current): max. rel. E error %.2e\n", err );
    CHECK( err > tol, "control run (no injection current) did not fail, error %g", err );
    nconfig++;

    return test_result( __func__, nconfig );
}

/**
 * @brief Gauss's law with thermal cathodes
 * 
 * @details Thermal cathodes injecting from both x walls (lower: open, upper:
 *          conducting, pec_absorbing), with y lattice positions and a
 *          temperature along all directions, periodic y. After every
 *          iteration div E must equal the charge density of the particles on
 *          all nodes except the 2 wall nodes. This checks the current of the
 *          injected particles node by node (including the y weights); as a
 *          control, the check must fail without it.
 * 
 * @param inj_current   Deposit the current of injected particles
 * @return              Max. Gauss's law residual (normalized)
 */
double test_cathode_gauss_config( uint2 const pdims, bool const inj_current ) {

    uint2  const tile_dims = make_uint2( 4, 4 );
    uint2  const gdims     = make_uint2( 32, 8 );
    uint2  const ntiles    = make_uint2( gdims.x / tile_dims.x, gdims.y / tile_dims.y );
    double const dxv[2]    = { 0.2, 0.4 };
    float2 const dx        = make_float2( dxv[0], dxv[1] );
    float2 const box       = make_float2( dxv[0] * gdims.x, dxv[1] * gdims.y );
    double const dt        = 0.9 * em2d::emf::courant( dx );
    int const n[2] = { (int) gdims.x, (int) gdims.y };

    em2d::simulation sim( ntiles, tile_dims, box, dt, pdims,
        { .x = axis_type::bounded, .y = axis_type::periodic } );
    {
        auto ebc = sim.emf.get_bc();
        auto jbc = sim.current.get_bc();
        ebc.x.upper = em2d::emf::bc::pec;
        jbc.x.upper = em2d::current::bc::pec_absorbing;
        sim.emf.set_bc( ebc );
        sim.current.set_bc( jbc );
    }

    em2d::cathode lower( "lower", -1.0f, make_uint2( 2, 2 ), edge::lower, 1.0f );
    lower.uth = make_float3( 0.1, 0.1, 0.1 );
    lower.inj_current = inj_current;
    sim.add_species( lower );

    em2d::cathode upper( "upper", 2.0f, make_uint2( 4, 2 ), edge::upper, 0.5f );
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
        global2 rho( gdims );
        for( auto * sp : { &lower, &upper } ) {
            double const q = sp -> get_q();
            for( auto const & h : host_particles( sp -> get_particles() ) ) {
                double w[2]; int c0[2];
                for( int a = 0; a < 2; a++ ) { c0[a] = h.cell[a]; w[a] = h.X(a) - c0[a]; }
                for( int j = 0; j < 2; j++ ) for( int i = 0; i < 2; i++ ) {
                    int m[2] = { c0[0] + i, ( c0[1] + j ) % n[1] };
                    rho.at( 0, m ) += q * ( i ? w[0] : 1 - w[0] ) * ( j ? w[1] : 1 - w[1] );
                }
            }
        }
        MPI_Allreduce( MPI_IN_PLACE, rho.v.data(), rho.v.size(), MPI_DOUBLE, MPI_SUM, sim.parallel.get_comm() );

        global2 E = gather_global( * sim.emf.E, sim.parallel.get_comm() );
        double res = 0, dmax = 1e-30;
        for( int j = 0; j < n[1]; j++ ) for( int i = 1; i < n[0]; i++ ) {
            int const m[2] = { i, j };
            double div = 0;
            for( int a = 0; a < 2; a++ ) {
                int mm[2] = { i, j }; mm[a] -= 1;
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

    uint2 ctrl{ 0, 0 };
    double max_gauss = 0;
    for_all_partitions( [&]( uint2 const dims ) {
        if ( dims.x > 8 || dims.y > 2 ) return;
        double const g = test_cathode_gauss_config( dims, true );
        CHECK( g < 1e-4, "Gauss's law residual %g (pdims %u,%u)", g, dims.x, dims.y );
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
 * @details Thermal plasma (with a fluid velocity) in a 16 x 8 cell box
 *          (4^2 tiles, anisotropic cells), using a moving window, advanced
 *          with zero fields for `niter` iterations, so that the particles
 *          are spread across tiles / ranks and the window has moved.
 */
struct diag_setup {
    uint2  const tile_dims = make_uint2( 4, 4 );
    uint2  const gdims     = make_uint2( 16, 8 );
    uint2  const ntiles    = make_uint2( gdims.x / tile_dims.x, gdims.y / tile_dims.y );
    float2 const dx        = make_float2( 0.5, 0.4 );
    float2 const box       = make_float2( dx.x * gdims.x, dx.y * gdims.y );
    double const dt        = 0.24;

    mpi::cart2d parallel;
    em2d::emf emf;
    em2d::current cur;
    em2d::species s;

    diag_setup( uint2 const pdims, int const niter ) :
        parallel( pdims, make_int2( 0, 1 ) ),
        emf( ntiles, tile_dims, box, dt, parallel, true ),
        cur( ntiles, tile_dims, box, dt, parallel, true ),
        s( "electrons", -1.0f, make_uint2( 2, 2 ) )
    {
        initialize_udist( s, em2d::udist::thermal( make_float3( 0.1, 0.2, 0.15 ), make_float3( -0.05, 0.1, 0.02 ) ),
            box, ntiles, tile_dims, dt, 0, parallel, true );
        for( int i = 0; i < niter; i++ ) {
            cur.zero();
            s.advance( emf, cur );
        }
    }

    /// @brief Window motion
    double motion() const { return s.get_moving_window().motion(); }

    /// @brief Checks if a parallel partition fits the (4,2) tiles
    static bool fits( uint2 const pdims ) { return pdims.x <= 4 && pdims.y <= 2; }
};

/**
 * @brief Tests species::gather()
 * 
 * @details For all quantities (positions scaled as in species::save(): cell
 *          size, and the window motion for x) the gathered value of every
 *          particle (at its particle buffer position) must match the host
 *          particle data. Also checks that the particle buffer is compact
 *          (required by save()).
 */
int test_gather() {
    test_header( __func__ );
    int nconfig = 0;

    for_all_partitions( [&]( uint2 const dims ) {
        if ( ! diag_setup::fits( dims ) ) return;
        diag_setup d( dims, 10 );

        auto & p = d.s.get_particles();
        auto v = p.view();
        uint2 const nt = p.get_local_ntiles();
        int const nlt  = nt.x * nt.y;
        std::vector<int> np( nlt ), off( nlt );
        gpu::device::memcpy_tohost( np.data(), v.tile_np, nlt );
        gpu::device::memcpy_tohost( off.data(), v.tile_offset, nlt );

        // Compact buffer
        uint64_t const local = d.s.local_np();
        size_t end = 0;
        for( int t = 0; t < nlt; t++ ) end = std::max<size_t>( end, off[t] + np[t] );
        CHECK( end == local, "particle buffer not compact (%zu, %lu particles)", end, (unsigned long) local );

        float * d_data = gpu::device::malloc<float>( std::max<size_t>( end, 1 ) );
        std::vector<float> g[5];
        float2 const scale[5] = {
            make_float2( d.dx.x, d.motion() ), make_float2( d.dx.y, 0 ),
            make_float2( 1, 0 ), make_float2( 1, 0 ), make_float2( 1, 0 )
        };
        part2d::quantity const quant[5] = { part2d::quantity::x, part2d::quantity::y,
            part2d::quantity::ux, part2d::quantity::uy, part2d::quantity::uz };
        for( int q = 0; q < 5; q++ ) {
            g[q].resize( end );
            d.s.gather( quant[q], d_data, scale[q] );
            if ( end ) gpu::device::memcpy_tohost( g[q].data(), d_data, end );
        }
        gpu::device::free( d_data );

        uint2 const ts = p.get_local_tile_start();
        uint2 const gn = p.get_global_ntiles();
        size_t bad = 0;
        double const dxv[2] = { d.dx.x, d.dx.y };
        for( auto const & h : host_particles( p ) ) {
            int const gt[2] = { h.gtile % (int) gn.x, h.gtile / (int) gn.x };
            int const t = ( gt[1] - (int) ts.y ) * (int) nt.x + ( gt[0] - (int) ts.x );
            size_t const i = off[t] + h.idx;
            for( int a = 0; a < 2; a++ ) {
                double const ex = dxv[a] * h.X(a) + ( a == 0 ? d.motion() : 0 );
                bad += std::abs( g[a][i] - ex ) > 1e-5 * ( 1 + std::abs( ex ) );
            }
            bad += ( g[2][i] != h.u.x ) + ( g[3][i] != h.u.y ) + ( g[4][i] != h.u.z );
        }

        size_t cnt[2] = { bad, (size_t) ( d.motion() > 0 ) };
        MPI_Allreduce( MPI_IN_PLACE, cnt, 2, MPI_UNSIGNED_LONG, MPI_SUM, d.parallel.get_comm() );
        CHECK( cnt[0] == 0, "%zu wrong gathered values (pdims %u,%u)", cnt[0], dims.x, dims.y );
        CHECK( cnt[1] > 0, "window did not move" );
        nconfig++;
    });

    return test_result( __func__, nconfig );
}

/**
 * @brief Host phasespace value of a particle (spatial quantities in cell
 *        units, relative to the window)
 */
double host_pha_value( host_part const & h, em2d::phasespace::quantity q ) {
    switch( q ) {
    case em2d::phasespace::quantity::x  : return h.X(0);
    case em2d::phasespace::quantity::y  : return h.X(1);
    case em2d::phasespace::quantity::ux : return h.u.x;
    case em2d::phasespace::quantity::uy : return h.u.y;
    case em2d::phasespace::quantity::uz : return h.u.z;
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
 *          quant1 <= quant0 must be left zeroed.
 */
int test_phasespace() {
    test_header( __func__ );
    int nconfig = 0;
    using Q = em2d::phasespace::quantity;

    struct p1 { Q q; float2 range; int size; };
    struct p2 { Q q0; float2 r0; int n0; Q q1; float2 r1; int n1; };

    double max_err = 0;
    for_all_partitions( [&]( uint2 const dims ) {
        if ( ! diag_setup::fits( dims ) ) return;
        diag_setup d( dims, 10 );

        double const dxv[2] = { d.dx.x, d.dx.y };
        double const q = std::abs( d.s.get_q() );
        auto const hp = host_particles( d.s.get_particles() );

        // Spatial ranges in simulation units, converted to cell units for the host deposit
        auto crange = [&]( Q const qq, float2 r ) {
            int const a = static_cast<int>( qq );
            if ( a < 2 ) return std::make_pair( r.x / dxv[a], r.y / dxv[a] );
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
            CHECK( hmax > 0, "%s: empty phasespace", what );
            CHECK( err <= 1e-4 * hmax, "%s: max. difference %g (max. value %g, pdims %u,%u)",
                what, err, hmax, dims.x, dims.y );
            max_err = std::max( max_err, err / hmax );
        };

        // 1D phasespaces
        p1 const pha1[] = {
            { Q::x,  make_float2( 0, d.box.x ), 32 },
            { Q::y,  make_float2( 0.5, d.box.y - 1.0 ), 20 },
            { Q::uy, make_float2( -0.3, 0.4 ), 25 },
        };
        for( auto const & c : pha1 ) {
            std::vector<double> host( c.size, 0 );
            auto const r = crange( c.q, c.range );
            double const rdx  = c.size / ( r.second - r.first );
            double const norm = q * dxv[0] * dxv[1] * c.size / ( c.range.y - c.range.x );
            for( auto const & h : hp ) {
                double const n = ( host_pha_value( h, c.q ) - r.first ) * rdx - 0.5;
                int const k = std::floor( n ); double const w = n - k;
                if ( k   >= 0 && k   < c.size ) host[k  ] += ( 1 - w ) * norm;
                if ( k+1 >= 0 && k+1 < c.size ) host[k+1] +=      w   * norm;
            }
            float * d_data = gpu::device::malloc<float>( c.size );
            d.s.dep_phasespace( d_data, c.q, c.range, c.size );
            std::vector<float> dev( c.size );
            gpu::device::memcpy_tohost( dev.data(), d_data, c.size );
            gpu::device::free( d_data );
            std::string qn, ql, qu; em2d::phasespace::qinfo( c.q, qn, ql, qu );
            compare( dev, host, qn.c_str() );
        }

        // 2D phasespaces
        p2 const pha2[] = {
            { Q::x,  make_float2( 0, d.box.x ), 16, Q::ux, make_float2( -0.4, 0.3 ), 12 },
            { Q::x,  make_float2( 0, d.box.x ), 16, Q::y,  make_float2( 0, d.box.y ), 8 },
            { Q::ux, make_float2( -0.2, 0.2 ), 10, Q::uz, make_float2( -0.3, 0.3 ), 14 },
        };
        for( auto const & c : pha2 ) {
            std::vector<double> host( c.n0 * c.n1, 0 );
            auto const r0 = crange( c.q0, c.r0 );
            auto const r1 = crange( c.q1, c.r1 );
            double const rdx0 = c.n0 / ( r0.second - r0.first );
            double const rdx1 = c.n1 / ( r1.second - r1.first );
            double const norm = q * dxv[0] * dxv[1] * ( c.n0 / ( c.r0.y - c.r0.x ) ) * ( c.n1 / ( c.r1.y - c.r1.x ) );
            for( auto const & h : hp ) {
                double const n0 = ( host_pha_value( h, c.q0 ) - r0.first ) * rdx0 - 0.5;
                double const n1 = ( host_pha_value( h, c.q1 ) - r1.first ) * rdx1 - 0.5;
                int const k0 = std::floor( n0 ); double const w0 = n0 - k0;
                int const k1 = std::floor( n1 ); double const w1 = n1 - k1;
                for( int j = 0; j < 2; j++ ) for( int i = 0; i < 2; i++ ) {
                    int const a = k0 + i, b = k1 + j;
                    if ( a >= 0 && a < c.n0 && b >= 0 && b < c.n1 )
                        host[ b * c.n0 + a ] += ( i ? w0 : 1 - w0 ) * ( j ? w1 : 1 - w1 ) * norm;
                }
            }
            float * d_data = gpu::device::malloc<float>( c.n0 * c.n1 );
            d.s.dep_phasespace( d_data, c.q0, c.r0, c.n0, c.q1, c.r1, c.n1 );
            std::vector<float> dev( c.n0 * c.n1 );
            gpu::device::memcpy_tohost( dev.data(), d_data, c.n0 * c.n1 );
            gpu::device::free( d_data );
            std::string qn0, qn1, ql, qu;
            em2d::phasespace::qinfo( c.q0, qn0, ql, qu );
            em2d::phasespace::qinfo( c.q1, qn1, ql, qu );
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
    if ( mpi::rank() == 0 ) printf( "  max. rel. difference %.1e\n", max_err );

    return test_result( __func__, nconfig );
}

/**
 * @brief Writes the species diagnostics (charge, particles, 1D / 2D
 *        phasespaces) after the moving window has moved, and checks that
 *        the files exist
 * 
 * @note Run on the largest partition that fits. The file contents are
 *       checked by check_save.py (charge density and phasespaces against
 *       the particle file, axis ranges including the window motion).
 */
int test_diag_save() {
    test_header( __func__ );
    int nconfig = 0;
    using Q = em2d::phasespace::quantity;

    // Use the largest partition that fits
    uint2 dims = make_uint2( 0, 0 );
    for_all_partitions( [&]( uint2 const pd ) {
        if ( diag_setup::fits( pd ) && dims.x == 0 ) dims = pd;
    });
    if ( dims.x == 0 ) return test_result( __func__, nconfig );

    diag_setup d( dims, 10 );
    d.s.save_charge();
    d.s.save();
    d.s.save_phasespace( Q::x, make_float2( 0, d.box.x ), 32 );
    d.s.save_phasespace( Q::x, make_float2( 0, d.box.x ), 32, Q::ux, make_float2( -0.5, 0.5 ), 24 );
    d.s.save_phasespace( Q::x, make_float2( 0, d.box.x ), 32, Q::y, make_float2( 0, d.box.y ), 16 );

    if ( mpi::root() ) {
        char it[16]; snprintf( it, sizeof(it), "%06d", (int) d.s.get_iter() );
        std::string const files[] = {
            std::string( "CHARGE/electrons/electrons-charge-" ) + it + ".zdf",
            std::string( "PARTICLES/electrons/particles-electrons-" ) + it + ".zdf",
            std::string( "PHASESPACE/electrons/electrons-x-" ) + it + ".zdf",
            std::string( "PHASESPACE/electrons/electrons-xux-" ) + it + ".zdf",
            std::string( "PHASESPACE/electrons/electrons-xy-" ) + it + ".zdf",
        };
        for( auto const & f : files ) {
            CHECK( std::filesystem::exists( f ), "file %s not found", f.c_str() );
        }
        printf( "  pdims %u,%u, window motion %g, wrote CHARGE/, PARTICLES/ and PHASESPACE/ files\n",
            dims.x, dims.y, d.motion() );
    }
    nconfig++;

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
    for( int axis = 0; axis < 2; axis++ ) {
        int count = 0;
        for_all_partitions( [&]( uint2 const dims ) {
            if ( count >= 2 ) return;
            uint2 const tile_dims = make_uint2( 4, 4 );
            uint2 gdims = make_uint2( 8, 8 );
            if ( axis == 0 ) gdims.x = 32;
            if ( axis == 1 ) gdims.y = 32;
            uint2 const ntiles = make_uint2( gdims.x / tile_dims.x, gdims.y / tile_dims.y );
            if ( ntiles.x < dims.x || ntiles.y < dims.y ) return;
            count++;

            mpi::cart2d parallel( dims, make_int2( 1, 1 ) );
            double const dxv[2] = { 0.3, 0.25 };
            float2 const box = make_float2( dxv[0] * gdims.x, dxv[1] * gdims.y );
            double const dt = 0.05;
            int const n[2] = { (int) gdims.x, (int) gdims.y };

            em2d::emf emf( ntiles, tile_dims, box, dt, parallel );
            em2d::current cur( ntiles, tile_dims, box, dt, parallel );

            em2d::species elec( "electrons", -1.0, make_uint2( 2, 2 ) );
            elec.initialize( box, ntiles, tile_dims, dt, 0, parallel, false );
            em2d::species ions( "ions", 1000.0, make_uint2( 2, 2 ) );
            ions.initialize( box, ntiles, tile_dims, dt, 1, parallel, false );

            float const A = 1e-3;
            set_u( elec.get_particles(), [&]( host_part const & h ) {
                float const v = A * std::sin( 2 * M_PI * h.X( axis ) / n[axis] );
                return make_float3( axis == 0 ? v : 0, axis == 1 ? v : 0, 0 );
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
            CHECK( err < 0.02, "axis %d: plasma frequency error %g (pdims %u,%u)", axis, err, dims.x, dims.y );
            max_err = std::max( max_err, err );
            nconfig++;
        });
    }

    return test_result( __func__, nconfig );
}

/**
 * @brief Tests the trajectory segment counter (species::count_seg,
 *        species::get_nseg()) and the move / deposit kernel variants
 *
 * @details Particles with velocities set from their position (up to ~0.75
 *          cells per step) are moved once with species::move( J ), for all
 *          species::move_min_blocks values and the fixed64
 *          (also in sets of 7 particles) and float accumulators, or with the
 *          fused species::push_move() (uniform E and B fields), for all
 *          species::push_block values. The particles
 *          are not sorted, so they keep their buffer order, and the number of
 *          segments must be exactly 1 per particle plus 1 per cell crossing
 *          (cell index change along x / y). Without count_seg the counter
 *          must stay at 0. The particle push counter (species::get_nmove())
 *          must equal the number of particles. The current deposited by the move (all 3
 *          components, after adding the guard cells) must match a host
 *          reference deposit (ref_deposit()) of the particle trajectories,
 *          using the momenta after the move (changed by the push in the
 *          fused kernel).
 */
int test_count_seg() {
    test_header( __func__ );
    int nconfig = 0;
    double max_jerr = 0;

    for_all_partitions( [&]( uint2 const dims ) {
        uint2 const tile_dims = make_uint2( 4, 4 );
        uint2 const ntiles    = make_uint2( 4, 4 );
        if ( ntiles.x < dims.x || ntiles.y < dims.y ) return;

        mpi::cart2d parallel( dims, make_int2( 1, 1 ) );
        float2 const box = make_float2( 0.1f * 16, 0.1f * 16 );
        double const dt = 0.05;
        int const n[2] = { 16, 16 };
        double const dxv[2] = { box.x / n[0], box.y / n[1] };

        // Uniform fields for the fused kernel
        em2d::emf emf( ntiles, tile_dims, box, dt, parallel );
        fill_all( * emf.E, [&]( int c, int, int, bool ) { return 0.2f - 0.1f * c; } );
        fill_all( * emf.B, [&]( int c, int, int, bool ) { return 0.3f + 0.2f * c; } );

        for( bool fused : { false, true } )
        for( int mb : { 0, 4, 5, 6 } )          // move: min. blocks; fused: block size 256, 384, 512 (0, 4, 5)
        for( int dep : { 0, 1, 2 } )            // 0 - fixed64, 1 - fixed64 in sets of 7, 2 - float
        for( bool count : { true, false } ) {
            if ( ! count && ( mb != 0 || dep != 0 ) ) continue;
            if ( fused && mb == 6 ) continue;
            int const push_block = ( mb == 0 ) ? 256 : ( ( mb == 4 ) ? 384 : 512 );

            em2d::current cur( ntiles, tile_dims, box, dt, parallel );
            cur.zero();

            em2d::species s( "electrons", -1.0f, make_uint2( 2, 3 ) );
            s.count_seg       = count;
            s.move_min_blocks = mb;
            s.push_block      = push_block;
            s.deposit_type    = ( dep == 2 ) ? em2d::species::deposit::fp32 : em2d::species::deposit::fixed64;
            if ( dep == 1 ) s.deposit_max_np = 7;
            s.initialize( box, ntiles, tile_dims, dt, 0, parallel, false );

            set_u( s.get_particles(), [&]( host_part const & h ) {
                return make_float3(
                    1.5f * std::sin( 0.7 * h.X(0) + 1.3 * h.X(1) ),
                    1.2f * std::cos( 0.9 * h.X(0) - 0.4 * h.X(1) ),
                    0.3f );
            } );

            auto const before = host_particles( s.get_particles() );
            if ( fused ) s.push_move( * emf.E, * emf.B, * cur.J );
            else         s.move( * cur.J );
            auto const after  = host_particles( s.get_particles() );

            // expected segments, crossings, counted segments, particles, particle pushes (get_nmove())
            unsigned long long cnt[5] = { 0, 0, 0, before.size(), s.get_nmove() };
            bool same = before.size() == after.size();
            if ( same ) {
                cnt[0] = before.size();
                for( size_t i = 0; i < before.size(); i++ ) {
                    int const c = ( before[i].cell[0] != after[i].cell[0] ) + ( before[i].cell[1] != after[i].cell[1] );
                    cnt[0] += c; cnt[1] += c;
                }
            }
            cnt[2] = s.get_nseg();
            MPI_Allreduce( MPI_IN_PLACE, cnt, 5, MPI_UNSIGNED_LONG_LONG, MPI_SUM, parallel.get_comm() );

            // Current: device (after adding the guard cells) vs. host reference
            double jerr = 0;
            {
                cur.J -> add_from_gc();
                global2 G = gather_global( * cur.J, parallel.get_comm() );
                global2 H( make_uint2( n[0], n[1] ) );
                double const q = s.get_q();
                double const qn[2] = { q * dxv[0] / dt, q * dxv[1] / dt };
                for( size_t i = 0; same && i < before.size(); i++ ) {
                    auto const & b = before[i];
                    auto const & a = after[i];
                    double const xo[2] = { b.x.x, b.x.y };
                    double const xn[2] = { ( a.cell[0] - b.cell[0] ) + (double) a.x.x, ( a.cell[1] - b.cell[1] ) + (double) a.x.y };
                    double const u[3] = { a.u.x, a.u.y, a.u.z };
                    double const vz = u[2] / std::sqrt( 1 + u[0]*u[0] + u[1]*u[1] + u[2]*u[2] );
                    ref_deposit( xo, xn, qn, q * vz, [&]( int c, int ii, int jj, double v ) {
                        H.at( c, ( b.cell[0] + ii + n[0] ) % n[0], ( b.cell[1] + jj + n[1] ) % n[1] ) += v;
                    });
                }
                MPI_Allreduce( MPI_IN_PLACE, H.v.data(), H.v.size(), MPI_DOUBLE, MPI_SUM, parallel.get_comm() );
                double jmax = 1e-30;
                for( int j = 0; j < n[1]; j++ ) for( int i = 0; i < n[0]; i++ ) for( int c = 0; c < 3; c++ ) {
                    jmax = std::max( jmax, std::abs( H.at( c, i, j ) ) );
                    jerr = std::max( jerr, std::abs( G.at( c, i, j ) - H.at( c, i, j ) ) );
                }
                jerr /= jmax;
            }
            max_jerr = std::max( max_jerr, jerr );

            char const * sname = fused ? "fused" : "move";
            CHECK( same, "%s, min. blocks %d: number of particles changed in move", sname, mb );
            CHECK( cnt[1] > 0, "%s, min. blocks %d: no cell crossings", sname, mb );
            CHECK( cnt[4] == cnt[3], "%s, min. blocks %d: %llu particle pushes counted, expected %llu (pdims %u,%u)",
                sname, mb, cnt[4], cnt[3], dims.x, dims.y );
            if ( count ) {
                CHECK( cnt[2] == cnt[0], "%s, min. blocks %d: %llu segments counted, expected %llu (pdims %u,%u)",
                    sname, mb, cnt[2], cnt[0], dims.x, dims.y );
            } else {
                CHECK( cnt[2] == 0, "%s: %llu segments counted with count_seg off", sname, cnt[2] );
            }
            CHECK( jerr < 1e-5, "%s, min. blocks %d, deposit %d: current error %g (pdims %u,%u)",
                sname, mb, dep, jerr, dims.x, dims.y );
            if ( mpi::rank() == 0 && nconfig == 0 )
                printf( "  %llu segments, %llu crossings\n", cnt[0], cnt[1] );
            nconfig++;
        }
    });
    if ( mpi::rank() == 0 ) printf( "  max. current error vs. host reference %.1e\n", max_jerr );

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
 *          the same global number of particles. Repeated for all partitions,
 *          the 4 combinations of x / y periodic boundaries and 1 and 2
 *          blocks per tile (block size 96).
 */
int test_tile_exit() {
    test_header( __func__ );
    int nconfig = 0;

    uint2  const tile_dims = make_uint2( 3, 4 );
    uint2  const ntiles    = make_uint2( 4, 4 );
    float2 const box       = make_float2( 0.5f * ntiles.x * tile_dims.x, 0.4f * ntiles.y * tile_dims.y );
    double const dt        = 0.1;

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

    for_all_partitions( [&]( uint2 const dims ) {
        if ( ntiles.x < dims.x || ntiles.y < dims.y ) return;
        for( int per = 0; per < 4; per++ )
        for( unsigned const blocks : { 1u, 2u } ) {
            mpi::cart2d parallel( dims, make_int2( per & 1, ( per >> 1 ) & 1 ) );

            // Two identical particle sets
            em2d::species sa( "a", -1.0f, make_uint2( 2, 3 ) ), sb( "b", -1.0f, make_uint2( 2, 3 ) );
            sa.set_udist( em2d::udist::thermal( make_float3( 0.1, 0.2, 0.3 ) ) );
            sb.set_udist( em2d::udist::thermal( make_float3( 0.1, 0.2, 0.3 ) ) );
            sa.initialize( box, ntiles, tile_dims, dt, 1, parallel, false );
            sb.initialize( box, ntiles, tile_dims, dt, 1, parallel, false );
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

            CHECK( ra == rb, "particles differ from reference (per %d, blocks %u, pdims %u,%u)", per, blocks, dims.x, dims.y );
            CHECK( nbad == 0, "%d particles outside their tile (per %d, blocks %u, pdims %u,%u)", nbad, per, blocks, dims.x, dims.y );
            CHECK( np[0] == np[1], "%llu particles, reference %llu (per %d, blocks %u, pdims %u,%u)",
                (unsigned long long) np[0], (unsigned long long) np[1], per, blocks, dims.x, dims.y );
            if ( mpi::rank() == 0 && nconfig == 0 )
                printf( "  %llu particles after the sort\n", (unsigned long long) np[0] );
            nconfig++;
        }
    });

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
    for_all_partitions( [&]( uint2 const dims ) {
        if ( count >= 2 ) return;
        uint2 const tile_dims = make_uint2( 4, 4 );
        uint2 const gdims = make_uint2( 32, 8 );
        uint2 const ntiles = make_uint2( gdims.x / tile_dims.x, gdims.y / tile_dims.y );
        if ( ntiles.x < dims.x || ntiles.y < dims.y ) return;
        count++;

        double const dxv[2] = { 0.3, 0.25 };
        float2 const box = make_float2( dxv[0] * gdims.x, dxv[1] * gdims.y );
        double const dt = 0.05;

        em2d::simulation sim( ntiles, tile_dims, box, dt, dims );

        // 1 particle per cell along x (at the cell centers), as em3d: with
        // 2 particles per cell along x the total energy also varies by
        // ~ (k Δx)^2 / 12 (finite grid / aliasing error of the energy, 3e-3
        // here, independent of Δt), which would hide the Δt^2 behavior
        em2d::species elec( "electrons", -1.0, make_uint2( 1, 2 ) );
        sim.add_species( elec );
        em2d::species ions( "ions", 1000.0, make_uint2( 1, 2 ) );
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
        if ( mpi::root() ) printf( "  pdims %u,%u: total energy variation %.2e (field energy 1 step later: %.2e)\n",
                                   dims.x, dims.y, var, var_lag );

        // Leapfrog: second order variation, ~ ( ω_p Δt )^2 = 2.5e-3 (1e-3
        // measured); with the lagged field energy, first order, ~ ω_p Δt
        CHECK( var < 3e-3, "total energy variation %g (pdims %u,%u)", var, dims.x, dims.y );
        CHECK( var_lag > 10 * var, "energy variation %g not much smaller than with the lagged field energy %g", var, var_lag );
        nconfig++;
    });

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
 *          y boundaries, and the geometries / filters:
 *          - 4 x 4 tiles of 16 x 8: compensated order 4 (5 passes),
 *            binomial order 1 (1 pass)
 *          - 3 x 4 tiles of 8 x 8: compensated order 6 (7 passes, the
 *            largest fused filter for 8 cell tiles), binomial order 2, and
 *            compensated order 8 (9 passes, never fused)
 *          - 1 x 4 tiles of 16 x 8 (a single tile along x): compensated
 *            order 4
 *          The fused kernel must be used if and only if there is a single
 *          rank along x and fewer passes than the tile size along x.
 */
int test_filter_x() {
    test_header( __func__ );

    using bc = em2d::current::bc;
    struct fx_config { bc::type x, y; char const * name; };
    fx_config const configs[] = {
        { bc::periodic, bc::periodic, "periodic x, periodic y" },
        { bc::periodic, bc::pec     , "periodic x, pec y" },
        { bc::none    , bc::pmc     , "open x, pmc y" },
        { bc::none    , bc::periodic, "open x, periodic y" },
        { bc::pec     , bc::pmc     , "pec x, pmc y" },
        { bc::pmc     , bc::pec     , "pmc x, pec y" },
    };

    using ax = em2d::filter::axis;
    struct flt_config { em2d::filter::digital f; char const * name; };
    struct geometry { uint2 tile_dims, ntiles; std::vector< flt_config > filters; };
    std::vector< geometry > const geometries = {
        { make_uint2( 16, 8 ), make_uint2( 4, 4 ), {
            { em2d::filter::compensated( ax::x, 4 ), "compensated x, order 4" },
            { em2d::filter::binomial( ax::x, 1 ), "binomial x, order 1" } } },
        { make_uint2( 8, 8 ), make_uint2( 3, 4 ), {
            { em2d::filter::compensated( ax::x, 6 ), "compensated x, order 6" },
            { em2d::filter::binomial( ax::x, 2 ), "binomial x, order 2" },
            { em2d::filter::compensated( ax::x, 8 ), "compensated x, order 8" } } },
        { make_uint2( 16, 8 ), make_uint2( 1, 4 ), {
            { em2d::filter::compensated( ax::x, 4 ), "compensated x, order 4" } } },
    };

    // All tile values of a grid (host copy, raw bytes)
    auto values = []( grid::tiled2d_vec3<float> const & g ) {
        uint2 const nt = g.get_local_ntiles();
        size_t const n = g.tile_vol * nt.x * nt.y;
        std::vector<float3> h( n );
        gpu::device::memcpy_tohost( h.data(), g.buffer(), n );
        std::vector< uint8_t > b( n * sizeof( float3 ) );
        std::memcpy( b.data(), h.data(), b.size() );
        return b;
    };
    // Random values on all local tile values (including guard cells)
    auto fill_random = []( grid::tiled2d_vec3<float> & g, std::mt19937 & gen ) {
        std::uniform_real_distribution<float> dist( -1.0f, 1.0f );
        uint2 const nt = g.get_local_ntiles();
        size_t const n = g.tile_vol * nt.x * nt.y;
        std::vector<float3> h( n );
        for( auto & v : h ) v = make_float3( dist( gen ), dist( gen ), dist( gen ) );
        gpu::device::memcpy_todevice( g.buffer(), h.data(), n );
    };

    int nconfig = 0;
    for( auto const & geo : geometries ) {
        uint2 const tile_dims = geo.tile_dims;
        uint2 const ntiles    = geo.ntiles;
        uint2 const gdims     = make_uint2( ntiles.x * tile_dims.x, ntiles.y * tile_dims.y );
        float2 const dx       = make_float2( 0.25f, 0.2f );
        float2 const box      = make_float2( dx.x * gdims.x, dx.y * gdims.y );
        float const dt        = 0.95f * em2d::emf::courant( dx );

        for( auto const & c : configs ) {
            for( auto const & fc : geo.filters ) {
                for_all_partitions( [&]( uint2 const partition ) {
                    if ( ntiles.x < partition.x || ntiles.y < partition.y ) return;

                    mpi::cart2d parallel( partition,
                        make_int2( c.x == bc::periodic, c.y == bc::periodic ) );
                    em2d::current jr( ntiles, tile_dims, box, dt, parallel );
                    em2d::current jd( ntiles, tile_dims, box, dt, parallel );
                    jr.filter_by_pass = true;

                    for( auto * j : { &jr, &jd } ) {
                        auto b = j -> get_bc();
                        b.x.lower = b.x.upper = c.x;
                        b.y.lower = b.y.upper = c.y;
                        j -> set_bc( b );
                        j -> set_filter( fc.f );

                        // Identical random raw deposit
                        std::mt19937 gen( 2024 + mpi::rank() );
                        fill_random( * j -> J, gen );
                    }
                    auto const raw = values( * jr.J );

                    bool const fused = jd.filter_fused();
                    bool const expect = ( partition.x == 1 ) && ( fc.f.get_passes().size() < tile_dims.x );
                    CHECK( fused == expect, "filter_fused() %d with partition %u,%u, %s (expected %d)",
                        fused, partition.x, partition.y, fc.name, expect );
                    CHECK( ! jr.filter_fused(), "filter_fused() true with filter_by_pass" );

                    for( auto * j : { &jr, &jd } ) j -> advance();

                    auto const ref = values( * jr.J );
                    int ok = ( values( * jd.J ) == ref );
                    MPI_Allreduce( MPI_IN_PLACE, &ok, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD );

                    if ( mpi::root() && partition.x == 1 && partition.y == 1 )
                        printf( "  %u x %u tiles of %u x %u, %s, %s: %s, %s\n",
                            ntiles.x, ntiles.y, tile_dims.x, tile_dims.y, c.name, fc.name,
                            fused ? "fused" : "one kernel per pass", ok ? "identical" : "different" );
                    CHECK( ok, "%u x %u tiles, %s, %s, partition %u,%u: results differ from the reference",
                        ntiles.x, ntiles.y, c.name, fc.name, partition.x, partition.y );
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
 *          Periodic, pec and pmc y boundaries.
 */
int test_window_shift() {
    test_header( __func__ );

    uint2 const tile_dims = make_uint2( 16, 8 );
    uint2 const ntiles    = make_uint2( 4, 2 );
    uint2 const gdims     = make_uint2( ntiles.x * tile_dims.x, ntiles.y * tile_dims.y );
    float2 const dx       = make_float2( 0.25f, 0.2f );
    float2 const box      = make_float2( dx.x * gdims.x, dx.y * gdims.y );
    float const dt        = 0.95f * em2d::emf::courant( dx );
    int const niter       = std::ceil( 4.5 * dx.x / dt );

    using ebc = em2d::emf::bc;
    using cbc = em2d::current::bc;
    struct y_config { ebc::type e; cbc::type c; char const * name; };
    y_config const ybcs[] = {
        { ebc::periodic, cbc::periodic, "periodic y" },
        { ebc::pec , cbc::pec , "pec y" },
        { ebc::pmc , cbc::pmc , "pmc y" },
    };

    // All local tile values (including guard cells) of a grid
    auto values = []( grid::tiled2d_vec3<float> const & g, std::vector<float> & out ) {
        uint2 const nt = g.get_local_ntiles();
        size_t const n = g.tile_vol * nt.x * nt.y;
        std::vector<float3> h( n );
        gpu::device::memcpy_tohost( h.data(), g.buffer(), n );
        for( auto const & v : h ) { out.push_back( v.x ); out.push_back( v.y ); out.push_back( v.z ); }
    };
    auto all_values = [&]( em2d::simulation & sim ) {
        std::vector<float> out;
        values( * sim.emf.E, out );
        values( * sim.emf.B, out );
        return out;
    };
    // Random values on all local tile values (including guard cells)
    auto fill_random = []( grid::tiled2d_vec3<float> & g, std::mt19937 & gen, float const a ) {
        std::uniform_real_distribution<float> dist( -a, a );
        uint2 const nt = g.get_local_ntiles();
        size_t const n = g.tile_vol * nt.x * nt.y;
        std::vector<float3> h( n );
        for( auto & v : h ) v = make_float3( dist( gen ), dist( gen ), dist( gen ) );
        gpu::device::memcpy_todevice( g.buffer(), h.data(), n );
    };

    // Simulation with a moving window, y boundaries and random fields
    auto make_sim = [&]( uint2 const partition, y_config const & yb ) {
        bool const periodic = ( yb.e == ebc::periodic );
        auto sim = std::make_unique<em2d::simulation>( ntiles, tile_dims, box, dt, partition,
            axes2{ .x = axis_type::moving_window, .y = periodic ? axis_type::periodic : axis_type::bounded } );
        if ( ! periodic ) {
            auto eb = sim -> emf.get_bc(); eb.y.lower = eb.y.upper = yb.e; sim -> emf.set_bc( eb );
            auto cb = sim -> current.get_bc(); cb.y.lower = cb.y.upper = yb.c; sim -> current.set_bc( cb );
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
            for_all_partitions( [&]( uint2 const partition ) {
                if ( ntiles.x < partition.x || ntiles.y < partition.y ) return;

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

                if ( mpi::root() && partition.x == 1 && partition.y == 1 )
                    printf( "  fields only, %s, %s: %d iterations, upper x gc %u / %u, %s\n",
                        with_j ? "current" : "no current", yb.name, niter, gcu[0], gcu[1],
                        ok ? "identical" : "different" );

                CHECK( gcu[0] == 3 && gcu[1] == 3, "upper x guard cells %u / %u (expected 3 / 3)", gcu[0], gcu[1] );
                CHECK( same, "fields only, %s, %s, partition %u,%u: results differ",
                    with_j ? "current" : "no current", yb.name, partition.x, partition.y );
                nconfig++;
            });
        }
    }

    // 2. With particles, results agree to roundoff
    double const tol = 1e-5;
    for( auto const & yb : ybcs ) {
        for( int filter = 0; filter < 2; filter++ ) {
            for_all_partitions( [&]( uint2 const partition ) {
                if ( ntiles.x < partition.x || ntiles.y < partition.y ) return;

                uint64_t np[2];
                std::vector<float> res[2];
                for( int k = 0; k < 2; k++ ) {
                    auto sim = make_sim( partition, yb );
                    sim -> emf.yee_shift = ( k == 0 );
                    if ( filter ) sim -> current.set_filter( em2d::filter::compensated( em2d::filter::axis::x, 2 ) );

                    em2d::species sp( "electrons", -1.0f, make_uint2( 2, 2 ) );
                    sp.deposit_type = em2d::species::deposit::fixed64;
                    if ( yb.e != ebc::periodic ) {
                        auto sbc = sp.get_bc();
                        sbc.y.lower = sbc.y.upper = em2d::species::bc::reflecting;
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

                if ( mpi::root() && partition.x == 1 && partition.y == 1 )
                    printf( "  particles, %s, %s: %d iterations, particles %lu / %lu, max. rel. difference %.1e\n",
                        filter ? "filter" : "no filter", yb.name, niter,
                        (unsigned long) np[0], (unsigned long) np[1], rel );

                CHECK( sizes && rel < tol, "particles, %s, %s, partition %u,%u: max. rel. difference %g",
                    filter ? "filter" : "no filter", yb.name, partition.x, partition.y, rel );
                CHECK( np[0] == np[1], "particles, %s, %s, partition %u,%u: particles %lu / %lu",
                    filter ? "filter" : "no filter", yb.name, partition.x, partition.y,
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

    for_all_partitions( [&]( uint2 const dims ) {
        uint2 const tile_dims = make_uint2( 4, 4 );
        uint2 const ntiles    = make_uint2( 4, 4 );
        if ( ntiles.x < dims.x || ntiles.y < dims.y ) return;

        float2 const box = make_float2( 3.2, 3.2 );
        double const dt  = 0.05;
        auto const ppc   = make_uint2( 2, 2 );
        em2d::density::step const density( coord::cart2d::x, 0.5, 1.0 );
        em2d::udist::thermal const udist( make_float3( 0.1, 0.2, 0.3 ), make_float3( 0, 0, 0.5 ) );

        em2d::simulation sim( ntiles, tile_dims, box, dt, dims );
        em2d::species a( "a", -1.0f, ppc ), b( "b", -1.0f, ppc );
        sim.add_species( a );
        a.set_density( density );
        a.set_udist( udist );
        b.set_density( density );
        b.set_udist( udist );
        sim.add_species( b );

        CHECK( ! sim.is_initialized(), "simulation initialized before init()" );
        sim.init();
        CHECK( sim.is_initialized(), "simulation not initialized after init()" );

        em2d::species ref_a( "ref_a", -1.0f, ppc ), ref_b( "ref_b", -1.0f, ppc );
        ref_a.set_density( density );
        ref_a.set_udist( udist );
        ref_b.set_density( density );
        ref_b.set_udist( udist );
        ref_a.initialize( box, ntiles, tile_dims, dt, 1, sim.parallel, false );
        ref_b.initialize( box, ntiles, tile_dims, dt, 2, sim.parallel, false );

        // Local momenta, in the order of the particle buffer
        auto momenta = []( em2d::species const & s ) {
            size_t const np = s.local_np();
            std::vector<float> u( 3 * np );
            if ( np == 0 ) return u;
            float * d = gpu::device::malloc<float>( np );
            part2d::quantity const quants[] = { part2d::quantity::ux, part2d::quantity::uy, part2d::quantity::uz };
            for( int i = 0; i < 3; i++ ) {
                s.gather( quants[i], d );
                gpu::device::memcpy_tohost( & u[ i * np ], d, np );
            }
            gpu::device::free( d );
            return u;
        };

        // The density step is at x = 1, box.x = 3.2
        uint64_t const np = a.global_np( true );
        uint64_t const all = 4ull * 16 * 16;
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
    void (*run)( em2d::simulation &, em2d::species &, em2d::species & );
};

/**
 * @brief Calls in the wrong order, before / after simulation::init()
 *
 * @note util::fatal() aborts the parallel job, so each case needs a separate
 *       run (`./zpic_test -e name`), see the `test_errors` script
 */
#define ERROR_CASE( name, msg, ... ) { name, msg, \
    []( [[maybe_unused]] em2d::simulation & sim, [[maybe_unused]] em2d::species & s, \
        [[maybe_unused]] em2d::species & s2 ) { __VA_ARGS__; } }

error_case const error_cases[] = {
    ERROR_CASE( "advance", "init() must be called before the first iteration", sim.advance() ),
    ERROR_CASE( "init_twice", "can only be called once", sim.init(); sim.init() ),
    ERROR_CASE( "add_species", "must be added before calling simulation::init()",
        sim.init(); sim.add_species( s2 ) ),
    // Both the boundaries and the species are invalid, the boundaries must
    // be checked before initializing any species
    ERROR_CASE( "init_bc", "boundary types do not match",
        em2d::simulation sim2( sim.global_ntiles, sim.tile_dims, sim.box, sim.dt, make_uint2( mpi::size(), 1 ),
            { .x = axis_type::moving_window, .y = axis_type::bounded } );
        auto bc = sim2.emf.get_bc();
        bc.y.lower = em2d::emf::bc::pec;
        sim2.emf.set_bc( bc );
        s2.set_udist( em2d::udist::thermal( make_float3( 0.1, 0.1, 0.1 ), make_float3( 0, 0, 0 ) ) );
        sim2.add_species( s2 );
        sim2.init() ),
    ERROR_CASE( "set_density", "set_density() called after",
        sim.init(); s.set_density( em2d::density::uniform( 2.0 ) ) ),
    ERROR_CASE( "set_udist", "set_udist() called after", sim.init(); s.set_udist( em2d::udist::none() ) ),
    ERROR_CASE( "set_bc_species", "set_bc() called after", sim.init(); s.set_bc( s.get_bc() ) ),
    ERROR_CASE( "set_bc_emf", "emf::set_bc() must be called before",
        sim.init(); sim.emf.set_bc( sim.emf.get_bc() ) ),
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
    ERROR_CASE( "info_np", "info_np() called before", s.info_np() ),
    ERROR_CASE( "save", "save() called before", s.save() ),
    ERROR_CASE( "save_charge", "save_charge() called before", s.save_charge() ),
    ERROR_CASE( "save_phasespace_1d", "save_phasespace() called before",
        s.save_phasespace( em2d::phasespace::quantity::ux, make_float2( -1, 1 ), 16 ) ),
    ERROR_CASE( "save_phasespace_2d", "save_phasespace() called before",
        s.save_phasespace( em2d::phasespace::quantity::x, make_float2( 0, 1 ), 16,
            em2d::phasespace::quantity::ux, make_float2( -1, 1 ), 16 ) ),
    ERROR_CASE( "dep_phasespace_1d", "dep_phasespace() called before",
        s.dep_phasespace( nullptr, em2d::phasespace::quantity::ux, make_float2( -1, 1 ), 16 ) ),
    ERROR_CASE( "dep_phasespace_2d", "dep_phasespace() called before",
        s.dep_phasespace( nullptr, em2d::phasespace::quantity::x, make_float2( 0, 1 ), 16,
            em2d::phasespace::quantity::ux, make_float2( -1, 1 ), 16 ) ),
    ERROR_CASE( "gather", "gather() called before", s.gather( part2d::quantity::ux, nullptr ) ),
    ERROR_CASE( "deposit_charge", "deposit_charge() called before",
        bounds_2d<unsigned int> gc;
        gc.x = {0,1}; gc.y = {0,1};
        grid::tiled2d<float> rho( sim.global_ntiles, sim.tile_dims, gc, sim.parallel );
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
        uint2 const n = make_uint2( 4, 4 );
        em2d::simulation sim( n, n, make_float2( 3.2, 3.2 ), 0.05, make_uint2( mpi::size(), 1 ) );
        em2d::species s( "electrons", -1.0f, make_uint2( 1, 1 ) ), s2( "other", -1.0f, make_uint2( 1, 1 ) );
        sim.add_species( s );
        c.run( sim, s, s2 );
        if ( mpi::root() ) std::cout << "error case " << name << ": the code did not stop\n";
        return 1;
    }
    if ( mpi::root() ) std::cout << "unknown error case " << name << '\n';
    return 1;
}

int main( int argc, char *argv[] ) {

    // List of the error test cases (name|message), for the test_errors script
    if ( argc == 2 && std::string( argv[1] ) == "-l" ) {
        for( auto const & c : error_cases ) std::cout << c.name << '|' << c.msg << '\n';
        return 0;
    }

    // Initialize the MPI environment
    mpi::init( & argc, & argv );

    // Initialize the gpu device
    gpu::parallel_init( MPI_COMM_WORLD );

    // Report kernel launch failures where they happen (see
    // gpu::device::check_launch_if_enabled())
    gpu::device::launch_checks = true;

    // Single error test case
    if ( argc == 3 && std::string( argv[1] ) == "-e" ) {
        int const failed = run_error_case( argv[2] );
        mpi::finalize();
        return failed;
    }

    int errors = 0;
    errors += test_cart2d();
    errors += test_tiled2d();
    errors += test_part_counts();
    errors += test_tile_sort();
    errors += test_yee();
    errors += test_yee_bc();
    errors += test_filter();
    errors += test_filter_x();
    errors += test_laser();
    errors += test_gaussian();
    errors += test_dep_current();
    errors += test_current();
    errors += test_inject();
    errors += test_push();
    errors += test_species();
    errors += test_reflect();
    errors += test_count_seg();
    errors += test_tile_exit();
    errors += test_plasma_osc();
    errors += test_energy();
    errors += test_mov_window_emf();
    errors += test_window_shift();
    errors += test_mov_window_inj();
    errors += test_cathode_inj();
    errors += test_cathode_push();
    errors += test_cathode_emf();
    errors += test_cathode_gauss();
    errors += test_gather();
    errors += test_phasespace();
    errors += test_diag_save();
    errors += test_init();

    // Writes files checked by check_save.py
    test_save();

    if ( mpi::root() ) {
        std::cout << ansi::bold << ( errors ? ansi::red + "Some tests failed" : ansi::green + "All tests passed" )
                  << ansi::reset << std::endl;
    }

    // Finalize the MPI environment
    mpi::finalize();

    return errors != 0;
}
