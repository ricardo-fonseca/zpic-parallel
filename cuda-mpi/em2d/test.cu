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

#include "core/gpu.cuh"
#include "parallel/mpi.hpp"
#include "parallel/partition.hpp"
#include "util/term.hpp"

#include "core/bounds.hpp"
#include "core/vec_types.cuh"
#include "grid/tiled2d.cuh"
#include "grid/tiled2d_vec3.cuh"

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

int main( int argc, char *argv[] ) {

    // Initialize the MPI environment
    mpi::init( & argc, & argv );

    // Initialize the gpu device
    gpu::parallel_init( MPI_COMM_WORLD );

    int errors = 0;
    errors += test_cart2d();
    errors += test_tiled2d();

    if ( mpi::root() ) {
        std::cout << ansi::bold << ( errors ? ansi::red + "Some tests failed" : ansi::green + "All tests passed" )
                  << ansi::reset << std::endl;
    }

    // Finalize the MPI environment
    mpi::finalize();

    return errors != 0;
}
