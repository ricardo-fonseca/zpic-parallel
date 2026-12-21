#pragma once

/**
 * @file tiled3d.cuh
 * @brief Tiled 3D grid with guard cells and MPI support
 *
 * @details 3D version of grid::tiled2d. The local grid is split into tiles of
 *          `tile_dims` cells, each stored contiguously in device memory with
 *          its own guard cells (x varies fastest, then y, then z). Tiles are
 *          also stored with x varying fastest.
 *
 *          Guard cell operations (copy_to_gc(), add_from_gc()) are done
 *          one direction at a time (x, then y, then z), each pass including
 *          the guard cells of the directions already processed. This fills
 *          in edge and corner guard cells without exchanging data with
 *          diagonal neighbors, so each pass needs at most 2 messages (lower
 *          and upper neighbor).
 */

#include <iostream>
#include <cassert>
#include <algorithm>
#include <climits>
#include <string>
#include <cstddef>

#include "../core/gpu.cuh"

#include "../core/vec_types.cuh"
#include "../core/bounds.hpp"
#include "../parallel/parallel.hpp"
#include "zdf-parallel.hpp"

#include "../util/memory.cuh"
#include "../util/math.hpp"

namespace grid {

template <class T>
struct tiled3d_view {

    /// @brief Local number of tiles
    const uint3 local_ntiles;

    /// @brief Data buffer
    T * d_buffer;

    /// @brief Tile grid dimensions
    const uint3 tile_dims;

    /// @brief Tile grid dimensions including guard cells
    const uint3 tile_ext_dims;

    /// @brief Offset, in cells, from the start of a tile's data buffer to its local (0,0,0) point
    const unsigned int inner_offset;

    /// @brief Tile guard cells
    const bounds_3d<unsigned int> gc;

    /// @brief Tile volume (may be larger than the product of tile_ext_dims for alignment)
    const std::size_t tile_vol;

    /// @brief Start position of local tiles in global tile grid
    uint3 local_tile_start;

    /**
     * @brief Buffer size
     *
     * @return total size of data buffers (in elements)
     */
    __host__ __device__
    inline std::size_t buffer_size() const noexcept {
        return tile_vol * static_cast<std::size_t>(local_ntiles.x) * local_ntiles.y * local_ntiles.z;
    };

    /**
     * @brief Flat tile index from tile coordinates
     *
     * @param tx    x tile index
     * @param ty    y tile index
     * @param tz    z tile index
     * @return unsigned int
     */
    __host__ __device__
    inline unsigned int tile_id( const unsigned int tx, const unsigned int ty, const unsigned int tz ) const noexcept {
        return ( tz * local_ntiles.y + ty ) * local_ntiles.x + tx;
    }

    /**
     * @brief Get a pointer to the start of a specific tile's data buffer
     *
     * @note This points at the first guard cell of the tile (if any), not at
     *       the tile's local (0,0,0) point. Use tile_data() for a pointer to
     *       the local (0,0,0) point instead.
     *
     * @param tid   Tile index (flat)
     * @return T*
     */
    __host__ __device__
    inline T * tile_buffer( const unsigned int tid ) const noexcept {
        return & d_buffer[ tid * tile_vol ];
    }

    /**
     * @brief Get a pointer to the start of a specific tile's data buffer
     *
     * @param tx    x tile index
     * @param ty    y tile index
     * @param tz    z tile index
     * @return T*
     */
    __host__ __device__
    inline T * tile_buffer( const unsigned int tx, const unsigned int ty, const unsigned int tz ) const noexcept {
        return & d_buffer[ tile_id( tx, ty, tz ) * tile_vol ];
    }

    /**
     * @brief Get a pointer to the start of a specific tile's data buffer
     *
     * @param tid   Tile index (x,y,z)
     * @return T*
     */
    __host__ __device__
    inline  T * tile_buffer( const uint3 tid ) const noexcept {
        return & d_buffer[ tile_id( tid.x, tid.y, tid.z ) * tile_vol ];
    }

    /**
     * @brief Get a pointer to a specific tile's local (0,0,0) point
     *
     * @note This skips past the tile's guard cells (if any). Use
     *       tile_buffer() for a pointer to the start of the tile's data
     *       buffer instead.
     *
     * @param tid   Tile index (flat)
     * @return T*
     */
    __host__ __device__
    inline T * tile_data( const unsigned int tid ) const noexcept {
        return & d_buffer[ tid * tile_vol + inner_offset ];
    }

    /**
     * @brief Get a pointer to a specific tile's local (0,0,0) point
     *
     * @param tx    x tile index
     * @param ty    y tile index
     * @param tz    z tile index
     * @return T*
     */
    __host__ __device__
    inline T * tile_data( const unsigned int tx, const unsigned int ty, const unsigned int tz ) const noexcept {
        return & d_buffer[ tile_id( tx, ty, tz ) * tile_vol + inner_offset ];
    }

    /**
     * @brief Get a pointer to a specific tile's local (0,0,0) point
     *
     * @param tid   Tile index (x,y,z)
     * @return T*
     */
    __host__ __device__
    inline T * tile_data( const uint3 tid ) const noexcept {
        return & d_buffer[ tile_id( tid.x, tid.y, tid.z ) * tile_vol + inner_offset ];
    }

    /**
     * @brief Y stride in each tile (same as tile_ext_dims.x)
     *
     * @return unsigned int
     */
    __host__ __device__
    inline unsigned int tile_ystride() const noexcept {
        return tile_ext_dims.x;
    }

    /**
     * @brief Z stride in each tile (same as tile_ext_dims.x * tile_ext_dims.y)
     *
     * @return unsigned int
     */
    __host__ __device__
    inline unsigned int tile_zstride() const noexcept {
        return tile_ext_dims.x * tile_ext_dims.y;
    }
};

/**
 * @brief CUDA kernels for grid::tiled3d
 *
 */
namespace kernel {
namespace tiled3d {

/**
 * @brief Loops over a box of a tile buffer, x varying fastest
 *
 * @note Calls f( offset, idx ) for every cell in the box, where `offset` is
 *       the position of the cell in the tile buffer and `idx` the linear
 *       index of the cell in the box (used for packing messages). Must be
 *       called by all threads in the block.
 *
 * @param origin    Box origin, in tile buffer coordinates (guard cells
 *                  included, i.e. (0,0,0) is the first guard cell)
 * @param size      Box size
 * @param ystride   Tile buffer y stride
 * @param zstride   Tile buffer z stride
 * @param f         Function to call
 */
template< class F >
__device__ inline void box_for( uint3 const origin, uint3 const size,
    unsigned int const ystride, unsigned int const zstride, F f ) {
    unsigned int const nxy = size.x * size.y;
    unsigned int const n   = nxy * size.z;
    for( unsigned int idx = gpu::block::thread_rank(); idx < n; idx += gpu::block::num_threads() ) {
        unsigned int const i = idx % size.x;
        unsigned int const j = ( idx / size.x ) % size.y;
        unsigned int const k = idx / nxy;
        f( ( origin.z + k ) * zstride + ( origin.y + j ) * ystride + origin.x + i, idx );
    }
}

/**
 * @brief Loops over the scalar components of the values in a box of a tile
 *        buffer, components varying fastest, then x
 *
 * @note Calls f( offset, idx ) for every scalar component in the box, where
 *       `offset` is the position of the scalar in the tile buffer (viewed as
 *       an array of scalar_comp<T>::type) and `idx` the linear index of the
 *       scalar in the box (used for packing messages; the packed layout is
 *       the same as packing whole values with box_for()). Must be called by
 *       all threads in the block.
 *
 * @note Rows that are contiguous in the tile buffer are merged: boxes
 *       spanning the full buffer along x (y and z layers) are processed as
 *       size.z contiguous runs, and boxes spanning the full buffer along x
 *       and y (z layers) as a single run, which reduces the index
 *       calculations (integer divisions) per scalar from 3 to 1 (y layers) or
 *       0 (z layers). Boxes not spanning the full buffer along x (x layers)
 *       use 2 divisions per scalar.
 *
 * @tparam nc       Number of scalar components per value
 * @param origin    Box origin, in tile buffer coordinates (guard cells
 *                  included, i.e. (0,0,0) is the first guard cell)
 * @param size      Box size (values)
 * @param ystride   Tile buffer y stride (values), must be the buffer x size
 * @param zstride   Tile buffer z stride (values), must be ystride times the
 *                  buffer y size
 * @param f         Function to call
 */
template< unsigned int nc, class F >
__device__ inline void box_for_comp( uint3 const origin, uint3 const size,
    unsigned int const ystride, unsigned int const zstride, F f ) {
    unsigned int const base = ( origin.z * zstride + origin.y * ystride + origin.x ) * nc;
    unsigned int const ys   = ystride * nc;
    unsigned int const zs   = zstride * nc;

    if ( size.x == ystride ) {
        if ( size.y * ystride == zstride ) {
            // Single contiguous run
            unsigned int const n = size.x * size.y * size.z * nc;
            for( unsigned int idx = gpu::block::thread_rank(); idx < n; idx += gpu::block::num_threads() ) {
                f( base + idx, idx );
            }
        } else {
            // size.z contiguous runs (each spanning size.y rows)
            unsigned int const run = size.x * size.y * nc;
            unsigned int const n   = run * size.z;
            for( unsigned int idx = gpu::block::thread_rank(); idx < n; idx += gpu::block::num_threads() ) {
                unsigned int const k = idx / run;
                unsigned int const i = idx - k * run;
                f( base + k * zs + i, idx );
            }
        }
    } else {
        // size.y * size.z rows
        unsigned int const row = size.x * nc;
        unsigned int const n   = row * size.y * size.z;
        for( unsigned int idx = gpu::block::thread_rank(); idx < n; idx += gpu::block::num_threads() ) {
            unsigned int const r = idx / row;
            unsigned int const i = idx - r * row;
            unsigned int const k = r / size.y;
            unsigned int const j = r - k * size.y;
            f( base + k * zs + j * ys + i, idx );
        }
    }
}

/**
 * @brief Origin of a set of layers (normal to `axis`) of a tile buffer
 *
 * @param layer     First layer, in tile buffer coordinates along `axis`
 */
template< int axis >
__device__ inline uint3 layer_origin( unsigned int const layer ) {
    uint3 o = make_uint3( 0, 0, 0 );
    comp<axis>( o ) = layer;
    return o;
}

/**
 * @brief Size of a set of layers (normal to `axis`), spanning the full tile
 *        buffer (guard cells included) along the other directions
 *
 * @param nlayers   Number of layers
 */
template< int axis >
__device__ inline uint3 layer_size( uint3 ext_dims, unsigned int const nlayers ) {
    comp<axis>( ext_dims ) = nlayers;
    return ext_dims;
}

/**
 * @brief Restricts a set of layers (normal to `axis`) to the interior of the
 *        tile along the directions that are processed after `axis` in a full
 *        guard cell update (y and z for x layers, z for y layers)
 *
 * @note Used by copy_to_gc() (passes in x, y, z order): the guard cells of
 *       the later directions are overwritten by the later passes (which
 *       include the guard cells of the earlier ones), so the earlier passes
 *       only need to copy the interior rows.
 *
 * @note Used by add_from_gc() (passes in z, y, x order): the values in the
 *       guard cells of the earlier directions have already been added to
 *       their destination by the earlier passes (which include the guard
 *       cells of the later ones), so the later passes only need to add the
 *       interior rows.
 *
 * @note In both cases this does not hold on the global (non-periodic) edges
 *       of the domain, where no pass writes / adds the guard cells beyond the
 *       edge: these may hold wall values (e.g. the upper PEC / PMC wall
 *       nodes) or values that the boundary conditions fold back into the
 *       domain (e.g. current deposited beyond a wall). On tiles at these
 *       edges the guard cells on that side are kept.
 *
 * @param origin    (in/out) Box origin
 * @param size      (in/out) Box size
 * @param gc        Number of guard cells
 * @param dims      Tile dimensions
 * @param tile_idx  Local tile index
 * @param ntiles    Local number of tiles
 * @param open      Global non-periodic edges of the local node (no neighbor
 *                  node): bit 0 / 1 - y lower / upper, bit 2 / 3 - z lower /
 *                  upper
 */
template< int axis >
__device__ inline void layer_partial( uint3 & origin, uint3 & size, bounds_3d<unsigned int> const gc,
    uint3 const dims, uint3 const tile_idx, uint3 const ntiles, unsigned int const open ) {

    // Restrict the range along direction d (1 - y, 2 - z) to the interior
    // rows, except on the global edges
    auto restrict = [&]( unsigned int & o, unsigned int & n, unsigned int const d,
        bounds<unsigned int> const g, unsigned int const dim, unsigned int const t, unsigned int const nt ) {
        bool const keep_lower = ( t == 0      ) && ( open & ( 1u << ( 2 * d - 2 ) ) );
        bool const keep_upper = ( t == nt - 1 ) && ( open & ( 1u << ( 2 * d - 1 ) ) );
        o = keep_lower ? 0 : g.lower;
        n = ( keep_lower ? g.lower : 0 ) + dim + ( keep_upper ? g.upper : 0 );
    };

    if constexpr ( axis == 0 ) {
        restrict( origin.y, size.y, 1, gc.y, dims.y, tile_idx.y, ntiles.y );
        restrict( origin.z, size.z, 2, gc.z, dims.z, tile_idx.z, ntiles.z );
    }
    if constexpr ( axis == 1 ) {
        restrict( origin.z, size.z, 2, gc.z, dims.z, tile_idx.z, ntiles.z );
    }
}

/**
 * @brief Index of the neighboring tile along `axis`
 *
 * @param tile_idx  Local tile index
 * @param shift     -1 (lower) or +1 (upper)
 * @param ntiles    Local number of tiles
 * @param periodic  Local periodic boundaries along `axis`
 * @return int      Neighbor tile index along `axis`, or -1 if there is no
 *                  local neighbor
 */
template< int axis >
__device__ inline int neighbor_tile( uint3 tile_idx, int const shift, uint3 ntiles, int const periodic ) {
    int t = static_cast<int>( comp<axis>( tile_idx ) ) + shift;
    int const n = comp<axis>( ntiles );
    if ( periodic ) {
        if ( t < 0 ) t += n;
        if ( t >= n ) t -= n;
    }
    return ( t >= 0 && t < n ) ? t : -1;
}

/**
 * @brief Wraps a local grid coordinate periodically
 *
 * @param c         (in/out) Coordinate, -n <= c < 2n
 * @param n         Local grid size along the direction
 * @param periodic  Local grid is periodic along the direction
 * @return          `true` if the coordinate is valid (inside the local grid,
 *                  after wrapping), `false` otherwise
 */
__device__ inline bool wrap_coord( int & c, int const n, int const periodic ) {
    if ( c < 0 ) {
        if ( ! periodic ) return false;
        c += n;
    } else if ( c >= n ) {
        if ( ! periodic ) return false;
        c -= n;
    }
    return true;
}

/**
 * @brief Loops over all the cells of a tile buffer (guard cells included)
 *        that map to a position inside the local grid, x varying fastest
 *
 * @details Calls f( offset, gx, gy, gz ) for every cell of the tile buffer
 *          whose local grid position (gx, gy, gz) is inside the local grid.
 *          Along the directions where the local grid is periodic
 *          (`periodic`), positions outside the local grid are wrapped around;
 *          along the other directions they are skipped. `offset` is the
 *          position of the cell in the tile buffer. Must be called by all
 *          threads in the block.
 *
 * @note Requires guard cells not larger than the local grid
 *
 * @param tiles     Tiled grid
 * @param tile_idx  Tile index (x,y,z)
 * @param periodic  Local grid periodic along x, y, z
 * @param f         Function to call
 */
template< class T, class F >
__device__ inline void ext_for( tiled3d_view<T> const & tiles, uint3 const tile_idx,
    int3 const periodic, F f ) {

    const uint3 ext = tiles.tile_ext_dims;
    const int3 local_dims = make_int3(
        tiles.local_ntiles.x * tiles.tile_dims.x,
        tiles.local_ntiles.y * tiles.tile_dims.y,
        tiles.local_ntiles.z * tiles.tile_dims.z );

    // Local grid position of the first cell of the tile buffer (first guard cell)
    const int3 start = make_int3(
        static_cast<int>( tile_idx.x * tiles.tile_dims.x ) - static_cast<int>( tiles.gc.x.lower ),
        static_cast<int>( tile_idx.y * tiles.tile_dims.y ) - static_cast<int>( tiles.gc.y.lower ),
        static_cast<int>( tile_idx.z * tiles.tile_dims.z ) - static_cast<int>( tiles.gc.z.lower ) );

    const unsigned int ystride = tiles.tile_ystride();
    const unsigned int zstride = tiles.tile_zstride();
    const unsigned int nxy = ext.x * ext.y;
    const unsigned int n   = nxy * ext.z;

    for( unsigned int idx = gpu::block::thread_rank(); idx < n; idx += gpu::block::num_threads() ) {
        const unsigned int i = idx % ext.x;
        const unsigned int j = ( idx / ext.x ) % ext.y;
        const unsigned int k = idx / nxy;

        int gx = start.x + static_cast<int>( i );
        int gy = start.y + static_cast<int>( j );
        int gz = start.z + static_cast<int>( k );

        if ( wrap_coord( gx, local_dims.x, periodic.x ) &&
             wrap_coord( gy, local_dims.y, periodic.y ) &&
             wrap_coord( gz, local_dims.z, periodic.z ) ) {
            f( k * zstride + j * ystride + i, gx, gy, gz );
        }
    }
}

/**
 * @brief CUDA kernel for add operation
 *
 * @tparam T
 * @param a
 * @param b
 * @param size
 */
template< class T >
__global__
void add(T * __restrict__ a, T const * __restrict__ b, size_t const size ) {
    const size_t idx = static_cast<size_t>( blockIdx.x ) * blockDim.x + threadIdx.x;
    if ( idx < size ) {
        a[idx] += b[idx];
    }
}

/**
 * @brief Gather values from all local tiles into a (strided) buffer
 *
 * @note Launch with grid( local_ntiles.x, local_ntiles.y, local_ntiles.z )
 */
template< class T2, class T1 >
__global__
void gather(
    T2 * const __restrict__ d_out, const uint3 out_stride,
    const tiled3d_view<T1> tiles )
{
    const uint3 tile_idx = make_uint3( blockIdx.x, blockIdx.y, blockIdx.z );
    T1 const * const __restrict__ tdata = tiles.tile_data( tile_idx );

    const auto tile_dims = tiles.tile_dims;
    const auto gix0 = tile_idx.x * tile_dims.x;
    const auto giy0 = tile_idx.y * tile_dims.y;
    const auto giz0 = tile_idx.z * tile_dims.z;

    const auto ystride = tiles.tile_ystride();
    const auto zstride = tiles.tile_zstride();

    box_for( make_uint3(0,0,0), tile_dims, ystride, zstride,
        [&]( unsigned int const off, unsigned int const idx ) {
            const auto ix = idx % tile_dims.x;
            const auto iy = ( idx / tile_dims.x ) % tile_dims.y;
            const auto iz = idx / ( tile_dims.x * tile_dims.y );
            const size_t out_idx = ( giz0 + iz ) * static_cast<size_t>( out_stride.z ) +
                                   ( giy0 + iy ) * static_cast<size_t>( out_stride.y ) +
                                   ( gix0 + ix ) * static_cast<size_t>( out_stride.x );
            d_out[ out_idx ] = tdata[ off ];
        }
    );
}

/**
 * @brief Scatter values from a (strided) buffer into all local tiles,
 *        including guard cells
 *
 * @details Guard cells inside the local grid, or along the directions where
 *          the local grid is periodic (`periodic`), are also set (see
 *          ext_for()); the other guard cells are not changed.
 *
 * @note Launch with grid( local_ntiles.x, local_ntiles.y, local_ntiles.z )
 */
template< class T2, class T1 >
__global__
void scatter(
    tiled3d_view<T1> tiles,
    T2 const * const __restrict__ d_in, const uint3 in_stride, int3 const periodic
){
    const uint3 tile_idx = make_uint3( blockIdx.x, blockIdx.y, blockIdx.z );
    T1 * const __restrict__ tbuf = tiles.tile_buffer( tile_idx );

    ext_for( tiles, tile_idx, periodic,
        [&]( unsigned int const off, int const gx, int const gy, int const gz ) {
            const size_t in_idx = gz * static_cast<size_t>( in_stride.z ) +
                                  gy * static_cast<size_t>( in_stride.y ) +
                                  gx * static_cast<size_t>( in_stride.x );
            tbuf[ off ] = d_in[ in_idx ];
        }
    );
}

/**
 * @brief Scatter values from a (strided) buffer into all local tiles,
 *        including guard cells, multiplying them by a scale factor
 *
 * @details Guard cells inside the local grid, or along the directions where
 *          the local grid is periodic (`periodic`), are also set (see
 *          ext_for()); the other guard cells are not changed.
 *
 * @note Launch with grid( local_ntiles.x, local_ntiles.y, local_ntiles.z )
 */
template< class T3, class T2, class T1 >
__global__
void scatter(
    tiled3d_view<T1> tiles,
    T2 const * const __restrict__ d_in, const uint3 in_stride, int3 const periodic, T3 const scale
){
    const uint3 tile_idx = make_uint3( blockIdx.x, blockIdx.y, blockIdx.z );
    T1 * const __restrict__ tbuf = tiles.tile_buffer( tile_idx );

    ext_for( tiles, tile_idx, periodic,
        [&]( unsigned int const off, int const gx, int const gy, int const gz ) {
            const size_t in_idx = gz * static_cast<size_t>( in_stride.z ) +
                                  gy * static_cast<size_t>( in_stride.y ) +
                                  gx * static_cast<size_t>( in_stride.x );
            tbuf[ off ] = d_in[ in_idx ] * scale;
        }
    );
}

/**
 * @brief Copies values from neighboring tiles (on the same node) into the
 *        guard cells along `axis`
 *
 * @note Launch with grid( local_ntiles.x, local_ntiles.y, local_ntiles.z ).
 *       The full extent of the tile buffer (guard cells included) is copied
 *       along the other directions, unless `partial` is set (see
 *       layer_partial()).
 *
 * @tparam axis     Direction (0 - x, 1 - y, 2 - z)
 * @tparam partial  Copy only the interior rows of the later directions
 * @param tiles     Tiled grid
 * @param periodic  Local periodic boundaries along `axis`
 * @param open      Global non-periodic edges of the local node (only used
 *                  if `partial` is set, see layer_partial())
 */
template< int axis, bool partial, typename T >
__global__
void local_copy_to_gc( tiled3d_view<T> tiles, const int periodic, const unsigned int open )
{
    // Data is accessed component by component (coalesced access)
    using S = typename scalar_comp<T>::type;
    constexpr unsigned int nc = scalar_comp<T>::n;

    const uint3 tile_idx = make_uint3( blockIdx.x, blockIdx.y, blockIdx.z );
    S * __restrict__ local = reinterpret_cast< S * >( tiles.tile_buffer( tile_idx ) );

    const auto ystride  = tiles.tile_ystride();
    const auto zstride  = tiles.tile_zstride();
    const auto lower    = comp<axis>( tiles.gc ).lower;
    const auto upper    = comp<axis>( tiles.gc ).upper;
    const auto dims     = comp<axis>( tiles.tile_dims );
    const auto ext_dims = tiles.tile_ext_dims;

    // Distance (scalars) between a cell and the cell `dims` positions above along `axis`
    int const shift = nc * dims * ( axis == 0 ? 1 : ( axis == 1 ? ystride : zstride ) );

    {   // Copy from lower neighbour: its last `lower` cells -> our lower guard cells
        int const nt = neighbor_tile<axis>( tile_idx, -1, tiles.local_ntiles, periodic );
        if ( nt >= 0 && lower > 0 ) {
            uint3 neighbor_idx = tile_idx; comp<axis>( neighbor_idx ) = nt;
            S const * __restrict__ neighbor = reinterpret_cast< S const * >( tiles.tile_buffer( neighbor_idx ) );
            uint3 origin = layer_origin<axis>( 0 );
            uint3 size   = layer_size<axis>( ext_dims, lower );
            if constexpr ( partial ) layer_partial<axis>( origin, size, tiles.gc, tiles.tile_dims, tile_idx, tiles.local_ntiles, open );
            box_for_comp<nc>( origin, size, ystride, zstride,
                [&]( unsigned int const off, unsigned int ) {
                    local[ off ] = neighbor[ off + shift ];
                }
            );
        }
    }

    {   // Copy from upper neighbour: its first `upper` cells -> our upper guard cells
        int const nt = neighbor_tile<axis>( tile_idx, +1, tiles.local_ntiles, periodic );
        if ( nt >= 0 && upper > 0 ) {
            uint3 neighbor_idx = tile_idx; comp<axis>( neighbor_idx ) = nt;
            S const * __restrict__ neighbor = reinterpret_cast< S const * >( tiles.tile_buffer( neighbor_idx ) );
            uint3 origin = layer_origin<axis>( lower + dims );
            uint3 size   = layer_size<axis>( ext_dims, upper );
            if constexpr ( partial ) layer_partial<axis>( origin, size, tiles.gc, tiles.tile_dims, tile_idx, tiles.local_ntiles, open );
            box_for_comp<nc>( origin, size, ystride, zstride,
                [&]( unsigned int const off, unsigned int ) {
                    local[ off ] = neighbor[ off - shift ];
                }
            );
        }
    }
}

/**
 * @brief Adds values from the guard cells of neighboring tiles (on the same
 *        node) along `axis`
 *
 * @note Launch with grid( local_ntiles.x, local_ntiles.y, local_ntiles.z ).
 *       The full extent of the tile buffer (guard cells included) is added
 *       along the other directions, unless `partial` is set (see
 *       layer_partial()).
 *
 * @tparam axis     Direction (0 - x, 1 - y, 2 - z)
 * @tparam partial  Add only the interior rows of the earlier directions
 *                  (passes in z, y, x order)
 * @param tiles     Tiled grid
 * @param periodic  Local periodic boundaries along `axis`
 * @param open      Global non-periodic edges of the local node (only used
 *                  if `partial` is set, see layer_partial())
 */
template< int axis, bool partial, typename T >
__global__
void local_add_from_gc( tiled3d_view<T> tiles, const int periodic, const unsigned int open )
{
    // Data is accessed component by component (coalesced access)
    using S = typename scalar_comp<T>::type;
    constexpr unsigned int nc = scalar_comp<T>::n;

    const uint3 tile_idx = make_uint3( blockIdx.x, blockIdx.y, blockIdx.z );
    S * __restrict__ local = reinterpret_cast< S * >( tiles.tile_buffer( tile_idx ) );

    const auto ystride  = tiles.tile_ystride();
    const auto zstride  = tiles.tile_zstride();
    const auto lower    = comp<axis>( tiles.gc ).lower;
    const auto upper    = comp<axis>( tiles.gc ).upper;
    const auto dims     = comp<axis>( tiles.tile_dims );
    const auto ext_dims = tiles.tile_ext_dims;

    // Distance (scalars) between a cell and the cell `dims` positions above along `axis`
    int const shift = nc * dims * ( axis == 0 ? 1 : ( axis == 1 ? ystride : zstride ) );

    {   // Add from lower neighbour: its upper guard cells -> our first `upper` cells
        int const nt = neighbor_tile<axis>( tile_idx, -1, tiles.local_ntiles, periodic );
        if ( nt >= 0 && upper > 0 ) {
            uint3 neighbor_idx = tile_idx; comp<axis>( neighbor_idx ) = nt;
            S const * __restrict__ neighbor = reinterpret_cast< S const * >( tiles.tile_buffer( neighbor_idx ) );
            uint3 origin = layer_origin<axis>( lower );
            uint3 size   = layer_size<axis>( ext_dims, upper );
            if constexpr ( partial ) layer_partial<axis>( origin, size, tiles.gc, tiles.tile_dims, tile_idx, tiles.local_ntiles, open );
            box_for_comp<nc>( origin, size, ystride, zstride,
                [&]( unsigned int const off, unsigned int ) {
                    local[ off ] += neighbor[ off + shift ];
                }
            );
        }
    }

    // The two regions do not overlap if tile_dims >= lower + upper (checked
    // by tiled3d), sync anyway so that this kernel is safe on its own
    gpu::block::sync();

    {   // Add from upper neighbour: its lower guard cells -> our last `lower` cells
        int const nt = neighbor_tile<axis>( tile_idx, +1, tiles.local_ntiles, periodic );
        if ( nt >= 0 && lower > 0 ) {
            uint3 neighbor_idx = tile_idx; comp<axis>( neighbor_idx ) = nt;
            S const * __restrict__ neighbor = reinterpret_cast< S const * >( tiles.tile_buffer( neighbor_idx ) );
            uint3 origin = layer_origin<axis>( dims );
            uint3 size   = layer_size<axis>( ext_dims, lower );
            if constexpr ( partial ) layer_partial<axis>( origin, size, tiles.gc, tiles.tile_dims, tile_idx, tiles.local_ntiles, open );
            box_for_comp<nc>( origin, size, ystride, zstride,
                [&]( unsigned int const off, unsigned int ) {
                    local[ off ] += neighbor[ off - shift ];
                }
            );
        }
    }
}

/**
 * @brief Operation used when packing / unpacking guard cell messages
 *
 */
enum class msg_op { copy_send, copy_recv, add_send, add_recv };

/**
 * @brief Packs / unpacks guard cell messages for the tiles on the lower and
 *        upper edges of the local grid along `axis`
 *
 * @note Launch with grid( n_u, n_v, 2 ), where n_u and n_v are the local
 *       number of tiles along the other two directions (in x, y, z order).
 *       blockIdx.z selects the message: 0 - lower, 1 - upper. A null message
 *       pointer skips that message. Each tile uses a contiguous block of the
 *       message, ordered by its position on the edge (u varying fastest);
 *       within the block, cells are ordered with x varying fastest.
 *
 *       copy_send  - lower: first `upper` cells,    upper: last `lower` cells
 *       copy_recv  - lower: lower guard cells (set), upper: upper guard cells (set)
 *       add_send   - lower: lower guard cells,      upper: upper guard cells
 *       add_recv   - lower: first `upper` cells (add), upper: last `lower` cells (add)
 *
 * @tparam axis     Direction (0 - x, 1 - y, 2 - z)
 * @tparam op       Operation
 * @param lower     Lower message buffer (or nullptr)
 * @param upper     Upper message buffer (or nullptr)
 * @param tiles     Tiled grid
 */
template< int axis, msg_op op, typename T >
__global__
void msg_pack( T * const __restrict__ lower, T * const __restrict__ upper, tiled3d_view<T> tiles ) {

    const bool is_upper = ( blockIdx.z == 1 );
    T * const __restrict__ msg_base = is_upper ? upper : lower;
    if ( msg_base == nullptr ) return;

    const auto ystride  = tiles.tile_ystride();
    const auto zstride  = tiles.tile_zstride();
    const auto gcl      = comp<axis>( tiles.gc ).lower;
    const auto gcu      = comp<axis>( tiles.gc ).upper;
    const auto dims     = comp<axis>( tiles.tile_dims );
    const auto ext_dims = tiles.tile_ext_dims;

    // Tile index: (blockIdx.x, blockIdx.y) are the other two directions
    uint3 tile_idx;
    if constexpr ( axis == 0 ) tile_idx = make_uint3( 0, blockIdx.x, blockIdx.y );
    if constexpr ( axis == 1 ) tile_idx = make_uint3( blockIdx.x, 0, blockIdx.y );
    if constexpr ( axis == 2 ) tile_idx = make_uint3( blockIdx.x, blockIdx.y, 0 );
    comp<axis>( tile_idx ) = is_upper ? comp<axis>( tiles.local_ntiles ) - 1 : 0;

    // Data is accessed component by component (coalesced access); the
    // message layout is the same as packing whole values
    using S = typename scalar_comp<T>::type;
    constexpr unsigned int nc = scalar_comp<T>::n;

    S * __restrict__ local = reinterpret_cast< S * >( tiles.tile_buffer( tile_idx ) );

    // First layer and number of layers
    unsigned int layer = 0, nlayers = 0;
    switch( op ) {
    case msg_op::copy_send:
        layer = is_upper ? dims : gcl;          nlayers = is_upper ? gcl : gcu; break;
    case msg_op::copy_recv:
        layer = is_upper ? gcl + dims : 0;      nlayers = is_upper ? gcu : gcl; break;
    case msg_op::add_send:
        layer = is_upper ? gcl + dims : 0;      nlayers = is_upper ? gcu : gcl; break;
    case msg_op::add_recv:
        layer = is_upper ? dims : gcl;          nlayers = is_upper ? gcl : gcu; break;
    }

    const uint3 size = layer_size<axis>( ext_dims, nlayers );
    const size_t face_idx = blockIdx.y * gridDim.x + blockIdx.x;
    S * __restrict__ msg = reinterpret_cast< S * >( & msg_base[ face_idx * size.x * size.y * size.z ] );

    box_for_comp<nc>( layer_origin<axis>( layer ), size, ystride, zstride,
        [&]( unsigned int const off, unsigned int const idx ) {
            if constexpr ( op == msg_op::copy_send || op == msg_op::add_send ) msg[ idx ] = local[ off ];
            if constexpr ( op == msg_op::copy_recv ) local[ off ] = msg[ idx ];
            if constexpr ( op == msg_op::add_recv  ) local[ off ] += msg[ idx ];
        }
    );
}

/**
 * @brief CUDA kernel for shifting all tile values left along x
 * 
 * @note The whole tile buffer (guard cells included) is shifted, using the
 *       upper x guard cells as the source of the values entering the tile.
 *       The last `shift` x positions of the buffer are set to T{}. Uses
 *       tile_vol elements of dynamic shared memory. Launch with
 *       grid( local_ntiles.x, local_ntiles.y, local_ntiles.z ).
 * 
 * @param tiles     Tiled grid
 * @param shift     Number of cells to shift
 */
template< typename T >
__global__
void x_shift_left( tiled3d_view<T> tiles, const unsigned int shift )
{
    T * __restrict__ local = gpu::block::shared_mem<T>();

    const uint3 tile_idx = make_uint3( blockIdx.x, blockIdx.y, blockIdx.z );
    T * __restrict__ buffer = tiles.tile_buffer( tile_idx );
    const auto ext_dims = tiles.tile_ext_dims;

    box_for( make_uint3( 0, 0, 0 ), ext_dims, tiles.tile_ystride(), tiles.tile_zstride(),
        [&]( unsigned int const off, unsigned int const idx ) {
            const unsigned int i = idx % ext_dims.x;
            local[ off ] = ( i + shift < ext_dims.x ) ? buffer[ off + shift ] : T{};
        }
    );

    gpu::block::sync();

    gpu::block::memcpy( buffer, local, ext_dims.x * ext_dims.y * ext_dims.z );
}

/**
 * @brief CUDA kernel for a 3 point convolution [a,b,c] along `axis`
 * 
 * @note The tile is copied to shared memory (tile_vol elements of dynamic
 *       shared memory) and the result is written directly to global memory.
 *       Guard cells are not modified (except as noted below) and must be
 *       updated afterwards. Launch with
 *       grid( local_ntiles.x, local_ntiles.y, local_ntiles.z ).
 * 
 * @note With ext = 1 the result is also computed on the first upper guard
 *       cell along all directions (ix = nx, iy = ny, iz = nz). Requires 2
 *       upper guard cells along `axis` and 1 along the other directions.
 *       This is needed when a physical boundary node lies on the first upper
 *       guard cell (e.g. PEC / PMC walls on a staggered grid); on internal
 *       tile boundaries these values are overwritten by the subsequent guard
 *       cell update.
 * 
 * @tparam axis     Direction (0 - x, 1 - y, 2 - z)
 * @param ext       0 - interior only, 1 - include first upper guard cells
 */
template< int axis, typename T, typename S >
__global__
void kernel3( tiled3d_view<T> tiles, S const a, S const b, S const c, int const ext )
{
    T * __restrict__ A = gpu::block::shared_mem<T>();

    const uint3 tile_idx = make_uint3( blockIdx.x, blockIdx.y, blockIdx.z );
    T * __restrict__ buffer = tiles.tile_buffer( tile_idx );

    // Copy data from tile buffer
    gpu::block::memcpy( A, buffer, tiles.tile_vol );
    gpu::block::sync();

    const auto ystride = tiles.tile_ystride();
    const auto zstride = tiles.tile_zstride();
    const int stride = ( axis == 0 ) ? 1 : ( ( axis == 1 ) ? ystride : zstride );

    const uint3 origin = make_uint3( tiles.gc.x.lower, tiles.gc.y.lower, tiles.gc.z.lower );
    const uint3 size   = make_uint3( tiles.tile_dims.x + ext, tiles.tile_dims.y + ext, tiles.tile_dims.z + ext );

    // Apply kernel, written directly to the tile buffer
    box_for( origin, size, ystride, zstride,
        [&]( unsigned int const off, unsigned int ) {
            buffer[ off ] = A[ off - stride ] * a +
                            A[ off          ] * b +
                            A[ off + stride ] * c;
        }
    );
}

/**
 * @brief One pass of a separable 3 point convolution, see kernel3_sep()
 *
 * @note Computes dst = [a,b,c] ⊗ src along `axis`. The result is computed
 *       on the tile interior (plus the first upper guard cell if ext = 1)
 *       along all directions except those in `ext_mask`, where it is also
 *       computed on the first lower and on one additional upper guard cell,
 *       as needed by the following passes.
 */
template< int axis, unsigned int ext_mask, typename T, typename S >
__device__ inline void kernel3_pass( tiled3d_view<T> const & tiles,
    T const * __restrict__ src, T * __restrict__ dst,
    S const a, S const b, S const c, int const ext )
{
    const auto ystride = tiles.tile_ystride();
    const auto zstride = tiles.tile_zstride();
    const int stride = ( axis == 0 ) ? 1 : ( ( axis == 1 ) ? ystride : zstride );

    uint3 origin = make_uint3( tiles.gc.x.lower, tiles.gc.y.lower, tiles.gc.z.lower );
    uint3 size   = make_uint3( tiles.tile_dims.x + ext, tiles.tile_dims.y + ext, tiles.tile_dims.z + ext );
    if constexpr ( ext_mask & 1 ) { origin.x -= 1; size.x += 2; }
    if constexpr ( ext_mask & 2 ) { origin.y -= 1; size.y += 2; }
    if constexpr ( ext_mask & 4 ) { origin.z -= 1; size.z += 2; }

    box_for( origin, size, ystride, zstride,
        [&]( unsigned int const off, unsigned int ) {
            dst[ off ] = src[ off - stride ] * a +
                         src[ off          ] * b +
                         src[ off + stride ] * c;
        }
    );
}

/**
 * @brief CUDA kernel for a separable 3 point convolution [a,b,c] along all
 *        directions in `mask` (bit 0 - x, bit 1 - y, bit 2 - z)
 *
 * @note The passes are done in x, y, z order with a single kernel launch.
 *       Every pass except the last one is also computed on the guard cell
 *       layers immediately before / after the tile along the directions
 *       filtered afterwards, so that the following passes can be done
 *       locally. This reads the edge / corner guard cells, which must be up
 *       to date (as is the case after copy_to_gc()). The result is the same
 *       as applying the 1D passes in sequence with a guard cell update after
 *       each pass.
 *
 * @note Uses 2 * tile_vol elements of dynamic shared memory. Only the tile
 *       interior (plus the extension below, if requested) is written; guard
 *       cells must be updated afterwards. Launch with
 *       grid( local_ntiles.x, local_ntiles.y, local_ntiles.z ).
 *
 * @note With ext = 1 the result is also computed on the first upper guard
 *       cell along all directions (ix = nx, iy = ny, iz = nz). Requires 2
 *       upper guard cells along the filtered directions and 1 along the
 *       other directions. See kernel3().
 *
 * @tparam mask     Filtered directions, must have at least 2 bits set
 * @param ext       0 - interior only, 1 - include first upper guard cells
 */
template< unsigned int mask, typename T, typename S >
__global__
void kernel3_sep( tiled3d_view<T> tiles, S const a, S const b, S const c, int const ext )
{
    static_assert( mask == 3 || mask == 5 || mask == 6 || mask == 7, 
        "kernel3_sep requires at least 2 filtered directions" );

    T * __restrict__ shm = gpu::block::shared_mem<T>();
    T * __restrict__ A = & shm[ 0 ];
    T * __restrict__ B = & shm[ tiles.tile_vol ];

    const uint3 tile_idx = make_uint3( blockIdx.x, blockIdx.y, blockIdx.z );
    T * __restrict__ buffer = tiles.tile_buffer( tile_idx );

    // Copy data from tile buffer
    gpu::block::memcpy( A, buffer, tiles.tile_vol );
    gpu::block::sync();

    if constexpr ( mask == 7 ) {
        // x pass: A -> B, extended along y and z
        kernel3_pass< 0, 6 >( tiles, A, B, a, b, c, ext );
        gpu::block::sync();
        // y pass: B -> A, extended along z
        kernel3_pass< 1, 4 >( tiles, B, A, a, b, c, ext );
        gpu::block::sync();
        // z pass: A -> tile buffer
        kernel3_pass< 2, 0 >( tiles, A, buffer, a, b, c, ext );
    } else {
        // 2 directions
        constexpr int first  = ( mask & 1 ) ? 0 : 1;
        constexpr int second = ( mask & 4 ) ? 2 : 1;
        kernel3_pass< first, ( 1u << second ) >( tiles, A, B, a, b, c, ext );
        gpu::block::sync();
        kernel3_pass< second, 0 >( tiles, B, buffer, a, b, c, ext );
    }
}

} // namespace tiled3d
} // namespace kernel

/**
 * @brief Tiled 3D grid class with MPI support
 *
 */
template <class T>
class tiled3d {
    protected:

    // Tags are paired so that a message sent with dest::lower is received with
    // source::upper (both have the same value). This ensures MPI tag matching
    // between sender and receiver without extra bookkeeping.

    /// @brief tags for outgoing messages
    struct source { enum tag { lower = 0, upper = 1 }; };
    /// @brief tags for incoming messages
    struct dest   { enum tag { upper = 0, lower = 1 }; };

    /// @brief Parallel partition
    const mpi::cart3d & part;

    /// @brief Local number of tiles
    uint3 local_ntiles;

    /// @brief Start position of local tiles in global tile grid
    uint3 local_tile_start;

    /// @brief Consider local boundaries periodic
    int3 local_periodic;

    /// @brief Local grid dimensions (all local tiles)
    uint3 local_dims;

    /// @brief Buffers for sending messages
    bounds< mpi::message<T>* > msg_send;

    /// @brief Buffers for receiving messages
    bounds< mpi::message<T>* > msg_recv;

    /// @brief Data buffer
    T * d_buffer;

    /**
     * @brief Message size (number of elements) for exchanging `nlayers`
     *        layers normal to `axis`, for all edge tiles
     */
    std::size_t msg_size( int const axis, unsigned int const nlayers ) const {
        std::size_t const nx = local_ntiles.x * static_cast<std::size_t>( tile_ext_dims.x );
        std::size_t const ny = local_ntiles.y * static_cast<std::size_t>( tile_ext_dims.y );
        std::size_t const nz = local_ntiles.z * static_cast<std::size_t>( tile_ext_dims.z );
        switch( axis ) {
            case 0: return ny * nz * nlayers;
            case 1: return nx * nz * nlayers;
            default: return nx * ny * nlayers;
        }
    }

    /**
     * @brief Set the local node information. This information will (may) be
     * different for each parallel node
     *
     * @note Global periodic information is taken from the parallel partition
     *
     */
    void initialize( ) {

        // Get local number of tiles and position
        part.grid_local( global_ntiles, local_ntiles, local_tile_start );

        // Get local grid size
        local_dims = local_ntiles * tile_dims;

        // Get local periodic flag
        local_periodic.x = part.periodic.x && (part.dims.x == 1);
        local_periodic.y = part.periodic.y && (part.dims.y == 1);
        local_periodic.z = part.periodic.z && (part.dims.z == 1);

        // Allocate main data buffer
        d_buffer = gpu::device::malloc<T>( buffer_size() );

        // Get maximum message size
        std::size_t max_msg_size = std::max( {
            msg_size( 0, std::max( gc.x.lower, gc.x.upper ) ),
            msg_size( 1, std::max( gc.y.lower, gc.y.upper ) ),
            msg_size( 2, std::max( gc.z.lower, gc.z.upper ) ) } );

        if ( max_msg_size > INT_MAX ) {
            util::fatal( "Guard cell message size (" + std::to_string( max_msg_size ) +
                         ") is too large for MPI" );
        }

        // Allocate message buffers
        int const max_count = std::max( static_cast<int>( max_msg_size ), 1 );
        msg_recv.lower = new mpi::message<T>( max_count, part.get_comm() );
        msg_recv.upper = new mpi::message<T>( max_count, part.get_comm() );
        msg_send.lower = new mpi::message<T>( max_count, part.get_comm() );
        msg_send.upper = new mpi::message<T>( max_count, part.get_comm() );
    }

    private:

    /**
     * @brief Validate grid / parallel parameters. The execution will stop if
     * errors are found.
     *
     */
    void validate_parameters() {
        // Grid parameters
        if ( global_ntiles.x == 0 || global_ntiles.y == 0 || global_ntiles.z == 0 ) {
            util::fatal( "Invalid number of tiles: " + to_string(global_ntiles) );
        }

        if ( tile_dims.x == 0 || tile_dims.y == 0 || tile_dims.z == 0 ) {
            util::fatal( "Invalid tile dimensions: " + to_string(tile_dims) );
        }

        // The total number of guard cells (lower + upper) must not exceed the
        // tile size, so that the regions of a tile that receive values from
        // the lower and upper neighbors (add_from_gc()) do not overlap
        if ( gc.x.lower + gc.x.upper > tile_dims.x )
            util::fatal( "Number of x guard cells (lower + upper) exceeds tile size along x" );

        if ( gc.y.lower + gc.y.upper > tile_dims.y )
            util::fatal( "Number of y guard cells (lower + upper) exceeds tile size along y" );

        if ( gc.z.lower + gc.z.upper > tile_dims.z )
            util::fatal( "Number of z guard cells (lower + upper) exceeds tile size along z" );

        // Parallel partition
        char const axis[] = { 'x', 'y', 'z' };
        unsigned int const pdims[]  = { part.dims.x, part.dims.y, part.dims.z };
        unsigned int const ntiles[] = { global_ntiles.x, global_ntiles.y, global_ntiles.z };
        for( int i = 0; i < 3; i++ ) {
            if ( pdims[i] > ntiles[i] ) {
                util::fatal ( std::string( "Number of parallel nodes along " ) + axis[i] + " (" +
                            std::to_string( pdims[i] ) +
                            ") is larger than number of tiles along " + axis[i] + " (" +
                            std::to_string( ntiles[i] ) + ')');
            }
        }
    }

    /**
     * @brief Copies edge values to neighboring guard cells along `axis`,
     *        including cells on other parallel nodes
     *
     * @note With `partial` set, the local copies (between tiles on this node)
     *       only cover the interior rows of the directions processed later
     *       (see kernel::tiled3d::layer_partial()); use only as part of a
     *       full x, y, z update. Messages always cover the full extent.
     *
     * @tparam axis     Direction (0 - x, 1 - y, 2 - z)
     * @tparam partial  Local copies of the interior rows only
     *
     * @warning Collective operation, must be called by all parallel nodes.
     */
    template< int axis, bool partial = false >
    void copy_to_gc_dir() {

        // Get neighbors
        int const sx = ( axis == 0 ), sy = ( axis == 1 ), sz = ( axis == 2 );
        int lnode = part.get_neighbor( -sx, -sy, -sz );
        int unode = part.get_neighbor( +sx, +sy, +sz );

        // Disable messages if only 1 node along this direction
        unsigned int const pdims = comp<axis>( part.dims );
        if ( pdims == 1 ) lnode = unode = -1;

        unsigned int const gcl = comp<axis>( gc ).lower;
        unsigned int const gcu = comp<axis>( gc ).upper;

        // Active messages
        const bool send_lower = lnode >= 0 && gcu > 0;
        const bool send_upper = unode >= 0 && gcl > 0;
        const bool recv_lower = lnode >= 0 && gcl > 0;
        const bool recv_upper = unode >= 0 && gcu > 0;

        // Grid for message kernels: tiles on the edge, lower / upper
        dim3 const msg_grid = ( axis == 0 ) ? dim3( local_ntiles.y, local_ntiles.z, 2 ) :
                              ( axis == 1 ) ? dim3( local_ntiles.x, local_ntiles.z, 2 ) :
                                              dim3( local_ntiles.x, local_ntiles.y, 2 );
        dim3 const block( 64 );

        // Post message receives
        if ( recv_lower ) msg_recv.lower->irecv( lnode, source::lower );
        if ( recv_upper ) msg_recv.upper->irecv( unode, source::upper );

        // Pack send messages
        if ( send_lower || send_upper ) {
            T * lower = ( send_lower ) ? msg_send.lower -> buffer : nullptr;
            T * upper = ( send_upper ) ? msg_send.upper -> buffer : nullptr;

            kernel::tiled3d::msg_pack< axis, kernel::tiled3d::msg_op::copy_send >
                <<< msg_grid, block >>> ( lower, upper, view() );
            gpu::device::sync();
        }

        // Send messages
        if ( send_lower ) msg_send.lower->isend( static_cast<int>( msg_size( axis, gcu ) ), lnode, dest::lower );
        if ( send_upper ) msg_send.upper->isend( static_cast<int>( msg_size( axis, gcl ) ), unode, dest::upper );

        // Process local tiles
        {
            dim3 const grid( local_ntiles.x, local_ntiles.y, local_ntiles.z );
            int const periodic = comp<axis>( local_periodic );
            kernel::tiled3d::local_copy_to_gc< axis, partial > <<< grid, block >>> ( view(), periodic, open_edges() );
        }

        // Wait for receive messages
        if ( recv_lower ) msg_recv.lower-> wait();
        if ( recv_upper ) msg_recv.upper-> wait();

        // Unpack receive messages
        if ( recv_lower || recv_upper ) {
            T * lower = ( recv_lower ) ? msg_recv.lower -> buffer : nullptr;
            T * upper = ( recv_upper ) ? msg_recv.upper -> buffer : nullptr;

            kernel::tiled3d::msg_pack< axis, kernel::tiled3d::msg_op::copy_recv >
                <<< msg_grid, block >>> ( lower, upper, view() );
            gpu::device::sync();
        }

        // Wait for send messages to complete
        if ( send_lower ) msg_send.lower->wait( );
        if ( send_upper ) msg_send.upper->wait( );
    }

    /**
     * @brief Global non-periodic edges of the local node along y and z (no
     *        neighbor node)
     *
     * @return unsigned int     bit 0 / 1 - y lower / upper, bit 2 / 3 - z
     *                          lower / upper
     */
    unsigned int open_edges() const {
        unsigned int open = 0;
        if ( part.get_neighbor( 0, -1, 0 ) < 0 ) open |= 1;
        if ( part.get_neighbor( 0, +1, 0 ) < 0 ) open |= 2;
        if ( part.get_neighbor( 0, 0, -1 ) < 0 ) open |= 4;
        if ( part.get_neighbor( 0, 0, +1 ) < 0 ) open |= 8;
        return open;
    }

    /**
     * @brief Adds values from neighboring guard cells to local data along
     *        `axis`, including values from other parallel nodes
     *
     * @note With `partial` set, the local additions (between tiles on this
     *       node) only cover the interior rows of the directions processed
     *       earlier, assuming the z, y, x order (see
     *       kernel::tiled3d::layer_partial()); use only as part of a full
     *       z, y, x update. Messages always cover the full extent.
     *
     * @tparam axis     Direction (0 - x, 1 - y, 2 - z)
     * @tparam partial  Local additions of the interior rows only
     *
     * @warning Collective operation, must be called by all parallel nodes.
     */
    template< int axis, bool partial = false >
    void add_from_gc_dir() {

        // Get neighbors
        int const sx = ( axis == 0 ), sy = ( axis == 1 ), sz = ( axis == 2 );
        int lnode = part.get_neighbor( -sx, -sy, -sz );
        int unode = part.get_neighbor( +sx, +sy, +sz );

        // Disable messages if only 1 node along this direction
        unsigned int const pdims = comp<axis>( part.dims );
        if ( pdims == 1 ) lnode = unode = -1;

        unsigned int const gcl = comp<axis>( gc ).lower;
        unsigned int const gcu = comp<axis>( gc ).upper;

        // Active messages
        const bool send_lower = lnode >= 0 && gcl > 0;
        const bool send_upper = unode >= 0 && gcu > 0;
        const bool recv_lower = lnode >= 0 && gcu > 0;
        const bool recv_upper = unode >= 0 && gcl > 0;

        // Grid for message kernels: tiles on the edge, lower / upper
        dim3 const msg_grid = ( axis == 0 ) ? dim3( local_ntiles.y, local_ntiles.z, 2 ) :
                              ( axis == 1 ) ? dim3( local_ntiles.x, local_ntiles.z, 2 ) :
                                              dim3( local_ntiles.x, local_ntiles.y, 2 );
        dim3 const block( 64 );

        // Post message receives
        if ( recv_lower ) msg_recv.lower->irecv( lnode, source::lower );
        if ( recv_upper ) msg_recv.upper->irecv( unode, source::upper );

        // Pack send messages
        if ( send_lower || send_upper ) {
            T * lower = ( send_lower ) ? msg_send.lower -> buffer : nullptr;
            T * upper = ( send_upper ) ? msg_send.upper -> buffer : nullptr;

            kernel::tiled3d::msg_pack< axis, kernel::tiled3d::msg_op::add_send >
                <<< msg_grid, block >>> ( lower, upper, view() );
            gpu::device::sync();
        }

        // Send messages
        if ( send_lower ) msg_send.lower->isend( static_cast<int>( msg_size( axis, gcl ) ), lnode, dest::lower );
        if ( send_upper ) msg_send.upper->isend( static_cast<int>( msg_size( axis, gcu ) ), unode, dest::upper );

        // Process local tiles
        {
            dim3 const grid( local_ntiles.x, local_ntiles.y, local_ntiles.z );
            int const periodic = comp<axis>( local_periodic );
            kernel::tiled3d::local_add_from_gc< axis, partial > <<< grid, block >>> ( view(), periodic, open_edges() );
        }

        // Wait for receive messages
        if ( recv_lower ) msg_recv.lower-> wait();
        if ( recv_upper ) msg_recv.upper-> wait();

        // Unpack receive messages
        if ( recv_lower || recv_upper ) {
            T * lower = ( recv_lower ) ? msg_recv.lower -> buffer : nullptr;
            T * upper = ( recv_upper ) ? msg_recv.upper -> buffer : nullptr;

            kernel::tiled3d::msg_pack< axis, kernel::tiled3d::msg_op::add_recv >
                <<< msg_grid, block >>> ( lower, upper, view() );
            gpu::device::sync();
        }

        // Wait for send messages to complete
        if ( send_lower ) msg_send.lower->wait( );
        if ( send_upper ) msg_send.upper->wait( );
    }

    protected:

    /**
     * @brief Copies edge values to neighboring guard cells along the
     *        directions split across parallel nodes only
     *
     * @note Used after setting all values inside the local grid, including
     *       the guard cells inside the local grid or along local periodic
     *       directions (e.g. kernel::tiled3d::scatter). Each pass covers the
     *       full extent of the tile buffer along the other directions
     *       (including guard cells set by the previous passes), so edge and
     *       corner guard cells are also set.
     *
     * @warning Collective operation, must be called by all parallel nodes.
     */
    void copy_to_gc_split() {
        if ( part.dims.x > 1 ) copy_to_gc_dir<0>();
        if ( part.dims.y > 1 ) copy_to_gc_dir<1>();
        if ( part.dims.z > 1 ) copy_to_gc_dir<2>();
    }

    public:

    /// @brief Global number of tiles
    const uint3 global_ntiles;

    /// @brief Tile grid dimensions
    const uint3 tile_dims;

    /// @brief Tile guard cells
    const bounds_3d<unsigned int> gc;

    /// @brief Tile grid dimensions including guard cells
    const uint3 tile_ext_dims;

    /// @brief Offset, in cells, from the start of a tile's data buffer to its local (0,0,0) point
    const unsigned int inner_offset;

    /// @brief Tile volume (may be larger than the product of tile_ext_dims for alignment)
    const std::size_t tile_vol;

    /// @brief Object name
    std::string name;

    /**
     * @brief Construct a new grid object
     *
     * @param global_ntiles     Global number of tiles
     * @param tile_dims         Individual tile size
     * @param gc                Number of guard cells
     * @param part              Parallel partition
     */
    tiled3d( uint3 const global_ntiles, uint3 const tile_dims, bounds_3d<unsigned int> const gc, const mpi::cart3d & part ):
        part( part ),
        d_buffer( nullptr ),
        global_ntiles( global_ntiles ),
        tile_dims( tile_dims ),
        gc(gc),
        tile_ext_dims( make_uint3( gc.x.lower + tile_dims.x + gc.x.upper,
                                   gc.y.lower + tile_dims.y + gc.y.upper,
                                   gc.z.lower + tile_dims.z + gc.z.upper )),
        inner_offset( ( gc.z.lower * tile_ext_dims.y + gc.y.lower ) * tile_ext_dims.x + gc.x.lower ),
        tile_vol( roundup<4>( tile_ext_dims.x * tile_ext_dims.y * tile_ext_dims.z ) ),
        name( "tiled3d grid" )
    {
        // Validate parameters
        validate_parameters();

        // Set local information (ntiles, tile_start and local_periodic)
        initialize();
    };

    /**
     * @brief Construct a new tile grid object
     *
     * @note: The number of guard cells is set to 0
     *
     * @param global_ntiles     Global number of tiles
     * @param tile_dims         Individual tile size
     * @param part              Parallel partition
     */
    tiled3d( uint3 const global_ntiles, uint3 const tile_dims, const mpi::cart3d & part ):
        tiled3d( global_ntiles, tile_dims, bounds_3d<unsigned int>( 0 ), part ) {};

    /**
    * @brief Move constructor
    *
    * @note Steals the data buffer and message buffers from `other`, leaving
    *       it in a valid but empty state (safe to destruct).
    *
    * @param other     tiled grid to move from
    */
    tiled3d( tiled3d && other ) noexcept :
        part( other.part ),
        local_ntiles( other.local_ntiles ),
        local_tile_start( other.local_tile_start ),
        local_periodic( other.local_periodic ),
        local_dims( other.local_dims ),
        msg_send( other.msg_send ),
        msg_recv( other.msg_recv ),
        d_buffer( other.d_buffer ),
        global_ntiles( other.global_ntiles ),
        tile_dims( other.tile_dims ),
        gc( other.gc ),
        tile_ext_dims( other.tile_ext_dims ),
        inner_offset( other.inner_offset ),
        tile_vol( other.tile_vol ),
        name( std::move( other.name ) )
    {
        // Null out other's owned resources so its destructor is a no-op
        other.d_buffer = nullptr;

        other.msg_send.lower = nullptr;
        other.msg_send.upper = nullptr;
        other.msg_recv.lower = nullptr;
        other.msg_recv.upper = nullptr;
    }

    /**
     * @brief tiled grid destructor
     *
     */
    ~tiled3d(){
        delete msg_recv.lower;
        delete msg_recv.upper;
        delete msg_send.lower;
        delete msg_send.upper;

        if ( d_buffer != nullptr ) gpu::device::free( d_buffer );
    };

    /**
     * @brief Delete default copy constructor
     *
     */
    tiled3d(const tiled3d&) = delete;

    /**
     * @brief Delete default copy assignment
     *
     */
    tiled3d& operator=(const tiled3d&) = delete;

    /**
     * @brief Returns a view of the tiled grid
     *
     * @return tiled3d_view<T>
     */
    tiled3d_view<T> view() noexcept {
        return {
            local_ntiles,
            d_buffer,
            tile_dims,
            tile_ext_dims,
            inner_offset,
            gc,
            tile_vol,
            local_tile_start };
    }

    /**
     * @brief Returns a read-only view of the tiled grid
     *
     * @note const qualified so that a const tiled grid can still hand a view
     *       to a read-only kernel. view() stays non-const: handing out a
     *       mutable view is a mutating operation on the grid.
     *
     * @return tiled3d_view<const T>
     */
    tiled3d_view<const T> cview() const noexcept {
        return {
            local_ntiles,
            d_buffer,
            tile_dims,
            tile_ext_dims,
            inner_offset,
            gc,
            tile_vol,
            local_tile_start };
    }

    /**
     * @brief Get a pointer to the data buffer
     *
     * @return T*
     */
    T * buffer() const noexcept { return d_buffer; }

    /**
     * @brief Get a pointer to the start of a specific tile's data buffer
     *
     * @note This points at the first guard cell of the tile (if any), not at
     *       the tile's local (0,0,0) point. Use tile_data() for a pointer to
     *       the local (0,0,0) point instead.
     *
     * @param tid   Tile index (flat)
     * @return T*
     */
    T * tile_buffer( const unsigned int tid ) const noexcept {
        return & d_buffer[ tid * tile_vol ];
    }

    /**
     * @brief Get a pointer to the start of a specific tile's data buffer
     *
     * @param tid   Tile index (x,y,z)
     * @return T*
     */
    T * tile_buffer( const uint3 tid ) const noexcept {
        return & d_buffer[ ( ( tid.z * local_ntiles.y + tid.y ) * local_ntiles.x + tid.x ) * tile_vol ];
    }

    /**
     * @brief Get a pointer to a specific tile's local (0,0,0) point
     *
     * @note This skips past the tile's guard cells (if any). Use
     *       tile_buffer() for a pointer to the start of the tile's data
     *       buffer instead.
     *
     * @param tid   Tile index (flat)
     * @return T*
     */
    T * tile_data( const unsigned int tid ) const noexcept {
        return & d_buffer[ tid * tile_vol + inner_offset ];
    }

    /**
     * @brief Get a pointer to a specific tile's local (0,0,0) point
     *
     * @param tid   Tile index (x,y,z)
     * @return T*
     */
    T * tile_data( const uint3 tid ) const noexcept {
        return & d_buffer[ ( ( tid.z * local_ntiles.y + tid.y ) * local_ntiles.x + tid.x ) * tile_vol + inner_offset ];
    }

    /**
     * @brief Get the local number of tiles
     *
     * @return uint3
     */
    uint3 get_local_ntiles() const noexcept { return local_ntiles; };

    /**
     * @brief Get the position of the local tiles in the global tile grid
     *
     * @return uint3
     */
    uint3 get_local_tile_start() const noexcept { return local_tile_start; };

    /**
     * @brief Get the global grid size
     *
     * @return uint3
     */
    uint3 get_global_dims() const noexcept { return global_ntiles * tile_dims; }

    /**
     * @brief Get the local grid size
     *
     * @return uint3
     */
    uint3 get_local_dims() const noexcept { return local_dims; }

    /**
     * @brief Get the parallel partition
     *
     * @return const mpi::cart3d&
     */
    const mpi::cart3d & get_part() const noexcept { return  part; }

    /**
     * @brief Stream extraction
     *
     * @param os
     * @param obj
     * @return std::ostream&
     */
    friend std::ostream& operator<<(std::ostream& os, const tiled3d & obj) {
        return os
            << obj.name << "{ "
            << obj.local_ntiles << " local tiles, "
            << obj.local_tile_start << " local start, "
            << obj.global_ntiles << " global tiles, "
            << obj.tile_dims << " points/tile }";
    }

    /**
     * @brief Buffer size
     *
     * @return total size of data buffers (in elements)
     */
    std::size_t buffer_size() const noexcept {
        return tile_vol * static_cast<std::size_t>( local_ntiles.x ) * local_ntiles.y * local_ntiles.z;
    };

    /**
     * @brief zero device data on a grid grid
     *
     */
    void zero() {
        gpu::device::zero( d_buffer, buffer_size() );
    };

    /**
     * @brief Sets data to a constant value
     *
     * @param val       Value
     */
    void set( T const & val ){
        gpu::device::set( d_buffer, buffer_size(), val );
    };

    /**
     * @brief Adds another grid object on top of local object
     *
     * @param rhs         Other object to add
     */
    void add( const tiled3d &rhs ) {
        // Check that the objects are compatible
        assert(( local_ntiles == rhs.get_local_ntiles() && tile_vol == rhs.tile_vol ));

        size_t const size = buffer_size( );
        int const block = 512;
        unsigned int const grid = (size -1) / block + 1;

        kernel::tiled3d::add <<< grid, block >>> ( d_buffer, rhs.d_buffer, size );
    };

    /**
     * @brief Operator +=
     *
     * @param rhs           Other grid to add
     * @return tiled3d<T>&
     */
    tiled3d & operator+=(const tiled3d & rhs) {
        add( rhs );
        return *this;
    }

    /**
     * @brief Gather tiled grid values
     *
     * @note
     * The default behavior is to output data into a contiguous array of
     * dimensions local_dims.z * local_dims.y * local_dims.x (x varying
     * fastest). The stride parameter can be used to specify different
     * memory layouts.
     *
     * @tparam T2               Output buffer datatype, must support T2 = T assignment
     * @param out               Output buffer
     * @param stride            (optional) Output buffer stride, defaults to a
     *                          contiguous memory layout
     * @return std::size_t      Total number of cells
     */
    template< typename T2 >
    std::size_t gather( T2 * const __restrict__ d_out, uint3 stride = {0,0,0} ) const {

        // Default to contiguous memory layout
        if ( stride.x == 0 ) {
            stride = make_uint3( 1, local_dims.x, local_dims.x * local_dims.y );
        }

        // Check that strides are valid
        assert(( stride.y > 0 && stride.z > 0 ));

        dim3 block( 64 );
        dim3 grid( local_ntiles.x, local_ntiles.y, local_ntiles.z );

        kernel::tiled3d::gather <<< grid, block >>> ( d_out, stride, cview() );

        return static_cast<std::size_t>( local_dims.x ) * local_dims.y * local_dims.z;
    }

    /**
     * @brief Scatter data into the tile grid and updates guard cell values
     *
     * @note
     * The default behavior is consider that the input data is a contiguous
     * array of dimensions local_dims.z * local_dims.y * local_dims.x. The
     * stride parameter can be used to specify different memory layouts.
     *
     * @note Guard cells inside the local grid, or along directions where the
     *       local grid is periodic, are set directly from the input buffer;
     *       the remaining ones are set with copy_to_gc_dir() along the
     *       directions split across parallel nodes. The result is the same as
     *       setting the local values and calling copy_to_gc().
     *
     * @warning Collective operation (updates guard cells), must be called by
     *          all parallel nodes.
     *
     * @tparam T2               Input buffer datatype
     * @param d_in              Input buffer
     * @param in_stride         (optional) Input buffer stride, defaults to a
     *                          contiguous memory layout
     * @return std::size_t      Total number of cells
     */
    template< typename T2 >
    std::size_t scatter( T2 const * const __restrict__ d_in, uint3 stride = {0,0,0} ) {

        // Default to contiguous memory layout
        if ( stride.x == 0 ) {
            stride = make_uint3( 1, local_dims.x, local_dims.x * local_dims.y );
        }

        // Check that strides are valid
        assert(( stride.y > 0 && stride.z > 0 ));

        dim3 block( 64 );
        dim3 grid( local_ntiles.x, local_ntiles.y, local_ntiles.z );

        kernel::tiled3d::scatter <<< grid, block >>> ( view(), d_in, stride, local_periodic );

        // Update guard cells along directions split across parallel nodes
        copy_to_gc_split();

        return static_cast<std::size_t>( local_dims.x ) * local_dims.y * local_dims.z;
    }

    /**
     * @brief Scatter data into the tile grid and updates guard cell values
     *
     * @note
     * The default behavior is consider that the input data is a contiguous
     * array of dimensions local_dims.z * local_dims.y * local_dims.x. The
     * stride parameter can be used to specify different memory layouts.
     *
     * The operation T2 = T3 * T must be supported.
     *
     * @note Guard cells are set as in scatter( d_in, stride ).
     *
     * @warning Collective operation (updates guard cells), must be called by
     *          all parallel nodes.
     *
     * @tparam T2               Input buffer datatype
     * @tparam T3               Scale factor datatype
     * @param d_in              Input buffer
     * @param scale             Scale factor
     * @param in_stride         (optional) Input buffer stride, defaults to a
     *                          contiguous memory layout
     * @return std::size_t      Total number of cells
     */
    template< typename T2, typename T3 >
    std::size_t scatter( T2 const * const __restrict__ d_in, T3 const scale,
        uint3 stride = {0,0,0} ) {

        // Default to contiguous memory layout
        if ( stride.x == 0 ) {
            stride = make_uint3( 1, local_dims.x, local_dims.x * local_dims.y );
        }

        // Check that strides are valid
        assert(( stride.y > 0 && stride.z > 0 ));

        dim3 block( 64 );
        dim3 grid( local_ntiles.x, local_ntiles.y, local_ntiles.z );

        kernel::tiled3d::scatter <<< grid, block >>> ( view(), d_in, stride, local_periodic, scale );

        // Update guard cells along directions split across parallel nodes
        copy_to_gc_split();

        return static_cast<std::size_t>( local_dims.x ) * local_dims.y * local_dims.z;
    }

    /**
     * @brief Copies x values to neighboring guard cells, including cells on
     *        other parallel nodes
     *
     * @warning Collective operation, must be called by all parallel nodes.
     */
    void copy_to_gc_x() { copy_to_gc_dir<0>(); }

    /**
     * @brief Copies y values to neighboring guard cells, including cells on
     *        other parallel nodes
     *
     * @warning Collective operation, must be called by all parallel nodes.
     */
    void copy_to_gc_y() { copy_to_gc_dir<1>(); }

    /**
     * @brief Copies z values to neighboring guard cells, including cells on
     *        other parallel nodes
     *
     * @warning Collective operation, must be called by all parallel nodes.
     */
    void copy_to_gc_z() { copy_to_gc_dir<2>(); }

    /**
     * @brief Copies edge values to neighboring guard cells, including other
     *        parallel nodes
     *
     * @note Directions are processed in order (x, then y, then z), each pass
     *       including the guard cells of the previous ones, so that edge and
     *       corner guard cells are also set. Since the later passes overwrite
     *       the guard cells along their direction, the local copies of the x
     *       pass only cover the interior y / z rows, and those of the y pass
     *       the interior z rows (except on the global non-periodic edges, see
     *       kernel::tiled3d::layer_partial()).
     *
     * @warning Collective operation, must be called by all parallel nodes.
     */
    void copy_to_gc()  {
        copy_to_gc_dir< 0, true >();
        copy_to_gc_dir< 1, true >();
        copy_to_gc_dir< 2 >();
    };

    /**
     * @brief Adds values from neighboring guard cells to local data, including
     *        values from other parallel nodes
     *
     * @note Directions are processed in order (z, then y, then x), each pass
     *       including the guard cells of the later ones, so that values in
     *       edge and corner guard cells reach the diagonal neighbors. Since
     *       the values in the guard cells of the earlier directions have
     *       already been added, the local additions of the y pass only cover
     *       the interior z rows, and those of the x pass the interior y / z
     *       rows (except on the global non-periodic edges, see
     *       kernel::tiled3d::layer_partial()). The x pass, where each row is
     *       only a few values long, is the most expensive one, hence the
     *       reverse order. A partial reduction along a single direction would
     *       leave the corner values unaccounted for, which is why no single
     *       direction version is public.
     *
     * @note The values left in the guard cells may differ from an x, y, z
     *       order update. The guard cells beyond the global non-periodic
     *       edges (used by the current boundary conditions) still receive
     *       all the contributions destined for them.
     *
     * @warning Collective operation, must be called by all parallel nodes.
     */
    void add_from_gc() {
        add_from_gc_dir< 2 >();
        add_from_gc_dir< 1, true >();
        add_from_gc_dir< 0, true >();
    }

    /**
     * @brief Left shifts data along x for a specified amount
     * 
     * @note Guard cells must be up to date on entry (the values entering
     *       each tile come from its upper x guard cells). On exit the x guard
     *       cells are updated; the values entering the upper x edge of the
     *       global grid (non periodic) are set to T{}.
     * 
     * @note Guard cells outside a non-periodic edge of the global grid are
     *       shifted with the rest of the tile but not updated afterwards, so
     *       their values are not meaningful (as in grid::tiled2d); they must
     *       be set by the boundary conditions.
     * 
     * @warning This operation is only allowed if the number of upper x guard
     *          cells is greater or equal to the requested shift. Collective
     *          operation, must be called by all parallel nodes.
     * 
     * @param shift     Number of cells to shift
     */
    void x_shift_left( unsigned int const shift ) {

        if ( shift > 0 && shift <= gc.x.upper ) {

            size_t const shm_size = tile_vol * sizeof(T);
            if ( shm_size > gpu::block::shared_mem_size() ) {
                util::fatal( "grid::tiled3d::x_shift_left(), tile size too large, insufficient shared memory" );
            }

            dim3 grid( local_ntiles.x, local_ntiles.y, local_ntiles.z );

            // Shift data using guard cell values
            gpu::block::set_shmem_size( kernel::tiled3d::x_shift_left<T>, shm_size );
            kernel::tiled3d::x_shift_left <<< grid, 1024, shm_size >>> ( view(), shift );

            // Copy x guard cells
            copy_to_gc_x();
        } else {
            util::fatal( "x_shift_left(), invalid shift value, must be 0 < shift <= gc.x.upper" );
        }
    }

    private:

    /**
     * @brief Convolution with a 3 point kernel [a,b,c] along `axis`
     * 
     * @note See kernel3_x(), kernel3_y() and kernel3_z()
     */
    template < int axis, typename S >
    void kernel3_dir( S const a, S const b, S const c, bool const upper_ext, bool const update_gc ) {

        char const name = "xyz"[ axis ];
        unsigned int const gcl = comp<axis>( gc ).lower;
        unsigned int const gcu = comp<axis>( gc ).upper;

        if ( gcl == 0 || gcu == 0 ) {
            util::fatal( std::string( "kernel3_" ) + name + "() requires at least 1 guard cell at both "
                         "the lower and upper " + name + " boundaries." );
        }

        if ( upper_ext ) {
            bool ok = ( gcu >= 2 ) && gc.x.upper >= 1 && gc.y.upper >= 1 && gc.z.upper >= 1;
            if ( ! ok ) {
                util::fatal( std::string( "kernel3_" ) + name + "() with upper_ext requires at least 2 upper " +
                             name + " guard cells and 1 upper guard cell along the other directions." );
            }
        }

        size_t const shm_size = tile_vol * sizeof(T);
        if ( shm_size > gpu::block::shared_mem_size() ) {
            util::fatal( std::string( "grid::tiled3d::kernel3_" ) + name + 
                         "(), tile size too large, insufficient shared memory" );
        }

        dim3 grid( local_ntiles.x, local_ntiles.y, local_ntiles.z );

        gpu::block::set_shmem_size( kernel::tiled3d::kernel3<axis,T,S>, shm_size );
        kernel::tiled3d::kernel3<axis> <<< grid, 1024, shm_size >>> ( 
            view(), a, b, c, upper_ext ? 1 : 0
        ); 

        // Update guard cells
        if ( update_gc ) copy_to_gc();
    }

    /**
     * @brief Separable convolution with a 3 point kernel [a,b,c] along all
     *        directions in `mask`
     * 
     * @note See kernel3_xy(), kernel3_xz(), kernel3_yz() and kernel3_xyz()
     */
    template < unsigned int mask, typename S >
    void kernel3_sep_dirs( S const a, S const b, S const c, bool const upper_ext ) {

        char const * const name = ( mask == 3 ) ? "xy" : ( mask == 5 ) ? "xz" : ( mask == 6 ) ? "yz" : "xyz";
        unsigned int const gcl[3] = { gc.x.lower, gc.y.lower, gc.z.lower };
        unsigned int const gcu[3] = { gc.x.upper, gc.y.upper, gc.z.upper };

        for( int d = 0; d < 3; d++ ) {
            if ( ( mask & ( 1u << d ) ) && ( gcl[d] == 0 || gcu[d] == 0 ) ) {
                util::fatal( std::string( "kernel3_" ) + name + "() requires at least 1 guard cell at both "
                             "the lower and upper boundaries along the filtered directions." );
            }
        }

        if ( upper_ext ) {
            bool ok = true;
            for( int d = 0; d < 3; d++ ) 
                ok = ok && ( gcu[d] >= ( ( mask & ( 1u << d ) ) ? 2u : 1u ) );
            if ( ! ok ) {
                util::fatal( std::string( "kernel3_" ) + name + "() with upper_ext requires at least 2 upper " +
                             "guard cells along the filtered directions and 1 along the other directions." );
            }
        }

        size_t const shm_size = 2 * tile_vol * sizeof(T);
        if ( shm_size > gpu::block::shared_mem_size() ) {
            util::fatal( std::string( "grid::tiled3d::kernel3_" ) + name + 
                         "(), tile size too large, insufficient shared memory" );
        }

        dim3 grid( local_ntiles.x, local_ntiles.y, local_ntiles.z );

        gpu::block::set_shmem_size( kernel::tiled3d::kernel3_sep<mask,T,S>, shm_size );
        kernel::tiled3d::kernel3_sep<mask> <<< grid, 1024, shm_size >>> ( 
            view(), a, b, c, upper_ext ? 1 : 0
        ); 

        // Update guard cells
        copy_to_gc();
    }

    public:

    /**
     * @brief Perform a convolution with a 3 point kernel [a,b,c] along x
     * 
     * @note Guard cells must be up to date on entry. Guard cells are updated
     *       on exit, unless `update_gc` is false.
     * 
     * @warning Collective operation, must be called by all parallel nodes.
     * 
     * @param a             Kernel value a
     * @param b             Kernel value b
     * @param c             Kernel value c
     * @param upper_ext     (optional) Also compute the result on the first
     *                      upper guard cell along all directions, see 
     *                      kernel::tiled3d::kernel3(). Requires 2 upper x
     *                      guard cells and 1 upper y and z guard cells.
     * @param update_gc     (optional) Update the guard cells (copy_to_gc())
     *                      after the convolution, defaults to true. If false
     *                      the caller must update them, e.g. copy_to_gc_x()
     *                      between consecutive passes along x (which only
     *                      read the x guard cells), and copy_to_gc() after
     *                      the last one.
     */
    template < typename S >
    void kernel3_x( S const a, S const b, S const c, bool const upper_ext = false,
        bool const update_gc = true ) {
        kernel3_dir<0>( a, b, c, upper_ext, update_gc );
    }

    /**
     * @brief Perform a convolution with a 3 point kernel [a,b,c] along y
     * 
     * @note See kernel3_x(). With upper_ext, requires 2 upper y guard cells
     *       and 1 upper x and z guard cells.
     */
    template < typename S >
    void kernel3_y( S const a, S const b, S const c, bool const upper_ext = false,
        bool const update_gc = true ) {
        kernel3_dir<1>( a, b, c, upper_ext, update_gc );
    }

    /**
     * @brief Perform a convolution with a 3 point kernel [a,b,c] along z
     * 
     * @note See kernel3_x(). With upper_ext, requires 2 upper z guard cells
     *       and 1 upper x and y guard cells.
     */
    template < typename S >
    void kernel3_z( S const a, S const b, S const c, bool const upper_ext = false,
        bool const update_gc = true ) {
        kernel3_dir<2>( a, b, c, upper_ext, update_gc );
    }

    /**
     * @brief Perform a separable convolution with a 3 point kernel [a,b,c]
     *        along x and y (single kernel launch and guard cell update)
     * 
     * @note Same result as kernel3_x() followed by kernel3_y(). Guard cells
     *       must be up to date on entry (including edge / corner guard
     *       cells). Guard cells are updated on exit. Requires 2 * tile_vol
     *       elements of shared memory.
     * 
     * @warning Collective operation, must be called by all parallel nodes.
     * 
     * @param a             Kernel value a
     * @param b             Kernel value b
     * @param c             Kernel value c
     * @param upper_ext     (optional) Also compute the result on the first
     *                      upper guard cell along all directions, see 
     *                      kernel::tiled3d::kernel3_sep(). Requires 2 upper
     *                      guard cells along the filtered directions and 1
     *                      along the other directions.
     */
    template < typename S >
    void kernel3_xy( S const a, S const b, S const c, bool const upper_ext = false ) {
        kernel3_sep_dirs<3>( a, b, c, upper_ext );
    }

    /**
     * @brief Perform a separable convolution with a 3 point kernel [a,b,c]
     *        along x and z
     * 
     * @note See kernel3_xy()
     */
    template < typename S >
    void kernel3_xz( S const a, S const b, S const c, bool const upper_ext = false ) {
        kernel3_sep_dirs<5>( a, b, c, upper_ext );
    }

    /**
     * @brief Perform a separable convolution with a 3 point kernel [a,b,c]
     *        along y and z
     * 
     * @note See kernel3_xy()
     */
    template < typename S >
    void kernel3_yz( S const a, S const b, S const c, bool const upper_ext = false ) {
        kernel3_sep_dirs<6>( a, b, c, upper_ext );
    }

    /**
     * @brief Perform a separable convolution with a 3 point kernel [a,b,c]
     *        along x, y and z
     * 
     * @note See kernel3_xy()
     */
    template < typename S >
    void kernel3_xyz( S const a, S const b, S const c, bool const upper_ext = false ) {
        kernel3_sep_dirs<7>( a, b, c, upper_ext );
    }

    /**
     * @brief Save grid values to disk with full metadata
     *
     * @note Data can be converted to a different datatype
     *
     * @warning Collective operation, must be called by all parallel nodes.
     *
     * @tparam T2       Datatype to be used for output, defaults to the grid
     *                  datatype. Must be supported by the ZDF library.
     * @param info      Grid metadata
     * @param iter      Iteration value
     * @param path      File path
     */
    template< typename T2 = T >
    void save( zdf::grid_info &info, const zdf::iteration &iter, const std::string & path ) {

        // Fill in global grid dimensions
        info.ndims = 3;
        info.count[0] = global_ntiles.x * tile_dims.x;
        info.count[1] = global_ntiles.y * tile_dims.y;
        info.count[2] = global_ntiles.z * tile_dims.z;

        // Allocate buffers on host and device to gather data
        const std::size_t bsize = static_cast<std::size_t>(local_dims.x) * local_dims.y * local_dims.z;
        T2 * h_data = gpu::host::malloc<T2>( bsize );
        T2 * d_data = gpu::device::malloc<T2>( bsize );

        // Gather data on contiguous grid
        gather( d_data );

        // Copy to host and free device memory
        gpu::device::memcpy_tohost( h_data, d_data, bsize );
        gpu::device::free( d_data );

        // Information on local chunk of grid data
        zdf::chunk chunk;
        chunk.count[0] = local_dims.x;
        chunk.count[1] = local_dims.y;
        chunk.count[2] = local_dims.z;
        chunk.start[0] = local_tile_start.x * tile_dims.x;
        chunk.start[1] = local_tile_start.y * tile_dims.y;
        chunk.start[2] = local_tile_start.z * tile_dims.z;
        chunk.stride[0] = chunk.stride[1] = chunk.stride[2] = 1;
        chunk.data = (void *) h_data;

        // Save data
        zdf::save_grid<T2>( chunk, info, iter, path, part.get_comm() );

        // Free temporary buffer
        gpu::host::free( h_data );
    };

    /**
     * @brief Save grid values to disk
     *
     * @note Data can be converted to a different datatype
     *
     * @warning Collective operation, must be called by all parallel nodes.
     *
     * @tparam T2       Datatype to be used for output, defaults to the grid
     *                  datatype. Must be supported by the ZDF library.
     * @param filename  Output file name
     */
    template< typename T2 = T >
    void save( const std::string & filename ) {
        // Allocate buffers on host and device to gather data
        const std::size_t bsize = static_cast<std::size_t>(local_dims.x) * local_dims.y * local_dims.z;
        T2 * h_data = gpu::host::malloc<T2>( bsize );
        T2 * d_data = gpu::device::malloc<T2>( bsize );

        // Gather data on contiguous grid
        gather( d_data );

        // Copy to host and free device memory
        gpu::device::memcpy_tohost( h_data, d_data, bsize );
        gpu::device::free( d_data );

        uint64_t global[3] = { global_ntiles.x * tile_dims.x, global_ntiles.y * tile_dims.y, global_ntiles.z * tile_dims.z };
        uint64_t start[3]  = { local_tile_start.x * tile_dims.x, local_tile_start.y * tile_dims.y, local_tile_start.z * tile_dims.z };
        uint64_t local[3]  = { local_dims.x, local_dims.y, local_dims.z };

        zdf::save_grid( h_data, 3, global, start, local, name, filename, part.get_comm() );

        // Free temporary buffer
        gpu::host::free( h_data );
    }

};

} // end of namespace grid
