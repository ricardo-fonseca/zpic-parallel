#pragma once

#include <iostream>
#include <cassert>
#include <algorithm>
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
struct tiled2d_view {

    /// @brief Local number of tiles
    const uint2 local_ntiles;

    /// @brief Data buffer
    T * d_buffer;

    /// @brief Tile grid dimensions
    const uint2 tile_dims;
    
    /// @brief Tile grid dimensions including guard cells
    const uint2 tile_ext_dims;

    /// @brief Offset, in cells, from the start of a tile's data buffer to its local (0,0) point
    const unsigned int inner_offset;

    /// @brief Tile guard cells
    const bounds_2d<unsigned int> gc;

    /// @brief Tile volume (may be larger than tile_ext_dim.x * tile_ext_dim.y for alignment)
    const std::size_t tile_vol;

    /// @brief Start position of local tiles in global tile grid
    uint2 local_tile_start;

    /**
     * @brief Buffer size
     * 
     * @return total size of data buffers (in elements)
     */
    __host__ __device__
    inline std::size_t buffer_size() const noexcept {
        return tile_vol * static_cast<std::size_t>(local_ntiles.x) * local_ntiles.y;
    };

    /**
     * @brief Get a pointer to the start of a specific tile's data buffer
     * 
     * @note This points at the first guard cell of the tile (if any), not at
     *       the tile's local (0,0) point. Use tile_data() for a pointer to
     *       the local (0,0) point instead.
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
     * @note This points at the first guard cell of the tile (if any), not at
     *       the tile's local (0,0) point. Use tile_data() for a pointer to
     *       the local (0,0) point instead.
     * 
     * @param tx    x tile index
     * @param ty    y tile index
     * @return T* 
     */
    __host__ __device__
    inline T * tile_buffer( const unsigned int tx, const unsigned int ty ) const noexcept {
        return & d_buffer[ (ty * local_ntiles.x + tx) * tile_vol ];
    }

    /**
     * @brief Get a pointer to the start of a specific tile's data buffer
     * 
     * @note This points at the first guard cell of the tile (if any), not at
     *       the tile's local (0,0) point. Use tile_data() for a pointer to
     *       the local (0,0) point instead.
     * 
     * @param tid   Tile index (x,y)
     * @return T* 
     */
    __host__ __device__
    inline  T * tile_buffer( const uint2 tid ) const noexcept {
        return & d_buffer[ (tid.y * local_ntiles.x + tid.x) * tile_vol ];
    }

    /**
     * @brief Get a pointer to a specific tile's local (0,0) point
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
     * @brief Get a pointer to a specific tile's local (0,0) point
     * 
     * @note This skips past the tile's guard cells (if any). Use
     *       tile_buffer() for a pointer to the start of the tile's data
     *       buffer instead.
     * 
     * @param tx    x tile index
     * @param ty    y tile index
     * @return T* 
     */
    __host__ __device__
    inline T * tile_data( const unsigned int tx, const unsigned int ty ) const noexcept {
        return & d_buffer[ (ty * local_ntiles.x + tx) * tile_vol + inner_offset ];
    }

    /**
     * @brief Get a pointer to a specific tile's local (0,0) point
     * 
     * @note This skips past the tile's guard cells (if any). Use
     *       tile_buffer() for a pointer to the start of the tile's data
     *       buffer instead.
     * 
     * @param tid   Tile index (x,y)
     * @return T* 
     */
    __host__ __device__
    inline T * tile_data( const uint2 tid ) const noexcept {
        return & d_buffer[ (tid.y * local_ntiles.x + tid.x) * tile_vol + inner_offset ];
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
};

/**
 * @brief CUDA kernels for tiled::grid
 * 
 */
namespace kernel {

/**
 * @brief CUDA kernel for add operation
 * 
 * @tparam T 
 * @param a 
 * @param b 
 * @param size 
 * @return __global__ 
 */
template< class T >
__global__
void add(T * __restrict__ a, T const * __restrict__ b, size_t const size ) {
    const size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if ( idx < size ) {
        a[idx] += b[idx];
    }
}

template< class T2, class T1 >
__global__
void gather( 
    T2 * const __restrict__ d_out, const unsigned int out_stride_y,
    const tiled2d_view<T1> tiles )
{
    unsigned const tx = blockIdx.x;
    unsigned const ty = blockIdx.y;

    T1 * const __restrict__ tdata = tiles.tile_data( tx, ty );

    const auto tile_dims  =tiles.tile_dims;

    const auto gix0 = tx * tile_dims.x;
    const auto giy0 = ty * tile_dims.y;

    const auto tile_stride_y = tiles.tile_ystride();

    for( int i = gpu::block::thread_rank(); i < tile_dims.x * tile_dims.y; i+= gpu::block::num_threads() ) {
        const auto ix = i % tile_dims.x;
        const auto iy = i / tile_dims.x;

        d_out[ (giy0 + iy) * out_stride_y + (gix0 + ix) ] =
                                tdata[ iy * tile_stride_y + ix ];
    }
}

template< class T2, class T1 >
__global__
void gather( 
    T2 * const __restrict__ d_out, const uint2 out_stride,
    const tiled2d_view<T1> tiles )
{
    unsigned const tx = blockIdx.x;
    unsigned const ty = blockIdx.y;

    T1 const * const __restrict__ tdata = tiles.tile_data( tx, ty );

    const auto tile_dims  = tiles.tile_dims;

    const auto gix0 = tx * tile_dims.x;
    const auto giy0 = ty * tile_dims.y;

    const auto tile_stride_y = tiles.tile_ystride();

    for( int i = gpu::block::thread_rank(); i < tile_dims.x * tile_dims.y; i+= gpu::block::num_threads() ) {
        const auto ix = i % tile_dims.x;
        const auto iy = i / tile_dims.x;
        d_out[ (giy0 + iy) * out_stride.y + (gix0 + ix) * out_stride.x ] =
                                tdata[ iy * tile_stride_y + ix ];
    }
}

namespace tiled2d {

/**
 * @brief Wraps a local grid coordinate along a direction
 *
 * @param c         (in/out) Coordinate
 * @param n         Local grid size along the direction
 * @param periodic  Local grid periodic along the direction
 * @return          `true` if the (wrapped) coordinate is inside the local
 *                  grid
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
 * @details Calls f( offset, gx, gy ) for every cell of the tile buffer whose
 *          local grid position (gx, gy) is inside the local grid. Along the
 *          directions where the local grid is periodic (`periodic`),
 *          positions outside the local grid are wrapped around; along the
 *          other directions they are skipped. `offset` is the position of
 *          the cell in the tile buffer. Must be called by all threads in the
 *          block. 2D version of kernel::tiled3d::ext_for().
 *
 * @note Requires guard cells not larger than the local grid
 *
 * @param tiles     Tiled grid
 * @param tile_idx  Tile index (x,y)
 * @param periodic  Local grid periodic along x, y
 * @param f         Function to call
 */
template< class T, class F >
__device__ inline void ext_for( tiled2d_view<T> const & tiles, uint2 const tile_idx,
    int2 const periodic, F f ) {

    const uint2 ext = tiles.tile_ext_dims;
    const int2 local_dims = make_int2(
        tiles.local_ntiles.x * tiles.tile_dims.x,
        tiles.local_ntiles.y * tiles.tile_dims.y );

    // Local grid position of the first cell of the tile buffer (first guard cell)
    const int2 start = make_int2(
        static_cast<int>( tile_idx.x * tiles.tile_dims.x ) - static_cast<int>( tiles.gc.x.lower ),
        static_cast<int>( tile_idx.y * tiles.tile_dims.y ) - static_cast<int>( tiles.gc.y.lower ) );

    const unsigned int ystride = tiles.tile_ystride();
    const unsigned int n = ext.x * ext.y;

    for( unsigned int idx = gpu::block::thread_rank(); idx < n; idx += gpu::block::num_threads() ) {
        const unsigned int j = idx / ext.x;
        const unsigned int i = idx - j * ext.x;

        int gx = start.x + static_cast<int>( i );
        int gy = start.y + static_cast<int>( j );

        if ( wrap_coord( gx, local_dims.x, periodic.x ) &&
             wrap_coord( gy, local_dims.y, periodic.y ) ) {
            f( j * ystride + i, gx, gy );
        }
    }
}

/**
 * @brief Scatter values from a (strided) buffer into all local tiles,
 *        including guard cells
 *
 * @details Guard cells inside the local grid, or along the directions where
 *          the local grid is periodic (`periodic`), are also set (see
 *          ext_for()); the other guard cells are not changed.
 *
 * @note Launch with grid( local_ntiles.x, local_ntiles.y )
 */
template< class T2, class T1 >
__global__
void scatter(
    tiled2d_view<T1> tiles,
    T2 const * const __restrict__ d_in, const uint2 in_stride, int2 const periodic
){
    const uint2 tile_idx = make_uint2( blockIdx.x, blockIdx.y );
    T1 * const __restrict__ tbuf = tiles.tile_buffer( tile_idx );

    ext_for( tiles, tile_idx, periodic,
        [&]( unsigned int const off, int const gx, int const gy ) {
            const size_t in_idx = gy * static_cast<size_t>( in_stride.y ) +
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
 * @note Launch with grid( local_ntiles.x, local_ntiles.y )
 */
template< class T3, class T2, class T1 >
__global__
void scatter(
    tiled2d_view<T1> tiles,
    T2 const * const __restrict__ d_in, const uint2 in_stride, int2 const periodic, T3 const scale
){
    const uint2 tile_idx = make_uint2( blockIdx.x, blockIdx.y );
    T1 * const __restrict__ tbuf = tiles.tile_buffer( tile_idx );

    ext_for( tiles, tile_idx, periodic,
        [&]( unsigned int const off, int const gx, int const gy ) {
            const size_t in_idx = gy * static_cast<size_t>( in_stride.y ) +
                                  gx * static_cast<size_t>( in_stride.x );
            tbuf[ off ] = d_in[ in_idx ] * scale;
        }
    );
}


/**
 * @brief Loops over the scalar components of the values in a box of a tile
 *        buffer, components varying fastest, then x
 *
 * @note Calls f( offset, idx ) for every scalar component in the box, where
 *       `offset` is the position of the scalar in the tile buffer (viewed as
 *       an array of scalar_comp<T>::type) and `idx` the linear index of the
 *       scalar in the box (used for packing messages; the packed layout is
 *       the same as packing whole values, x varying fastest). Must be called
 *       by all threads in the block.
 *
 * @note Consecutive threads access consecutive scalars (coalesced access).
 *       Boxes spanning the full buffer along x (y layers) are a single
 *       contiguous run, with no index calculation per scalar; other boxes
 *       (x layers) use 1 integer division per scalar.
 *
 * @tparam nc       Number of scalar components per value
 * @param origin    Box origin, in tile buffer coordinates (guard cells
 *                  included, i.e. (0,0) is the first guard cell)
 * @param size      Box size (values)
 * @param ystride   Tile buffer y stride (values), must be the buffer x size
 * @param f         Function to call
 */
template< unsigned int nc, class F >
__device__ inline void box_for_comp( uint2 const origin, uint2 const size,
    unsigned int const ystride, F f ) {
    unsigned int const base = ( origin.y * ystride + origin.x ) * nc;

    if ( size.x == ystride ) {
        // Single contiguous run
        unsigned int const n = size.x * size.y * nc;
        for( unsigned int idx = gpu::block::thread_rank(); idx < n; idx += gpu::block::num_threads() ) {
            f( base + idx, idx );
        }
    } else {
        // size.y rows
        unsigned int const row = size.x * nc;
        unsigned int const ys  = ystride * nc;
        unsigned int const n   = row * size.y;
        for( unsigned int idx = gpu::block::thread_rank(); idx < n; idx += gpu::block::num_threads() ) {
            unsigned int const j = idx / row;
            unsigned int const i = idx - j * row;
            f( base + j * ys + i, idx );
        }
    }
}

/**
 * @brief Origin of a set of layers (normal to `axis`) of a tile buffer
 *
 * @param layer     First layer, in tile buffer coordinates along `axis`
 */
template< int axis >
__device__ inline uint2 layer_origin( unsigned int const layer ) {
    uint2 o = make_uint2( 0, 0 );
    comp<axis>( o ) = layer;
    return o;
}

/**
 * @brief Size of a set of layers (normal to `axis`), spanning the full tile
 *        buffer (guard cells included) along the other direction
 *
 * @param nlayers   Number of layers
 */
template< int axis >
__device__ inline uint2 layer_size( uint2 ext_dims, unsigned int const nlayers ) {
    comp<axis>( ext_dims ) = nlayers;
    return ext_dims;
}

/**
 * @brief Restricts a set of x layers to the interior y rows of the tile
 *
 * @note Used by copy_to_gc() (passes in x, y order): the y guard cells are
 *       overwritten by the y pass (which includes the x guard cells), so the
 *       x pass only needs to copy the interior rows.
 *
 * @note Used by add_from_gc() (passes in y, x order): the values in the y
 *       guard cells have already been added to their destination by the y
 *       pass (which includes the x guard cells), so the x pass only needs to
 *       add the interior rows.
 *
 * @note In both cases this does not hold on the global (non-periodic) y
 *       edges of the domain, where no pass writes / adds the guard cells
 *       beyond the edge: these may hold wall values (e.g. the upper PEC / PMC
 *       wall nodes) or values that the boundary conditions fold back into
 *       the domain (e.g. current deposited beyond a wall). On tiles at these
 *       edges the y guard cells on that side are kept.
 *
 * @note Only x layers (axis 0) are restricted; y layers are left unchanged
 *
 * @param origin    (in/out) Box origin
 * @param size      (in/out) Box size
 * @param gc        Number of guard cells
 * @param dims      Tile dimensions
 * @param tile_idx  Local tile index
 * @param ntiles    Local number of tiles
 * @param open      Global non-periodic y edges of the local node (no
 *                  neighbor node): bit 0 / 1 - y lower / upper
 */
template< int axis >
__device__ inline void layer_partial( uint2 & origin, uint2 & size, bounds_2d<unsigned int> const gc,
    uint2 const dims, uint2 const tile_idx, uint2 const ntiles, unsigned int const open ) {

    if constexpr ( axis == 0 ) {
        bool const keep_lower = ( tile_idx.y == 0            ) && ( open & 1u );
        bool const keep_upper = ( tile_idx.y == ntiles.y - 1 ) && ( open & 2u );
        origin.y = keep_lower ? 0 : gc.y.lower;
        size.y   = ( keep_lower ? gc.y.lower : 0 ) + dims.y + ( keep_upper ? gc.y.upper : 0 );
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
__device__ inline int neighbor_tile( uint2 tile_idx, int const shift, uint2 ntiles, int const periodic ) {
    int t = static_cast<int>( comp<axis>( tile_idx ) ) + shift;
    int const n = comp<axis>( ntiles );
    if ( periodic ) {
        if ( t < 0 ) t += n;
        if ( t >= n ) t -= n;
    }
    return ( t >= 0 && t < n ) ? t : -1;
}

/**
 * @brief Copies values from neighboring tiles (on the same node) into the
 *        guard cells along `axis`
 *
 * @note Launch with grid( local_ntiles.x, local_ntiles.y ). The full extent
 *       of the tile buffer (guard cells included) is copied along the other
 *       direction, unless `partial` is set (see layer_partial()).
 *
 * @tparam axis     Direction (0 - x, 1 - y)
 * @tparam partial  Copy only the interior y rows (x pass of copy_to_gc())
 * @param tiles     Tiled grid
 * @param periodic  Local periodic boundaries along `axis`
 * @param open      Global non-periodic y edges of the local node (only used
 *                  if `partial` is set, see layer_partial())
 */
template< int axis, bool partial, typename T >
__global__
void local_copy_to_gc( tiled2d_view<T> tiles, const int periodic, const unsigned int open )
{
    // Data is accessed component by component (coalesced access)
    using S = typename scalar_comp<T>::type;
    constexpr unsigned int nc = scalar_comp<T>::n;

    const uint2 tile_idx = make_uint2( blockIdx.x, blockIdx.y );
    S * __restrict__ local = reinterpret_cast< S * >( tiles.tile_buffer( tile_idx ) );

    const auto ystride  = tiles.tile_ystride();
    const auto lower    = comp<axis>( tiles.gc ).lower;
    const auto upper    = comp<axis>( tiles.gc ).upper;
    const auto dims     = comp<axis>( tiles.tile_dims );
    const auto ext_dims = tiles.tile_ext_dims;

    // Distance (scalars) between a cell and the cell `dims` positions above along `axis`
    int const shift = nc * dims * ( axis == 0 ? 1 : ystride );

    {   // Copy from lower neighbour: its last `lower` cells -> our lower guard cells
        int const nt = neighbor_tile<axis>( tile_idx, -1, tiles.local_ntiles, periodic );
        if ( nt >= 0 && lower > 0 ) {
            uint2 neighbor_idx = tile_idx; comp<axis>( neighbor_idx ) = nt;
            S const * __restrict__ neighbor = reinterpret_cast< S const * >( tiles.tile_buffer( neighbor_idx ) );
            uint2 origin = layer_origin<axis>( 0 );
            uint2 size   = layer_size<axis>( ext_dims, lower );
            if constexpr ( partial ) layer_partial<axis>( origin, size, tiles.gc, tiles.tile_dims, tile_idx, tiles.local_ntiles, open );
            box_for_comp<nc>( origin, size, ystride,
                [&]( unsigned int const off, unsigned int ) {
                    local[ off ] = neighbor[ off + shift ];
                }
            );
        }
    }

    {   // Copy from upper neighbour: its first `upper` cells -> our upper guard cells
        int const nt = neighbor_tile<axis>( tile_idx, +1, tiles.local_ntiles, periodic );
        if ( nt >= 0 && upper > 0 ) {
            uint2 neighbor_idx = tile_idx; comp<axis>( neighbor_idx ) = nt;
            S const * __restrict__ neighbor = reinterpret_cast< S const * >( tiles.tile_buffer( neighbor_idx ) );
            uint2 origin = layer_origin<axis>( lower + dims );
            uint2 size   = layer_size<axis>( ext_dims, upper );
            if constexpr ( partial ) layer_partial<axis>( origin, size, tiles.gc, tiles.tile_dims, tile_idx, tiles.local_ntiles, open );
            box_for_comp<nc>( origin, size, ystride,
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
 * @note Launch with grid( local_ntiles.x, local_ntiles.y ). The full extent
 *       of the tile buffer (guard cells included) is added along the other
 *       direction, unless `partial` is set (see layer_partial()).
 *
 * @tparam axis     Direction (0 - x, 1 - y)
 * @tparam partial  Add only the interior y rows (x pass of add_from_gc(),
 *                  passes in y, x order)
 * @param tiles     Tiled grid
 * @param periodic  Local periodic boundaries along `axis`
 * @param open      Global non-periodic y edges of the local node (only used
 *                  if `partial` is set, see layer_partial())
 */
template< int axis, bool partial, typename T >
__global__
void local_add_from_gc( tiled2d_view<T> tiles, const int periodic, const unsigned int open )
{
    // Data is accessed component by component (coalesced access)
    using S = typename scalar_comp<T>::type;
    constexpr unsigned int nc = scalar_comp<T>::n;

    const uint2 tile_idx = make_uint2( blockIdx.x, blockIdx.y );
    S * __restrict__ local = reinterpret_cast< S * >( tiles.tile_buffer( tile_idx ) );

    const auto ystride  = tiles.tile_ystride();
    const auto lower    = comp<axis>( tiles.gc ).lower;
    const auto upper    = comp<axis>( tiles.gc ).upper;
    const auto dims     = comp<axis>( tiles.tile_dims );
    const auto ext_dims = tiles.tile_ext_dims;

    // Distance (scalars) between a cell and the cell `dims` positions above along `axis`
    int const shift = nc * dims * ( axis == 0 ? 1 : ystride );

    {   // Add from lower neighbour: its upper guard cells -> our first `upper` cells
        int const nt = neighbor_tile<axis>( tile_idx, -1, tiles.local_ntiles, periodic );
        if ( nt >= 0 && upper > 0 ) {
            uint2 neighbor_idx = tile_idx; comp<axis>( neighbor_idx ) = nt;
            S const * __restrict__ neighbor = reinterpret_cast< S const * >( tiles.tile_buffer( neighbor_idx ) );
            uint2 origin = layer_origin<axis>( lower );
            uint2 size   = layer_size<axis>( ext_dims, upper );
            if constexpr ( partial ) layer_partial<axis>( origin, size, tiles.gc, tiles.tile_dims, tile_idx, tiles.local_ntiles, open );
            box_for_comp<nc>( origin, size, ystride,
                [&]( unsigned int const off, unsigned int ) {
                    local[ off ] += neighbor[ off + shift ];
                }
            );
        }
    }

    // The two regions do not overlap if tile_dims >= lower + upper, sync
    // anyway so that this kernel is safe on its own
    gpu::block::sync();

    {   // Add from upper neighbour: its lower guard cells -> our last `lower` cells
        int const nt = neighbor_tile<axis>( tile_idx, +1, tiles.local_ntiles, periodic );
        if ( nt >= 0 && lower > 0 ) {
            uint2 neighbor_idx = tile_idx; comp<axis>( neighbor_idx ) = nt;
            S const * __restrict__ neighbor = reinterpret_cast< S const * >( tiles.tile_buffer( neighbor_idx ) );
            uint2 origin = layer_origin<axis>( dims );
            uint2 size   = layer_size<axis>( ext_dims, lower );
            if constexpr ( partial ) layer_partial<axis>( origin, size, tiles.gc, tiles.tile_dims, tile_idx, tiles.local_ntiles, open );
            box_for_comp<nc>( origin, size, ystride,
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
 * @note Launch with grid( n, 2 ), where n is the local number of tiles along
 *       the other direction. blockIdx.y selects the message: 0 - lower,
 *       1 - upper. A null message pointer skips that message. Each tile uses
 *       a contiguous block of the message, ordered by its position on the
 *       edge; within the block, cells are ordered with x varying fastest.
 *
 *       copy_send  - lower: first `upper` cells,    upper: last `lower` cells
 *       copy_recv  - lower: lower guard cells (set), upper: upper guard cells (set)
 *       add_send   - lower: lower guard cells,      upper: upper guard cells
 *       add_recv   - lower: first `upper` cells (add), upper: last `lower` cells (add)
 *
 * @tparam axis     Direction (0 - x, 1 - y)
 * @tparam op       Operation
 * @param lower     Lower message buffer (or nullptr)
 * @param upper     Upper message buffer (or nullptr)
 * @param tiles     Tiled grid
 */
template< int axis, msg_op op, typename T >
__global__
void msg_pack( T * const __restrict__ lower, T * const __restrict__ upper, tiled2d_view<T> tiles ) {

    const bool is_upper = ( blockIdx.y == 1 );
    T * const __restrict__ msg_base = is_upper ? upper : lower;
    if ( msg_base == nullptr ) return;

    const auto ystride  = tiles.tile_ystride();
    const auto gcl      = comp<axis>( tiles.gc ).lower;
    const auto gcu      = comp<axis>( tiles.gc ).upper;
    const auto dims     = comp<axis>( tiles.tile_dims );
    const auto ext_dims = tiles.tile_ext_dims;

    // Tile index: blockIdx.x is the other direction
    uint2 tile_idx = ( axis == 0 ) ? make_uint2( 0, blockIdx.x ) : make_uint2( blockIdx.x, 0 );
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

    const uint2 size = layer_size<axis>( ext_dims, nlayers );
    S * __restrict__ msg = reinterpret_cast< S * >( & msg_base[ blockIdx.x * size.x * size.y ] );

    box_for_comp<nc>( layer_origin<axis>( layer ), size, ystride,
        [&]( unsigned int const off, unsigned int const idx ) {
            if constexpr ( op == msg_op::copy_send || op == msg_op::add_send ) msg[ idx ] = local[ off ];
            if constexpr ( op == msg_op::copy_recv ) local[ off ] = msg[ idx ];
            if constexpr ( op == msg_op::add_recv  ) local[ off ] += msg[ idx ];
        }
    );
}

} // namespace tiled2d

template< typename T >
__global__
void x_shift_left( tiled2d_view<T> tiles, const unsigned shift )
{

    auto * local = gpu::block::shared_mem<T>();

    const uint2 tile_idx = { blockIdx.x, blockIdx.y };

    const int ystride = tiles.tile_ystride();
    const int tile_vol = tiles.tile_ext_dims.x * tiles.tile_ext_dims.y;

    auto * __restrict__ buffer = tiles.tile_buffer( tile_idx );

    for( int idx = gpu::block::thread_rank(); idx < tile_vol; idx += gpu::block::num_threads() ) {
        const int i = idx % tiles.tile_ext_dims.x;
        const int j = idx / tiles.tile_ext_dims.x;
        if ( i + shift < tiles.tile_ext_dims.x ) {
            local[ i + j * ystride ] = buffer[ (i + shift) + j * ystride ];
        } else {
            local[ i + j * ystride ] = T{};
        }
    }

    gpu::block::sync();

    gpu::block::memcpy( buffer, local, tile_vol );
}

/**
 * @brief CUDA kernel for a 3 point convolution [a,b,c] along x
 * 
 * @note The tile is copied to shared memory and the result is written
 *       directly to global memory. Guard cells are not modified (except as
 *       noted below) and must be updated afterwards.
 * 
 * @note With ext = 1 the result is also computed on the first upper x guard
 *       column and the first upper y guard row (ix = nx, iy = ny). Requires
 *       gc.x.upper >= 2 and gc.y.upper >= 1. This is needed when a physical
 *       boundary node lies on the first upper guard cell (e.g. PEC / PMC
 *       walls on a staggered grid); on internal tile boundaries these values
 *       are overwritten by the subsequent guard cell update.
 * 
 * @param ext   0 - interior only, 1 - include first upper guard row/column
 */
template< typename T, typename S >
__global__
void kernel3_x( tiled2d_view<T> tiles, S const a, S const b, S const c, int const ext )
{
    auto * __restrict__ A = gpu::block::shared_mem<T>();

    const uint2  tile_idx = { blockIdx.x, blockIdx.y };
    T * __restrict__ buffer = tiles.tile_buffer( tile_idx );

    // Copy data from tile buffer
    gpu::block::memcpy( A, buffer, tiles.tile_vol );

    // Synchronize 
    gpu::block::sync();

    // Apply kernel, written directly to the tile buffer
    const int ystride = tiles.tile_ystride();
    const int nx      = tiles.tile_dims.x + ext;
    const int ny      = tiles.tile_dims.y + ext;
    const int offset  = tiles.inner_offset;

    for( int idx = gpu::block::thread_rank(); idx < ny * nx; idx += gpu::block::num_threads() ) {
        const int iy = idx / nx;
        const int ix = idx % nx;
        const int k  = iy * ystride + ix + offset;
        buffer[ k ] = A[ k - 1 ] * a +
                      A[ k     ] * b +
                      A[ k + 1 ] * c;
    }
}

/**
 * @brief CUDA kernel for a 3 point convolution [a,b,c] along y
 * 
 * @note The tile is copied to shared memory and the result is written
 *       directly to global memory. Guard cells are not modified (except as
 *       noted below) and must be updated afterwards.
 * 
 * @note With ext = 1 the result is also computed on the first upper x guard
 *       column and the first upper y guard row (ix = nx, iy = ny). Requires
 *       gc.y.upper >= 2 and gc.x.upper >= 1. See kernel3_x().
 * 
 * @param ext   0 - interior only, 1 - include first upper guard row/column
 */
template< typename T, typename S >
__global__
void kernel3_y( tiled2d_view<T> tiles, S const a, S const b, S const c, int const ext )
{
    auto * __restrict__ A = gpu::block::shared_mem<T>();

    const uint2  tile_idx = { blockIdx.x, blockIdx.y };
    T * __restrict__ buffer = tiles.tile_buffer( tile_idx );

    // Copy data from tile buffer
    gpu::block::memcpy( A, buffer, tiles.tile_vol );

    // Synchronize 
    gpu::block::sync();

    // Apply kernel, written directly to the tile buffer
    const int ystride = tiles.tile_ystride();
    const int nx      = tiles.tile_dims.x + ext;
    const int ny      = tiles.tile_dims.y + ext;
    const int offset  = tiles.inner_offset;

    for( int idx = gpu::block::thread_rank(); idx < ny * nx; idx += gpu::block::num_threads() ) {
        const int iy = idx / nx;
        const int ix = idx % nx;
        const int k  = iy * ystride + ix + offset;
        buffer[ k ] = A[ k - ystride ] * a +
                      A[ k           ] * b +
                      A[ k + ystride ] * c;
    }
}

/**
 * @brief CUDA kernel for a separable 3x3 convolution, [a,b,c] along x
 *        followed by [a,b,c] along y
 * 
 * @note The x pass is applied to the tile's interior rows and to the first
 *       lower / upper y guard rows, so that the y pass can be done locally.
 *       This reads the corner guard cells, which must be up to date (as is
 *       the case after copy_to_gc()).
 * 
 * @note With ext = 1 the result is also computed on the first upper x guard
 *       column and the first upper y guard row (ix = nx, iy = ny). Requires
 *       gc.x.upper >= 2 and gc.y.upper >= 2. See kernel3_x().
 * 
 * @note Only the tile interior (plus the extension above, if requested) is
 *       written; guard cells must be updated afterwards.
 * 
 * @param ext   0 - interior only, 1 - include first upper guard row/column
 */
template< typename T, typename S >
__global__
void kernel3_xy( tiled2d_view<T> tiles, S const a, S const b, S const c, int const ext )
{
    auto * shm = gpu::block::shared_mem<T>();

    const uint2  tile_idx = { blockIdx.x, blockIdx.y };
    T * __restrict__ buffer = tiles.tile_buffer( tile_idx );

    T * __restrict__ A = & shm[0];
    T * __restrict__ B = & shm[tiles.tile_vol];

    // Copy data from tile buffer
    gpu::block::memcpy( A, buffer, tiles.tile_vol );

    // Synchronize 
    gpu::block::sync();

    const int ystride = tiles.tile_ystride();
    const int nx      = tiles.tile_dims.x + ext;
    const int ny      = tiles.tile_dims.y + ext;
    const int offset  = tiles.inner_offset;

    // x pass, rows -1 to ny (inclusive)
    for( int idx = gpu::block::thread_rank(); idx < ( ny + 2 ) * nx; idx += gpu::block::num_threads() ) {
        const int iy = idx / nx - 1;
        const int ix = idx % nx;
        const int k  = iy * ystride + ix + offset;
        B[ k ] = A[ k - 1 ] * a +
                 A[ k     ] * b +
                 A[ k + 1 ] * c;
    }

    // Synchronize 
    gpu::block::sync();

    // y pass, written directly to the tile buffer
    for( int idx = gpu::block::thread_rank(); idx < ny * nx; idx += gpu::block::num_threads() ) {
        const int iy = idx / nx;
        const int ix = idx % nx;
        const int k  = iy * ystride + ix + offset;
        buffer[ k ] = B[ k - ystride ] * a +
                      B[ k           ] * b +
                      B[ k + ystride ] * c;
    }
}

} // namespace kernel

/**
 * @brief Tiled grid class with MPI support
 * 
 */
template <class T>
class tiled2d {
    protected:

    // Tags are paired so that a message sent with dest::lower is received with
    // source::upper (both have the same value). This ensures MPI tag matching
    // between sender and receiver without extra bookkeeping.

    /// @brief tags for outgoing messages
    struct source { enum tag { lower = 0, upper = 1 }; };
    /// @brief tags for incoming messages
    struct dest   { enum tag { upper = 0, lower = 1 }; };

    /// @brief Parallel partition
    const mpi::cart2d & part;

    /// @brief Local number of tiles
    uint2 local_ntiles;

    /// @brief Start position of local tiles in global tile grid
    uint2 local_tile_start;

    /// @brief Consider local boundaries periodic
    int2 local_periodic;

    /// @brief Local grid dimensions (all local tiles)
    uint2 local_dims;

    /// @brief Buffers for sending messages
    bounds< mpi::message<T>* > msg_send;

    /// @brief Buffers for receiving messages
    bounds< mpi::message<T>* > msg_recv;

    /// @brief Data buffer
    T * d_buffer;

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

        // Allocate main data buffer
        d_buffer = gpu::device::malloc<T>( buffer_size() );

        // Get maximum message size
        int max_msg_size = std::max(
            ( local_ntiles.y * tile_ext_dims.y ) * std::max( gc.x.lower, gc.x.upper ),
            std::max( gc.y.lower, gc.y.upper ) * ( local_ntiles.x * tile_ext_dims.x )
        );

        // Allocate message buffers
        msg_recv.lower = new mpi::message<T>( max_msg_size, part.get_comm() );
        msg_recv.upper = new mpi::message<T>( max_msg_size, part.get_comm() );
        msg_send.lower = new mpi::message<T>( max_msg_size, part.get_comm() );
        msg_send.upper = new mpi::message<T>( max_msg_size, part.get_comm() );

    }

    private:

    /**
     * @brief Validate grid / parallel parameters. The execution will stop if
     * errors are found.
     * 
     */
    void validate_parameters() {
        // Grid parameters
        if ( global_ntiles.x == 0 || global_ntiles.y == 0 ) {
            util::fatal( "Invalid number of tiles: " + to_string(global_ntiles) );
        }

        if ( tile_dims.x == 0 || tile_dims.y == 0 ) {
            util::fatal( "Invalid tile dimensions: " + to_string(tile_dims) );
        }

        if ( gc.x.lower > tile_dims.x || gc.x.upper > tile_dims.x )
            util::fatal( "Number of x guard cells exceeds tile size along x" );

        if ( gc.y.lower > tile_dims.y || gc.y.upper > tile_dims.y )
            util::fatal( "Number of y guard cells exceeds tile size along y" );

        // Parallel partition
        if ( part.dims.x > global_ntiles.x ) {
            util::fatal ( "Number of parallel nodes along x (" +
                         std::to_string(part.dims.x) +
                         ") is larger than number of tiles along x(" +
                         std::to_string(global_ntiles.x) + ')');
        }

        if ( part.dims.y > global_ntiles.y ) {
            util::fatal ( "Number of parallel nodes along y (" +
                         std::to_string(part.dims.y) +
                         ") is larger than number of tiles along y(" +
                         std::to_string(global_ntiles.y) + ')');
        }
    }

    public:

    /// @brief Global number of tiles
    const uint2 global_ntiles;

    /// @brief Tile grid dimensions
    const uint2 tile_dims;
    
    /// @brief Tile guard cells
    const bounds_2d<unsigned int> gc;
    
    /// @brief Tile grid dimensions including guard cells
    const uint2 tile_ext_dims;

    /// @brief Offset, in cells, from the start of a tile's data buffer to its local (0,0) point
    const unsigned int inner_offset;

    /// @brief Tile volume (may be larger than tile_ext_dim.x * tile_ext_dim.y for alignment)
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
    tiled2d( uint2 const global_ntiles, uint2 const tile_dims, bounds_2d<unsigned int> const gc, const mpi::cart2d & part ):
        part( part ),
        d_buffer( nullptr ), 
        global_ntiles( global_ntiles ),
        tile_dims( tile_dims ),
        gc(gc),
        tile_ext_dims( make_uint2( gc.x.lower + tile_dims.x + gc.x.upper,
                            gc.y.lower + tile_dims.y + gc.y.upper )),
        inner_offset( gc.y.lower * tile_ext_dims.x + gc.x.lower ),
        tile_vol( roundup<4>( tile_ext_dims.x * tile_ext_dims.y ) ),
        name( "tiled grid" )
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
     * @param tile_dims                Individual tile size
     * @param part              Parallel partition
     */
    tiled2d( uint2 const global_ntiles, uint2 const tile_dims, const mpi::cart2d & part ):
        part( part ),
        d_buffer( nullptr ),
        global_ntiles( global_ntiles ),
        tile_dims( tile_dims ),
        gc( 0 ),
        tile_ext_dims( make_uint2( tile_dims.x, tile_dims.y )),
        inner_offset( 0 ),
        tile_vol( roundup<4>( tile_dims.x * tile_dims.y )),
        name( "tiled grid" )
    {
        // Validate parameters
        validate_parameters();

        // Set local information (ntiles, tile_start and periodic)
        initialize();
    };

    /**
    * @brief Move constructor
    *
    * @note Steals the data buffer and message buffers from `other`, leaving
    *       it in a valid but empty state (safe to destruct).
    *
    * @param other     tiled grid to move from
    */
    tiled2d( tiled2d && other ) noexcept :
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
    ~tiled2d(){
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
    tiled2d(const tiled2d&) = delete;

    /**
     * @brief Delete default copy assignment
     * 
     */
    tiled2d& operator=(const tiled2d&) = delete;

    /**
     * @brief Returns a view of the tiled grid
     * 
     * @return tiled2d_view<T> 
     */
    tiled2d_view<T> view() noexcept {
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
     * @return tiled2d_view<const T> 
     */
    tiled2d_view<const T> cview() const noexcept {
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
     *       the tile's local (0,0) point. Use tile_data() for a pointer to
     *       the local (0,0) point instead.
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
     * @note This points at the first guard cell of the tile (if any), not at
     *       the tile's local (0,0) point. Use tile_data() for a pointer to
     *       the local (0,0) point instead.
     * 
     * @param tx    x tile index
     * @param ty    y tile index
     * @return T* 
     */
    T * tile_buffer( const unsigned int tx, const unsigned int ty ) const noexcept {
        return & d_buffer[ (ty * local_ntiles.x + tx) * tile_vol ];
    }

    /**
     * @brief Get a pointer to the start of a specific tile's data buffer
     * 
     * @note This points at the first guard cell of the tile (if any), not at
     *       the tile's local (0,0) point. Use tile_data() for a pointer to
     *       the local (0,0) point instead.
     * 
     * @param tid   Tile index (x,y)
     * @return T* 
     */
    T * tile_buffer( const uint2 tid ) const noexcept {
        return & d_buffer[ (tid.y * local_ntiles.x + tid.x) * tile_vol ];
    }

    /**
     * @brief Get a pointer to a specific tile's local (0,0) point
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
     * @brief Get a pointer to a specific tile's local (0,0) point
     * 
     * @note This skips past the tile's guard cells (if any). Use
     *       tile_buffer() for a pointer to the start of the tile's data
     *       buffer instead.
     * 
     * @param tx    x tile index
     * @param ty    y tile index
     * @return T* 
     */
    T * tile_data( const unsigned int tx, const unsigned int ty ) const noexcept {
        return & d_buffer[ (ty * local_ntiles.x + tx) * tile_vol + inner_offset ];
    }

    /**
     * @brief Get a pointer to a specific tile's local (0,0) point
     * 
     * @note This skips past the tile's guard cells (if any). Use
     *       tile_buffer() for a pointer to the start of the tile's data
     *       buffer instead.
     * 
     * @param tid   Tile index (x,y)
     * @return T* 
     */
    T * tile_data( const uint2 tid ) const noexcept {
        return & d_buffer[ (tid.y * local_ntiles.x + tid.x) * tile_vol + inner_offset ];
    }

    /**
     * @brief Get the local number of tiles
     * 
     * @return uint2 
     */
    uint2 get_local_ntiles() const noexcept { return local_ntiles; };

    /**
     * @brief Returns the local tile offset in the global MPI tile grid
     * 
     * @return uint2 
     */
    uint2 get_local_tile_start() const noexcept { return local_tile_start; };

    /**
     * @brief Get the global grid dimensions
     * 
     * @return uint2 
     */
    uint2 get_global_dims() const noexcept { return global_ntiles  * tile_dims; }

    /**
     * @brief Get the local dims object
     * 
     * @return uint2 
     */
    uint2 get_local_dims() const noexcept { return local_dims; }

    /**
     * @brief Get the parallel 
     * 
     * @return const mpi::cart2d& 
     */
    const mpi::cart2d & get_part() const noexcept { return  part; }

    /**
     * @brief Stream extraction
     * 
     * @param os 
     * @param obj 
     * @return std::ostream& 
     */
    friend std::ostream& operator<<(std::ostream& os, const tiled2d & obj) {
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
        return (static_cast <std::size_t> (tile_vol)) * ( local_ntiles.x * local_ntiles.y ) ;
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
    void add( const tiled2d &rhs ) {
        // Check that the objects are compatible
        assert(( local_ntiles == rhs.get_local_ntiles() && tile_vol == rhs.tile_vol ));

        size_t const size = buffer_size( );
        int const block = 512;
        int const grid = (size -1) / block + 1;

        kernel::add <<< grid, block >>> ( d_buffer, rhs.d_buffer, size );
    };

    /**
     * @brief Operator +=
     * 
     * @param rhs           Other grid to add
     * @return grid<T>& 
     */
    tiled2d & operator+=(const tiled2d & rhs) {
        add( rhs );
        return *this;
    }

    /**
     * @brief Gather tiled grid values
     * 
     * @note
     * The default behavior is to output data into a contiguous array of 
     * dimensions local_dims.y * local_dims.x. The stride parameter can be used
     * to specify different memory layouts.
     * 
     * @tparam T2               Output buffer datatype, must support T2 = T assignment
     * @param out               Output buffer
     * @param stride            (optional) Output buffer stride, defaults to a
     *                          contiguous memory layout
     * @return unsigned int     Total number of cells
     */
    template< typename T2 >
    unsigned int gather( T2 * const __restrict__ d_out, uint2 stride = {0,0} ) const {

        // Default to contiguous memory layout
        if ( stride.x == 0 ) {
            stride = make_uint2( 1, local_dims.x );
        }

        // Check that y stride is valid
        assert(( stride.y > 0 ));

        dim3 block( 64 );
        dim3 grid( local_ntiles.x, local_ntiles.y );

        if ( stride.x == 1 ) {
            // Optimized version for x stride == 1
            kernel::gather <<< grid, block >>> (
                d_out, stride.y, cview()
            );
        } else {
            // Arbitrary x stride
            kernel::gather <<< grid, block >>> (
                d_out, stride, cview()
            );
        }

        return local_dims.x * local_dims.y;
    }

    /**
     * @brief Scatter data into the tile grid and updates guard cell values
     * 
     * @note
     * The default behavior is consider that the input data is a contiguous
     * array of dimensions local_dims.y * local_dims.x. The stride parameter
     * can be used to specify different memory layouts.
     *
     * @note Guard cells inside the local grid, or along directions where the
     *       local grid is periodic, are set directly from the input buffer
     *       (kernel::tiled2d::scatter); the remaining ones are set by
     *       scatter_gc(). The result is the same as setting the local values
     *       and calling copy_to_gc().
     *
     * @warning Collective operation (updates guard cells), must be called by
     *          all parallel nodes.
     * 
     * @tparam T2               Input buffer datatype
     * @param d_in              Input buffer
     * @param in_stride         (optional) Input buffer stride, defaults to a
     *                          contiguous memory layout
     * @return unsigned int     Total number of cells
     */
    template< typename T2 >
    unsigned int scatter( T2 const * const __restrict__ d_in, uint2 stride = {0,0} ) {

        // Default to contiguous memory layout
        if ( stride.x == 0 ) {
            stride = make_uint2( 1, local_dims.x );
        }

        // Check that y stride is valid
        assert(( stride.y > 0 ));

        dim3 block( 64 );
        dim3 grid( local_ntiles.x, local_ntiles.y );

        kernel::tiled2d::scatter <<< grid, block >>> ( view(), d_in, stride, local_periodic );

        // Update the remaining guard cells
        scatter_gc();

        return local_dims.x * local_dims.y;
    }

    /**
     * @brief Scatter data into the tile grid and updates guard cell values
     * 
     * @note
     * The default behavior is consider that the input data is a contiguous
     * array of dimensions local_dims.y * local_dims.x. The stride parameter
     * can be used to specify different memory layouts.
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
     * @return unsigned int     Total number of cells
     */
    template< typename T2, typename T3 >
    unsigned int scatter( T2 const * const __restrict__ d_in, T3 const scale, 
        uint2 stride = {0,0} ) {

        // Default to contiguous memory layout
        if ( stride.x == 0 ) {
            stride = make_uint2( 1, local_dims.x );
        }

        // Check that y stride is valid
        assert(( stride.y > 0 ));

        dim3 block( 64 );
        dim3 grid( local_ntiles.x, local_ntiles.y );

        kernel::tiled2d::scatter <<< grid, block >>> ( view(), d_in, stride, local_periodic, scale );

        // Update the remaining guard cells
        scatter_gc();

        return local_dims.x * local_dims.y;
    }

    /**
     * @brief Copies edge values to neighboring guard cells along `axis`,
     *        including cells on other parallel nodes
     *
     * @note With `partial` set, the local copies (between tiles on this node)
     *       only cover the interior y rows (see
     *       kernel::tiled2d::layer_partial()); use only as the x pass of a
     *       full x, y update. Messages always cover the full extent.
     *
     * @tparam axis     Direction (0 - x, 1 - y)
     * @tparam partial  Local copies of the interior rows only
     *
     * @warning Collective operation, must be called by all parallel nodes.
     */
    template< int axis, bool partial = false >
    void copy_to_gc_dir() {

        // Get neighbors
        int const sx = ( axis == 0 ), sy = ( axis == 1 );
        int lnode = part.get_neighbor( -sx, -sy );
        int unode = part.get_neighbor( +sx, +sy );

        // Disable messages if only 1 node along this direction
        if ( comp<axis>( part.dims ) == 1 ) lnode = unode = -1;

        unsigned int const gcl = comp<axis>( gc ).lower;
        unsigned int const gcu = comp<axis>( gc ).upper;

        // Active messages
        const bool send_lower = lnode >= 0 && gcu > 0;
        const bool send_upper = unode >= 0 && gcl > 0;
        const bool recv_lower = lnode >= 0 && gcl > 0;
        const bool recv_upper = unode >= 0 && gcu > 0;

        // Grid for message kernels: tiles on the edge, lower / upper
        dim3 const msg_grid( ( axis == 0 ) ? local_ntiles.y : local_ntiles.x, 2 );
        dim3 const block( 64 );

        // Post message receives
        if ( recv_lower ) msg_recv.lower->irecv( lnode, source::lower );
        if ( recv_upper ) msg_recv.upper->irecv( unode, source::upper );

        // Pack send messages
        if ( send_lower || send_upper ) {
            T * lower = ( send_lower ) ? msg_send.lower -> buffer : nullptr;
            T * upper = ( send_upper ) ? msg_send.upper -> buffer : nullptr;

            kernel::tiled2d::msg_pack< axis, kernel::tiled2d::msg_op::copy_send >
                <<< msg_grid, block >>> ( lower, upper, view() );
            gpu::device::sync();
        }

        // Send messages
        if ( send_lower ) msg_send.lower->isend( msg_size( axis, gcu ), lnode, dest::lower );
        if ( send_upper ) msg_send.upper->isend( msg_size( axis, gcl ), unode, dest::upper );

        // Process local tiles
        {
            dim3 const grid( local_ntiles.x, local_ntiles.y );
            kernel::tiled2d::local_copy_to_gc< axis, partial > <<< grid, block >>> (
                view(), comp<axis>( local_periodic ), open_edges()
            );
        }

        // Wait for receive messages
        if ( recv_lower ) msg_recv.lower-> wait();
        if ( recv_upper ) msg_recv.upper-> wait();

        // Unpack receive messages
        if ( recv_lower || recv_upper ) {
            T * lower = ( recv_lower ) ? msg_recv.lower -> buffer : nullptr;
            T * upper = ( recv_upper ) ? msg_recv.upper -> buffer : nullptr;

            kernel::tiled2d::msg_pack< axis, kernel::tiled2d::msg_op::copy_recv >
                <<< msg_grid, block >>> ( lower, upper, view() );
            gpu::device::sync();
        }

        // Wait for send messages to complete
        if ( send_lower ) msg_send.lower->wait( );
        if ( send_upper ) msg_send.upper->wait( );
    }

    /**
     * @brief Adds values from neighboring guard cells to local data along
     *        `axis`, including values from other parallel nodes
     *
     * @note With `partial` set, the local additions (between tiles on this
     *       node) only cover the interior y rows, assuming the y, x order (see
     *       kernel::tiled2d::layer_partial()); use only as the x pass of a
     *       full y, x update. Messages always cover the full extent.
     *
     * @tparam axis     Direction (0 - x, 1 - y)
     * @tparam partial  Local additions of the interior rows only
     *
     * @warning Collective operation, must be called by all parallel nodes.
     */
    template< int axis, bool partial = false >
    void add_from_gc_dir() {

        // Get neighbors
        int const sx = ( axis == 0 ), sy = ( axis == 1 );
        int lnode = part.get_neighbor( -sx, -sy );
        int unode = part.get_neighbor( +sx, +sy );

        // Disable messages if only 1 node along this direction
        if ( comp<axis>( part.dims ) == 1 ) lnode = unode = -1;

        unsigned int const gcl = comp<axis>( gc ).lower;
        unsigned int const gcu = comp<axis>( gc ).upper;

        // Active messages
        const bool send_lower = lnode >= 0 && gcl > 0;
        const bool send_upper = unode >= 0 && gcu > 0;
        const bool recv_lower = lnode >= 0 && gcu > 0;
        const bool recv_upper = unode >= 0 && gcl > 0;

        // Grid for message kernels: tiles on the edge, lower / upper
        dim3 const msg_grid( ( axis == 0 ) ? local_ntiles.y : local_ntiles.x, 2 );
        dim3 const block( 64 );

        // Post message receives
        if ( recv_lower ) msg_recv.lower->irecv( lnode, source::lower );
        if ( recv_upper ) msg_recv.upper->irecv( unode, source::upper );

        // Pack send messages
        if ( send_lower || send_upper ) {
            T * lower = ( send_lower ) ? msg_send.lower -> buffer : nullptr;
            T * upper = ( send_upper ) ? msg_send.upper -> buffer : nullptr;

            kernel::tiled2d::msg_pack< axis, kernel::tiled2d::msg_op::add_send >
                <<< msg_grid, block >>> ( lower, upper, view() );
            gpu::device::sync();
        }

        // Send messages
        if ( send_lower ) msg_send.lower->isend( msg_size( axis, gcl ), lnode, dest::lower );
        if ( send_upper ) msg_send.upper->isend( msg_size( axis, gcu ), unode, dest::upper );

        // Process local tiles
        {
            dim3 const grid( local_ntiles.x, local_ntiles.y );
            kernel::tiled2d::local_add_from_gc< axis, partial > <<< grid, block >>> (
                view(), comp<axis>( local_periodic ), open_edges()
            );
        }

        // Wait for receive messages
        if ( recv_lower ) msg_recv.lower-> wait();
        if ( recv_upper ) msg_recv.upper-> wait();

        // Unpack receive messages
        if ( recv_lower || recv_upper ) {
            T * lower = ( recv_lower ) ? msg_recv.lower -> buffer : nullptr;
            T * upper = ( recv_upper ) ? msg_recv.upper -> buffer : nullptr;

            kernel::tiled2d::msg_pack< axis, kernel::tiled2d::msg_op::add_recv >
                <<< msg_grid, block >>> ( lower, upper, view() );
            gpu::device::sync();
        }

        // Wait for send messages to complete
        if ( send_lower ) msg_send.lower->wait( );
        if ( send_upper ) msg_send.upper->wait( );
    }

    /**
     * @brief Global non-periodic y edges of the local node (no neighbor
     *        node)
     *
     * @return unsigned int     bit 0 / 1 - y lower / upper
     */
    unsigned int open_edges() const {
        unsigned int open = 0;
        if ( part.get_neighbor( 0, -1 ) < 0 ) open |= 1;
        if ( part.get_neighbor( 0, +1 ) < 0 ) open |= 2;
        return open;
    }

    /**
     * @brief Size (values) of a guard cell message along `axis`
     *
     * @param axis      Direction (0 - x, 1 - y)
     * @param nlayers   Number of guard cell layers
     */
    int msg_size( int const axis, unsigned int const nlayers ) const {
        return ( axis == 0 ) ?
            static_cast<int>( ( local_ntiles.y * tile_ext_dims.y ) * nlayers ) :
            static_cast<int>( nlayers * ( local_ntiles.x * tile_ext_dims.x ) );
    }

    public:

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
     * @brief Copies edge values to neighboring guard cells, including other
     *        parallel nodes
     *
     * @note Directions are processed in order (x, then y), the y pass
     *       including the x guard cells, so that corner guard cells are
     *       also set. Since the y pass overwrites the y guard cells, the
     *       local copies of the x pass only cover the interior y rows (except
     *       on the global non-periodic y edges, see
     *       kernel::tiled2d::layer_partial()).
     *
     * @warning Collective operation, must be called by all parallel nodes.
     */
    void copy_to_gc()  {
        copy_to_gc_dir< 0, true >();
        copy_to_gc_dir< 1 >();
    };

    protected:

    /**
     * @brief Copies edge values to neighboring guard cells along the
     *        directions split across parallel nodes only
     *
     * @note Used after setting all values inside the local grid, including
     *       the guard cells inside the local grid or along local periodic
     *       directions (e.g. kernel::tiled2d::scatter). Each pass covers the
     *       full extent of the tile buffer along the other direction
     *       (including guard cells set by the previous pass), so corner
     *       guard cells are also set.
     *
     * @warning Collective operation, must be called by all parallel nodes.
     */
    void copy_to_gc_split() {
        if ( part.dims.x > 1 ) copy_to_gc_dir<0>();
        if ( part.dims.y > 1 ) copy_to_gc_dir<1>();
    }

    /**
     * @brief Sets the guard cells not set by kernel::tiled2d::scatter, after
     *        a scatter
     *
     * @note With global periodic boundaries along x and y, only the guard
     *       cells along the directions split across parallel nodes are
     *       missing (copy_to_gc_split()). Otherwise copy_to_gc() is used:
     *       its local passes also copy the guard cells beyond a global
     *       non-periodic edge (e.g. the y guard rows into the x guard cells
     *       of the corners) from the neighboring tiles, which the scatter
     *       kernel leaves unchanged (it only writes positions inside the
     *       local grid).
     *
     * @warning Collective operation, must be called by all parallel nodes.
     */
    void scatter_gc() {
        if ( part.periodic.x && part.periodic.y ) {
            copy_to_gc_split();
        } else {
            copy_to_gc();
        }
    }

    // add_from_gc_x() / add_from_gc_y() are kept internal: a partial guard
    // cell reduction along a single direction leaves the tile corners
    // unaccounted for, so callers should use add_from_gc(), which performs
    // both directions in the required order. Promote them if a caller
    // genuinely needs a single direction.

    /**
     * @brief Adds values from neighboring x guard cells to local data,
     *        including cells from other parallel nodes
     * 
     * @warning Collective operation, must be called by all parallel nodes.
     */
    void add_from_gc_x() { add_from_gc_dir<0>(); }

    /**
     * @brief Adds values from neighboring y guard cells to local data,
     *        including cells from other parallel nodes
     * 
     * @warning Collective operation, must be called by all parallel nodes.
     */
    void add_from_gc_y() { add_from_gc_dir<1>(); }

    public:

    /**
     * @brief Adds values from neighboring guard cells to local data, including
     *        values from other parallel nodes
     *
     * @note Directions are processed in order (y, then x), the y pass
     *       including the x guard cells, so that values in corner guard
     *       cells reach the diagonal neighbors. Since the values in the y
     *       guard cells have already been added, the local additions of the
     *       x pass only cover the interior y rows (except on the global
     *       non-periodic y edges, see kernel::tiled2d::layer_partial()). The
     *       x pass, where each row is only a few values long, is the most
     *       expensive one, hence the reverse order.
     *
     * @note The values left in the guard cells may differ from an x, y order
     *       update. The guard cells beyond the global non-periodic edges
     *       (used by the current boundary conditions) still receive all the
     *       contributions destined for them.
     *
     * @warning Collective operation, must be called by all parallel nodes.
     */
    void add_from_gc() {
        add_from_gc_dir< 1 >();
        add_from_gc_dir< 0, true >();
    }

    /**
     * @brief Left shifts data for a specified amount
     * 
     * @warning This operation is only allowed if the number of upper x guard cells
     * is greater or equal to the requested shift
     * 
     * @param shift Number of cells to shift
     */
    void x_shift_left( unsigned int const shift ) {

        if ( shift > 0 && shift <= gc.x.upper ) {

            dim3 grid( local_ntiles.x, local_ntiles.y );

            // Shift data using guard cell values
            size_t shm_size = tile_vol * sizeof(T);
            gpu::block::set_shmem_size( kernel::x_shift_left<T>, shm_size );
            kernel::x_shift_left <<< grid, 1024, shm_size >>> ( 
                view(), shift
            );

            // Copy x guard cells
            copy_to_gc_x();
        } else {
            util::fatal( "x_shift_left(), invalid shift value, must be 0 < shift <= gc.x.upper" );
        }
    }

    /**
     * @brief Perform a convolution with a 3 point kernel [a,b,c] along x
     * 
     * @note Guard cells must be up to date on entry. Guard cells are updated
     *       on exit, unless `update_gc` is false.
     * 
     * @param a             Kernel value a
     * @param b             Kernel value b
     * @param c             Kernel value c
     * @param upper_ext     (optional) Also compute the result on the first
     *                      upper x guard column and first upper y guard row,
     *                      see kernel::kernel3_x(). Requires gc.x.upper >= 2
     *                      and gc.y.upper >= 1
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

        if (( gc.x.lower > 0) && (gc.x.upper > 0)) {

            if ( upper_ext && ( gc.x.upper < 2 || gc.y.upper < 1 ) ) {
                util::fatal( "kernel3_x() with upper_ext requires at least 2 upper x guard cells"
                            " and 1 upper y guard cell." );
            }

            dim3 grid( local_ntiles.x, local_ntiles.y );

            size_t shm_size = tile_vol * sizeof(T);

            if ( shm_size > gpu::block::shared_mem_size() ) {
                util::fatal("grid::kernel3_x(), tile size too large, insufficient shared memory");
            }

            gpu::block::set_shmem_size( kernel::kernel3_x<T,S>, shm_size );
            kernel::kernel3_x <<< grid, 1024, shm_size >>> ( 
                view(), a, b, c, upper_ext ? 1 : 0
            ); 

            // Update guard cells
            if ( update_gc ) copy_to_gc();

        } else {
            util::fatal( "kernel3_x() requires at least 1 guard cell at both the lower and upper x boundaries." );
        }

    }

    /**
     * @brief Perform a convolution with a 3 point kernel [a,b,c] along y
     * 
     * @note Guard cells must be up to date on entry. Guard cells are updated
     *       on exit.
     * 
     * @param a             Kernel value a
     * @param b             Kernel value b
     * @param c             Kernel value c
     * @param upper_ext     (optional) Also compute the result on the first
     *                      upper x guard column and first upper y guard row,
     *                      see kernel::kernel3_y(). Requires gc.y.upper >= 2
     *                      and gc.x.upper >= 1
     */
    template < typename S >
    void kernel3_y( S const a, S const b, S const c, bool const upper_ext = false ) {

        if (( gc.y.lower > 0) && (gc.y.upper > 0)) {

            if ( upper_ext && ( gc.y.upper < 2 || gc.x.upper < 1 ) ) {
                util::fatal( "kernel3_y() with upper_ext requires at least 2 upper y guard cells"
                            " and 1 upper x guard cell." );
            }

            dim3 grid( local_ntiles.x, local_ntiles.y );

            size_t shm_size = tile_vol * sizeof(T);

            if ( shm_size > gpu::block::shared_mem_size() ) {
                util::fatal("grid::kernel3_y(), tile size too large, insufficient shared memory");
            }

            gpu::block::set_shmem_size( kernel::kernel3_y<T,S>, shm_size );
            kernel::kernel3_y <<< grid, 1024, shm_size >>> ( 
                view(), a, b, c, upper_ext ? 1 : 0
            ); 

            // Update guard cells
            copy_to_gc();

        } else {
            util::fatal( "kernel3_y() requires at least 1 guard cell at both the lower and upper y boundaries." );
        }

    }

    /**
     * @brief Perform a separable 2D convolution with a 3 point kernel [a,b,c]
     *        along x and y
     * 
     * @note Equivalent to kernel3_x( a, b, c ) followed by kernel3_y( a, b, c ),
     *       i.e. a 3x3 kernel [a,b,c] ⊗ [a,b,c], but with a single kernel
     *       launch and a single guard cell update.
     * 
     * @note Guard cells (including corners) must be up to date on entry, as
     *       with kernel3_x() / kernel3_y(). Guard cells are updated on exit.
     * 
     * @param a             Kernel value a
     * @param b             Kernel value b
     * @param c             Kernel value c
     * @param upper_ext     (optional) Also compute the result on the first
     *                      upper x guard column and first upper y guard row,
     *                      see kernel::kernel3_xy(). Requires gc.x.upper >= 2
     *                      and gc.y.upper >= 2
     */
    template < typename S >
    void kernel3_xy( S const a, S const b, S const c, bool const upper_ext = false ) {

        if (( gc.x.lower > 0) && (gc.x.upper > 0) && 
            ( gc.y.lower > 0) && (gc.y.upper > 0)) {

            if ( upper_ext && ( gc.x.upper < 2 || gc.y.upper < 2 ) ) {
                util::fatal( "kernel3_xy() with upper_ext requires at least 2 upper x and y guard cells." );
            }

            dim3 grid( local_ntiles.x, local_ntiles.y );

            size_t shm_size = 2 * tile_vol * sizeof(T);

            if ( shm_size > gpu::block::shared_mem_size() ) {
                util::fatal("grid::kernel3_xy(), tile size too large, insufficient shared memory");
            }

            gpu::block::set_shmem_size( kernel::kernel3_xy<T,S>, shm_size );
            kernel::kernel3_xy <<< grid, 1024, shm_size >>> ( 
                view(), a, b, c, upper_ext ? 1 : 0
            ); 

            // Update guard cells
            copy_to_gc();

        } else {
            util::fatal( "kernel3_xy() requires at least 1 guard cell at all x and y boundaries." );
        }

    }
    
    /**
     * @brief Save grid values to disk with full metadata
     *
     * @note Data can be converted to a different datatype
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
        info.ndims = 2;
        info.count[0] = global_ntiles.x * tile_dims.x;
        info.count[1] = global_ntiles.y * tile_dims.y;

        // Allocate buffers on host and device to gather data
        const std::size_t bsize = static_cast<std::size_t>(local_dims.x) * local_dims.y;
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
        chunk.start[0] = local_tile_start.x * tile_dims.x;
        chunk.start[1] = local_tile_start.y * tile_dims.y;
        chunk.stride[0] = chunk.stride[1] = 1;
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
     * @tparam T2       Datatype to be used for output, defaults to the grid 
     *                  datatype. Must be supported by the ZDF library.
     * @param filename  Output file name
     */
    template< typename T2 = T >
    void save( const std::string & filename ) {
        // Allocate buffers on host and device to gather data
        const std::size_t bsize = static_cast<std::size_t>(local_dims.x) * local_dims.y;
        T2 * h_data = gpu::host::malloc<T2>( bsize );
        T2 * d_data = gpu::device::malloc<T2>( bsize );

        // Gather data on contiguous grid
        gather( d_data );

        // Copy to host and free device memory
        gpu::device::memcpy_tohost( h_data, d_data, bsize );
        gpu::device::free( d_data );

        uint64_t global[2] = { global_ntiles.x * tile_dims.x, global_ntiles.y * tile_dims.y };
        uint64_t start[2]  = { local_tile_start.x * tile_dims.x, local_tile_start.y * tile_dims.y };
        uint64_t local[2]  = { local_dims.x, local_dims.y };

        zdf::save_grid( h_data, 2, global, start, local, name, filename, part.get_comm() );

        // Free temporary buffer
        gpu::host::free( h_data );
    }

};

} // end of namespace grid
