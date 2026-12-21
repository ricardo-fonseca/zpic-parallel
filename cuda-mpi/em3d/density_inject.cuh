#pragma once

/**
 * @file density_inject.cuh
 * @brief Particle injection kernels shared by all density profiles
 *
 * @details Moved from density.cu so that profiles defined as templates on
 *          user types (see density::custom in density_custom.cuh) can use
 *          them. All kernels are templated on the particle data (view) type,
 *          and work with both part3d and part3d_q particles; for particles
 *          with an individual charge (see has_charge) injected particles get
 *          charge q_ref times the profile value (mask weight).
 */

#include "core/gpu.cuh"
#include "util/math.hpp"
#include "density.hpp"

namespace em3d {

namespace density {

namespace detail {

/**
 * @brief Thread block size for the injection / counting kernels
 *
 * Enough threads to cover one tile (1 thread per cell), rounded up to a full
 * warp, at most 1024.
 *
 * @param part      Particle data object
 * @return dim3     Block size
 */
template< class P >
inline dim3 inject_block( P & part ) {
    auto const tile_dims = part.get_tile_dims();
    unsigned int nt = roundup<gpu::warp_size>( tile_dims.x * tile_dims.y * tile_dims.z );
    if ( nt > 1024 ) nt = 1024;
    return dim3( nt );
}

/**
 * @brief Grid size for the injection / counting kernels (1 block per local tile)
 *
 * @param part      Particle data object
 * @return dim3     Grid size
 */
template< class P >
inline dim3 inject_grid( P & part ) {
    auto const ntiles = part.get_local_ntiles();
    return dim3( ntiles.x, ntiles.y, ntiles.z );
}

/**
 * @brief Injection range clipped to a single tile (tile cell coordinates)
 *
 */
struct tile_range {
    /// @brief Lower / upper (inclusive) x cell
    int ri0, ri1;
    /// @brief Lower / upper (inclusive) y cell
    int rj0, rj1;
    /// @brief Lower / upper (inclusive) z cell
    int rk0, rk1;
    /// @brief Number of cells along x
    int row;
    /// @brief Number of cells in an xy plane
    int plane;
    /// @brief Total number of cells
    int vol;
};

/**
 * @brief Clips the (local) injection range to the current tile
 *
 * @param range         Cell range (local, inclusive)
 * @param tile_idx      Tile index (x,y,z)
 * @param tile_dims     Tile dimensions
 * @param r             (out) Clipped range in tile coordinates
 * @return true         Range overlaps the tile
 * @return false        Range does not overlap the tile
 */
__device__
inline bool clip_range(
    bounds_3d<unsigned int> const range, int3 const tile_idx, int3 const tile_dims,
    tile_range & r )
{
    r.ri0 = static_cast<int>( range.x.lower ) - tile_idx.x * tile_dims.x;
    r.ri1 = static_cast<int>( range.x.upper ) - tile_idx.x * tile_dims.x;
    r.rj0 = static_cast<int>( range.y.lower ) - tile_idx.y * tile_dims.y;
    r.rj1 = static_cast<int>( range.y.upper ) - tile_idx.y * tile_dims.y;
    r.rk0 = static_cast<int>( range.z.lower ) - tile_idx.z * tile_dims.z;
    r.rk1 = static_cast<int>( range.z.upper ) - tile_idx.z * tile_dims.z;

    if (( r.ri0 >= tile_dims.x ) || ( r.ri1 < 0 ) ||
        ( r.rj0 >= tile_dims.y ) || ( r.rj1 < 0 ) ||
        ( r.rk0 >= tile_dims.z ) || ( r.rk1 < 0 )) return false;

    if ( r.ri0 < 0 ) r.ri0 = 0;
    if ( r.rj0 < 0 ) r.rj0 = 0;
    if ( r.rk0 < 0 ) r.rk0 = 0;
    if ( r.ri1 >= tile_dims.x ) r.ri1 = tile_dims.x - 1;
    if ( r.rj1 >= tile_dims.y ) r.rj1 = tile_dims.y - 1;
    if ( r.rk1 >= tile_dims.z ) r.rk1 = tile_dims.z - 1;

    r.row = r.ri1 - r.ri0 + 1;
    int const col = r.rj1 - r.rj0 + 1;
    int const lay = r.rk1 - r.rk0 + 1;

    // Empty (inverted) range
    if (( r.row <= 0 ) || ( col <= 0 ) || ( lay <= 0 )) return false;

    r.plane = r.row * col;
    r.vol   = r.plane * lay;
    return true;
}

/**
 * @brief Cell (tile coordinates) corresponding to linear index inside the clipped range
 *
 */
__device__
inline int3 range_cell( tile_range const & r, int const idx ) {
    int const k   = idx / r.plane;
    int const rem = idx - k * r.plane;
    int const j   = rem / r.row;
    int const i   = rem - j * r.row;
    return make_int3( i + r.ri0, j + r.rj0, k + r.rk0 );
}

/**
 * @brief Position of particle (i0,i1,i2) inside the cell, in [-0.5, 0.5)
 *
 */
__device__
inline float3 cell_pos( unsigned const i0, unsigned const i1, unsigned const i2,
    double const dpcx, double const dpcy, double const dpcz ) {

    return make_float3(
        fma( dpcx, i0 + 0.5, -0.5 ),
        fma( dpcy, i1 + 0.5, -0.5 ),
        fma( dpcz, i2 + 0.5, -0.5 )
    );
}

/**
 * @brief Particle-in-cell indices (i0,i1,i2) from the flat index
 *
 */
__device__
inline uint3 ppc_cell( uint3 const ppc, unsigned const ppc_idx ) {
    unsigned const i2  = ppc_idx / ( ppc.x * ppc.y );
    unsigned const rem = ppc_idx - i2 * ( ppc.x * ppc.y );
    unsigned const i1  = rem / ppc.x;
    unsigned const i0  = rem - i1 * ppc.x;
    return make_uint3( i0, i1, i2 );
}

/**
 * @brief Global cell offset of the current tile
 *
 */
template< class V >
__device__
inline int3 tile_shift( V const & part, int3 const tile_idx ) {
    return make_int3(
        ( static_cast<int>( part.local_tile_start.x ) + tile_idx.x ) * static_cast<int>( part.tile_dims.x ),
        ( static_cast<int>( part.local_tile_start.y ) + tile_idx.y ) * static_cast<int>( part.tile_dims.y ),
        ( static_cast<int>( part.local_tile_start.z ) + tile_idx.z ) * static_cast<int>( part.tile_dims.z )
    );
}

/**
 * @brief Tile index and flat tile id of the current block
 *
 * @note Launch with grid( ntiles.x, ntiles.y, ntiles.z )
 */
template< class V >
__device__
inline int3 block_tile( V const & part, int & tile_id ) {
    int3 const tile_idx = make_int3( blockIdx.x, blockIdx.y, blockIdx.z );
    tile_id = ( tile_idx.z * static_cast<int>( part.local_ntiles.y ) + tile_idx.y ) *
              static_cast<int>( part.local_ntiles.x ) + tile_idx.x;
    return tile_idx;
}

/**
 * @brief Kernel for injecting particles using a mask profile
 *
 * @details All candidate particles in the tile (cells in range x particles per
 *          cell) are processed in a single flat loop, so that all threads are
 *          kept busy even when the injection range is small (e.g. a single
 *          cell layer when a moving window advances).
 *
 *          The flat candidate index is `n = ppc_idx * r.vol + cell_idx`, i.e.
 *          the particle-in-cell index is the slowest, which matches the
 *          particle ordering of the uniform kernel.
 *
 *          Particle positions in the buffer are deterministic: each injected
 *          particle is stored at the position given by the number of injected
 *          candidates with a lower flat index. This is computed using a
 *          ballot-based block scan: each warp counts its injected particles
 *          with a ballot, warp totals are exchanged through shared memory,
 *          and each warp combines them with 2 warp reductions. Warp totals
 *          are double-buffered, so only 1 block sync per iteration is required.
 *
 *          The mask returns the profile weight w of the candidate particle,
 *          which is injected if w > 0. Particles with an individual charge
 *          (see has_charge) get charge q_ref * w.
 *
 * @note    Requires a 1D block with a whole number of warps.
 *
 * @tparam mask_t       Mask type, `mask( shift, cell, pos )` returns the weight
 * @param mask          Injection mask
 * @param range         Cell range (local) to inject particles in
 * @param ppc           Number of particles per cell
 * @param part          Particle data
 * @param q_ref         Reference particle charge (individual charge only)
 */
template < class mask_t, class V >
__global__
void inject_mask(
    mask_t mask,
    bounds_3d<unsigned int> range,
    const uint3 ppc,
    V const part,
    float const q_ref )
{
    int tile_id;
    int3 const tile_idx  = block_tile( part, tile_id );
    int3 const tile_dims = make_int3( part.tile_dims.x, part.tile_dims.y, part.tile_dims.z );

    // Block-uniform early exit
    tile_range r;
    if ( ! clip_range( range, tile_idx, tile_dims, r ) ) return;

    // Total number of candidate particles in tile
    int const np_cell = ppc.x * ppc.y * ppc.z;
    int const total   = r.vol * np_cell;

    // Block-uniform early exit (e.g. ppc = 0)
    if ( total == 0 ) return;

    // Number of particles before injection (kept in a register by every thread,
    // all threads update it identically)
    int np = part.tile_np[ tile_id ];

    int const offset =  part.tile_offset[ tile_id ];
    int3   * __restrict__ ix = &part.ix[ offset ];
    float3 * __restrict__ x  = &part.x[ offset ];
    float3 * __restrict__ u  = &part.u[ offset ];

    double const dpcx = 1.0 / ppc.x;
    double const dpcy = 1.0 / ppc.y;
    double const dpcz = 1.0 / ppc.z;

    // Position in global tile array
    int3 const shift = tile_shift( part, tile_idx );

    int const thread_rank = gpu::block::thread_rank();
    int const num_threads = gpu::block::num_threads();

    int const      lane        = gpu::warp::thread_rank();
    int const      warp_id     = gpu::warp::group_rank();
    int const      nwarps      = gpu::block::num_warps();
    unsigned const lanemask_lt = ( 1u << lane ) - 1;

    /// @brief [shared] Number of injected particles per warp (double buffered)
    __shared__ int _warp_np[ 2 ][ gpu::max_warps ];

    // Ensure uniform trip count for all threads
    int const niter = ( total + num_threads - 1 ) / num_threads;

    for( int it = 0; it < niter; it++ ) {
        int const n = it * num_threads + thread_rank;

        int3   cell = make_int3( 0, 0, 0 );
        float3 pos  = make_float3( 0, 0, 0 );
        float  w    = 0;

        if ( n < total ) {
            // Particle-in-cell index (slowest) and cell index (fastest)
            int const ppc_idx  = n / r.vol;
            int const cell_idx = n - ppc_idx * r.vol;

            uint3 const pc = ppc_cell( ppc, ppc_idx );

            pos  = cell_pos( pc.x, pc.y, pc.z, dpcx, dpcy, dpcz );
            cell = range_cell( r, cell_idx );
            w    = mask( shift, cell, pos );
        }
        int const inj = ( w > 0 );

        // Number of injected particles in this warp
        unsigned const ballot = gpu::warp::ballot( inj );

        // Exchange warp totals. Double buffering makes this safe with a single
        // sync: a warp can only write this buffer again 2 iterations later,
        // after the next iteration's sync, i.e., after all warps are done
        // reading it
        int * const warp_np = _warp_np[ it & 1 ];
        if ( lane == 0 ) warp_np[ warp_id ] = __popc( ballot );
        gpu::block::sync();

        // Lane l holds the total of warp l
        int const v = ( lane < nwarps ) ? warp_np[ lane ] : 0;

        // Injected particles in previous warps, and in the whole block
        int const prev = gpu::warp::reduce_add( ( lane < warp_id ) ? v : 0 );
        int const sum  = gpu::warp::reduce_add( v );

        if ( inj ) {
            int const k = np + prev + __popc( ballot & lanemask_lt );
            ix[ k ] = cell;
            x[ k ]  = pos;
            u[ k ]  = make_float3(0,0,0);
            if constexpr ( has_charge< V > ) part.q[ offset + k ] = q_ref * w;
        }

        np += sum;
    }

    // All threads read tile_np[ tile_id ] before the first sync in the loop
    // (niter >= 1), so it is safe to update it here without an additional sync
    if ( thread_rank == 0 )
        part.tile_np[ tile_id ] = np;
}

/**
 * @brief Kernel for counting how many particles will be injected by a mask profile
 *
 * @note Uses the same injection test as inject_mask() (weight > 0)
 *
 * @tparam mask_t       Mask type
 * @param mask          Injection mask
 * @param range         Cell range (local) to inject particles in
 * @param ppc           Number of particles per cell
 * @param part          Particle data
 * @param tile_np       (out) Number of particles to inject per tile
 */
template < class mask_t, class V >
__global__
void np_mask(
    mask_t mask,
    bounds_3d<unsigned int> range,
    const uint3 ppc,
    V const part, int * tile_np )
{
    int tile_id;
    int3 const tile_idx  = block_tile( part, tile_id );
    int3 const tile_dims = make_int3( part.tile_dims.x, part.tile_dims.y, part.tile_dims.z );

    int const thread_rank = gpu::block::thread_rank();
    int const num_threads = gpu::block::num_threads();

    __shared__ int np_tile;
    if ( thread_rank == 0 ) np_tile = 0;
    gpu::block::sync();

    int inj_np = 0;

    tile_range r;
    if ( clip_range( range, tile_idx, tile_dims, r ) ) {

        double const dpcx = 1.0 / ppc.x;
        double const dpcy = 1.0 / ppc.y;
        double const dpcz = 1.0 / ppc.z;

        int3 const shift = tile_shift( part, tile_idx );

        // No collectives inside this loop, so a non-uniform trip count is fine
        for( int idx = thread_rank; idx < r.vol; idx += num_threads ) {
            int3 const cell = range_cell( r, idx );
            for( unsigned i2 = 0; i2 < ppc.z; i2++ ) {
                for( unsigned i1 = 0; i1 < ppc.y; i1++ ) {
                    for( unsigned i0 = 0; i0 < ppc.x; i0++ ) {
                        float3 const pos = cell_pos( i0, i1, i2, dpcx, dpcy, dpcz );
                        inj_np += ( mask( shift, cell, pos ) > 0 );
                    }
                }
            }
        }
    }

    // Called by every thread in the block
    inj_np = gpu::warp::reduce_add( inj_np );
    if ( gpu::warp::thread_rank() == 0 ) {
        gpu::block::atomic_fetch_add( &np_tile, inj_np );
    }
    gpu::block::sync();

    if ( thread_rank == 0 )
        tile_np[ tile_id ] = np_tile;
}

/**
 * @brief Launches inject_mask() (np == nullptr) or np_mask() (np != nullptr)
 *
 * @param mask      Injection mask
 * @param part      Particle data object
 * @param ppc       Number of particles per cell
 * @param range     Cell range (local) to inject particles in
 * @param np        (out) Number of particles to inject per tile, or nullptr
 *                  to inject
 * @param q_ref     Reference particle charge (individual charge only)
 */
template< class mask_t, class P >
void launch_mask( mask_t const & mask, P & part, uint3 const ppc,
    bounds_3d<unsigned int> const range, int * np, float const q_ref = 0 )
{
    dim3 const grid  = inject_grid( part );
    dim3 const block = inject_block( part );
    if ( np ) {
        np_mask <<< grid, block >>> ( mask, range, ppc, part.view(), np );
    } else {
        inject_mask <<< grid, block >>> ( mask, range, ppc, part.view(), q_ref );
    }
}

} // namespace detail

} // namespace density

} // namespace em3d
