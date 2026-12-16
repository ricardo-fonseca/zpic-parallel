#pragma once

/**
 * @file tile_exit2d.cuh
 * @brief Tracking of particles leaving their tile inside a particle advance
 *        kernel (2D), replacing the bnd_check() step of particles::tile_sort()
 *
 * @details Particle sorting (particles::tile_sort()) starts by checking which
 *          particles have left their tile (bnd_check()), which requires
 *          reading the cell index of all particles. A particle advance kernel
 *          that already has the new cell index of each particle can do this
 *          instead, using a part2d::tile_exit object:
 *
 *          Host code:
 *
 *              // Reset sort data and get tracking info for the kernel
 *              auto const exit = particles -> tile_exit( sort );
 *              kernel <<< grid( local tiles, ... ), block >>> ( ..., exit );
 *              ...
 *              // Sort, skipping bnd_check()
 *              particles -> tile_sort( tmp, sort, extra, true );
 *
 *          Kernel code (all threads of the block):
 *
 *              part2d::tile_exit exit( exit_view, tile_id );  // before the particle loop
 *              ...
 *              exit.check( i, ix );     // each particle (index in tile), after the move
 *              ...
 *              exit.finish( n );        // after the loop, n particles processed by the block
 *
 *          The tile id is the local tile index, tile_id = ty * ntiles.x + tx.
 *          Several blocks may process (disjoint subsets of the particles of)
 *          the same tile.
 *
 * @note    Shared by all particle types (does not depend on the particle
 *          quantities). 2D version of tile_exit3d.cuh.
 */

#include "../core/vec_types.cuh"
#include "../core/gpu.cuh"

#include "bnd_type.hpp"
#include "part_tiles2d.cuh"
#include "sort2d.hpp"

namespace part2d {

/**
 * @brief Data required to track particles leaving their tile inside a kernel
 *        (see part2d::tile_exit), from particles::tile_exit()
 */
struct tile_exit_view {
    /// @brief Sort data (counters must be zeroed)
    particle_sort_view sort;
    /// @brief Offset of each local tile in the particle buffer
    int const * tile_offset;
    /// @brief Tile dimensions
    int2 tile_dims;
    /// @brief Local node boundaries
    bnd_type local_bnd;
};

/**
 * @brief Tracks particles leaving their tile inside a particle advance kernel
 *
 * @details Produces the same sort data as the bnd_check() step of
 *          particles::tile_sort(): the number of particles moving in each
 *          direction per tile (`sort.npt`, 9 directions, see
 *          part2d::edge_dir_shift()), the indices of the particles leaving
 *          each tile (`sort.idx`, `sort.nidx`) and the new number of
 *          particles per tile (`sort.new_np`), using global atomics.
 *
 *          Space in the `sort.idx[]` list is reserved with a warp-aggregated
 *          reservation (1 global atomic per warp with leaving particles),
 *          using the active threads of the warp, so check() may be called
 *          inside non-uniform loops.
 *
 * @note    The constructor and finish() synchronize the block, so they must be
 *          called by all threads of the block.
 */
class tile_exit {

    /// @brief Number of directions (including the tile itself)
    static constexpr int ndir = 9;
    /// @brief Direction of particles staying in the tile (0,0)
    static constexpr int local_dir = 4;

    /// @brief Tracking data
    tile_exit_view const v;
    /// @brief Tile id
    int const tile_id;
    /// @brief Indices of particles leaving the tile
    int * const idx;
    /// @brief [shared] Number of particles moving in each direction (this block)
    int * const _npt;

    /// @brief Shared memory direction counters
    __device__ static int * shared_npt() {
        __shared__ int _npt_shared[ ndir ];
        return _npt_shared;
    }

    public:

    /**
     * @brief Construct a new tile_exit object, zeroing the block counters
     *
     * @note Synchronizes the block
     *
     * @param v         Tracking data (from particles::tile_exit())
     * @param tile_id   Local tile id
     */
    __device__ tile_exit( tile_exit_view const & v, int const tile_id ) :
        v( v ), tile_id( tile_id ),
        idx( & v.sort.idx[ v.tile_offset[ tile_id ] ] ),
        _npt( shared_npt() )
    {
        for( int i = gpu::block::thread_rank(); i < ndir; i += gpu::block::num_threads() ) _npt[i] = 0;
        gpu::block::sync();
    }

    /**
     * @brief Checks if a particle has left the tile
     *
     * @param i     Particle index (in tile)
     * @param ix    Particle cell (after the move, tile coordinates)
     */
    __device__ void check( int const i, int2 const ix ) {
        const int xcross = ( ix.x >= v.tile_dims.x ) - ( ix.x < 0 );
        const int ycross = ( ix.y >= v.tile_dims.y ) - ( ix.y < 0 );
        const bool out = xcross || ycross;

        // Warp-aggregated reservation in the index list (active threads)
        const unsigned mask = __ballot_sync( __activemask(), out );
        if ( out ) {
            const int lane   = gpu::warp::thread_rank();
            const int leader = __ffs( mask ) - 1;
            int base = 0;
            if ( lane == leader )
                base = gpu::device::atomic_fetch_add( & v.sort.nidx[ tile_id ], __popc( mask ) );
            base = __shfl_sync( mask, base, leader );
            idx[ base + __popc( mask & ( ( 1u << lane ) - 1 ) ) ] = i;

            gpu::block::atomic_fetch_add( & _npt[ part2d::edge_dir_shift( xcross, ycross ) ], 1 );
        }
    }

    /**
     * @brief Adds the block counts to the global sort data
     *
     * @note Synchronizes the block
     *
     * @param n     Number of particles processed (checked) by the block
     */
    __device__ void finish( int const n ) {
        gpu::block::sync();

        // Number of particles staying in the tile (this block)
        if ( gpu::block::thread_rank() == 0 ) {
            int nout = 0;
            for( int i = 0; i < ndir; i++ ) nout += _npt[i];   // _npt[local_dir] is still 0 here
            _npt[ local_dir ] = n - nout;
        }
        gpu::block::sync();

        // ntiles needs to be signed because of the comparisons in tid_coords()
        const int2 ntiles   = make_int2( v.sort.ntiles.x, v.sort.ntiles.y );
        const int2 tile_idx = make_int2( tile_id % ntiles.x, tile_id / ntiles.x );

        for( int i = gpu::block::thread_rank(); i < ndir; i += gpu::block::num_threads() ) {
            const int np = _npt[i];
            if ( np > 0 ) {
                // Add number of particles leaving tile in each direction
                gpu::device::atomic_fetch_add( & v.sort.npt[ ndir * tile_id + i ], np );

                // Add number of particles to target tile
                int dx, dy;
                part2d::edge_shift_dir( i, dx, dy );
                const int2 target = make_int2( tile_idx.x + dx, tile_idx.y + dy );
                const int target_tid = part2d::tid_coords( target, ntiles, v.local_bnd );

                if ( target_tid >= 0 ) {
                    gpu::device::atomic_fetch_add( & v.sort.new_np[ target_tid ], np );
                }
            }
        }
    }
};

} // namespace part2d
