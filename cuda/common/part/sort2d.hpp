#pragma once

#include <cstdint>
#include "../core/vec_types.cuh"
#include "../core/gpu.cuh"
#include "../util/memory.cuh"
#include "../util/math.hpp"

#include <cub/device/device_scan.cuh>

#include "part_tiles2d.cuh"

namespace part2d {

/**
 * @brief   Data structure to hold particle sort data
 * 
 * @warning This is meant to be used only as a superclass for particle_sort. The
 *          struct does not include methods for allocating / deallocating
 *          memory
 *
 * 
 */
struct particle_sort_view {
    /// @brief Maximum number of particles to be sorted
    uint32_t max_part;
    /// @brief Particle index list [max_part]
    int *idx;
    /// @brief Number of particles in index list [ntiles]
    int * nidx;
    /// @brief Number of particles leaving tile in all directions [ntiles * 9]
    int * npt;
    /// @brief New number of particles per tile [ntiles]
    int * new_np;
    /// @brief Number of tiles
    const uint2 ntiles;
};

/**
 * @brief Class for particle sorting data
 * 
 * @note This class does not hold any actual particle data, only particle
 *       inidices and counts. It should work for any type of particle data.
 * 
 */
class particle_sort {

    /// @brief Maximum number of particles to be sorted
    uint32_t max_part;
    /// @brief Particle index list [max_part]
    int *idx;
    /// @brief Number of particles in index list [ntiles]
    int * nidx;
    /// @brief Number of particles leaving tile in all directions [ntiles * 9]
    int * npt;
    /// @brief New number of particles per tile [ntiles]
    int * new_np;
    /// @brief Number of tiles
    const uint2 ntiles;

    /// @brief Temporary storage for the device-wide scan of the tile counts
    void * scan_tmp;
    /// @brief Size of scan_tmp (bytes)
    size_t scan_tmp_bytes;

    private:

    /**
     * @brief Size of the per-tile counters buffer (new_np, nidx and npt)
     * 
     * @return int  Number of int elements
     */
    inline int counters_size() const {
        return 11 * part2d::grid_tiles( ntiles );
    }

    public:

    /**
     * @brief Construct a new Particle Sort object
     * 
     * @param ntiles        Number of tiles
     * @param max_part      Maximum number of particles in buffer
     */
    particle_sort( uint2 const ntiles, uint32_t const max_part ) :
        max_part( max_part ), ntiles( ntiles )
    {
        idx = gpu::device::malloc<int>( max_part );

        // Number of tiles
        const int grid_tiles = part2d::grid_tiles(ntiles);

        // Single buffer for all per-tile counters, so they can be zeroed
        // together in reset():
        //   [ new_np (tiles) | nidx (tiles) | npt (9 * tiles) ]
        new_np = gpu::device::malloc<int>( counters_size() );
        nidx   = &new_np[ grid_tiles ];
        npt    = &nidx[ grid_tiles ];

        gpu::device::zero( new_np, counters_size() );

        // Temporary storage for the device-wide scan of the tile counts,
        // see update_tile_info()
        scan_tmp_bytes = 0;
        gpu::check_err(
            cub::DeviceScan::ExclusiveSum( nullptr, scan_tmp_bytes, (int *) nullptr, (int *) nullptr,
                                           part2d::grid_tiles( ntiles ) ),
            "Unable to get temporary storage size for tile offset scan" );
        scan_tmp = gpu::device::malloc<char>( scan_tmp_bytes > 0 ? scan_tmp_bytes : 1 );
    }

    /**
     * @brief Destroy the Particle Sort object
     * 
     */
    ~particle_sort() {
        gpu::device::free( (char *) scan_tmp );

        // new_np, nidx and npt share the same buffer
        gpu::device::free( new_np );
        gpu::device::free( idx );
    }

    particle_sort( const particle_sort & ) = delete;
    particle_sort( particle_sort && ) = delete;

    particle_sort_view view() const noexcept {
        return {
            max_part,
            idx,
            nidx,
            npt,
            new_np,
            ntiles
        };
    }

    /**
     * @brief Checks if idx buffer is large enough, grows if needed
     *
     * @note idx buffer is grown in multiples of 64k elements
     * 
     * @param new_max   New maximum number of particles required
     */
    void check_buffer( uint32_t new_max ) {
        if ( new_max > max_part ) {
            gpu::device::free( idx );
            max_part = roundup<65536>(new_max);
            idx = gpu::device::malloc<int>( max_part );
        }
    }

    /**
     * @brief Sets np values to 0
     * 
     * @note `bnd_check()` accumulates `new_np`, `npt` and `nidx` using global
     *       atomics (it may use multiple blocks per tile), so all must be
     *       zeroed before it is called. They share a single buffer, so this
     *       is done with a single memset.
     */
    void reset() {
        gpu::device::zero( new_np, counters_size() );
    }

    /**
     * @brief Temporary storage for the device-wide scan of the tile counts
     *        (num_items = grid_tiles), allocated on construction
     * 
     * @param bytes     (out) Size of the temporary storage (bytes)
     * @return void*    Temporary storage (device memory)
     */
    void * get_scan_tmp( size_t & bytes ) const { bytes = scan_tmp_bytes; return scan_tmp; }
};

}
