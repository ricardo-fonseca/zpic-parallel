#pragma once

/**
 * @file sort3d.hpp
 * @brief Temporary data for sorting 3D tiled particle buffers
 * 
 * @note Development version, local to em3d (step 2).
 */

#include <cstdint>
#include <cstddef>

#include "core/vec_types.cuh"
#include "parallel/partition.hpp"
#include "core/gpu.cuh"
#include "util/memory.cuh"
#include "util/math.hpp"

#include "comms3d.hpp"

namespace part3d {

/**
 * @brief   Data structure to hold particle sort data
 * 
 * @note    View (no memory management) of a particle_sort object, to be
 *          passed to kernels.
 */
struct particle_sort_view {
    /// @brief Maximum number of particles to be sorted
    uint32_t max_part;
    /// @brief Particle index list [max_part]
    int *idx;
    /// @brief Number of particles in index list [local tiles]
    int * nidx;
    /// @brief Number of particles leaving tile in all directions [local tiles * 27]
    int * npt;
    /// @brief New number of particles per tile [local tiles + edge tiles]
    int * new_np;
    /// @brief Local number of tiles
    const uint3 ntiles;
};

/**
 * @brief Temporary data for sorting particles
 * 
 */
class particle_sort {

    /// @brief Maximum number of particles to be sorted
    uint32_t max_part;

    /// @brief Particle index list [max_part]
    int *idx;

    /// @brief Number of particles in index list [local tiles]
    int * nidx;

    /// @brief Number of particles leaving tile in all directions [local tiles * 27]
    int * npt;

    /// @brief New number of particles per tile [local tiles + edge tiles]
    int * new_np;

    /// @brief Local number of tiles
    const uint3 ntiles;

    /**
     * @brief Messages with the number of particles per edge tile
     * 
     */
    struct message {
        /// @brief Buffer for all 26 messages
        int * buffer;
        /// @brief Number of particles per message (in device memory)
        int * d_msg_np;
        /// @brief Number of particles per message (in host memory)
        int * h_msg_np;
        /// @brief Total number of particles to be exchanged
        int total_np;
        /// @brief Message requests
        MPI_Request requests[ndir];
    };

    /// @brief MPI communicator
    MPI_Comm comm;

    /// @brief Neighbor ranks
    int neighbor[ndir];

    /// @brief Temporary storage for the device-wide scan (see update_tile_info())
    void * scan_tmp;

    /// @brief Size of scan_tmp (bytes)
    size_t scan_tmp_bytes;

    private:

    /**
     * @brief Size of the counter buffer
     *  
     * @note Single buffer holding (in this order) new_np (local + edge
     *       tiles), nidx (local tiles) and npt (27 * local tiles)
     */
    inline size_t counters_size() const {
        return part3d::all_tiles( ntiles ) + ( 1 + ndir ) * static_cast<size_t>( part3d::local_tiles( ntiles ) );
    }

    /**
     * @brief MPI tag for messages coming from direction `dir`
     */
    inline int source_tag( int dir ) {
        return ( ( ndir - 1 ) - dir ) | 0x100;
    }

    /**
     * @brief MPI tag for messages going to direction `dir`
     */
    inline int dest_tag( int dir ) {
        return dir | 0x100;
    }

    public:

    /// @brief Incoming messages
    particle_sort::message recv;
    /// @brief Outgoing messages
    particle_sort::message send;

    /**
     * @brief Construct a new particle sort object
     * 
     * @param ntiles        Local number of tiles
     * @param max_part      Maximum number of particles in buffer
     * @param par           Parallel partition
     * @param periodic      Global periodic boundaries for particles
     */
    particle_sort( uint3 const ntiles, uint32_t const max_part, const mpi::cart3d & par, const int3 periodic );

    /**
     * @brief Destroy the particle sort object
     * 
     */
    ~particle_sort();

    particle_sort( const particle_sort & ) = delete;
    particle_sort( particle_sort && ) = delete;
    particle_sort & operator=( const particle_sort & ) = delete;
    particle_sort & operator=( particle_sort && ) = delete;

    /**
     * @brief Returns a view of the sort data
     * 
     * @return particle_sort_view 
     */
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
     * @brief Grows the particle index buffer if necessary
     * 
     * @param new_max   New maximum number of particles
     */
    void check_buffer( uint32_t new_max ) {
        if ( new_max > max_part ) {
            gpu::device::free( idx );
            max_part = roundup<65536>(new_max);
            idx = gpu::device::malloc<int>( max_part );
        }
    }

    /**
     * @brief Sets all counters to 0
     * 
     */
    void reset() {
        gpu::device::zero( new_np, counters_size() );
    }

    /**
     * @brief Exchange number of particles in edge tiles with neighbors
     * 
     * @note Sets recv.buffer (number of particles coming into each edge tile)
     *       and the number of particles per message (send/recv.d_msg_np)
     * 
     * @warning Collective operation, must be called by all parallel nodes.
     */
    void exchange_np();

    /**
     * @brief Updates the neighbor ranks (e.g. after changing the periodic
     *        boundaries)
     * 
     * @param par       Parallel partition
     * @param periodic  Global periodic boundaries for particles
     */
    void update_neighbors( const mpi::cart3d & par, const int3 periodic ) {
        for( int dir = 0; dir < ndir; dir++ )
            neighbor[ dir ] = part3d::dir_neighbor( dir, par, periodic );
    }

    /**
     * @brief Neighbor rank for a direction (-1 if none)
     */
    int get_neighbor( int const dir ) const { return neighbor[ dir ]; }

    /**
     * @brief Temporary storage for the device-wide scan of the tile counts
     *        (num_items = local + edge tiles + 1), allocated on construction
     */
    void * get_scan_tmp( size_t & bytes ) const { bytes = scan_tmp_bytes; return scan_tmp; }
};

}
