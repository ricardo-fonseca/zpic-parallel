#pragma once

/**
 * @file message3d.hpp
 * @brief Particle data messages for 3D tiled particle buffers
 *
 * @note Development version, local to em3d (step 2). Port of the 2D
 *       part2d::particle_message class to 27 directions.
 */

#include <cstdint>

#include "parallel/partition.hpp"
#include "util/memory.cuh"
#include "util/math.hpp"
#include "util/error.hpp"

#include "part_tiles3d.cuh"
#include "comms3d.hpp"

namespace part3d {

/**
 * @brief Class for handling particle data messages
 *
 * @details Holds a single (device) buffer for the messages to / from all
 *          26 neighbors. Messages are stored in direction order, and
 *          messages to / from directions with no neighbor, or with no data,
 *          are not sent / posted.
 */
class particle_message {

    private:

    /**
     * @brief Message tag for incoming messages
     *
     * @param dir   Communication direction (0-26)
     * @return int
     */
    inline int source_tag( int dir ) {
        return ( ( ndir - 1 ) - dir ) | 0x200;
    }

    /**
     * @brief Message tag for outgoing messages
     *
     * @param dir   Communication direction (0-26)
     * @return int
     */
    inline int dest_tag( int dir ) {
        return dir | 0x200;
    }

    enum class message_type { none = 0, send, receive };

    /// @brief Active message type
    message_type active;

    /// @brief Maximum data size (bytes)
    uint32_t max_size;
    /// @brief Neighbor ranks
    int neighbor[ ndir ];
    /// @brief MPI communicator for messages
    MPI_Comm comm;
    /// @brief Message handles
    MPI_Request requests[ ndir ];

    public:

    /// @brief Particle data (packed)
    uint8_t * buffer;
    /// @brief Individual message size (bytes)
    int size[ ndir ];

    /**
     * @brief Construct a new particle message object
     *
     * @param par       Parallel partition
     * @param periodic  Global periodic boundaries for particles
     */
    particle_message( const mpi::cart3d & par, int3 const periodic ) {

        // Buffers for particle data messages (initially empty)
        buffer = nullptr;
        max_size = 0;

        // Communicator
        comm = par.get_comm();

        // Initialize neighbor ranks and message requests
        for( int dir = 0; dir < ndir; dir++ ) {
            neighbor[ dir ] = part3d::dir_neighbor( dir, par, periodic );
            requests[ dir ] = MPI_REQUEST_NULL;
            size[ dir ] = 0;
        }

        active = message_type::none;
    }

    /**
     * @brief Destroy the particle message object
     *
     */
    ~particle_message() {
        if ( active != message_type::none ) {
            for( int i = 0; i < ndir; i++ ) {
                if ( requests[i] != MPI_REQUEST_NULL )
                    MPI_Cancel( &requests[i] );
            }
            MPI_Waitall( ndir, requests, MPI_STATUSES_IGNORE );
        }
        gpu::device::free( buffer );
    }

    particle_message( const particle_message & ) = delete;
    particle_message( particle_message && ) = delete;

    /**
     * @brief Checks if data buffer is large enough to hold all messages and grows
     *        it if necessary
     * @note Buffer is grown in multiples of 1 MB
     *
     * @param total_size    Total required size in bytes
     */
    void check_buffer( uint32_t total_size ) {
        if ( active ==  message_type::none ) {
            if ( total_size > max_size ) {
                gpu::device::free( buffer );
                max_size = roundup<1048576>(total_size);
                buffer = gpu::device::malloc<uint8_t>( max_size );
            }
        } else {
            util::fatal("particle_message::check_buffer() called on an active message");
        }
    }

    /**
     * @brief Start all non-blocking send messages
     *
     */
    void isend( ) {
        if ( active != message_type::none ) {
            util::fatal( "particle_message::isend() - Tried to send messages before other messages complete." );
        }

        active = message_type::send;

        uint32_t offset = 0;
        for( int i = 0; i < ndir; i++ ) {
            if ( (neighbor[i] >= 0) && (size[i] > 0) ) {
                MPI_Isend( &buffer[offset], size[i], MPI_BYTE, neighbor[i], dest_tag(i), comm, &requests[i]);
                offset += size[i];
            } else {
                requests[i] = MPI_REQUEST_NULL;
            }
        }
    }

    /**
     * @brief Start all non-blocking receive messages
     *
     */
    void irecv( ) {

        if ( active != message_type::none ) {
            util::fatal( "particle_message::irecv() - Tried to receive message before other message completes." );
        }
        active = message_type::receive;

        // Post receives
        uint32_t offset = 0;
        for( int i = 0; i < ndir; i++ ) {
            if ( (neighbor[i] >= 0) && ( size[i] > 0 ) ) {
                MPI_Irecv( &buffer[offset], size[i], MPI_BYTE, neighbor[i], source_tag(i), comm, &requests[i]);
                offset += size[i];
            } else {
                requests[i] = MPI_REQUEST_NULL;
            }
        }
    }

    /**
     * @brief Wait for all messages to complete
     *
     * @return int
     */
    int wait() {
        int ierr = MPI_Waitall( ndir, requests, MPI_STATUSES_IGNORE );
        active = message_type::none;
        for( int i = 0; i < ndir; i++ ) size[i] = 0;
        return ierr;
    }

    /**
     * @brief Update neighbor ranks
     *
     * @param par           Parallel partition
     * @param periodic      Global periodic boundaries
     */
    void update_neighbors( const mpi::cart3d & par, const int3 periodic ) {
        if ( active != message_type::none )
            util::fatal( "particle_message::update_neighbors() - called on an active message" );
        for( int dir = 0; dir < ndir; dir++ )
            neighbor[ dir ] = part3d::dir_neighbor( dir, par, periodic );
    }

};

}
