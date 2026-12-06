#pragma once

/**
 * @file message.hpp
 * @brief Particle data messages (any number of dimensions)
 *
 * @details Shared implementation of the particle data messages, used by
 *          the 2D (`part2d::particle_message`, message2d.hpp) and 3D
 *          (`part3d::particle_message`, message3d.hpp) particle classes. The
 *          dimension specific wrappers only set the neighbor ranks.
 */

#include <cstdint>

#include "../parallel/partition.hpp"
#include "../util/memory.cuh"
#include "../util/math.hpp"
#include "../util/error.hpp"

namespace part {

/**
 * @brief Class for handling particle data messages
 *
 * @details Holds a single (device) buffer for the messages to / from all
 *          neighbors. Messages are stored in direction order, and messages
 *          to / from directions with no neighbor, or with no data, are not
 *          sent / posted.
 *
 * @note    Not meant to be used directly; use the dimension specific
 *          wrappers (`part2d::particle_message`, `part3d::particle_message`)
 *
 * @tparam ndir     Number of directions (including the local one), e.g. 9
 *                  for 2D, 27 for 3D. Direction `dir` and direction
 *                  `( ndir - 1 ) - dir` must be opposite.
 */
template< int ndir >
class particle_message {

    private:

    /**
     * @brief Message tag for incoming messages
     *
     * @param dir   Communication direction
     * @return int
     */
    inline int source_tag( int dir ) {
        return ( ( ndir - 1 ) - dir ) | 0x200;
    }

    /**
     * @brief Message tag for outgoing messages
     *
     * @param dir   Communication direction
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

    protected:

    /**
     * @brief Construct a new particle message object
     *
     * @note Neighbor ranks are initialized to -1 (no neighbor), the wrapper
     *       classes must call set_neighbors()
     *
     * @param par   Parallel partition
     */
    explicit particle_message( const mpi::cart & par ) {

        // Buffers for particle data messages (initially empty)
        buffer = nullptr;
        max_size = 0;

        // Communicator
        comm = par.get_comm();

        // Initialize neighbor ranks and message requests
        for( int dir = 0; dir < ndir; dir++ ) {
            neighbor[ dir ] = -1;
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

    /**
     * @brief Sets the neighbor ranks
     *
     * @param rank  Function returning the neighbor rank for a direction (-1
     *              if no neighbor)
     */
    template< class F >
    void set_neighbors( F && rank ) {
        if ( active != message_type::none )
            util::fatal( "particle_message::update_neighbors() - called on an active message" );
        for( int dir = 0; dir < ndir; dir++ )
            neighbor[ dir ] = rank( dir );
    }

    public:

    /// @brief Particle data (packed)
    uint8_t * buffer;
    /// @brief Individual message size (bytes)
    int size[ ndir ];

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
};

}
