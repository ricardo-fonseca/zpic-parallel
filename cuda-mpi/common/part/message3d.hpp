#pragma once

/**
 * @file message3d.hpp
 * @brief Particle data messages for 3D tiled particle buffers
 * 
 * @note See message.hpp for the implementation, this class only sets the
 *       neighbor ranks for the 27 directions.
 */

#include "../parallel/partition.hpp"

#include "message.hpp"
#include "comms3d.hpp"

namespace part3d {

/**
 * @brief Class for handling particle data messages (3D, 27 directions)
 * 
 */
class particle_message : public part::particle_message<27> {
    public:

    /**
     * @brief Construct a new particle message object
     * 
     * @param par       Parallel partition
     * @param periodic  Global periodic boundaries for particles
     */
    particle_message( const mpi::cart3d & par, const int3 periodic ) :
        part::particle_message<27>( par ) {
        update_neighbors( par, periodic );
    }

    /**
     * @brief Update neighbor ranks
     * 
     * @param par           Parallel partition
     * @param periodic      Global periodic boundaries
     */
    void update_neighbors( const mpi::cart3d & par, const int3 periodic ) {
        set_neighbors( [&]( int dir ) { return part3d::dir_neighbor( dir, par, periodic ); } );
    }
};

}
