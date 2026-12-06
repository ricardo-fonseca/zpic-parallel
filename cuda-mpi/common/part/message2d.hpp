#pragma once

/**
 * @file message2d.hpp
 * @brief Particle data messages for 2D tiled particle buffers
 * 
 * @note See message.hpp for the implementation, this class only sets the
 *       neighbor ranks for the 9 directions.
 */

#include "../parallel/partition.hpp"

#include "message.hpp"
#include "comms2d.hpp"

namespace part2d {

/**
 * @brief Class for handling particle data messages (2D, 9 directions)
 * 
 */
class particle_message : public part::particle_message<9> {
    public:

    /**
     * @brief Construct a new particle message object
     * 
     * @param par       Parallel partition
     * @param periodic  Global periodic boundaries for particles
     */
    particle_message( const mpi::cart2d & par, const int2 periodic ) :
        part::particle_message<9>( par ) {
        update_neighbors( par, periodic );
    }

    /**
     * @brief Update neighbor ranks
     * 
     * @param par           Parallel partition
     * @param periodic      Global periodic boundaries
     */
    void update_neighbors( const mpi::cart2d & par, const int2 periodic ) {
        set_neighbors( [&]( int dir ) { return part2d::dir_neighbor( dir, par, periodic ); } );
    }
};

}
