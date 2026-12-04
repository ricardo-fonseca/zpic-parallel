#pragma once

/**
 * @file comms3d.hpp
 * @brief Neighbor nodes for exchanging particles (3D)
 * 
 * @note Development version, local to em3d (step 2).
 */

#include "parallel/partition.hpp"
#include "part_tiles3d.cuh"

namespace part3d {

/**
 * @brief Gets the rank of the neighbor node that receives particles moving
 *        in the given direction
 * 
 * @param shiftx    x shift (-1, 0 or 1)
 * @param shifty    y shift (-1, 0 or 1)
 * @param shiftz    z shift (-1, 0 or 1)
 * @param partition Parallel partition
 * @param periodic  Global periodic boundaries for particles
 * @return int      Neighbor rank, or -1 if no messages are needed in this
 *                  direction (single node along a shifted direction, non
 *                  periodic global boundary, or the neighbor is the local
 *                  node)
 */
inline int shift_neighbor( const int shiftx, const int shifty, const int shiftz,
    const mpi::cart3d & partition, const int3 periodic ) {
    
    const int3 dims = make_int3( partition.dims.x, partition.dims.y, partition.dims.z );

    // Single node along this axis: never requires messages
    if ( shiftx != 0 && dims.x == 1 ) return -1;
    if ( shifty != 0 && dims.y == 1 ) return -1;
    if ( shiftz != 0 && dims.z == 1 ) return -1;

    const auto coords = partition.get_coords();

    // Shift crosses a non-periodic global boundary
    // This accounts for non-periodic particle boundaries on periodic parallel partitions
    if ( ! periodic.x && ( ( shiftx < 0 && coords.x == 0 ) ||
                           ( shiftx > 0 && coords.x == dims.x - 1 ) ) ) return -1;
    if ( ! periodic.y && ( ( shifty < 0 && coords.y == 0 ) ||
                           ( shifty > 0 && coords.y == dims.y - 1 ) ) ) return -1;
    if ( ! periodic.z && ( ( shiftz < 0 && coords.z == 0 ) ||
                           ( shiftz > 0 && coords.z == dims.z - 1 ) ) ) return -1;

    // Get communication neighbor
    const int neighbor = partition.get_neighbor( shiftx, shifty, shiftz );

    return ( neighbor != partition.get_rank() ) ? neighbor : -1;
}

/**
 * @brief Gets the rank of the neighbor node in the given direction
 * 
 * @param dir       Direction index (see part_tiles3d.cuh)
 * @param partition Parallel partition
 * @param periodic  Global periodic boundaries for particles
 * @return int      Neighbor rank, or -1 if no messages are needed
 */
inline int dir_neighbor( const int dir, const mpi::cart3d & partition, const int3 periodic ) {
    int shiftx, shifty, shiftz;
    part3d::edge_shift_dir( dir, shiftx, shifty, shiftz );
    return shift_neighbor( shiftx, shifty, shiftz, partition, periodic );
}

}
