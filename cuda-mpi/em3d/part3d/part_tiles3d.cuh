#pragma once

/**
 * @file part_tiles3d.cuh
 * @brief Tile / direction helpers for 3D tiled particle buffers
 * 
 * @details Particles may move at most one tile in each direction per time
 *          step, so there are 27 possible directions (including staying in
 *          the same tile). Directions are numbered as
 * 
 *              dir = ( ( dz + 1 ) * 3 + ( dy + 1 ) ) * 3 + ( dx + 1 )
 * 
 *          with dx, dy, dz in {-1, 0, 1}, so that dir = 13 is the local tile
 *          and 26 - dir is the opposite direction.
 * 
 *          Besides the local tiles, the tile counters (number of particles,
 *          offsets) include "edge tiles", one for each tile on the other side
 *          of a node boundary, used to send particles to other nodes:
 * 
 *          - faces   (6 directions, one component != 0): one edge tile for
 *            each local tile on that face
 *          - edges   (12 directions, two components != 0): one edge tile for
 *            each local tile along that edge
 *          - corners (8 directions, three components != 0): one edge tile
 * 
 *          Edge tiles are stored after the local tiles, grouped by direction
 *          (in direction order); within a direction they are indexed by the
 *          tile coordinates along the directions with a 0 component, x
 *          varying fastest.
 * 
 * @note Development version, local to em3d (step 2).
 */

#include "core/vec_types.cuh"
#include "bnd_type3d.hpp"

namespace part3d {

/// @brief Number of directions (including the local tile)
inline constexpr int ndir = 27;

/// @brief Direction of the local tile (no motion)
inline constexpr int local_dir = 13;

/**
 * @brief Gets direction index from shift values
 * 
 * @param dx    x shift (-1, 0 or 1)
 * @param dy    y shift (-1, 0 or 1)
 * @param dz    z shift (-1, 0 or 1)
 * @return int  Direction index (0 to 26)
 */
__host__ __device__
inline constexpr int edge_dir_shift( const int dx, const int dy, const int dz ) {
    return ( ( dz + 1 ) * 3 + ( dy + 1 ) ) * 3 + ( dx + 1 );
}

/**
 * @brief Gets shift values from direction index
 * 
 * @param dir   Direction index (0 to 26)
 * @param dx    (out) x shift
 * @param dy    (out) y shift
 * @param dz    (out) z shift
 */
__host__ __device__
inline constexpr void edge_shift_dir( const int dir, int & dx, int & dy, int & dz ) {
    dx = dir % 3 - 1;
    dy = ( dir / 3 ) % 3 - 1;
    dz = dir / 9 - 1;
}

/**
 * @brief Number of edge tiles in a given direction
 * 
 * @param dir       Direction index (0 to 26)
 * @param ntiles    Local number of tiles
 * @return int      Number of edge tiles (0 for the local direction)
 */
__host__ __device__
inline constexpr int edge_ntiles( const int dir, const int3 ntiles ) {
    if ( dir == local_dir ) return 0;
    int dx = 0, dy = 0, dz = 0;
    edge_shift_dir( dir, dx, dy, dz );
    int size = 1;
    if ( dx == 0 ) size *= ntiles.x;
    if ( dy == 0 ) size *= ntiles.y;
    if ( dz == 0 ) size *= ntiles.z;
    return size;
}

/**
 * @brief Position of the first edge tile of a given direction, relative to
 *        the start of the edge tiles
 * 
 * @param dir       Direction index (0 to 26, not 13)
 * @param ntiles    Local number of tiles
 * @return int      Position of first edge tile
 */
__host__ __device__
inline constexpr int edge_tile_start( const int dir, const int3 ntiles ) {
    int start = 0;
    for( int d = 0; d < dir; d++ ) start += edge_ntiles( d, ntiles );
    return start;
}

/**
 * @brief Direction of an edge tile
 * 
 * @param edge_idx  Edge tile index, relative to the start of the edge tiles
 * @param ntiles    Local number of tiles
 * @return int      Direction index
 */
__host__ __device__
inline constexpr int edge_tile_dir( const int edge_idx, const int3 ntiles ) {
    int start = 0;
    for( int d = 0; d < ndir; d++ ) {
        start += edge_ntiles( d, ntiles );
        if ( edge_idx < start ) return d;
    }
    return ndir;
}

/**
 * @brief Index of a tile within the edge tiles of a direction
 * 
 * @note Uses the tile coordinates along the directions with a 0 shift,
 *       x varying fastest
 * 
 * @param coords    Tile coordinates
 * @param dir       Direction index
 * @param ntiles    Local number of tiles
 * @return int      Index within the edge tiles of `dir`
 */
__host__ __device__
inline constexpr int edge_index( const int3 coords, const int dir, const int3 ntiles ) {
    int dx = 0, dy = 0, dz = 0;
    edge_shift_dir( dir, dx, dy, dz );
    int k = 0, stride = 1;
    if ( dx == 0 ) { k += coords.x * stride; stride *= ntiles.x; }
    if ( dy == 0 ) { k += coords.y * stride; stride *= ntiles.y; }
    if ( dz == 0 ) { k += coords.z * stride; }
    return k;
}

/**
 * @brief Checks if there is a communication boundary in the given direction
 * 
 * @param dir           Direction index
 * @param local_bnd     Local node boundary types
 * @return true         All boundaries crossed in this direction are
 *                      communication boundaries
 */
__host__ __device__
inline bool edge_dir_comm( const int dir, part3d::bnd_type const local_bnd ) {
    int dx = 0, dy = 0, dz = 0;
    part3d::edge_shift_dir( dir, dx, dy, dz );

    if ( dx < 0 && local_bnd.x.lower != part3d::bnd_t::comm ) return false;
    if ( dx > 0 && local_bnd.x.upper != part3d::bnd_t::comm ) return false;
    if ( dy < 0 && local_bnd.y.lower != part3d::bnd_t::comm ) return false;
    if ( dy > 0 && local_bnd.y.upper != part3d::bnd_t::comm ) return false;
    if ( dz < 0 && local_bnd.z.lower != part3d::bnd_t::comm ) return false;
    if ( dz > 0 && local_bnd.z.upper != part3d::bnd_t::comm ) return false;

    return true;
}

/**
 * @brief Flat index of a local tile
 */
__host__ __device__
inline constexpr int local_tid( const int3 coords, const int3 ntiles ) {
    return ( coords.z * ntiles.y + coords.y ) * ntiles.x + coords.x;
}

/**
 * @brief Coordinates of a local tile from its flat index
 */
__host__ __device__
inline constexpr int3 tile_coords( const int tid, const int3 ntiles ) {
    return int3{ tid % ntiles.x, ( tid / ntiles.x ) % ntiles.y, tid / ( ntiles.x * ntiles.y ) };
}

/**
 * @brief Gets the tile id (local or edge) from tile coordinates
 * 
 * @note Coordinates may be outside the local tile range by at most 1 in
 *       each direction. Local periodic boundaries are applied first;
 *       coordinates still outside the local range map to the edge tiles of
 *       the corresponding direction (if it is a communication direction).
 * 
 * @param coords        Tile coordinates
 * @param ntiles        Local number of tiles
 * @param local_bnd     Local node boundary types
 * @return int          Tile id, or -1 if there is no tile at these
 *                      coordinates (non-periodic global boundary)
 */
__host__ __device__
inline int tid_coords( int3 coords, int3 const ntiles, part3d::bnd_type const local_bnd ) {

    // Local (non-parallel) periodic wrap
    if ( local_bnd.x.lower == part3d::bnd_t::periodic ) {
        if      ( coords.x < 0 )         coords.x += ntiles.x;
        else if ( coords.x >= ntiles.x ) coords.x -= ntiles.x;
    }
    if ( local_bnd.y.lower == part3d::bnd_t::periodic ) {
        if      ( coords.y < 0 )         coords.y += ntiles.y;
        else if ( coords.y >= ntiles.y ) coords.y -= ntiles.y;
    }
    if ( local_bnd.z.lower == part3d::bnd_t::periodic ) {
        if      ( coords.z < 0 )         coords.z += ntiles.z;
        else if ( coords.z >= ntiles.z ) coords.z -= ntiles.z;
    }

    // Edge (communication with other nodes) shift
    const int dx  = ( coords.x >= ntiles.x ) - ( coords.x < 0 );
    const int dy  = ( coords.y >= ntiles.y ) - ( coords.y < 0 );
    const int dz  = ( coords.z >= ntiles.z ) - ( coords.z < 0 );
    const int dir = part3d::edge_dir_shift( dx, dy, dz );

    // Local tile
    if ( dir == local_dir ) return local_tid( coords, ntiles );

    // No neighbor in this direction
    if ( ! part3d::edge_dir_comm( dir, local_bnd ) ) return -1;

    return ntiles.x * ntiles.y * ntiles.z +             // base
           part3d::edge_tile_start( dir, ntiles ) +     // direction
           part3d::edge_index( coords, dir, ntiles );   // position
}

/**
 * @brief Gets the local tile on the edge of the local grid that matches
 *        edge tile `k` of direction `dir`
 * 
 * @note This is the tile that receives particles coming from the neighbor
 *       in direction `dir`, from that neighbor's edge tile `k` (of the
 *       opposite direction)
 * 
 * @param dir       Direction index
 * @param k         Index within the edge tiles of `dir`
 * @param ntiles    Local number of tiles
 * @return int      Local tile id
 */
__host__ __device__
inline constexpr int local_edge_tid( const int dir, int k, const int3 ntiles ) {
    int dx = 0, dy = 0, dz = 0;
    part3d::edge_shift_dir( dir, dx, dy, dz );

    int3 c{ 0, 0, 0 };
    if ( dx == 0 ) { c.x = k % ntiles.x; k /= ntiles.x; } else c.x = ( dx > 0 ) ? ntiles.x - 1 : 0;
    if ( dy == 0 ) { c.y = k % ntiles.y; k /= ntiles.y; } else c.y = ( dy > 0 ) ? ntiles.y - 1 : 0;
    if ( dz == 0 ) { c.z = k;                           } else c.z = ( dz > 0 ) ? ntiles.z - 1 : 0;

    return local_tid( c, ntiles );
}

/**
 * @brief Number of edge tiles (all directions)
 *
 * @param ntiles    Local number of tiles
 * @return int      Number of edge tiles
 */
__host__ __device__
inline constexpr int msg_tiles( const uint3 ntiles ) {
    return  2 * ( ntiles.y * ntiles.z +         // x faces
                  ntiles.x * ntiles.z +         // y faces
                  ntiles.x * ntiles.y ) +       // z faces
            4 * ( ntiles.x +                    // edges along x
                  ntiles.y +                    // edges along y
                  ntiles.z ) +                  // edges along z
            8;                                  // corners
}

/**
 * @brief Number of local tiles
 */
__host__ __device__
inline constexpr int local_tiles( const uint3 ntiles ) {
    return ntiles.x * ntiles.y * ntiles.z;
}

/**
 * @brief Number of local and edge tiles
 */
__host__ __device__
inline constexpr int all_tiles( const uint3 ntiles ) {
    return local_tiles( ntiles ) + msg_tiles( ntiles );
}

} // namespace part3d
