#pragma once

/**
 * @file bnd_type.hpp
 * @brief Local node boundary types for tiled particle buffers
 *
 * @details The boundary type values (`bnd_t`) are shared by all dimensions;
 *          each dimension defines its own `bnd_type` (lower / upper boundary
 *          type for each direction).
 */

#include <string>
#include "../core/bounds.hpp"

namespace part {

/**
 * @brief Local node boundary type values
 *
 */
struct bnd_t {
    enum type { none = 0, periodic, comm };

    /**
     * @brief Name of boundary type
     *
     * @param t                 Boundary type
     * @return std::string      Name of boundary type
     */
    static std::string name( const type t ) {
        switch( t ) {
            case none:      return "none";
            case periodic:  return "periodic";
            case comm:      return "comm";
        }
        return "-";
    }
};

}

namespace part2d {

/// @brief Local node boundary type values
using bnd_t = part::bnd_t;

/**
 * @brief Local boundary type (2D)
 *
 */
using bnd_type = bounds_2d<bnd_t::type>;

}

namespace part3d {

/// @brief Local node boundary type values
using bnd_t = part::bnd_t;

/**
 * @brief Local boundary type (3D)
 *
 */
using bnd_type = bounds_3d<bnd_t::type>;

}
