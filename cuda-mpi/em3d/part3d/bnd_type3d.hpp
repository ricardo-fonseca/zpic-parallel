#pragma once

/**
 * @file bnd_type3d.hpp
 * @brief Particle boundary types for 3D tiled particle buffers
 * 
 * @note Development version, local to em3d (step 2). Will be merged with
 *       common/part/bnd_type.hpp when the generic 3D particle class is
 *       written.
 */

#include <string>
#include "core/bounds.hpp"

namespace part3d {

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

/**
 * @brief Local boundary type
 * 
 */
using bnd_type = bounds_3d<bnd_t::type>;

}
