#pragma once

/**
 * @file particles.hpp
 * @brief Particles (3D cartesian)
 * 
 * @note See common/part/particles3d_common.hpp for details. The cell index (int3 ix) is
 *       always included and must not be listed.
 */

#define PARTICLES_NAMESPACE part3d

#define PARTICLES_QUANTITIES( X ) \
    X( float3, x, "Position inside cell normalized to cell size [-0.5,0.5)" ) \
    X( float3, u, "Generalized velocity" )

#include "part/particles3d_common.hpp"
