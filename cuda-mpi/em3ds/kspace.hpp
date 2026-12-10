#pragma once

#include "grid/fft3d.cuh"

namespace em3ds {

/**
 * @brief Sets the axis metadata for k-space data saved with
 *        grid::fft::kspace_save()
 *
 * @note kx runs from 0 to nx/2 (r2c half spectrum); ky and kz are rotated
 *       by kspace_save() and run from -floor(n/2) to floor((n-1)/2) modes
 *
 * @param axis          (out) Axis metadata (3 values)
 * @param kglobal       Global k-space grid dimensions
 * @param box           Simulation box size
 */
inline void kspace_axes( zdf::grid_axis axis[3], const uint3 kglobal, const float3 box ) {

    const float3 dk = grid::fft::dk( box );
    const double2 ky = grid::fft::kspace_axis_range( kglobal.y, dk.y );
    const double2 kz = grid::fft::kspace_axis_range( kglobal.z, dk.z );

    axis[0] = zdf::grid_axis {
        .name = (char *) "kx",
        .min = 0.0,
        .max = ( kglobal.x - 1 ) * static_cast<double>( dk.x ),
        .label = (char *) "k_x",
        .units = (char *) "\\omega_n/c"
    };

    axis[1] = zdf::grid_axis {
        .name = (char *) "ky",
        .min = ky.x,
        .max = ky.y,
        .label = (char *) "k_y",
        .units = (char *) "\\omega_n/c"
    };

    axis[2] = zdf::grid_axis {
        .name = (char *) "kz",
        .min = kz.x,
        .max = kz.y,
        .label = (char *) "k_z",
        .units = (char *) "\\omega_n/c"
    };
}

/**
 * @brief Sets the axis metadata for real space data
 *
 * @param axis          (out) Axis metadata (3 values)
 * @param box           Simulation box size
 */
inline void real_axes( zdf::grid_axis axis[3], const float3 box ) {

    axis[0] = zdf::grid_axis {
        .name = (char *) "x",
        .min = 0.0,
        .max = box.x,
        .label = (char *) "x",
        .units = (char *) "c/\\omega_n"
    };

    axis[1] = zdf::grid_axis {
        .name = (char *) "y",
        .min = 0.0,
        .max = box.y,
        .label = (char *) "y",
        .units = (char *) "c/\\omega_n"
    };

    axis[2] = zdf::grid_axis {
        .name = (char *) "z",
        .min = 0.0,
        .max = box.z,
        .label = (char *) "z",
        .units = (char *) "c/\\omega_n"
    };
}

} // namespace em3ds
