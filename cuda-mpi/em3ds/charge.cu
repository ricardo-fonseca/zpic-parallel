#include "charge.hpp"
#include "core/gpu.cuh"

namespace em3ds {

/**
 * @brief Advance charge density to next iteration
 *
 * Adds up charge deposited on guard cells, adds the neutralizing background,
 * transforms to k-space and filters the result.
 *
 */
void charge::advance() {

    // Add up charge deposited on guard cells (all boundaries are periodic)
    rho -> add_from_gc( );

    // Add neutralizing background
    // This is preferable to initializing rho to this value before charge deposition
    // because it leads to less roundoff errors
    if ( neutral ) rho -> add( *neutral );

    // Calculate frho
    fft_forward -> transform( *frho, *rho );

    // Filter charge (k-space only, rho is left unfiltered)
    filter -> apply( *frho );

    // Advance iteration count
    iter++;
}

/**
 * @brief Save charge density data to diagnostic file
 *
 * @param quant     Which quantity to save
 */
void charge::save( const quantity quant ) {

    if ( quant != quantity::rho ) util::fatal( "Invalid charge quantity selected" );

    zdf::grid_axis axis[3];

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

    zdf::grid_info info = {
        .name = (char *) "rho",
        .label = (char *) "\\rho",
        .units = (char *) "e \\omega_n^2 / c",
        .axis = axis
    };

    zdf::iteration iteration = {
        .n = iter,
        .t = iter * dt,
        .time_units = (char *) "1/\\omega_n"
    };

    rho -> save( info, iteration, "CHARGE" );
}

} // namespace em3ds
