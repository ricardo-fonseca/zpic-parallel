#include "charge.hpp"
#include "kspace.hpp"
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
 * @param quant     Which quantity to save (rho or frho)
 */
void charge::save( const quantity quant ) {

    zdf::iteration iteration = {
        .n = iter,
        .t = iter * dt,
        .time_units = (char *) "1/\\omega_n"
    };

    zdf::grid_axis axis[3];

    switch( quant ) {
    case quantity::rho: {
        real_axes( axis, box );
        zdf::grid_info info = {
            .name = (char *) "rho",
            .label = (char *) "\\rho",
            .units = (char *) "e \\omega_n^2 / c",
            .axis = axis
        };
        rho -> save( info, iteration, "CHARGE" );
        } break;
    case quantity::frho: {
        kspace_axes( axis, frho -> get_global_dims(), box );
        zdf::grid_info info = {
            .name = (char *) "frho",
            .label = (char *) "\\mathcal{F}\\,\\rho",
            .units = (char *) "e \\omega_n^2 / c",
            .axis = axis
        };
        grid::fft::kspace_save( *frho, info, iteration, "CHARGE" );
        } break;
    default:
        util::fatal( "Invalid charge quantity selected" );
    }
}

} // namespace em3ds
