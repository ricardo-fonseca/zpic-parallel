#include "charge.hpp"
#include "core/gpu.cuh"

namespace em2ds {

/**
 * @brief Advance charge density to next iteration
 * 
 * Adds up charge deposited on guard cells, adds the neutralizing
 * background, transforms to k-space and filters the result.
 * 
 */
void charge::advance() {

    // Add up charge deposited on guard cells (periodic boundaries, or
    // dropped beyond non-periodic edges, see charge::bc)
    rho ->  add_from_gc( );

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

    std::string name = "rho";      // Dataset name
    std::string label = "\\rho";    // Dataset label (for plots)

    grid::tiled2d<float> * f = nullptr;
    grid::flat2d<charge::complex_t> * cf = nullptr;

    switch (quant) {
        case quantity::rho :
            f = rho;
            name = "rho";
            label = "\\rho";
            break;
        case quantity::frho :
            cf = frho;
            name = "frho";
            label = "\\mathcal{F}\\,\\rho";
            break;
    }

    zdf::grid_info info = {
        .name = (char *) name.c_str(),
        .ndims = 2,
        .label = (char *) label.c_str(),
        .units = (char *) "e \\omega_n^2 / c",
    };

    zdf::iteration iteration = {
        .n = iter,
        .t = iter * dt,
        .time_units = (char *) "1/\\omega_n"
    };

    zdf::grid_axis axis[2];

    if ( f != nullptr ) {
        // Real field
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

        info.axis = axis;

        f -> save( info, iteration, "CHARGE" );

    } else {
        // Complex field
        // kx: 0 ... nx/2 (r2c half spectrum)
        // ky: kspace_save() rotates by ceil(ny/2) rows, so it runs from
        //     -floor(ny/2) to floor((ny-1)/2) modes
        const float2 dk = grid::fft::dk( box );
        const int nky = cf -> get_global_dims().y;

        axis[0] = zdf::grid_axis {
            .name = (char *) "kx",
            .min = 0.0,
            .max = (cf -> get_global_dims().x - 1) * dk.x,
            .label = (char *) "k_x",
            .units = (char *) "\\omega_n/c"
        };

        axis[1] = zdf::grid_axis {
            .name = (char *) "ky",
            .min =  - dk.y * ( nky / 2 ),
            .max =    dk.y * ( (nky - 1) / 2 ),
            .label = (char *) "k_y",
            .units = (char *) "\\omega_n/c"
        };

        info.axis = axis;

        grid::fft::kspace_save( *cf, info, iteration, "CHARGE");
    }
}

} // namespace em2ds
