#include "current.hpp"

namespace em3ds {

/**
 * @brief Advance electric current density to next iteration
 *
 * Adds up current deposited on guard cells, transforms to k-space and
 * filters the result.
 *
 */
void current::advance() {

    // Add up current deposited on guard cells (all boundaries are periodic)
    J -> add_from_gc( );

    // Calculate fJ
    fft_forward -> transform( *fJ, *J );

    // Apply filtering (k-space only, J is left unfiltered)
    filter -> apply( *fJ );

    // Advance iteration count
    iter++;
}

/**
 * @brief Save electric current data to diagnostic file
 *
 * @param quant     Which quantity to save
 * @param jc        Current component to save
 */
void current::save( const quantity quant, const fcomp::cart jc ) {

    if ( quant != quantity::j ) util::fatal( "Invalid current quantity selected" );

    std::string vfname = "J";      // Dataset name
    std::string vflabel = "J_";    // Dataset label (for plots)

    switch ( jc ) {
        case( fcomp::x ) :
            vfname  += 'x';
            vflabel += 'x';
            break;
        case( fcomp::y ) :
            vfname  += 'y';
            vflabel += 'y';
            break;
        case( fcomp::z ) :
            vfname  += 'z';
            vflabel += 'z';
            break;
        default:
            util::fatal( "Invalid field component (fc) selected" );
    }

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
        .name = (char *) vfname.c_str(),
        .label = (char *) vflabel.c_str(),
        .units = (char *) "e \\omega_n^2 / c",
        .axis = axis
    };

    zdf::iteration iteration = {
        .n = iter,
        .t = iter * dt,
        .time_units = (char *) "1/\\omega_n"
    };

    J -> save( jc, info, iteration, "CURRENT" );
}

} // namespace em3ds
