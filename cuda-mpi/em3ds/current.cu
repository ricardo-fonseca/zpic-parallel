#include "current.hpp"
#include "kspace.hpp"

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
 * @param quant     Which quantity to save (j or fj)
 * @param jc        Current component to save
 */
void current::save( const quantity quant, const fcomp::cart jc ) {

    std::string vfname;     // Dataset name
    std::string vflabel;    // Dataset label (for plots)

    switch ( quant ) {
        case quantity::j :
            vfname = "J";
            vflabel = "J_";
            break;
        case quantity::fj :
            vfname = "fJ";
            vflabel = "\\mathcal{F}\\,J_";
            break;
        default:
            util::fatal( "Invalid current quantity selected" );
    }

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
    if ( quant == quantity::j ) real_axes( axis, box );
    else kspace_axes( axis, fJ -> get_global_dims(), box );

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

    if ( quant == quantity::j ) {
        J -> save( jc, info, iteration, "CURRENT" );
    } else {
        grid::fft::kspace_save( *fJ, jc, info, iteration, "CURRENT" );
    }
}

} // namespace em3ds
