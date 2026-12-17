#include "current.hpp"

namespace em2ds {

/**
 * @brief Advance electric current to next iteration
 * 
 * Adds up current deposited on guard cells, transforms to k-space and
 * filters the result.
 * 
 */
void current::advance() {

    // Add up current deposited on guard cells (periodic boundaries, or
    // dropped beyond non-periodic edges, see current::bc)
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

    grid::tiled2d_vec3<float> * f = nullptr;
    grid::flat2d_xyz<current::complex_t> * cf = nullptr;

    switch (quant) {
        case quantity::j :
            f = J;
            vfname = "J";
            vflabel = "J_";
            break;
        case quantity::fj :
            cf = fJ;
            vfname = "fJ";
            vflabel = "\\mathcal{F}\\,J_";
            break;
        default:
            util::fatal( "Invalid field type selected" );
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

    zdf::grid_info info = {
        .name = (char *) vfname.c_str(),
        .ndims = 2,
        .label = (char *) vflabel.c_str(),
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

        f -> save( jc, info, iteration, "CURRENT" );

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
            .min = - dk.y * ( nky / 2 ),
            .max =   dk.y * ( (nky - 1) / 2 ),
            .label = (char *) "k_y",
            .units = (char *) "\\omega_n/c"
        };

        info.axis = axis;

        grid::fft::kspace_save( *cf, jc, info, iteration, "CURRENT" );
    }
}

} // namespace em2ds
