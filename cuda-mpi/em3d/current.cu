#include "current.hpp"

#include <string>

namespace em3d {

namespace kernel {

namespace current_wall {


/**
 * @brief Lower wall (pec / pmc) boundary condition for one line of cells
 *
 * The wall sits on node 0. Layout along the line normal to the wall
 * (stride s):
 *
 *  p[-s]   normal: -1/2  tangential: -1 (guard)
 *  p[ 0]   normal: +1/2  tangential: wall node
 *  p[+s]   normal: +3/2  tangential: +1
 *
 * Fold (particle reflection, same for pec and pmc): the current deposited
 * beyond the wall is mirrored into the domain, with the normal component
 * reversed. The deposit on the wall node is its own mirror and is unchanged.
 * pec_absorbing walls skip the fold: the current deposited beyond the wall
 * is overwritten by the image values below.
 *
 * Images (wall type dependent):
 *  pec - opposite sign image charges: normal J even, tangential J odd, so
 *        the tangential J on the wall node is 0
 *  pmc - same sign image charges: normal J odd, tangential J even, so the
 *        tangential J on the wall node is doubled (fold step only)
 *
 * @tparam axis     Wall normal direction (0 - x, 1 - y, 2 - z)
 * @param p         Pointer to the wall node
 * @param s         Stride along the line normal to the wall
 * @param type      Wall type (pec, pmc or pec_absorbing)
 * @param fold      Fold guard cell current and correct wall node (once per step)
 */
template< int axis >
__device__ void lower_conducting( float3 * const p, int const s, current::bc::type const type, bool const fold ) {
    constexpr int a1 = ( axis + 1 ) % 3;
    constexpr int a2 = ( axis + 2 ) % 3;

    // pec_absorbing walls use pec images, but particles are not reflected
    const bool pec     = ( type != current::bc::pmc );
    const bool reflect = ( type != current::bc::pec_absorbing );

    if ( fold ) {
        if ( reflect ) {
            comp<axis>( p[ 0 ] ) -= comp<axis>( p[ -s ] );
            comp<a1>  ( p[ s ] ) += comp<a1>  ( p[ -s ] );
            comp<a2>  ( p[ s ] ) += comp<a2>  ( p[ -s ] );
        }

        if ( ! pec ) {
            comp<a1>( p[ 0 ] ) *= 2;
            comp<a2>( p[ 0 ] ) *= 2;
        }
    }

    if ( pec ) {
        comp<a1>( p[ 0 ] ) = 0;
        comp<a2>( p[ 0 ] ) = 0;
    }

    const float pn = pec ? +1.0f : -1.0f;   // normal component parity
    const float pt = -pn;                   // tangential component parity

    comp<axis>( p[ -s ] ) = pn * comp<axis>( p[ 0 ] );
    comp<a1>  ( p[ -s ] ) = pt * comp<a1>  ( p[ s ] );
    comp<a2>  ( p[ -s ] ) = pt * comp<a2>  ( p[ s ] );
}

/**
 * @brief Upper wall (pec / pmc) boundary condition for one line of cells
 *
 * The wall sits on node n (first upper guard cell). Layout along the line
 * normal to the wall (stride s):
 *
 *  p[-2s]  normal: n-3/2         tangential: n-2
 *  p[ -s]  normal: n-1/2         tangential: n-1
 *  p[  0]  normal: n+1/2 (guard) tangential: wall node (guard)
 *  p[ +s]  normal: n+3/2 (guard) tangential: n+1 (guard)
 *
 * See lower_conducting() for the fold / image rules.
 *
 * @tparam axis     Wall normal direction (0 - x, 1 - y, 2 - z)
 * @param p         Pointer to the wall node
 * @param s         Stride along the line normal to the wall
 * @param type      Wall type (pec, pmc or pec_absorbing)
 * @param fold      Fold guard cell current and correct wall node (once per step)
 */
template< int axis >
__device__ void upper_conducting( float3 * const p, int const s, current::bc::type const type, bool const fold ) {
    constexpr int a1 = ( axis + 1 ) % 3;
    constexpr int a2 = ( axis + 2 ) % 3;

    // pec_absorbing walls use pec images, but particles are not reflected
    const bool pec     = ( type != current::bc::pmc );
    const bool reflect = ( type != current::bc::pec_absorbing );

    if ( fold ) {
        if ( reflect ) {
            comp<axis>( p[  -s  ] ) -= comp<axis>( p[ 0 ] );
            comp<axis>( p[ -2*s ] ) -= comp<axis>( p[ s ] );
            comp<a1>  ( p[  -s  ] ) += comp<a1>  ( p[ s ] );
            comp<a2>  ( p[  -s  ] ) += comp<a2>  ( p[ s ] );
        }

        if ( ! pec ) {
            comp<a1>( p[ 0 ] ) *= 2;
            comp<a2>( p[ 0 ] ) *= 2;
        }
    }

    if ( pec ) {
        comp<a1>( p[ 0 ] ) = 0;
        comp<a2>( p[ 0 ] ) = 0;
    }

    const float pn = pec ? +1.0f : -1.0f;   // normal component parity
    const float pt = -pn;                   // tangential component parity

    comp<axis>( p[ 0 ] ) = pn * comp<axis>( p[  -s  ] );
    comp<axis>( p[ s ] ) = pn * comp<axis>( p[ -2*s ] );
    comp<a1>  ( p[ s ] ) = pt * comp<a1>  ( p[  -s  ] );
    comp<a2>  ( p[ s ] ) = pt * comp<a2>  ( p[  -s  ] );
}

/**
 * @brief Check if boundary condition is a conducting wall
 */
__device__ inline bool is_conducting( current::bc::type t ) {
    return t == current::bc::pec || t == current::bc::pmc || t == current::bc::pec_absorbing;
}

} // namespace current_wall

/**
 * @brief Wall (pec / pmc) boundary conditions for the current density along
 *        one direction
 *
 * @details The walls sit on node 0 (lower) and on node tile_dims (upper,
 *          first upper guard cell) along `axis`, see lower_conducting() /
 *          upper_conducting().
 *
 * @note All extended lines (including the guard cells along the other two
 *       directions) are processed. The directions must be processed one
 *       after the other (any order): all operations are linear and act
 *       identically on every line, so the operations along different
 *       directions commute where they overlap (edges / corners), which
 *       gives the correct values for particles crossing 2 or 3 walls. The
 *       guard cells of internal tiles are copies of neighbour tile / node
 *       data that receive the exact same operations, so they remain
 *       consistent.
 *
 * @note Launch with grid( 2, n1, n2 ): blockIdx.x selects the boundary
 *       (0 - lower, 1 - upper), blockIdx.y / blockIdx.z the tile along
 *       directions (axis+1)%3 and (axis+2)%3. Requires tile_dims >= 4 and
 *       gc.upper >= 2 along `axis` (checked in current::validate_bc()).
 *
 * @tparam axis         Wall normal direction (0 - x, 1 - y, 2 - z)
 * @param J_grid        View of tiled current grid
 * @param local_bc      Local rank boundary conditions
 * @param fold          See current::process_bc()
 */
template< int axis >
__global__
void current_bc(
    grid::tiled3d_vec3_view<float> J_grid,
    current::bc_type local_bc, bool const fold ) {


    constexpr int a1 = ( axis + 1 ) % 3;
    constexpr int a2 = ( axis + 2 ) % 3;

    const int bnd = blockIdx.x;

    const current::bc::type type = ( bnd == 0 ) ? comp<axis>( local_bc ).lower : comp<axis>( local_bc ).upper;
    if ( ! current_wall::is_conducting( type ) ) return;

    // Tile on the boundary
    uint3 tile_idx;
    comp<axis>( tile_idx ) = ( bnd == 0 ) ? 0 : comp<axis>( J_grid.local_ntiles ) - 1;
    comp<a1>( tile_idx ) = blockIdx.y;
    comp<a2>( tile_idx ) = blockIdx.z;

    // Strides along the wall normal and along the other two directions
    const int stride[3] = { 1, (int) J_grid.tile_ystride(), (int) J_grid.tile_zstride() };
    const int s  = stride[ axis ];
    const int s1 = stride[ a1 ];
    const int s2 = stride[ a2 ];

    // Wall position (lower: node 0, upper: node tile_dims, first upper guard cell)
    const int iwall = (int) comp<axis>( J_grid.gc ).lower +
                      ( ( bnd == 0 ) ? 0 : (int) comp<axis>( J_grid.tile_dims ) );

    float3 * const __restrict__ J0 = & J_grid.tile_buffer( tile_idx )[ iwall * s ];

    // Extended layer (including guard cells) along the other two directions
    const int ext1 = comp<a1>( J_grid.tile_ext_dims );
    const int ext2 = comp<a2>( J_grid.tile_ext_dims );

    for( int idx = gpu::block::thread_rank(); idx < ext1 * ext2; idx += gpu::block::num_threads() ) {
        float3 * const p = & J0[ ( idx % ext1 ) * s1 + ( idx / ext1 ) * s2 ];
        if ( bnd == 0 ) {
            current_wall::lower_conducting<axis>( p, s, type, fold );
        } else {
            current_wall::upper_conducting<axis>( p, s, type, fold );
        }
    }
}

} // namespace kernel

/**
 * @brief Apply wall (pec / pmc) boundary conditions on local physical edges
 *
 * @param fold  See current.hpp
 */
void current::process_bc( const bool fold ) {

    const dim3 block( 64 );
    const uint3 ntiles = J -> get_local_ntiles();

    // x boundaries
    if ( is_conducting( local_bc.x.lower ) || is_conducting( local_bc.x.upper ) ) {
        dim3 grid( 2, ntiles.y, ntiles.z );
        kernel::current_bc<0> <<< grid, block >>> ( J -> view(), local_bc, fold );
    }

    // y boundaries (must run after x boundaries, see kernel notes)
    if ( is_conducting( local_bc.y.lower ) || is_conducting( local_bc.y.upper ) ) {
        dim3 grid( 2, ntiles.z, ntiles.x );
        kernel::current_bc<1> <<< grid, block >>> ( J -> view(), local_bc, fold );
    }

    // z boundaries (must run after y boundaries, see kernel notes)
    if ( is_conducting( local_bc.z.lower ) || is_conducting( local_bc.z.upper ) ) {
        dim3 grid( 2, ntiles.x, ntiles.y );
        kernel::current_bc<2> <<< grid, block >>> ( J -> view(), local_bc, fold );
    }
}

/**
 * @brief Advance electric current to next iteration
 *
 * Adds up current deposited on guard cells, applies physical boundary
 * conditions and filters the result.
 *
 */
void current::advance() {

    // Add up current deposited on guard cells, then update guard cells
    J -> add_from_gc( );
    J -> copy_to_gc( );

    // Fold current deposited beyond walls back into the domain and set the
    // image currents
    process_bc( true );

    // Apply filtering. Every filter pass ends with copy_to_gc(), which leaves
    // physical edge guard cells untouched, so the image currents at walls
    // are refreshed after each pass
    filter -> apply( *J, true, [this]{ process_bc( false ); } );

    // Advance iteration count
    iter++;

    // Move simulation window if needed. The current grid holds no data across
    // iterations (it is zeroed before deposition), only the window position
    // needs updating
    if ( mov_window.needs_move( iter * dt ) )
        mov_window.advance();
}

/**
 * @brief Save electric current data to diagnostic file
 *
 * @param jc        Current component to save
 */
void current::save( const fcomp::cart jc ) const {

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
        .min = mov_window.motion(),
        .max = box.x + mov_window.motion(),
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

} // namespace em3d
