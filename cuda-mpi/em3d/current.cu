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


/**
 * @brief Filter passes for the fused x filter kernel (kernel argument)
 */
struct filter_x_passes {
    int n;
    float a[ current::filter_x_max_passes ];
    float b[ current::filter_x_max_passes ];
    float c[ current::filter_x_max_passes ];
};

/**
 * @brief Copy the tile columns read by the fused x filter of the
 *        neighbouring tiles to a scratch buffer
 *
 * For P passes the fused filter of tile t reads x columns -P .. nx + P. The
 * columns -1 .. nx + 1 are in the tile buffer (guard cells included), the
 * others are read from the neighbours' edge columns, stored by this kernel
 * for the rows iy = 0 .. ny, iz = 0 .. nz (first upper y / z guard cells
 * included), 2 (P - 1) values per row:
 *
 *  j = 0 .. P-2:       column nx - P + j, read as columns -P .. -2 by the
 *                      upper x neighbour
 *  j = P-1 .. 2P-3:    column j - P + 3 (2 .. P), read as columns
 *                      nx + 2 .. nx + P by the lower x neighbour
 *
 * @note Launch with grid( local_ntiles.x, local_ntiles.y, local_ntiles.z ),
 *       only for P > 1. The fused filter writes the tile buffers, so the
 *       neighbours' values can not be read from the grid in the same kernel.
 *
 * @param J_grid    Current grid
 * @param strips    Scratch buffer, 2 (P - 1) (ny + 1) (nz + 1) values per tile
 * @param P         Number of passes, 1 < P < nx
 */
__global__
void current_filter_x_strips( const grid::tiled3d_vec3_view<float> J_grid,
    float3 * __restrict__ strips, int const P ) {

    const uint3 tile_idx = make_uint3( blockIdx.x, blockIdx.y, blockIdx.z );
    const int tid     = J_grid.tile_id( tile_idx.x, tile_idx.y, tile_idx.z );
    const int nx      = J_grid.tile_dims.x;
    const int ny1     = J_grid.tile_dims.y + 1;
    const int nrows   = ny1 * ( J_grid.tile_dims.z + 1 );
    const int ws      = 2 * P - 2;
    const int ystride = J_grid.tile_ystride();
    const int zstride = J_grid.tile_zstride();

    float3 const * __restrict__ J = J_grid.tile_data( tile_idx );
    float3 * __restrict__ s = & strips[ tid * ws * nrows ];

    for( int idx = gpu::block::thread_rank(); idx < ws * nrows; idx += gpu::block::num_threads() ) {
        const int r  = idx / ws;
        const int j  = idx % ws;
        const int ix = ( j < P - 1 ) ? nx - P + j : j - P + 3;
        s[ idx ] = J[ ( r % ny1 ) * ystride + ( r / ny1 ) * zstride + ix ];
    }
}

/**
 * @brief Fused x filter, all passes in shared memory
 *
 * Gives the same result (bit for bit) as one kernel3_x() pass per kernel,
 * with the guard cells and the wall images updated between passes (see
 * current::apply_filter()). With a single rank along x each tile row is a
 * section of a global row, g = g0 + ix, and the per pass algorithm is:
 *
 *  - every pass computes g = 0 .. NX (the first upper guard cell, ext)
 *  - periodic x: the guard cells g = -1, NX, NX + 1 are copies of
 *    g = NX - 1, 0, 1, i.e. a periodic convolution
 *  - open x: g = -1 and g = NX + 1 are left unchanged
 *  - pec / pmc x walls: the x wall images (current_bc<0>()) are set after
 *    every pass
 *
 * The tile window, x columns -P .. nx + P (P passes) on the rows
 * iy = 0 .. ny, iz = 0 .. nz (ext), is loaded to shared memory and every
 * pass is computed on columns 1 - P .. nx + P - 1, clipped to 0 .. NX at
 * non periodic x boundaries. Columns within p of the window edges are wrong
 * after pass p, but these are never read for the columns 0 .. nx stored at
 * the end. The other rows (iy = -1, ny + 1 or iz = -1, nz + 1) are not read
 * by an x pass and are not modified. The y / z wall images on the window
 * rows (pec tangential components zeroed on the wall nodes, normal
 * component images on the upper guard rows) are mapped to the same images
 * by an x pass (linear, ±1 factors are exact).
 *
 * @note The y / z guard cells, wall images and the x guard cells of
 *       internal tile boundaries must be updated afterwards: copy_to_gc()
 *       and process_bc( false ).
 *
 * @note Launch with grid( local_ntiles.x, local_ntiles.y, local_ntiles.z ),
 *       a single rank along x, 0 < P < nx, and
 *       2 (nx + 2P + 1)(ny + 1)(nz + 1) float3 values of dynamic shared
 *       memory.
 *
 * @param J_grid    Current grid, guard cells and images valid on entry
 * @param strips    Edge columns of all tiles (current_filter_x_strips()),
 *                  not used if P = 1
 * @param passes    Filter passes
 * @param local_bc  Local rank boundary conditions
 */
__global__
void current_filter_x( const grid::tiled3d_vec3_view<float> J_grid,
    float3 const * __restrict__ strips, const filter_x_passes passes,
    const current::bc_type local_bc ) {

    auto * shm = gpu::block::shared_mem< float3 >();

    const uint3 tile_idx = make_uint3( blockIdx.x, blockIdx.y, blockIdx.z );
    const int P       = passes.n;
    const int nx      = J_grid.tile_dims.x;
    const int ntx     = J_grid.local_ntiles.x;
    const int ny1     = J_grid.tile_dims.y + 1;
    const int nrows   = ny1 * ( J_grid.tile_dims.z + 1 );   // rows iy = 0 .. ny, iz = 0 .. nz
    const int W       = nx + 2 * P + 1;                     // columns -P .. nx + P
    const int ws      = 2 * P - 2;
    const int ystride = J_grid.tile_ystride();
    const int zstride = J_grid.tile_zstride();

    float3 * A = & shm[ 0 ];
    float3 * B = & shm[ W * nrows ];

    // Neighbouring tiles along x (all on this rank)
    const bool periodic = ( local_bc.x.lower == current::bc::periodic );
    const int tx  = tile_idx.x;
    const int lnb = ( tx > 0       ) ? tx - 1 : ( periodic ? ntx - 1 : -1 );
    const int unb = ( tx < ntx - 1 ) ? tx + 1 : ( periodic ? 0       : -1 );

    float3 * __restrict__ J = J_grid.tile_data( tile_idx );
    float3 const * lstrip = ( ws > 0 && lnb >= 0 ) ?
        & strips[ J_grid.tile_id( lnb, tile_idx.y, tile_idx.z ) * ws * nrows ] : nullptr;
    float3 const * ustrip = ( ws > 0 && unb >= 0 ) ?
        & strips[ J_grid.tile_id( unb, tile_idx.y, tile_idx.z ) * ws * nrows ] : nullptr;

    // Load the window to both buffers, values beyond a non periodic edge are never used
    for( int idx = gpu::block::thread_rank(); idx < W * nrows; idx += gpu::block::num_threads() ) {
        const int r  = idx / W;
        const int ix = idx % W - P;
        float3 v = make_float3( 0, 0, 0 );
        if ( ix >= -1 && ix <= nx + 1 ) {
            v = J[ ( r % ny1 ) * ystride + ( r / ny1 ) * zstride + ix ];
        } else if ( ix < -1 ) {
            if ( lstrip ) v = lstrip[ r * ws + ix + P ];
        } else {
            if ( ustrip ) v = ustrip[ r * ws + ix - nx + P - 3 ];
        }
        A[ idx ] = v;
        B[ idx ] = v;
    }

    // Columns computed by every pass
    int lo = 1 - P;
    int hi = nx + P - 1;
    if ( ! periodic ) {
        const int g0 = tx * nx;
        const int NX = ntx * nx;
        if ( lo < -g0 )     lo = -g0;
        if ( hi > NX - g0 ) hi = NX - g0;
    }
    const int w = hi - lo + 1;

    // x walls on this tile (P < nx, so only the edge tiles hold wall nodes)
    const auto xl = ( tx == 0 ) ? local_bc.x.lower : current::bc::none;
    const auto xu = ( tx == ntx - 1 ) ? local_bc.x.upper : current::bc::none;
    const bool wl = current_wall::is_conducting( xl );
    const bool wu = current_wall::is_conducting( xu );

    gpu::block::sync();

    for( int p = 0; p < P; p++ ) {
        const float a = passes.a[p];
        const float b = passes.b[p];
        const float c = passes.c[p];

        // Same expression as grid::kernel::tiled3d::kernel3()
        for( int idx = gpu::block::thread_rank(); idx < w * nrows; idx += gpu::block::num_threads() ) {
            const int r = idx / w;
            const int k = r * W + idx % w + lo + P;
            B[ k ] = A[ k - 1 ] * a +
                     A[ k     ] * b +
                     A[ k + 1 ] * c;
        }

        gpu::block::sync();

        // x wall images (current_bc<0>())
        if ( wl || wu ) {
            for( int r = gpu::block::thread_rank(); r < nrows; r += gpu::block::num_threads() ) {
                if ( wl ) current_wall::lower_conducting<0>( & B[ r * W + P ], 1, xl, false );
                if ( wu ) current_wall::upper_conducting<0>( & B[ r * W + P + nx ], 1, xu, false );
            }
            gpu::block::sync();
        }

        float3 * tmp = A; A = B; B = tmp;
    }

    // Store columns 0 .. nx on the window rows
    for( int idx = gpu::block::thread_rank(); idx < ( nx + 1 ) * nrows; idx += gpu::block::num_threads() ) {
        const int r  = idx / ( nx + 1 );
        const int ix = idx % ( nx + 1 );
        J[ ( r % ny1 ) * ystride + ( r / ny1 ) * zstride + ix ] = A[ r * W + ix + P ];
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
 * @brief Shared memory needed by the fused x filter kernel (bytes)
 */
std::size_t current::filter_x_shm() const {
    const auto P = filter.get_passes().size();
    const auto tile_dims = J -> tile_dims;
    return 2 * ( tile_dims.x + 2 * P + 1 ) * ( tile_dims.y + 1 ) * ( tile_dims.z + 1 ) * sizeof( float3 );
}

bool current::filter_fused() const {

    if ( filter_by_pass ) return false;
    if ( filter.get_dirs() != filter::axis::x ) return false;

    const auto P = filter.get_passes().size();
    if ( P < 1 || P > static_cast<std::size_t>( filter_x_max_passes ) ) return false;

    // The edge tiles must hold all the physical x boundaries in their window
    if ( P >= J -> tile_dims.x ) return false;

    // All x neighbours must be local
    if ( J -> get_part().dims.x != 1 ) return false;

    if ( filter_shm_limit == 0 ) filter_shm_limit = gpu::block::shared_mem_size();
    return filter_x_shm() <= filter_shm_limit;
}

/**
 * @brief All passes of the x filter in a single kernel
 *
 * @note Guard cells and images must be valid on entry. The y / z guard
 *       cells, the x guard cells of internal tile boundaries and the images
 *       must be updated afterwards (copy_to_gc(), process_bc( false )).
 */
void current::apply_filter_x_fused() {

    auto const & fp = filter.get_passes();
    const int P = fp.size();

    kernel::filter_x_passes passes;
    passes.n = P;
    for( int k = 0; k < P; k++ ) {
        passes.a[k] = fp[k].a;
        passes.b[k] = fp[k].b;
        passes.c[k] = fp[k].c;
    }

    const uint3 ntiles    = J -> get_local_ntiles();
    const uint3 tile_dims = J -> tile_dims;
    const dim3 grid( ntiles.x, ntiles.y, ntiles.z );
    const dim3 block( 256 );

    // Edge columns of all tiles
    const std::size_t nstrip = static_cast<std::size_t>( 2 * P - 2 ) * ( tile_dims.y + 1 ) * ( tile_dims.z + 1 ) *
        ntiles.x * ntiles.y * ntiles.z;
    float3 * const scratch = ( P > 1 ) ?
        reinterpret_cast< float3 * >( filter_scratch.get( nstrip * sizeof( float3 ) ) ) : nullptr;

    if ( P > 1 ) kernel::current_filter_x_strips <<< grid, block >>> ( J -> view(), scratch, P );

    const std::size_t shm_size = filter_x_shm();
    gpu::block::set_shmem_size( kernel::current_filter_x, shm_size );
    kernel::current_filter_x <<< grid, block, shm_size >>> ( J -> view(), scratch, passes, local_bc );
}

/**
 * @brief Apply the digital filter
 *
 * @note For a filter along x, all passes are done in a single kernel (plus
 *       a kernel copying the tile edge columns, see
 *       kernel::current_filter_x()) if filter_fused() is true, followed by
 *       a final guard cell / image update.
 *
 * @note Otherwise (several ranks along x, too many passes for the tile
 *       size or shared memory), one kernel per pass is used. The passes do
 *       not read the y / z guard cells, so only the x guard cells are
 *       updated between passes (copy_to_gc_x()), plus the wall images if
 *       there are x walls, and the y / z guard cells and images are only set
 *       after the last pass. This gives the same result as updating all
 *       guard cells and setting the images after every pass
 *       (filter::digital::apply(), used for the other directions and with
 *       filter_by_pass):
 *       - The first upper y / z guard rows (computed by every pass,
 *         upper_ext) are computed from the same values as the first rows of
 *         the tiles above (their x guard cells come from the x neighbour's
 *         guard rows, themselves equal to the first rows of the tiles
 *         above), so they already hold the values the y / z guard cell
 *         update would copy.
 *       - The y / z wall images on the rows read by an x pass (pec
 *         tangential components zeroed on the wall nodes, normal component
 *         images on the upper guard rows) are mapped to the same images by
 *         an x pass (linear, ±1 factors are exact).
 *       - The x wall images, in the x guard cells, are read by the next pass
 *         and are still set after every pass.
 */
void current::apply_filter() {

    auto const & passes = filter.get_passes();
    if ( passes.empty() ) return;

    if ( filter_by_pass || filter.get_dirs() != filter::axis::x ) {
        // Every filter pass ends with copy_to_gc(), which leaves physical
        // edge guard cells untouched, so the image currents at walls are
        // refreshed after each pass
        filter.apply( *J, true, [this]{ process_bc( false ); } );
        return;
    }

    if ( filter_fused() ) {
        apply_filter_x_fused();
    } else {
        bool const x_walls = is_conducting( local_bc.x.lower ) || is_conducting( local_bc.x.upper );

        for( size_t k = 0; k < passes.size(); k++ ) {
            auto const & p = passes[k];
            J -> kernel3_x( p.a, p.b, p.c, true, false );

            if ( k + 1 < passes.size() ) {
                // Only the x guard cells (and x wall images) are read by the next pass
                J -> copy_to_gc_x();
                if ( x_walls ) process_bc( false );
            }
        }
    }

    // Update all guard cells and images
    J -> copy_to_gc();
    process_bc( false );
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

    // Apply filtering (refreshing the wall images after every pass)
    apply_filter();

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
