#include "emf.hpp"

#include <iostream>
#include "grid/tiled3d_vec3.cuh"

#define opt_yee_block 256

namespace em3d {

namespace kernel {

/**
 * @brief B advance for Yee algorithm
 *
 * @details Updates B on cells [-1, tile_dims] along each direction, so that
 *          a full B/2 - E - B/2 step can be done on each tile with a single
 *          guard cell exchange (requires 1 lower and 2 upper guard cells),
 *          plus `ext` extra upper x cells (see yee_store())
 *
 * @param E         Pointer to 0,0,0 coordinate of E field
 * @param B         Pointer to 0,0,0 coordinate of B field
 * @param tile_dims Internal tile size
 * @param ystride   Stride for y coordinate
 * @param zstride   Stride for z coordinate
 * @param dt_dx     \Delta t / \Delta x (per direction)
 * @param ext       Extra upper x cell (0 or 1, see yee_store())
 */
__device__
void yee_b(
    float3 const * const __restrict__ E,
    float3 * const __restrict__ B,
    uint3 const tile_dims, int const ystride, int const zstride,
    float3 const dt_dx, int const ext = 0 )
{
    int const range_x = tile_dims.x + 2 + ext;
    int const range_y = tile_dims.y + 2;
    int const range_z = tile_dims.z + 2;

    for( int idx = gpu::block::thread_rank(); idx < range_z * range_y * range_x; idx += gpu::block::num_threads() ) {
        const int ix = -1 + idx % range_x;
        const int iy = -1 + ( idx / range_x ) % range_y;
        const int iz = -1 + idx / ( range_x * range_y );

        const int i = ix + iy * ystride + iz * zstride;

        // B -= dt * curl E
        B[ i ].x += ( - dt_dx.y * ( E[ i + ystride ].z - E[ i ].z )
                      + dt_dx.z * ( E[ i + zstride ].y - E[ i ].y ) );
        B[ i ].y += ( - dt_dx.z * ( E[ i + zstride ].x - E[ i ].x )
                      + dt_dx.x * ( E[ i + 1       ].z - E[ i ].z ) );
        B[ i ].z += ( - dt_dx.x * ( E[ i + 1       ].y - E[ i ].y )
                      + dt_dx.y * ( E[ i + ystride ].x - E[ i ].x ) );
    }
}

/**
 * @brief E advance for Yee algorithm ( no current )
 *
 * @details Updates E on cells [0, tile_dims+1] along each direction (see
 *          yee_b())
 *
 * @param E         Pointer to 0,0,0 coordinate of E field
 * @param B         Pointer to 0,0,0 coordinate of B field
 * @param tile_dims Internal tile size
 * @param ystride   Stride for y coordinate
 * @param zstride   Stride for z coordinate
 * @param dt_dx     \Delta t / \Delta x (per direction)
 */
__device__
void yee_e(
    float3 * const __restrict__ E,
    float3 const * const __restrict__ B,
    uint3 const tile_dims, int const ystride, int const zstride,
    float3 const dt_dx )
{
    int const range_x = tile_dims.x + 2;
    int const range_y = tile_dims.y + 2;
    int const range_z = tile_dims.z + 2;

    for( int idx = gpu::block::thread_rank(); idx < range_z * range_y * range_x; idx += gpu::block::num_threads() ) {
        const int ix = idx % range_x;
        const int iy = ( idx / range_x ) % range_y;
        const int iz = idx / ( range_x * range_y );

        const int i = ix + iy * ystride + iz * zstride;

        // E += dt * curl B
        E[ i ].x += ( + dt_dx.y * ( B[ i ].z - B[ i - ystride ].z )
                      - dt_dx.z * ( B[ i ].y - B[ i - zstride ].y ) );
        E[ i ].y += ( + dt_dx.z * ( B[ i ].x - B[ i - zstride ].x )
                      - dt_dx.x * ( B[ i ].z - B[ i - 1       ].z ) );
        E[ i ].z += ( + dt_dx.x * ( B[ i ].y - B[ i - 1       ].y )
                      - dt_dx.y * ( B[ i ].x - B[ i - ystride ].x ) );
    }
}

/**
 * @brief E advance for Yee algorithm, including current
 * 
 * @note Same as yee_e() with the additional - Δt J term. The current is
 *       read on the same (extended) range as E is updated, so the J guard
 *       cells must be valid (see current::advance()).
 *
 * @param E         Pointer to 0,0,0 coordinate of E field (shared memory)
 * @param B         Pointer to 0,0,0 coordinate of B field (shared memory)
 * @param tile_dims Internal tile size
 * @param ystride   Stride for y coordinate
 * @param zstride   Stride for z coordinate
 * @param J         Pointer to 0,0,0 coordinate of J (global memory)
 * @param J_ystride J stride for y coordinate
 * @param J_zstride J stride for z coordinate
 * @param dt_dx     Time step over cell size
 * @param dt        Time step
 */
__device__
void yeeJ_e(
    float3 * const __restrict__ E,
    float3 const * const __restrict__ B,
    uint3 const tile_dims, int const ystride, int const zstride,
    float3 const * const __restrict__ J, int const J_ystride, int const J_zstride,
    float3 const dt_dx, float const dt )
{
    int const range_x = tile_dims.x + 2;
    int const range_y = tile_dims.y + 2;
    int const range_z = tile_dims.z + 2;

    for( int idx = gpu::block::thread_rank(); idx < range_z * range_y * range_x; idx += gpu::block::num_threads() ) {
        const int ix = idx % range_x;
        const int iy = ( idx / range_x ) % range_y;
        const int iz = idx / ( range_x * range_y );

        const int i  = ix + iy * ystride + iz * zstride;
        const float3 j = J[ ix + iy * J_ystride + iz * J_zstride ];

        // E += dt * ( curl B - J )
        E[ i ].x += ( + dt_dx.y * ( B[ i ].z - B[ i - ystride ].z )
                      - dt_dx.z * ( B[ i ].y - B[ i - zstride ].y ) )
                    - dt * j.x;
        E[ i ].y += ( + dt_dx.z * ( B[ i ].x - B[ i - zstride ].x )
                      - dt_dx.x * ( B[ i ].z - B[ i - 1       ].z ) )
                    - dt * j.y;
        E[ i ].z += ( + dt_dx.x * ( B[ i ].y - B[ i - 1       ].y )
                      - dt_dx.y * ( B[ i ].x - B[ i - ystride ].x ) )
                    - dt * j.z;
    }
}

/**
 * @brief Enforce zero tangential E on the PEC wall nodes of a tile
 * 
 * @details The bc kernels only run after the full B/2 - E - B/2 step. Without
 *          this the second B half step would use the tangential E evolved on
 *          the wall node, polluting B next to the wall.
 * 
 * @note Must be called after the E update and before the second B half
 *       step, with a block synchronization before and after.
 * 
 * @note Edge / corner cells may be written by the loops for 2 or 3 walls;
 *       all of them write zero to the shared (tangential) component, so this
 *       is benign.
 * 
 * @param E             Pointer to 0,0,0 coordinate of E field (shared memory)
 * @param tile_idx      Tile index
 * @param local_ntiles  Local number of tiles
 * @param tile_dims     Internal tile size
 * @param ystride       Stride for y coordinate
 * @param zstride       Stride for z coordinate
 * @param bc            Local rank boundary conditions
 */
__device__
void pec_walls( 
    float3 * const __restrict__ E, 
    uint3 const tile_idx, uint3 const local_ntiles,
    uint3 const tile_dims, int const ystride, int const zstride,
    emf::bc_type const bc )
{
    const int nx = tile_dims.x;
    const int ny = tile_dims.y;
    const int nz = tile_dims.z;

    // E is updated on cells 0 .. n+1 along each direction

    // x walls (zero Ey, Ez)
    if ( tile_idx.x == 0 && bc.x.lower == emf::bc::pec ) {
        for( int idx = gpu::block::thread_rank(); idx < (ny+2) * (nz+2); idx += gpu::block::num_threads() ) {
            const int i = ( idx % (ny+2) ) * ystride + ( idx / (ny+2) ) * zstride;
            E[ i ].y = 0;
            E[ i ].z = 0;
        }
    }

    if ( tile_idx.x == local_ntiles.x - 1 && bc.x.upper == emf::bc::pec ) {
        for( int idx = gpu::block::thread_rank(); idx < (ny+2) * (nz+2); idx += gpu::block::num_threads() ) {
            const int i = nx + ( idx % (ny+2) ) * ystride + ( idx / (ny+2) ) * zstride;
            E[ i ].y = 0;
            E[ i ].z = 0;
        }
    }

    // y walls (zero Ex, Ez)
    if ( tile_idx.y == 0 && bc.y.lower == emf::bc::pec ) {
        for( int idx = gpu::block::thread_rank(); idx < (nx+2) * (nz+2); idx += gpu::block::num_threads() ) {
            const int i = ( idx % (nx+2) ) + ( idx / (nx+2) ) * zstride;
            E[ i ].x = 0;
            E[ i ].z = 0;
        }
    }

    if ( tile_idx.y == local_ntiles.y - 1 && bc.y.upper == emf::bc::pec ) {
        for( int idx = gpu::block::thread_rank(); idx < (nx+2) * (nz+2); idx += gpu::block::num_threads() ) {
            const int i = ( idx % (nx+2) ) + ny * ystride + ( idx / (nx+2) ) * zstride;
            E[ i ].x = 0;
            E[ i ].z = 0;
        }
    }

    // z walls (zero Ex, Ey)
    if ( tile_idx.z == 0 && bc.z.lower == emf::bc::pec ) {
        for( int idx = gpu::block::thread_rank(); idx < (nx+2) * (ny+2); idx += gpu::block::num_threads() ) {
            const int i = ( idx % (nx+2) ) + ( idx / (nx+2) ) * ystride;
            E[ i ].x = 0;
            E[ i ].y = 0;
        }
    }

    if ( tile_idx.z == local_ntiles.z - 1 && bc.z.upper == emf::bc::pec ) {
        for( int idx = gpu::block::thread_rank(); idx < (nx+2) * (ny+2); idx += gpu::block::num_threads() ) {
            const int i = ( idx % (nx+2) ) + ( idx / (nx+2) ) * ystride + nz * zstride;
            E[ i ].x = 0;
            E[ i ].y = 0;
        }
    }
}

/**
 * @brief Store a field tile from shared memory, shifted left by one cell
 *        along x when the moving window moves (shift = 1)
 *
 * Folds the moving window shift (grid::tiled3d::x_shift_left( 1 )) into the
 * Yee kernel: cell i takes the new value of cell i + 1 (along x). This
 * requires 3 upper x guard cells (set by emf() with a moving window) and the
 * first B half advance on one extra x cell (ext = 1): after the Yee step E
 * is then correct on x cells 0 .. nx + 1 and B on x cells 0 .. nx, so the
 * new interior values (x cells 1 .. nx) are the same, bit for bit, as the
 * ones x_shift_left() takes from the neighbouring tile after the guard cell
 * update. The guard cells are set afterwards by copy_to_gc() /
 * process_bc().
 *
 * @note The second B half advance does not use the extra x cell: B on x
 *       cell nx + 1 would need the new E on x cell nx + 2, which is not
 *       computed, and after the shift it lands on a guard cell, overwritten
 *       by the guard cell update.
 *
 * @note The new E on x cell nx + 1 uses the current on the first upper x
 *       guard cell, so the current guard cells must hold the values of the
 *       neighbouring tile, as set by current::advance() (without the shift
 *       these E values are overwritten by the guard cell update).
 *
 * The last x guard cell (nx + 2) is zeroed, as x_shift_left() does. On the
 * last tile of the upper x edge of the global domain (open, moving window)
 * the Yee step is done as without the shift (ext = 0), so that x cell
 * nx - 1 takes the value evolved on the first upper guard cell, as with
 * x_shift_left().
 *
 * @warning Must be called by all threads in the block
 *
 * @param fld_grid  Field grid
 * @param tile_id   Tile id
 * @param local     Field tile (shared memory, full tile buffer)
 * @param shift     0 - no shift (plain copy), 1 - shift left 1 cell
 */
__device__
void yee_store( grid::tiled3d_vec3_view<float> const & fld_grid, int const tile_id,
    float3 const * const __restrict__ local, int const shift )
{
    float3 * const __restrict__ buffer = fld_grid.tile_buffer( tile_id );

    if ( shift == 0 ) {
        gpu::block::memcpy( buffer, local, fld_grid.tile_vol );
        return;
    }

    const int ext_x   = fld_grid.tile_ext_dims.x;
    const int ext_y   = fld_grid.tile_ext_dims.y;
    const int ext_z   = fld_grid.tile_ext_dims.z;
    const int ystride = fld_grid.tile_ystride();
    const int zstride = fld_grid.tile_zstride();

    for( int idx = gpu::block::thread_rank(); idx < ext_x * ext_y * ext_z; idx += gpu::block::num_threads() ) {
        const int i = idx % ext_x;
        const int j = ( idx / ext_x ) % ext_y;
        const int k = idx / ( ext_x * ext_y );
        const int n = i + j * ystride + k * zstride;
        buffer[ n ] = ( i < ext_x - 1 ) ? local[ n + 1 ] : float3{0,0,0};
    }
}

/**
 * @brief Complete Yee step (no current)
 *
 * @note Launch with grid( local_ntiles.x, local_ntiles.y, local_ntiles.z ),
 *       and 2 * tile_vol * sizeof(float3) bytes of dynamic shared memory
 *
 * @tparam with_current  Include the current (- Δt J) in the E advance
 * @param E_grid    Electric field
 * @param B_grid    Magnetic field
 * @param J_grid    Current density (read only, ignored if with_current is
 *                  false)
 * @param dt_dx     time step over cell size ratio
 * @param dt        time step
 * @param local_bc  Local rank boundary conditions
 * @param shift     Moving window shift (0 or 1, see yee_store())
 * @param upper_edge    The local rank is on the upper x edge of the global
 *                      domain
 */
template< bool with_current >
__global__ __launch_bounds__(opt_yee_block)
void yee(
    grid::tiled3d_vec3_view<float> E_grid,
    grid::tiled3d_vec3_view<float> B_grid,
    grid::tiled3d_view<const float3> J_grid,
    float3 const dt_dx, float const dt, emf::bc_type const local_bc,
    int const shift, bool const upper_edge ) {

    const uint3 tile_idx  = make_uint3( blockIdx.x, blockIdx.y, blockIdx.z );
    const int tile_id     = E_grid.tile_id( tile_idx.x, tile_idx.y, tile_idx.z );
    const uint3 tile_dims = E_grid.tile_dims;

    // Copy E and B into shared memory
    auto * shm = gpu::block::shared_mem<float3>();
    float3 * __restrict__ E_local = & shm[0];
    float3 * __restrict__ B_local = & shm[ E_grid.tile_vol ];

    gpu::block::memcpy(E_local, E_grid.tile_buffer(tile_id), E_grid.tile_vol);
    gpu::block::memcpy(B_local, B_grid.tile_buffer(tile_id), B_grid.tile_vol);

    gpu::block::sync();

    float3 * const __restrict__ E = & E_local[ E_grid.inner_offset ];
    float3 * const __restrict__ B = & B_local[ B_grid.inner_offset ];

    const int ystride = E_grid.tile_ystride();
    const int zstride = E_grid.tile_zstride();
    const float3 dt_dx_2 = make_float3( dt_dx.x / 2, dt_dx.y / 2, dt_dx.z / 2 );

    // Moving window shift (see yee_store()), last tile at the upper x edge
    const bool edge = upper_edge && ( tile_idx.x == E_grid.local_ntiles.x - 1 );
    const int  ext  = ( shift && ! edge ) ? 1 : 0;

    // Half B advance
    yee_b( E, B, tile_dims, ystride, zstride, dt_dx_2, ext );
    gpu::block::sync();

    // Full E advance
    if constexpr ( with_current ) {
        yeeJ_e( E, B, tile_dims, ystride, zstride, 
                J_grid.tile_data( tile_idx ), J_grid.tile_ystride(), J_grid.tile_zstride(),
                dt_dx, dt );
    } else {
        yee_e( E, B, tile_dims, ystride, zstride, dt_dx );
    }
    gpu::block::sync();

    // Keep tangential E zero on PEC walls
    pec_walls( E, tile_idx, E_grid.local_ntiles, tile_dims, ystride, zstride, local_bc );
    gpu::block::sync();

    // Half B advance (the extra x cell is not needed here, see yee_store())
    yee_b( E, B, tile_dims, ystride, zstride, dt_dx_2 );
    gpu::block::sync();

    // Copy data to global memory (shifted if the window moves)
    yee_store( E_grid, tile_id, E_local, shift );
    yee_store( B_grid, tile_id, B_local, shift );
}

} // namespace kernel

/**
 * @brief Moving window
 * 
 * When using a moving simulation window checks if a window move is due at
 * the current iteration and if so shifts left the data by one cell.
 * 
 * @note The new rightmost interior layer takes the values of the first
 *       upper guard layer (at the open x boundary these were evolved by the
 *       Yee kernel from stale guard values); only the last guard layer is
 *       zeroed.
 */
void emf::move_window() {

    if ( mov_window.needs_move( iter * dt ) ) {

        E->x_shift_left(1);
        B->x_shift_left(1);

        mov_window.advance();
    }
}

/**
 * @brief Advance EM fields 1 time step (no current)
 *
 */
void emf::advance() {

    const auto ntiles   = E -> get_local_ntiles();

    float3 const dt_dx   = make_float3( dt/dx.x, dt/dx.y, dt/dx.z );

    dim3 grid( ntiles.x, ntiles.y, ntiles.z );
    auto block = opt_yee_block;
    size_t shm_size = 2 * E -> tile_vol * sizeof(float3);

    // Moving window shift in the Yee kernel
    const int  shift      = yee_shift_due() ? 1 : 0;
    const bool upper_edge = E -> get_part().on_edge( coord::cart3d::x, edge::upper );

    gpu::block::set_shmem_size( kernel::yee<false>, shm_size );
    kernel::yee<false> <<< grid, block, shm_size >>> (
        E -> view(), B -> view(), grid::tiled3d_view<const float3>{}, dt_dx, dt, local_bc,
        shift, upper_edge
    );

    // Update guard cells with new values
    E -> copy_to_gc();
    B -> copy_to_gc();

    // Do additional bc calculations if needed
    process_bc();

    // Advance internal iteration number
    iter += 1;

    // Move simulation window if needed
    if ( shift ) mov_window.advance();
    else if ( mov_window.active() ) move_window();
}

/**
 * @brief Advance EM fields 1 time step including current
 * 
 * @param current   Electric current (after current::advance())
 */
void emf::advance( current & current ) {

    const auto ntiles   = E -> get_local_ntiles();

    float3 const dt_dx   = make_float3( dt/dx.x, dt/dx.y, dt/dx.z );

    dim3 grid( ntiles.x, ntiles.y, ntiles.z );
    auto block = opt_yee_block;
    size_t shm_size = 2 * E -> tile_vol * sizeof(float3);

    // Moving window shift in the Yee kernel
    const int  shift      = yee_shift_due() ? 1 : 0;
    const bool upper_edge = E -> get_part().on_edge( coord::cart3d::x, edge::upper );

    gpu::block::set_shmem_size( kernel::yee<true>, shm_size );
    kernel::yee<true> <<< grid, block, shm_size >>> (
        E -> view(), B -> view(), current.J -> cview(), dt_dx, dt, local_bc,
        shift, upper_edge
    );

    // Update guard cells with new values
    E -> copy_to_gc();
    B -> copy_to_gc();

    // Do additional bc calculations if needed
    process_bc();

    // Advance internal iteration number
    iter += 1;

    // Move simulation window if needed
    if ( shift ) mov_window.advance();
    else if ( mov_window.active() ) move_window();
}

namespace kernel {

/**
 * @brief Physical boundary conditions (conducting walls) for one direction
 * 
 * @details For a wall normal to direction `axis` the normal (n) and
 *          tangential (t) components outside the wall are set from the
 *          image conditions:
 * 
 *          | Wall | E normal | E tangential   | B normal       | B tangential |
 *          |------|----------|----------------|----------------|--------------|
 *          | PEC  | even     | odd, 0 on wall | odd, 0 on wall | even         |
 *          | PMC  | odd      | even           | even           | odd          |
 * 
 *          Normal E and tangential B sit on half cell positions along
 *          `axis`, tangential E and normal B on the cell nodes. The wall is
 *          at node 0 for the lower boundary and at node tile_dims (the first
 *          upper guard cell) for the upper boundary. For PMC walls the
 *          tangential E and normal B on the upper wall node are evolved by
 *          the Yee solver and are not modified here.
 * 
 * @note Launch with grid( 2, n1, n2 ): blockIdx.x selects the boundary
 *       (0 - lower, 1 - upper), blockIdx.y / blockIdx.z the tile along
 *       directions (axis+1)%3 and (axis+2)%3. The full extended tile layer
 *       (including guard cells along the other directions) is processed.
 *       The directions must be processed one after the other: the image
 *       conditions along different directions commute, so the edge / corner
 *       guard cells are set correctly by whichever direction is processed
 *       last (the order itself does not matter).
 * 
 * @tparam axis         Wall normal direction (0 - x, 1 - y, 2 - z)
 * @param E_grid        View of tiled electric field grid
 * @param B_grid        View of tiled magnetic field grid
 * @param local_bc      Local rank boundary conditions
 */
template< int axis >
__global__
void emf_bc( 
    grid::tiled3d_vec3_view<float> E_grid,
    grid::tiled3d_vec3_view<float> B_grid,
    emf::bc_type local_bc ) {


    constexpr int a1 = ( axis + 1 ) % 3;
    constexpr int a2 = ( axis + 2 ) % 3;

    const int bnd = blockIdx.x;

    const emf::bc::type type = ( bnd == 0 ) ? comp<axis>( local_bc ).lower : comp<axis>( local_bc ).upper;
    if ( type != emf::bc::pec && type != emf::bc::pmc ) return;

    // Tile on the boundary
    uint3 tile_idx;
    comp<axis>( tile_idx ) = ( bnd == 0 ) ? 0 : comp<axis>( E_grid.local_ntiles ) - 1;
    comp<a1>( tile_idx ) = blockIdx.y;
    comp<a2>( tile_idx ) = blockIdx.z;

    // Strides along the wall normal and along the other two directions
    const int stride[3] = { 1, (int) E_grid.tile_ystride(), (int) E_grid.tile_zstride() };
    const int s  = stride[ axis ];
    const int s1 = stride[ a1 ];
    const int s2 = stride[ a2 ];

    // Wall position (lower: node 0, upper: node tile_dims, first upper guard cell)
    const int iwall = (int) comp<axis>( E_grid.gc ).lower + 
                      ( ( bnd == 0 ) ? 0 : (int) comp<axis>( E_grid.tile_dims ) );

    float3 * const __restrict__ E0 = & E_grid.tile_buffer( tile_idx )[ iwall * s ];
    float3 * const __restrict__ B0 = & B_grid.tile_buffer( tile_idx )[ iwall * s ];

    // Extended layer (including guard cells) along the other two directions
    const int ext1 = comp<a1>( E_grid.tile_ext_dims );
    const int ext2 = comp<a2>( E_grid.tile_ext_dims );

    for( int idx = gpu::block::thread_rank(); idx < ext1 * ext2; idx += gpu::block::num_threads() ) {
        const int off = ( idx % ext1 ) * s1 + ( idx / ext1 ) * s2;
        float3 * const __restrict__ E = & E0[ off ];
        float3 * const __restrict__ B = & B0[ off ];

        if ( bnd == 0 ) {
            // Lower boundary, wall at E[0] / B[0]
            if ( type == emf::bc::pec ) {
                comp<axis>( E[-s] ) =  comp<axis>( E[0] );
                comp<a1>  ( E[-s] ) = -comp<a1>  ( E[s] );
                comp<a2>  ( E[-s] ) = -comp<a2>  ( E[s] );

                comp<a1>( E[0] ) = 0;
                comp<a2>( E[0] ) = 0;

                comp<axis>( B[-s] ) = -comp<axis>( B[s] );
                comp<a1>  ( B[-s] ) =  comp<a1>  ( B[0] );
                comp<a2>  ( B[-s] ) =  comp<a2>  ( B[0] );

                comp<axis>( B[0] ) = 0;
            } else {
                // pmc
                comp<axis>( E[-s] ) = -comp<axis>( E[0] );
                comp<a1>  ( E[-s] ) =  comp<a1>  ( E[s] );
                comp<a2>  ( E[-s] ) =  comp<a2>  ( E[s] );

                comp<axis>( B[-s] ) =  comp<axis>( B[s] );
                comp<a1>  ( B[-s] ) = -comp<a1>  ( B[0] );
                comp<a2>  ( B[-s] ) = -comp<a2>  ( B[0] );
            }
        } else {
            // Upper boundary, wall at E[0] / B[0] (first upper guard cell)
            if ( type == emf::bc::pec ) {
                comp<axis>( E[0] ) = comp<axis>( E[-s] );
                comp<a1>  ( E[0] ) = 0;
                comp<a2>  ( E[0] ) = 0;

                comp<axis>( E[s] ) =  comp<axis>( E[-2*s] );
                comp<a1>  ( E[s] ) = -comp<a1>  ( E[-s] );
                comp<a2>  ( E[s] ) = -comp<a2>  ( E[-s] );

                comp<axis>( B[0] ) = 0;
                comp<a1>  ( B[0] ) = comp<a1>( B[-s] );
                comp<a2>  ( B[0] ) = comp<a2>( B[-s] );

                comp<axis>( B[s] ) = -comp<axis>( B[-s] );
                comp<a1>  ( B[s] ) =  comp<a1>  ( B[-2*s] );
                comp<a2>  ( B[s] ) =  comp<a2>  ( B[-2*s] );
            } else {
                // pmc
                comp<axis>( E[0] ) = -comp<axis>( E[-s] );

                comp<axis>( E[s] ) = -comp<axis>( E[-2*s] );
                comp<a1>  ( E[s] ) =  comp<a1>  ( E[-s] );
                comp<a2>  ( E[s] ) =  comp<a2>  ( E[-s] );

                comp<a1>  ( B[0] ) = -comp<a1>( B[-s] );
                comp<a2>  ( B[0] ) = -comp<a2>( B[-s] );

                comp<axis>( B[s] ) =  comp<axis>( B[-s] );
                comp<a1>  ( B[s] ) = -comp<a1>  ( B[-2*s] );
                comp<a2>  ( B[s] ) = -comp<a2>  ( B[-2*s] );
            }
        }
    }
}

} // namespace kernel

/**
 * @brief Processes "physical" boundary conditions
 * 
 * @note Physical boundaries are only applied on ranks that sit on the
 *       corresponding edge of the global domain; internal partition
 *       boundaries were already handled by copy_to_gc(). Directions are
 *       processed one after the other (see kernel::emf_bc).
 */
void emf::process_bc() {

    dim3 block( 64 );
    const uint3 ntiles = E -> get_local_ntiles();

    // x boundaries
    if ( is_conducting( local_bc.x.lower ) || is_conducting( local_bc.x.upper ) ) {
        dim3 grid( 2, ntiles.y, ntiles.z );
        kernel::emf_bc<0> <<< grid, block >>> ( E -> view(), B -> view(), local_bc );
    }

    // y boundaries
    if ( is_conducting( local_bc.y.lower ) || is_conducting( local_bc.y.upper ) ) {
        dim3 grid( 2, ntiles.z, ntiles.x );
        kernel::emf_bc<1> <<< grid, block >>> ( E -> view(), B -> view(), local_bc );
    }

    // z boundaries
    if ( is_conducting( local_bc.z.lower ) || is_conducting( local_bc.z.upper ) ) {
        dim3 grid( 2, ntiles.x, ntiles.y );
        kernel::emf_bc<2> <<< grid, block >>> ( E -> view(), B -> view(), local_bc );
    }
}

/**
 * @brief Updates all guard cells after the field values have been
 *        modified directly
 *
 */
void emf::update_gc() {
    E -> copy_to_gc();
    B -> copy_to_gc();
    process_bc();
}

/**
 * @brief Save EMF data to diagnostic file
 *
 * @param quant     Field to save (emf::quantity::e or emf::quantity::b)
 * @param fc        Field component to save (fcomp::x, fcomp::y or fcomp::z)
 */
void emf::save( const emf::quantity quant, const fcomp::cart fc ) const {

    std::string vfname;  // Dataset name
    std::string vflabel; // Dataset label (for plots)

    grid::tiled3d_vec3<float> * f = nullptr;

    switch ( quant ) {
        case quantity::e :
            f = E.get();
            vfname = "E";
            vflabel = "E_";
            break;
        case quantity::b :
            f = B.get();
            vfname = "B";
            vflabel = "B_";
            break;
        default:
            util::fatal( "Invalid quantity selected" );
    }

    switch ( fc ) {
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
        .units = (char *) "m_e c \\omega_n e^{-1}",
        .axis = axis
    };

    zdf::iteration iteration = {
        .n = iter,
        .t = iter * dt,
        .time_units = (char *) "1/\\omega_n"
    };

    f -> save( fc, info, iteration, "EMF" );
}

namespace kernel {

/**
 * @brief Adds the (squared) field values of all local cells
 *
 * @note Launch with grid( local_ntiles.x, local_ntiles.y, local_ntiles.z ),
 *       the block size must be a multiple of the warp size (at most 1024
 *       threads)
 * @note The values are added up inside each warp and then inside the block
 *       (shared memory), so that each block does a single set of 6 global
 *       atomic operations (one set per warp was very slow, ~4.6 ms for 24^3
 *       tiles of 8^3 cells on an A100)
 *
 * @param E_fld     Electric field
 * @param B_fld     Magnetic field
 * @param d_energy  (out) Sum of E.x^2, E.y^2, E.z^2, B.x^2, B.y^2, B.z^2
 */
__global__
void get_energy(
    grid::tiled3d_view<const float3> E_fld, grid::tiled3d_view<const float3> B_fld,
    double * const __restrict__ d_energy ) {

    const uint3 tile_idx = make_uint3( blockIdx.x, blockIdx.y, blockIdx.z );

    float3 const * const __restrict__ E = E_fld.tile_data( tile_idx );
    float3 const * const __restrict__ B = B_fld.tile_data( tile_idx );

    const int ystride = E_fld.tile_ystride();
    const int zstride = E_fld.tile_zstride();

    double3 ene_E = double3{0};
    double3 ene_B = double3{0};

    const int3 nx = make_int3( E_fld.tile_dims.x, E_fld.tile_dims.y, E_fld.tile_dims.z );
    const int vol = nx.x * nx.y * nx.z;

    for( int idx = gpu::block::thread_rank(); idx < vol; idx += gpu::block::num_threads() ) {
        int const i = idx % nx.x;
        int const j = ( idx / nx.x ) % nx.y;
        int const k = idx / ( nx.x * nx.y );

        float3 const efld = E[ k * zstride + j * ystride + i ];
        float3 const bfld = B[ k * zstride + j * ystride + i ];

        ene_E.x += static_cast<double>(efld.x) * efld.x;
        ene_E.y += static_cast<double>(efld.y) * efld.y;
        ene_E.z += static_cast<double>(efld.z) * efld.z;

        ene_B.x += static_cast<double>(bfld.x) * bfld.x;
        ene_B.y += static_cast<double>(bfld.y) * bfld.y;
        ene_B.z += static_cast<double>(bfld.z) * bfld.z;
    }

    // Add up energy inside each warp
    double ene[6] = { ene_E.x, ene_E.y, ene_E.z, ene_B.x, ene_B.y, ene_B.z };
    for( int c = 0; c < 6; c++ ) ene[c] = gpu::warp::reduce_add( ene[c] );

    /// @brief [shared] Warp partial sums
    __shared__ double _warp_ene[ 32 ][ 6 ];

    const int warp_id = gpu::block::thread_rank() / gpu::warp_size;
    const int nwarps  = ( gpu::block::num_threads() + gpu::warp_size - 1 ) / gpu::warp_size;
    if ( gpu::warp::thread_rank() == 0 ) {
        for( int c = 0; c < 6; c++ ) _warp_ene[ warp_id ][ c ] = ene[c];
    }
    gpu::block::sync();

    // Add up energy from all warps (first warp) and add the block total to
    // the global values
    if ( warp_id == 0 ) {
        const int lane = gpu::warp::thread_rank();
        for( int c = 0; c < 6; c++ ) {
            double v = ( lane < nwarps ) ? _warp_ene[ lane ][ c ] : 0;
            v = gpu::warp::reduce_add( v );
            if ( lane == 0 ) gpu::device::atomic_fetch_add( & d_energy[c], v );
        }
    }
}

}

/**
 * @brief Get local field energy per field component
 *
 * @warning This function will always recalculate the energy each time it is
 *          called.
 *
 * @param ene_E     Total E-field energy (per component)
 * @param ene_B     Total B-field energy (per component)
 */
void emf::get_energy( double3 & ene_E, double3 & ene_B ) const {

    // Zero energy values
    gpu::device::zero( d_energy, 6 );

    // Add up energy from all local cells
    const auto ntiles = E -> get_local_ntiles();
    dim3 grid( ntiles.x, ntiles.y, ntiles.z );
    dim3 block( 256 );
    kernel::get_energy <<< grid, block >>> (
        E->cview(), B->cview(), d_energy
    );

    // Copy results to host
    double h_energy[6];
    gpu::device::memcpy_tohost( h_energy, d_energy, 6 );

    // Normalize
    const double dV = static_cast<double>( dx.x ) * dx.y * dx.z;
    ene_E.x = 0.5 * dV * h_energy[0];
    ene_E.y = 0.5 * dV * h_energy[1];
    ene_E.z = 0.5 * dV * h_energy[2];

    ene_B.x = 0.5 * dV * h_energy[3];
    ene_B.y = 0.5 * dV * h_energy[4];
    ene_B.z = 0.5 * dV * h_energy[5];
}

} // namespace em3d
