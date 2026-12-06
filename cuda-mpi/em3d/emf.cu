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
 *          guard cell exchange (requires 1 lower and 2 upper guard cells)
 *
 * @param E         Pointer to 0,0,0 coordinate of E field
 * @param B         Pointer to 0,0,0 coordinate of B field
 * @param tile_dims Internal tile size
 * @param ystride   Stride for y coordinate
 * @param zstride   Stride for z coordinate
 * @param dt_dx     \Delta t / \Delta x (per direction)
 */
__device__
void yee_b(
    float3 const * const __restrict__ E,
    float3 * const __restrict__ B,
    uint3 const tile_dims, int const ystride, int const zstride,
    float3 const dt_dx )
{
    int const range_x = tile_dims.x + 2;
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
 * @brief Complete Yee step (no current)
 *
 * @note Launch with grid( local_ntiles.x, local_ntiles.y, local_ntiles.z ),
 *       and 2 * tile_vol * sizeof(float3) bytes of dynamic shared memory
 *
 * @param E_grid    Electric field
 * @param B_grid    Magnetic field
 * @param dt_dx     time step over cell size ratio
 */
__global__ __launch_bounds__(opt_yee_block)
void yee(
    grid::tiled3d_vec3_view<float> E_grid,
    grid::tiled3d_vec3_view<float> B_grid,
    float3 const dt_dx ) {

    const int tile_id     = E_grid.tile_id( blockIdx.x, blockIdx.y, blockIdx.z );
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

    // Half B advance
    yee_b( E, B, tile_dims, ystride, zstride, dt_dx_2 );
    gpu::block::sync();

    // Full E advance
    yee_e( E, B, tile_dims, ystride, zstride, dt_dx );
    gpu::block::sync();

    // Half B advance
    yee_b( E, B, tile_dims, ystride, zstride, dt_dx_2 );
    gpu::block::sync();

    // Copy data to global memory
    gpu::block::memcpy(E_grid.tile_buffer(tile_id), E_local, E_grid.tile_vol);
    gpu::block::memcpy(B_grid.tile_buffer(tile_id), B_local, B_grid.tile_vol);
}

} // namespace kernel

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

    gpu::block::set_shmem_size( kernel::yee, shm_size );
    kernel::yee <<< grid, block, shm_size >>> (
        E -> view(), B -> view(), dt_dx
    );

    // Update guard cells with new values
    E -> copy_to_gc();
    B -> copy_to_gc();

    // Advance internal iteration number
    iter += 1;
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
 *       the block size must be a multiple of the warp size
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

    // Add up energy from all warps
    ene_E.x = gpu::warp::reduce_add( ene_E.x );
    ene_E.y = gpu::warp::reduce_add( ene_E.y );
    ene_E.z = gpu::warp::reduce_add( ene_E.z );

    ene_B.x = gpu::warp::reduce_add( ene_B.x );
    ene_B.y = gpu::warp::reduce_add( ene_B.y );
    ene_B.z = gpu::warp::reduce_add( ene_B.z );

    if ( gpu::warp::thread_rank() == 0 ) {
        gpu::device::atomic_fetch_add( &(d_energy[0]), ene_E.x );
        gpu::device::atomic_fetch_add( &(d_energy[1]), ene_E.y );
        gpu::device::atomic_fetch_add( &(d_energy[2]), ene_E.z );

        gpu::device::atomic_fetch_add( &(d_energy[3]), ene_B.x );
        gpu::device::atomic_fetch_add( &(d_energy[4]), ene_B.y );
        gpu::device::atomic_fetch_add( &(d_energy[5]), ene_B.z );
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
    dim3 block( 1024 );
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
