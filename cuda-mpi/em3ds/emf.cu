#include "emf.hpp"
#include "kspace.hpp"
#include "grid/fft3d.cuh"
#include "core/gpu.cuh"

#include <cmath>
#include <iostream>
#include <ostream>
#include <sstream>

namespace em3ds {

/**
* @brief Construct a new EMF object
*
* @param global_ntiles     Global number of tiles
* @param tile_dims         Individual tile size
* @param box               Global simulation box size
* @param dt                Time step
* @param parallel          Parallel partition
*/
emf::emf( uint3 const global_ntiles, uint3 const tile_dims, float3 const box, double const dt, mpi::cart3d & parallel ) :
    dx( make_float3(
        box.x / ( tile_dims.x * global_ntiles.x ),
        box.y / ( tile_dims.y * global_ntiles.y ),
        box.z / ( tile_dims.z * global_ntiles.z ) ) ),
    dt( dt ), box(box)
{
    // Verify Courant condition
    // The PSATD field solve itself has no CFL stability limit (it is exact in
    // vacuum for a current that is constant over the time step); this limit
    // is imposed by the particle push
    auto cour = std::sqrt( 1.0f/( 1.0f/(dx.x*dx.x) + 1.0f/(dx.y*dx.y) + 1.0f/(dx.z*dx.z) ) );
    if ( dt >= cour ){
        std::ostringstream msg;
        msg << "Invalid timestep, courant condition violation."
            << " For the current resolution " << dx
            << " the maximum timestep is dt = " << cour;
        util::fatal( msg.str() );
    }

    // Only periodic boundaries are supported
    if (( ! parallel.periodic.x ) || ( ! parallel.periodic.y ) || ( ! parallel.periodic.z ) ) {
        util::fatal("EMF algorithm only supports periodic boundaries and parallel partitions.");
    }

    // Guard cells (1 below, 2 above)
    // These are required for field interpolation
    bounds_3d<unsigned int> gc;
    gc.x = {1,2};
    gc.y = {1,2};
    gc.z = {1,2};

    E = new grid::tiled3d_vec3<float> ( global_ntiles, tile_dims, gc, parallel );
    E -> name = "Electric field";

    B = new grid::tiled3d_vec3<float> ( global_ntiles, tile_dims, gc, parallel );
    B -> name = "Magnetic field";

    // Check shared memory buffer
    // E and B tiles (including guard cells) are loaded into shared memory for
    // field interpolation
    auto local_mem_size = gpu::block::shared_mem_size();
    if ( local_mem_size < 2 * E->tile_vol * sizeof( float3 ) ) {
        std::ostringstream msg;
        msg << "Tile size too large " << tile_dims << " (plus guard cells),"
            << " insufficient local memory (" << local_mem_size << " B) for EMF object.";
        util::fatal( msg.str() );
    }

    // Create FFT plan
    fft_backward = new grid::fft::c2r_plan3d( *E );

    // Create complex grids for the Fourier transforms
    fE  = fft_backward->new_kspace_grid3();
    fEt = fft_backward->new_kspace_grid3();
    fB  = fft_backward->new_kspace_grid3();

    fE  -> name = "F(E)";
    fEt -> name = "F(Et)";
    fB  -> name = "F(B)";

    // Zero fields
    // Initial fields, if any, are set in k-space (fEt, fB) by the caller
    E -> zero();
    B -> zero();

    fE  -> zero();
    fEt -> zero();
    fB  -> zero();

    // Device buffer for energy calculations
    d_energy = gpu::device::malloc<double>( 6 );

    // Reset iteration number
    iter = 0;
}

namespace kernel {

/**
 * @brief Get the ky, kz values for a local k-space row (fixed ky, kz)
 *
 * @param view      k-space grid view
 * @param iy        Local ky index
 * @param iz        Local kz index
 * @param dk        k-space cell size
 * @return float3   (0, ky, kz)
 */
template< class View >
__device__ inline float3 row_k( const View & view, const int iy, const int iz, const float3 dk ) {
    static_assert( ! grid::fft::kspace_transposed, "Normal k-space layout expected" );
    return grid::fft::k(
        make_int3( 0, int( view.local_start.y ) + iy, int( view.local_start.z ) + iz ),
        view.global_dims, dk );
}

/**
 * @brief Advance transverse component of E field and B field using PSATD
 *        algorithm without electric current
 *
 * @note Launch with grid( local_dims.y, local_dims.z ), one block per local
 *       k-space row
 *
 * @param fEt   Fourier transform of transverse component of E-field
 * @param fB    Fourier transform of magnetic field
 * @param dk    k-space cell size
 * @param dt    Time step
 */
__global__
void advance_psatd_nocurr(
    grid::flat3d_xyz_view<emf::complex_t> fEt,
    grid::flat3d_xyz_view<emf::complex_t> fB,
    const float3 dk, const float dt )
{
    constexpr emf::complex_t I{0,1};

    const int iy = blockIdx.x;
    const int iz = blockIdx.y;
    const float3 kr = row_k( fEt, iy, iz, dk );
    const float ky = kr.y;
    const float kz = kr.z;

    const int nx = fEt.local_dims.x;
    const size_t off = ( size_t( iz ) * fEt.local_dims.y + iy ) * nx;

    emf::complex_t * const __restrict__ fEtx = & fEt.x_buffer[ off ];
    emf::complex_t * const __restrict__ fEty = & fEt.y_buffer[ off ];
    emf::complex_t * const __restrict__ fEtz = & fEt.z_buffer[ off ];

    emf::complex_t * const __restrict__ fBx  = & fB.x_buffer[ off ];
    emf::complex_t * const __restrict__ fBy  = & fB.y_buffer[ off ];
    emf::complex_t * const __restrict__ fBz  = & fB.z_buffer[ off ];

    for( int ix = gpu::block::thread_rank(); ix < nx; ix += gpu::block::num_threads() ) {
        const float kx = ( int( fEt.local_start.x ) + ix ) * dk.x;

        const float k2 = kx*kx + ky*ky + kz*kz;
        const float k  = sqrtf( k2 );

        // PSATD Field advance equations
        const float C   = cosf( k * dt );
        const float S_k = ( k > 0 ) ? sinf( k * dt ) / k : dt;

        const auto Ex = fEtx[ix], Ey = fEty[ix], Ez = fEtz[ix];
        const auto Bx = fBx[ix],  By = fBy[ix],  Bz = fBz[ix];

        // E += S/k ( i k x B ), B -= S/k ( i k x E )
        fEtx[ix] = C * Ex + S_k * ( I * ( ky * Bz - kz * By ) );
        fEty[ix] = C * Ey + S_k * ( I * ( kz * Bx - kx * Bz ) );
        fEtz[ix] = C * Ez + S_k * ( I * ( kx * By - ky * Bx ) );

        fBx[ix]  = C * Bx - S_k * ( I * ( ky * Ez - kz * Ey ) );
        fBy[ix]  = C * By - S_k * ( I * ( kz * Ex - kx * Ez ) );
        fBz[ix]  = C * Bz - S_k * ( I * ( kx * Ey - ky * Ex ) );
    }
}

/**
 * @brief Advance transverse component of E field and B field using PSATD
 *        algorithm
 *
 * @note Launch with grid( local_dims.y, local_dims.z ), one block per local
 *       k-space row
 * @note The k = 0 (uniform) current mode is ignored
 *
 * @param fEt   Fourier transform of transverse component of E-field
 * @param fB    Fourier transform of magnetic field
 * @param fJ    Fourier transform of current density
 * @param dk    k-space cell size
 * @param dt    Time step
 */
__global__
void advance_psatd(
    grid::flat3d_xyz_view<emf::complex_t> fEt,
    grid::flat3d_xyz_view<emf::complex_t> fB,
    grid::flat3d_xyz_view<emf::complex_t> fJ,
    const float3 dk, float const dt )
{
    constexpr emf::complex_t I{0,1};

    const int iy = blockIdx.x;
    const int iz = blockIdx.y;
    const float3 kr = row_k( fEt, iy, iz, dk );
    const float ky = kr.y;
    const float kz = kr.z;

    const int nx = fEt.local_dims.x;
    const size_t off = ( size_t( iz ) * fEt.local_dims.y + iy ) * nx;

    emf::complex_t * const __restrict__ fEtx = & fEt.x_buffer[ off ];
    emf::complex_t * const __restrict__ fEty = & fEt.y_buffer[ off ];
    emf::complex_t * const __restrict__ fEtz = & fEt.z_buffer[ off ];

    emf::complex_t * const __restrict__ fBx  = & fB.x_buffer[ off ];
    emf::complex_t * const __restrict__ fBy  = & fB.y_buffer[ off ];
    emf::complex_t * const __restrict__ fBz  = & fB.z_buffer[ off ];

    emf::complex_t const * const __restrict__ fJx  = & fJ.x_buffer[ off ];
    emf::complex_t const * const __restrict__ fJy  = & fJ.y_buffer[ off ];
    emf::complex_t const * const __restrict__ fJz  = & fJ.z_buffer[ off ];

    for( int ix = gpu::block::thread_rank(); ix < nx; ix += gpu::block::num_threads() ) {
        const float kx = ( int( fEt.local_start.x ) + ix ) * dk.x;

        const float k2 = kx*kx + ky*ky + kz*kz;
        const float k  = sqrtf( k2 );

        const auto Jx = fJx[ix], Jy = fJy[ix], Jz = fJz[ix];

        // Transverse current
        const emf::complex_t kdJ  = kx * Jx + ky * Jy + kz * Jz;
        const emf::complex_t Jtx = ( k2 > 0 ) ? Jx - kx * kdJ / k2 : 0;
        const emf::complex_t Jty = ( k2 > 0 ) ? Jy - ky * kdJ / k2 : 0;
        const emf::complex_t Jtz = ( k2 > 0 ) ? Jz - kz * kdJ / k2 : 0;

        // PSATD Field advance equations
        const float C   = cosf( k * dt );
        const float S_k = ( k > 0 ) ? sinf( k * dt ) / k : dt;
        const emf::complex_t I1mC_k2 = ( k2 > 0 ) ? I * ( 1.0f - C ) / k2 : 0;

        const auto Ex = fEtx[ix], Ey = fEty[ix], Ez = fEtz[ix];
        const auto Bx = fBx[ix],  By = fBy[ix],  Bz = fBz[ix];

        fEtx[ix] = C * Ex + S_k * ( I * ( ky * Bz - kz * By ) - Jtx );
        fEty[ix] = C * Ey + S_k * ( I * ( kz * Bx - kx * Bz ) - Jty );
        fEtz[ix] = C * Ez + S_k * ( I * ( kx * By - ky * Bx ) - Jtz );

        fBx[ix]  = C * Bx - S_k * ( I * ( ky * Ez - kz * Ey ) ) + I1mC_k2 * ( ky * Jz - kz * Jy );
        fBy[ix]  = C * By - S_k * ( I * ( kz * Ex - kx * Ez ) ) + I1mC_k2 * ( kz * Jx - kx * Jz );
        fBz[ix]  = C * Bz - S_k * ( I * ( kx * Ey - ky * Ex ) ) + I1mC_k2 * ( kx * Jy - ky * Jx );
    }
}

/**
 * @brief Update Electric field from charge density
 *
 * @note Launch with grid( local_dims.y, local_dims.z ), one block per local
 *       k-space row
 *
 * @param fE        Fourier transform of E-field (full)
 * @param fEt       Fourier transform of E-field (transverse)
 * @param frho_src  Fourier transform of charge density
 * @param dk        k-space cell size
 */
__global__
void update_fE(
    grid::flat3d_xyz_view<emf::complex_t> fE,
    grid::flat3d_xyz_view<emf::complex_t> fEt,
    grid::flat3d_view<emf::complex_t> frho_src,
    float3 const dk )
{
    constexpr emf::complex_t I{0,1};

    const int iy = blockIdx.x;
    const int iz = blockIdx.y;
    const float3 kr = row_k( fEt, iy, iz, dk );
    const float ky = kr.y;
    const float kz = kr.z;

    const int nx = fEt.local_dims.x;
    const size_t off = ( size_t( iz ) * fEt.local_dims.y + iy ) * nx;

    emf::complex_t * const __restrict__ fEx = & fE.x_buffer[ off ];
    emf::complex_t * const __restrict__ fEy = & fE.y_buffer[ off ];
    emf::complex_t * const __restrict__ fEz = & fE.z_buffer[ off ];

    emf::complex_t const * const __restrict__ fEtx = & fEt.x_buffer[ off ];
    emf::complex_t const * const __restrict__ fEty = & fEt.y_buffer[ off ];
    emf::complex_t const * const __restrict__ fEtz = & fEt.z_buffer[ off ];

    emf::complex_t const * const __restrict__ frho = & frho_src.d_buffer[ off ];

    for( int ix = gpu::block::thread_rank(); ix < nx; ix += gpu::block::num_threads() ) {
        const float kx = ( int( fEt.local_start.x ) + ix ) * dk.x;

        // Longitudinal field from Gauss's law: E_L = -i k rho / k^2
        const float k2 = kx*kx + ky*ky + kz*kz;
        const float inv_k2 = ( k2 > 0 ) ? 1.f / k2 : 0;

        const emf::complex_t phi = frho[ix] * inv_k2;

        fEx[ix] = -I * kx * phi + fEtx[ix];
        fEy[ix] = -I * ky * phi + fEty[ix];
        fEz[ix] = -I * kz * phi + fEtz[ix];
    }
}

} // namespace kernel

/**
 * @brief Advance EM fields 1 time step (no current or charge)
 *
 */
void emf::advance() {

    const uint3 ld = fEt -> get_local_dims();
    dim3 grid( ld.y, ld.z );

    // Advance transverse fields
    kernel::advance_psatd_nocurr <<< grid, 256 >>> (
        fEt -> view(), fB -> view(), grid::fft::dk( box ), dt );

    // Transform to real fields
    // This will already update halo values in the scatter stage
    fft_backward -> transform( *E, *fEt );
    fft_backward -> transform( *B, *fB );

    // Advance internal iteration number
    iter += 1;
}

/**
 * @brief Advance EM fields 1 time step including current
 *
 * @param current   Electric current
 * @param charge    Electric charge
 */
void emf::advance( current & current, charge & charge ) {

    // The k-space grids come from different FFT plans, make sure they share
    // the same local layout
    if ( current.fJ -> get_local_dims()  != fEt -> get_local_dims()  ||
         current.fJ -> get_local_start() != fEt -> get_local_start() ||
         charge.frho -> get_local_dims()  != fEt -> get_local_dims()  ||
         charge.frho -> get_local_start() != fEt -> get_local_start() ) {
        util::fatal( "emf::advance(): k-space layout of current / charge does not match EMF grids" );
    }

    const uint3 ld = fEt -> get_local_dims();
    dim3 grid( ld.y, ld.z );

    // Advance transverse fields
    kernel::advance_psatd <<< grid, 256 >>> (
        fEt -> view() , fB  -> view(), current.fJ  -> view(),
        grid::fft::dk( box ), dt
    );

    // Update total E-field
    kernel::update_fE <<< grid, 256 >>> (
        fE -> view(), fEt -> view(), charge.frho -> view(),
        grid::fft::dk( box )
    );

    // Transform to real fields
    // This will already update halo values in the scatter stage
    fft_backward -> transform( *E, *fE );
    fft_backward -> transform( *B, *fB );

    // Advance internal iteration number
    iter += 1;
}

/**
 * @brief Save EMF data to diagnostic file
 *
 * @param quant     Field to save (E, B, fE, fEt or fB)
 * @param fc        Field component to save (x, y or z)
 */
void emf::save( const quantity quant, fcomp::cart const fc ) const {

    std::string vfname;  // Dataset name
    std::string vflabel; // Dataset label (for plots)

    grid::tiled3d_vec3<float> * f = nullptr;
    grid::flat3d_xyz<emf::complex_t> * cf = nullptr;

    switch ( quant ) {
        case quantity::e :
            f = E;
            vfname = "E";
            vflabel = "E_";
            break;
        case quantity::b :
            f = B;
            vfname = "B";
            vflabel = "B_";
            break;
        case quantity::fe :
            cf = fE;
            vfname = "fE";
            vflabel = "\\mathcal{F}\\,E_";
            break;
        case quantity::fet :
            cf = fEt;
            vfname = "fEt";
            vflabel = "\\mathcal{F}\\,E^\\perp_";
            break;
        case quantity::fb :
            cf = fB;
            vfname = "fB";
            vflabel = "\\mathcal{F}\\,B_";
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
    if ( f ) real_axes( axis, box );
    else kspace_axes( axis, cf -> get_global_dims(), box );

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

    if ( f ) {
        f -> save( fc, info, iteration, "EMF" );
    } else {
        grid::fft::kspace_save( *cf, fc, info, iteration, "EMF" );
    }
}

namespace kernel {

/**
 * @brief Add up the local field energy (sum of squared field values)
 *
 * @note Launch with one block per local tile; d_energy must be zeroed before
 *       the launch
 * @note The values are added up inside each warp and then inside the block
 *       (shared memory), so that each block does a single set of 6 global
 *       atomic operations (one set per warp was very slow, ~4.6 ms for 24^3
 *       tiles of 8^3 cells on an A100, em3d)
 *
 * @param E_fld     Electric field
 * @param B_fld     Magnetic field
 * @param d_energy  Output (6 values: Ex, Ey, Ez, Bx, By, Bz)
 */
__global__
void get_energy(
    grid::tiled3d_view<const float3> E_fld, grid::tiled3d_view<const float3> B_fld,
    double * const __restrict__ d_energy )
{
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

} // namespace kernel

/**
 * @brief Get total field energy per field component
 *
 * @warning This function will always recalculate the energy each time it is
 *          called. Collective: values are summed over all parallel nodes.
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

    // Sum over all parallel nodes
    E -> get_part().allreduce( h_energy, 6, MPI_SUM );

    // Normalize
    const double dV = static_cast<double>( dx.x ) * dx.y * dx.z;
    ene_E.x = 0.5 * dV * h_energy[0];
    ene_E.y = 0.5 * dV * h_energy[1];
    ene_E.z = 0.5 * dV * h_energy[2];

    ene_B.x = 0.5 * dV * h_energy[3];
    ene_B.y = 0.5 * dV * h_energy[4];
    ene_B.z = 0.5 * dV * h_energy[5];
}

} // namespace em3ds
