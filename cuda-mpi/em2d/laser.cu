#include "core/gpu.cuh"
#include "grid/tiled2d_vec3.cuh"
#include "laser.hpp"

#include <iostream>
#include <cassert>
#include <cmath>

#include "filter.hpp"

namespace em2d {

namespace laser {
namespace kernel {

// Note: Plain-data copies of the laser parameters are passed to the kernels
// because objects of classes with virtual functions may not be passed as
// arguments to __global__ functions.

/**
 * @brief Gets longitudinal laser envelope at a given position
 * 
 * @param env       Envelope parameters
 * @param x         Position
 * @return double   Laser envelope
 */
__device__
inline double lon_env( const laser::envelope & env, const double x ) {

    if ( x > env.start ) {
        // Ahead of laser
        return 0.0;
    } else if ( x > env.start - env.rise ) {
        // Laser rise
        const double csi = x - env.start;
        const double e = sin( M_PI_2 * csi / env.rise );
        return e*e;
    } else if ( x > env.start - ( env.rise + env.flat ) ) {
        // Flat-top
        return 1.0;
    } else if ( x > env.start - ( env.rise + env.flat + env.fall ) ) {
        // Laser fall
        const double csi = x - ( env.start - env.rise - env.flat - env.fall );
        const double e = sin( M_PI_2 * csi / env.fall );
        return e*e;
    }

    // Before laser
    return 0.0;
}

/**
 * @brief Plane wave vector potential
 * 
 * @note A = a0 env(x) sin(k x) (0, cos(pol), sin(pol))
 */
struct plane_wave_A {
    /// @brief Longitudinal envelope
    envelope env;
    /// @brief Wavenumber (= omega0, normalized units)
    double k;
    /// @brief Vector potential amplitude (a0)
    double a0;
    /// @brief Cosine of the polarization angle
    double cos_pol;
    /// @brief Sine of the polarization angle
    double sin_pol;

    /**
     * @brief Transverse vector potential (Ay, Az) at position (x,y)
     */
    __device__ double2 operator()( const double x, const double ) const {
        const double a = a0 * lon_env( env, x ) * sin( k * x );
        return make_double2( a * cos_pol, a * sin_pol );
    }
};

/**
 * @brief Gaussian beam vector potential
 * 
 * @note 2D (slab) paraxial Gaussian beam, amplitude factor (W0/W)^(1/2) and
 *       Gouy phase 0.5 * atan(x/z0) (the 3D values are W0/W and atan(x/z0)):
 *       A = a0 env(x) (W0/W)^(1/2) exp(-r²/W²) sin( k (x + r²/2R) - gouy )
 *           (0, cos(pol), sin(pol)), with x measured from the focal plane
 */
struct gaussian_A {
    /// @brief Longitudinal envelope
    envelope env;
    /// @brief Laser frequency
    double omega0;
    /// @brief Beam waist
    double W0;
    /// @brief Focal plane position
    double focus;
    /// @brief Beam axis position
    double axis;
    /// @brief Vector potential amplitude (a0)
    double a0;
    /// @brief Cosine of the polarization angle
    double cos_pol;
    /// @brief Sine of the polarization angle
    double sin_pol;

    /**
     * @brief Transverse vector potential (Ay, Az) at position (x,y)
     */
    __device__ double2 operator()( const double x, const double y ) const {
        const double r2   = ( y - axis ) * ( y - axis );
        const double zf   = x - focus;
        const double z0   = omega0 * ( W0 * W0 ) / 2;
        const double curv = 0.5 * r2 * zf / ( z0*z0 + zf*zf );
        const double rWl2 = ( z0*z0 ) / ( z0*z0 + zf*zf );
        const double gouy = 0.5 * atan2( zf, z0 );

        const double a = a0 * lon_env( env, x ) * sqrt( sqrt( rWl2 ) ) * exp( - r2 * rWl2 / ( W0 * W0 ) ) *
                         sin( omega0 * ( zf + curv ) - gouy );
        return make_double2( a * cos_pol, a * sin_pol );
    }
};

/**
 * @brief Sets the laser fields from the vector potential
 * 
 * @note The laser fields are obtained from the transverse vector potential
 *       A = (0, Ay, Az) of a pulse moving along +x, A( x - t, y ), as
 *       E⊥ = - ∂A/∂t = ∂A/∂x and B = ∇ × A (∂/∂z = 0), using centered
 *       differences on the Yee grid positions (E.x is set later by lon_x(),
 *       if required):
 * 
 *          E.y (i, j+½)    = [ Ay(i+½) - Ay(i-½) ] / Δx
 *          E.z (i, j)      = [ Az(i+½) - Az(i-½) ] / Δx
 *          B.x (i, j+½)    = [ Az(j+1) - Az(j) ] / Δy
 *          B.y (i+½, j)    = - [ Az(i+1) - Az(i) ] / Δx
 *          B.z (i+½, j+½)  = [ Ay(i+1) - Ay(i) ] / Δx
 * 
 *       B is the discrete curl of A, so div B = 0 exactly, and the sums
 *       along x of the transverse E components vanish (for A = 0 at both
 *       ends), so the longitudinal component E.x obtained by lon_x() is 0
 *       behind the pulse. A is evaluated in double precision.
 * 
 * @note The values are set inside the tile and on the first upper guard
 *       cell along all directions (upper PEC / PMC wall nodes); on internal
 *       tile / node boundaries these are overwritten by the guard cell
 *       update. Launch with grid( local_ntiles.x, local_ntiles.y ), requires
 *       at least 1 upper guard cell along all directions.
 * 
 * @tparam V        Vector potential, V( x, y ) returns (Ay, Az)
 * @param A         Vector potential
 * @param E_fld     E field grid
 * @param B_fld     B field grid
 * @param dx        Cell size
 */
template< class V >
__global__
void laser_fields(
    V const A,
    grid::tiled2d_vec3_view<float> E_fld, grid::tiled2d_vec3_view<float> B_fld, 
    float2 const dx )
{
    const uint2 tile_idx = make_uint2( blockIdx.x, blockIdx.y );

    float3 * const __restrict__ E = E_fld.tile_data( tile_idx );
    float3 * const __restrict__ B = B_fld.tile_data( tile_idx );

    const int ix0 = ( E_fld.local_tile_start.x + tile_idx.x ) * E_fld.tile_dims.x;
    const int iy0 = ( E_fld.local_tile_start.y + tile_idx.y ) * E_fld.tile_dims.y;
    const int ystride = E_fld.tile_ystride();

    const double dx_x = dx.x, dx_y = dx.y;

    // Vector potential at global grid position (gi, gj) (cell units)
    auto a = [&]( const double gi, const double gj ) {
        return A( gi * dx_x, gj * dx_y );
    };

    // Interior + first upper guard cell
    const int nx = E_fld.tile_dims.x + 1;
    const int ny = E_fld.tile_dims.y + 1;

    for( int idx = gpu::block::thread_rank(); idx < nx * ny; idx += gpu::block::num_threads() ) {
        const int ix = idx % nx;
        const int iy = idx / nx;

        const double i = ix0 + ix;
        const double j = iy0 + iy;

        // Ay at (j+½) and Az at (j), integer x positions
        const double Ay_0 = a( i,     j + 0.5 ).x;
        const double Ay_1 = a( i + 1, j + 0.5 ).x;
        const double Az_0 = a( i,     j       ).y;
        const double Az_1 = a( i + 1, j       ).y;

        const double Ey = ( a( i + 0.5, j + 0.5 ).x - a( i - 0.5, j + 0.5 ).x ) / dx_x;
        const double Ez = ( a( i + 0.5, j       ).y - a( i - 0.5, j       ).y ) / dx_x;

        const double Bx =   ( a( i, j + 1 ).y - Az_0 ) / dx_y;
        const double By = - ( Az_1 - Az_0 ) / dx_x;
        const double Bz =   ( Ay_1 - Ay_0 ) / dx_x;

        const int idx2 = ix + iy * ystride;
        E[ idx2 ] = make_float3( 0, Ey, Ez );
        B[ idx2 ] = make_float3( Bx, By, Bz );
    }
}

/**
 * @brief Divergence correction - Prefix scan local data to get longitudinal
 *        component E.x
 * 
 * @note One warp per row (iy) of the local grid, with a right to left
 *       inclusive warp scan along x. Rows include the first upper y guard
 *       cell of every tile (upper wall nodes, see laser_fields()), i.e.
 *       there are local_ntiles.y * ( tile_dims.y + 1 ) rows.
 * 
 * @note Must be called with grid( nrows ) and block( gpu::warp_size ).
 *       Guard cells must be valid on entry.
 *
 * @param E_grid        E field grid
 * @param dx_dy         Δx / Δy
 * @param sendbuf       Message send buffer (final sums, one per row)
 */
__global__
void lon_x_scan (
    grid::tiled2d_vec3_view<float> E_grid, 
    double const dx_dy, double * const __restrict__ sendbuf
)
{
    // Row is block ID
    const int row = blockIdx.x;

    // Get tile index and tile iy coordinate
    const int tile_idx_y = row / ( E_grid.tile_dims.y + 1 );
    const int iy         = row - tile_idx_y * ( E_grid.tile_dims.y + 1 );

    const int ystride = E_grid.tile_ystride();
    const int nx      = E_grid.tile_dims.x;
    const int laneId  = gpu::block::thread_rank();

    // Running sum, kept in registers (same value on all lanes)
    double divEx = 0;

    // Start of the rightmost warp-sized chunk in a tile
    const int start = ( ( nx - 1 ) / gpu::warp_size ) * gpu::warp_size;
    
    // Process tiles right to left
    for( int tile_idx_x = E_grid.local_ntiles.x - 1; tile_idx_x >= 0; tile_idx_x-- ) {

        float3 * const __restrict__ tile_E = E_grid.tile_data( tile_idx_x, tile_idx_y ) + iy * ystride;

        // All lanes leave this loop on the same iteration, so full mask
        // warp operations are safe
        for( int ix = start + laneId; ix >= 0; ix -= gpu::warp_size ) {

            double dEx = 0;

            // If inside tile read x divergence
            if ( ix < nx ) {
                dEx = dx_dy * ( tile_E[ ix + 1 ].y - tile_E[ ix + 1 - ystride ].y );
            }

            // Do a right to left inclusive scan
            #pragma unroll
            for( int i = 1; i < gpu::warp_size; i <<= 1 ) {
                const double tmpE = __shfl_down_sync( gpu::full_mask, dEx, i );
                if ( laneId < gpu::warp_size - i ) dEx += tmpE;
            }

            // If inside tile store longitudinal component
            if ( ix < nx ) tile_E[ ix ].x = divEx + dEx;

            // Lane 0 holds the chunk total, broadcast it to all lanes
            divEx += __shfl_sync( gpu::full_mask, dEx, 0 );
        }
    }
    
    if ( laneId == 0 ) {
        // Copy final divergence value to send buffer
        sendbuf[ row ] = divEx;
    }
}

/**
 * @brief Divergence correction - Add contribution from other parallel nodes
 * 
 * @note Must be called with grid( nrows ), see lon_x_scan()
 * 
 * @param E_grid        E field grid
 * @param recvbuf       Message receive buffer (one value per row)
 */
__global__
void lon_x_sum (
    grid::tiled2d_vec3_view<float> E_grid, 
    double const * const __restrict__ recvbuf
)
{
    // Row is block ID
    const int row = blockIdx.x;

    const double divEx = recvbuf[ row ];

    // Get tile index and tile iy coordinate
    const int tile_idx_y = row / ( E_grid.tile_dims.y + 1 );
    const int iy         = row - tile_idx_y * ( E_grid.tile_dims.y + 1 );

    const int ystride = E_grid.tile_ystride();

    for( int tile_idx_x = 0; tile_idx_x < (int) E_grid.local_ntiles.x; tile_idx_x++ ) {

        float3 * const __restrict__ tile_E = E_grid.tile_data( tile_idx_x, tile_idx_y ) + iy * ystride;

        for( int ix = gpu::block::thread_rank(); ix < (int) E_grid.tile_dims.x; ix += gpu::block::num_threads() ) {
            tile_E[ ix ].x += divEx;
        }
    }    
}

} // namespace kernel
} // namespace laser

namespace {

/**
 * @brief Get cell size from box size and global grid dimensions
 */
float2 cell_size( const grid::tiled2d_vec3<float> & E, const float2 box ) {
    return make_float2(
        box.x / E.get_global_dims().x,
        box.y / E.get_global_dims().y
    );
}

} // anonymous namespace

/**
 * @brief Validates laser parameters
 * 
 * @note Invalid parameters cause the simulation to stop (util::fatal)
 */
void laser::pulse::validate() const {

    if ( a0 <= 0 ) {
        util::fatal( "Invalid laser parameter (a0), must be > 0" );
    }    

    if ( omega0 <= 0 ) {
        util::fatal( "Invalid laser parameter (omega0), must be > 0" );
    }    

    // If fwhm > 0 it overrides the rise/flat/fall parameters, so these are
    // only checked when it is not set
    if ( fwhm <= 0 ) {
        if ( rise <= 0 ) {
            util::fatal( "Invalid laser parameter (rise), must be > 0" );
        }

        if ( flat < 0 ) {
            util::fatal( "Invalid laser parameter (flat), must be >= 0" );
        }

        if ( fall <= 0 ) {
            util::fatal( "Invalid laser parameter (fall), must be > 0" );
        }
    }
}

/**
 * @brief Get the longitudinal envelope
 * 
 * @note If fwhm > 0 this returns rise = fall = fwhm and flat = 0, otherwise
 *       the rise, flat and fall parameters are used
 * 
 * @return laser::envelope 
 */
laser::envelope laser::pulse::get_envelope() const {
    if ( fwhm > 0 ) {
        return laser::envelope{ start, fwhm, 0.0f, fwhm };
    }
    return laser::envelope{ start, rise, flat, fall };
}

/**
 * @brief Get the polarization direction
 * 
 * @note Uses cos_pol / sin_pol if either is set, otherwise these are
 *       calculated from the polarization angle
 * 
 * @return float2   { cos(polarization), sin(polarization) }
 */
float2 laser::pulse::get_polarization() const {
    if (( cos_pol == 0 ) && ( sin_pol == 0 )) {
        return make_float2( std::cos( polarization ), std::sin( polarization ) );
    }
    return make_float2( cos_pol, sin_pol );
}

/**
 * @brief Adds a new laser pulse onto an EMF object
 * 
 * @param emf   EMF object
 * @return      Returns 0 on success
 */
int laser::pulse::add( emf & emf ) const {

    grid::tiled2d_vec3<float> tmp_E( emf.E -> global_ntiles, emf.E -> tile_dims, emf.E -> gc, emf.E -> part );
    grid::tiled2d_vec3<float> tmp_B( emf.B -> global_ntiles, emf.B -> tile_dims, emf.B -> gc, emf.B -> part );

    // copy_to_gc() never writes guard cells on non-periodic global
    // boundaries, so these must start at zero
    tmp_E.zero();
    tmp_B.zero();

    // Get laser fields
    int ierr = launch( tmp_E, tmp_B, emf.box );

    // Add laser to simulation
    if ( ! ierr ) {
        // Get longitudinal components if needed
        lon_x( tmp_E, tmp_B, cell_size( tmp_E, emf.box ) );

        if ( filter > 0 ) {
            // Filtering along x commutes with the discrete divergence, so
            // the filtered field remains divergence free. The first upper
            // guard cell is also filtered (upper wall nodes)
            filter::compensated fcomp( filter::axis::x, filter );
            fcomp.apply( tmp_E, true );
            fcomp.apply( tmp_B, true );
        }
        emf.E->add( tmp_E );
        emf.B->add( tmp_B );

        // Update guard cells, including the image values outside conducting
        // walls (tmp_E / tmp_B only have valid guard cells between tiles /
        // nodes and across periodic boundaries)
        emf.update_gc();
    }

    return ierr;
}

/**
 * @brief Launches a plane wave
 * 
 * The E and B tiled grids have the complete laser field.
 * 
 * @param E     Electric field
 * @param B     Magnetic field
 * @param box   Box size
 * @return      Returns 0 on success
 */
int laser::plane_wave::launch( grid::tiled2d_vec3<float>& E, grid::tiled2d_vec3<float>& B, const float2 box ) const {

    validate();

    if ( E.gc.x.upper < 1 || E.gc.y.upper < 1 ) {
        util::fatal( "laser::plane_wave::launch() requires at least 1 upper guard cell along all directions" );
    }

    const float2 dx  = cell_size( E, box );
    const float2 pol = get_polarization();

    const kernel::plane_wave_A A {
        get_envelope(), omega0, a0, pol.x, pol.y
    };

    dim3 block( 64 );
    dim3 grid( E.get_local_ntiles().x, E.get_local_ntiles().y );

    kernel::laser_fields <<< grid, block >>> (
        A, E.view(), B.view(), dx
    );

    E.copy_to_gc();
    B.copy_to_gc();

    return 0;
}

/**
 * @brief Validate Gaussian laser parameters
 * 
 * @note Invalid parameters cause the simulation to stop (util::fatal)
 */
void laser::gaussian::validate() const {
    
    laser::pulse::validate();

    if ( W0 <= 0 ) {
        util::fatal( "Invalid laser parameter (W0), must be > 0" );
    }
}

/**
 * @brief Launches a Gaussian pulse
 * 
 * The E and B tiled grids have the complete laser field, except for E.x
 * (see lon_x())
 * 
 * @param E     Electric field
 * @param B     Magnetic field
 * @param box   Box size
 * @return      Returns 0 on success
 */
int laser::gaussian::launch( grid::tiled2d_vec3<float>& E, grid::tiled2d_vec3<float>& B, const float2 box ) const {

    validate();

    if ( E.gc.x.upper < 1 || E.gc.y.upper < 1 ) {
        util::fatal( "laser::gaussian::launch() requires at least 1 upper guard cell along all directions" );
    }

    const float2 dx  = cell_size( E, box );
    const float2 pol = get_polarization();

    const kernel::gaussian_A A {
        get_envelope(), omega0, W0, focus, axis, a0, pol.x, pol.y
    };

    dim3 block( 64 );
    dim3 grid( E.get_local_ntiles().x, E.get_local_ntiles().y );

    kernel::laser_fields <<< grid, block >>> (
        A, E.view(), B.view(), dx
    );

    // lon_x() reads neighboring cells across tile / node boundaries, so the
    // guard cells must be valid first
    E.copy_to_gc();
    B.copy_to_gc();

    return 0;
}

/**
 * @brief Sets the longitudinal component of E to ensure 0 divergence
 * 
 * @note B is not modified: B.x is obtained from the vector potential in
 *       launch(), and div B = 0 by construction.
 * 
 * @note Guard cells must be valid on entry. Guard cells are updated on exit.
 * 
 * @note Ex is obtained by integrating div E = 0 along x, from right to
 *       left. Since the transverse fields are x derivatives of the vector
 *       potential, Ex is 0 behind the pulse (no static tail).
 * 
 * @warning The algorithm assumes 0 field at the right boundary of the box
 *          (Ex = 0 at x = (nx + 1/2) Δx), i.e. the laser pulse must not
 *          extend beyond the right boundary.
 * 
 * @param E     E field
 * @param B     B field (not used)
 * @param dx    Cell size
 * @return      Returns 0 on success
 */
int laser::gaussian::lon_x( grid::tiled2d_vec3<float>& E, grid::tiled2d_vec3<float>&, const float2 dx ) const {

    if ( E.gc.y.lower < 1 || E.gc.x.upper < 1 || E.gc.y.upper < 1 ) {
        util::fatal( "laser::gaussian::lon_x() requires at least 1 lower y guard cell and 1 upper guard cell along all directions" );
    }

    // Rows include the first upper y guard cell of every tile
    const unsigned int nrows = E.get_local_ntiles().y * ( E.tile_dims.y + 1 );

    double * __restrict__ sendbuf = gpu::device::malloc<double>( nrows );

    const double dx_dy = (double) dx.x / (double) dx.y;

    dim3 grid( nrows );
    dim3 block( gpu::warp_size );

    laser::kernel::lon_x_scan <<< grid, block >>> ( 
        E.view(), dx_dy, sendbuf
    );

    // If there is a parallel partition along x, add in contribution from nodes to the right
    if ( E.part.dims.x > 1 ) {
        double * __restrict__ recvbuf = gpu::device::malloc<double>( nrows );
        
        // Create a communicator with nodes having the same y coordinate
        int color = E.part.get_coords().y;
        // Reorder ranks right to left
        int key   = E.part.dims.x - 1 - E.part.get_coords().x;
        MPI_Comm newcomm;
        MPI_Comm_split( E.part.get_comm(), color, key, &newcomm );
        
        // Ensure all device data is up to date
        gpu::device::sync();

        // Add contribution from all nodes to the right
        // Note: device buffers, requires CUDA-aware MPI
        MPI_Exscan( sendbuf, recvbuf, nrows, MPI_DOUBLE, MPI_SUM, newcomm );

        // Add result to local grid
        // Rightmost node should not do this because the exscan result is undetermined
        // i.e. not necessarily 0
        if ( key > 0 ) {
            laser::kernel::lon_x_sum <<< grid, block >>> ( 
                E.view(), recvbuf );
        }

        MPI_Comm_free( &newcomm );
        gpu::device::free( recvbuf );
    }

    // Free temporary memory
    gpu::device::free( sendbuf );

    // Correct longitudinal values on guard cells
    E.copy_to_gc();

    return 0;
}

} // namespace em2d
