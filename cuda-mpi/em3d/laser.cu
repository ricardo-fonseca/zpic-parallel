#include "core/gpu.cuh"
#include "grid/tiled3d_vec3.cuh"
#include "laser.hpp"

#include <iostream>
#include <cmath>

#include "filter.hpp"

namespace em3d {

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
     * @brief Transverse vector potential (Ay, Az) at position (x,y,z)
     */
    __device__ double2 operator()( const double x, const double, const double ) const {
        const double a = a0 * lon_env( env, x ) * sin( k * x );
        return make_double2( a * cos_pol, a * sin_pol );
    }
};

/**
 * @brief Gaussian beam vector potential
 * 
 * @note Paraxial 3D Gaussian beam, amplitude W0/W(x), Gouy phase atan(x/z0):
 *       A = a0 env(x) (W0/W) exp(-r²/W²) sin( k (x + r²/2R) - gouy )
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
    /// @brief Beam axis position (y,z)
    double axis_y, axis_z;
    /// @brief Vector potential amplitude (a0)
    double a0;
    /// @brief Cosine of the polarization angle
    double cos_pol;
    /// @brief Sine of the polarization angle
    double sin_pol;

    /**
     * @brief Transverse vector potential (Ay, Az) at position (x,y,z)
     */
    __device__ double2 operator()( const double x, const double y, const double z ) const {
        const double r2   = ( y - axis_y ) * ( y - axis_y ) + ( z - axis_z ) * ( z - axis_z );
        const double zf   = x - focus;
        const double z0   = omega0 * ( W0 * W0 ) / 2;
        const double curv = 0.5 * r2 * zf / ( z0*z0 + zf*zf );
        const double rWl2 = ( z0*z0 ) / ( z0*z0 + zf*zf );
        const double gouy = atan2( zf, z0 );

        const double a = a0 * lon_env( env, x ) * sqrt( rWl2 ) * exp( - r2 * rWl2 / ( W0 * W0 ) ) *
                         sin( omega0 * ( zf + curv ) - gouy );
        return make_double2( a * cos_pol, a * sin_pol );
    }
};

/**
 * @brief Sets the laser fields from the vector potential
 * 
 * @note The laser fields are obtained from the transverse vector potential
 *       A = (0, Ay, Az) of a pulse moving along +x, A( x - t, y, z ), as
 *       E⊥ = - ∂A/∂t = ∂A/∂x and B = ∇ × A, using centered differences on
 *       the Yee grid positions (E.x is set later by lon_x(), if required):
 * 
 *          E.y (i, j+½, k)     = [ Ay(i+½) - Ay(i-½) ] / Δx
 *          E.z (i, j, k+½)     = [ Az(i+½) - Az(i-½) ] / Δx
 *          B.x (i, j+½, k+½)   = [ Az(j+1) - Az(j) ] / Δy - [ Ay(k+1) - Ay(k) ] / Δz
 *          B.y (i+½, j, k+½)   = - [ Az(i+1) - Az(i) ] / Δx
 *          B.z (i+½, j+½, k)   = [ Ay(i+1) - Ay(i) ] / Δx
 * 
 *       B is the discrete curl of A, so div B = 0 exactly, and the sums
 *       along x of the transverse E components vanish (for A = 0 at both
 *       ends), so the longitudinal component E.x obtained by lon_x() is 0
 *       behind the pulse. A is evaluated in double precision.
 * 
 * @note The values are set inside the tile and on the first upper guard
 *       cell along all directions (upper PEC / PMC wall nodes); on internal
 *       tile / node boundaries these are overwritten by the guard cell
 *       update. Launch with grid( local_ntiles.x, local_ntiles.y,
 *       local_ntiles.z ), requires at least 1 upper guard cell along all
 *       directions.
 * 
 * @tparam V        Vector potential, V( x, y, z ) returns (Ay, Az)
 * @param A         Vector potential
 * @param E_fld     E field grid
 * @param B_fld     B field grid
 * @param dx        Cell size
 */
template< class V >
__global__
void laser_fields(
    V const A,
    grid::tiled3d_vec3_view<float> E_fld, grid::tiled3d_vec3_view<float> B_fld, 
    float3 const dx )
{
    const uint3 tile_idx = make_uint3( blockIdx.x, blockIdx.y, blockIdx.z );

    float3 * const __restrict__ E = E_fld.tile_data( tile_idx );
    float3 * const __restrict__ B = B_fld.tile_data( tile_idx );

    const int ix0 = ( E_fld.local_tile_start.x + tile_idx.x ) * E_fld.tile_dims.x;
    const int iy0 = ( E_fld.local_tile_start.y + tile_idx.y ) * E_fld.tile_dims.y;
    const int iz0 = ( E_fld.local_tile_start.z + tile_idx.z ) * E_fld.tile_dims.z;
    const int ystride = E_fld.tile_ystride();
    const int zstride = E_fld.tile_zstride();

    const double dx_x = dx.x, dx_y = dx.y, dx_z = dx.z;

    // Vector potential at global grid position (gi, gj, gk) (cell units)
    auto a = [&]( const double gi, const double gj, const double gk ) {
        return A( gi * dx_x, gj * dx_y, gk * dx_z );
    };

    // Interior + first upper guard cell
    const int nx = E_fld.tile_dims.x + 1;
    const int ny = E_fld.tile_dims.y + 1;
    const int nz = E_fld.tile_dims.z + 1;

    for( int idx = gpu::block::thread_rank(); idx < nx * ny * nz; idx += gpu::block::num_threads() ) {
        const int ix = idx % nx;
        const int iy = ( idx / nx ) % ny;
        const int iz = idx / ( nx * ny );

        const double i = ix0 + ix;
        const double j = iy0 + iy;
        const double k = iz0 + iz;

        // Ay at (j+½, k) and Az at (j, k+½), integer x positions
        const double Ay_0 = a( i,     j + 0.5, k       ).x;
        const double Ay_1 = a( i + 1, j + 0.5, k       ).x;
        const double Az_0 = a( i,     j,       k + 0.5 ).y;
        const double Az_1 = a( i + 1, j,       k + 0.5 ).y;

        const double Ey = ( a( i + 0.5, j + 0.5, k       ).x - a( i - 0.5, j + 0.5, k       ).x ) / dx_x;
        const double Ez = ( a( i + 0.5, j,       k + 0.5 ).y - a( i - 0.5, j,       k + 0.5 ).y ) / dx_x;

        const double Bx = ( a( i, j + 1,   k + 0.5 ).y - Az_0 ) / dx_y -
                          ( a( i, j + 0.5, k + 1   ).x - Ay_0 ) / dx_z;
        const double By = - ( Az_1 - Az_0 ) / dx_x;
        const double Bz =   ( Ay_1 - Ay_0 ) / dx_x;

        const int idx3 = ix + iy * ystride + iz * zstride;
        E[ idx3 ] = make_float3( 0, Ey, Ez );
        B[ idx3 ] = make_float3( Bx, By, Bz );
    }
}

/**
 * @brief Divergence correction - Prefix scan local data to get longitudinal
 *        component E.x
 * 
 * @note One warp per row (iy, iz) of the local grid, with a right to left
 *       inclusive warp scan along x. Rows include the first upper y / z
 *       guard cell of every tile (upper wall nodes, see laser_fields()),
 *       i.e. there are local_ntiles.y * ( tile_dims.y + 1 ) rows along y
 *       and local_ntiles.z * ( tile_dims.z + 1 ) along z.
 * 
 * @note Must be called with grid( nrows_y, nrows_z ) and
 *       block( gpu::warp_size ). Guard cells must be valid on entry.
 *
 * @param E_grid        E field grid
 * @param dx_dy         Δx / Δy
 * @param dx_dz         Δx / Δz
 * @param sendbuf       Message send buffer (final sums, one per row)
 */
__global__
void lon_x_scan (
    grid::tiled3d_vec3_view<float> E_grid, 
    double const dx_dy, double const dx_dz,
    double * const __restrict__ sendbuf
)
{
    // Row is block ID
    const int row_y = blockIdx.x;
    const int row_z = blockIdx.y;

    // Get tile index and tile iy / iz coordinates
    const int tile_idx_y = row_y / ( E_grid.tile_dims.y + 1 );
    const int iy         = row_y - tile_idx_y * ( E_grid.tile_dims.y + 1 );
    const int tile_idx_z = row_z / ( E_grid.tile_dims.z + 1 );
    const int iz         = row_z - tile_idx_z * ( E_grid.tile_dims.z + 1 );

    const int ystride = E_grid.tile_ystride();
    const int zstride = E_grid.tile_zstride();
    const int nx      = E_grid.tile_dims.x;
    const int laneId  = gpu::block::thread_rank();

    // Running sum, kept in registers (same value on all lanes)
    double divEx = 0;

    // Start of the rightmost warp-sized chunk in a tile
    const int start = ( ( nx - 1 ) / gpu::warp_size ) * gpu::warp_size;

    // Process tiles right to left
    for( int tile_idx_x = E_grid.local_ntiles.x - 1; tile_idx_x >= 0; tile_idx_x-- ) {

        float3 * const __restrict__ tile_E = E_grid.tile_data( tile_idx_x, tile_idx_y, tile_idx_z ) + 
            iy * ystride + iz * zstride;

        // All lanes leave this loop on the same iteration, so full mask
        // warp operations are safe
        for( int ix = start + laneId; ix >= 0; ix -= gpu::warp_size ) {

            double dEx = 0;

            // If inside tile read x divergence
            if ( ix < nx ) {
                dEx = dx_dy * ( tile_E[ ix + 1 ].y - tile_E[ ix + 1 - ystride ].y ) +
                      dx_dz * ( tile_E[ ix + 1 ].z - tile_E[ ix + 1 - zstride ].z );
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
        sendbuf[ row_z * gridDim.x + row_y ] = divEx;
    }
}

/**
 * @brief Divergence correction - Add contribution from other parallel nodes
 * 
 * @note Must be called with grid( nrows_y, nrows_z ), see lon_x_scan()
 * 
 * @param E_grid        E field grid
 * @param recvbuf       Message receive buffer (one value per row)
 */
__global__
void lon_x_sum (
    grid::tiled3d_vec3_view<float> E_grid, 
    double const * const __restrict__ recvbuf
)
{
    // Row is block ID
    const int row_y = blockIdx.x;
    const int row_z = blockIdx.y;

    const double divEx = recvbuf[ row_z * gridDim.x + row_y ];

    // Get tile index and tile iy / iz coordinates
    const int tile_idx_y = row_y / ( E_grid.tile_dims.y + 1 );
    const int iy         = row_y - tile_idx_y * ( E_grid.tile_dims.y + 1 );
    const int tile_idx_z = row_z / ( E_grid.tile_dims.z + 1 );
    const int iz         = row_z - tile_idx_z * ( E_grid.tile_dims.z + 1 );

    const int ystride = E_grid.tile_ystride();
    const int zstride = E_grid.tile_zstride();

    for( int tile_idx_x = 0; tile_idx_x < (int) E_grid.local_ntiles.x; tile_idx_x++ ) {

        float3 * const __restrict__ tile_E = E_grid.tile_data( tile_idx_x, tile_idx_y, tile_idx_z ) + 
            iy * ystride + iz * zstride;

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
float3 cell_size( const grid::tiled3d_vec3<float> & E, const float3 box ) {
    return make_float3(
        box.x / E.get_global_dims().x,
        box.y / E.get_global_dims().y,
        box.z / E.get_global_dims().z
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

    grid::tiled3d_vec3<float> tmp_E( emf.E -> global_ntiles, emf.E -> tile_dims, emf.E -> gc, emf.E -> get_part() );
    grid::tiled3d_vec3<float> tmp_B( emf.B -> global_ntiles, emf.B -> tile_dims, emf.B -> gc, emf.B -> get_part() );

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

        emf.E -> add( tmp_E );
        emf.B -> add( tmp_B );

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
int laser::plane_wave::launch( grid::tiled3d_vec3<float>& E, grid::tiled3d_vec3<float>& B, const float3 box ) const {

    validate();

    if ( E.gc.x.upper < 1 || E.gc.y.upper < 1 || E.gc.z.upper < 1 ) {
        util::fatal( "laser::plane_wave::launch() requires at least 1 upper guard cell along all directions" );
    }

    const float3 dx  = cell_size( E, box );
    const float2 pol = get_polarization();

    const kernel::plane_wave_A A {
        get_envelope(), omega0, a0, pol.x, pol.y
    };

    dim3 block( 64 );
    dim3 grid( E.get_local_ntiles().x, E.get_local_ntiles().y, E.get_local_ntiles().z );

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
int laser::gaussian::launch( grid::tiled3d_vec3<float>& E, grid::tiled3d_vec3<float>& B, const float3 box ) const {

    validate();

    if ( E.gc.x.upper < 1 || E.gc.y.upper < 1 || E.gc.z.upper < 1 ) {
        util::fatal( "laser::gaussian::launch() requires at least 1 upper guard cell along all directions" );
    }

    const float3 dx  = cell_size( E, box );
    const float2 pol = get_polarization();

    const kernel::gaussian_A A {
        get_envelope(), omega0, W0, focus, axis.x, axis.y, a0, pol.x, pol.y
    };

    dim3 block( 64 );
    dim3 grid( E.get_local_ntiles().x, E.get_local_ntiles().y, E.get_local_ntiles().z );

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
 *       potential, Ex is 0 behind the pulse (no static tail). The order of
 *       the (double precision) sums depends on the tile size and parallel
 *       partition, so results may differ in the last bit for different
 *       partitions.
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
int laser::gaussian::lon_x( grid::tiled3d_vec3<float>& E, grid::tiled3d_vec3<float>&, const float3 dx ) const {

    if ( E.gc.y.lower < 1 || E.gc.z.lower < 1 || E.gc.x.upper < 1 || E.gc.y.upper < 1 || E.gc.z.upper < 1 ) {
        util::fatal( "laser::gaussian::lon_x() requires at least 1 lower y, z guard cell and 1 upper guard cell along all directions" );
    }

    // Rows include the first upper y / z guard cell of every tile
    const uint3 lnt = E.get_local_ntiles();
    const unsigned int nrows_y = lnt.y * ( E.tile_dims.y + 1 );
    const unsigned int nrows_z = lnt.z * ( E.tile_dims.z + 1 );
    const size_t nrows = static_cast<size_t>( nrows_y ) * nrows_z;

    double * __restrict__ sendbuf = gpu::device::malloc<double>( nrows );

    const double dx_dy = (double) dx.x / (double) dx.y;
    const double dx_dz = (double) dx.x / (double) dx.z;

    dim3 grid( nrows_y, nrows_z );
    dim3 block( gpu::warp_size );

    laser::kernel::lon_x_scan <<< grid, block >>> ( 
        E.view(), dx_dy, dx_dz, sendbuf
    );

    // If there is a parallel partition along x, add in contribution from nodes to the right
    const auto & part = E.get_part();
    if ( part.dims.x > 1 ) {
        double * __restrict__ recvbuf = gpu::device::malloc<double>( nrows );

        // Create a communicator with nodes having the same y, z coordinates
        const int3 coords = part.get_coords();
        int color = coords.z * part.dims.y + coords.y;
        // Reorder ranks right to left
        int key   = part.dims.x - 1 - coords.x;
        MPI_Comm newcomm;
        MPI_Comm_split( part.get_comm(), color, key, &newcomm );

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

} // namespace em3d
