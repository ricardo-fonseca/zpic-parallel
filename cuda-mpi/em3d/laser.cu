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
 * @brief Plane wave kernel parameters
 */
struct plane_wave_params {
    /// @brief Longitudinal envelope
    envelope env;
    /// @brief Wavenumber (= omega0, normalized units)
    float k;
    /// @brief Field amplitude (omega0 * a0)
    float amp;
    /// @brief Cosine of the polarization angle
    float cos_pol;
    /// @brief Sine of the polarization angle
    float sin_pol;
};

/**
 * @brief Gaussian beam kernel parameters
 */
struct gaussian_params {
    /// @brief Longitudinal envelope
    envelope env;
    /// @brief Laser frequency
    float omega0;
    /// @brief Beam waist
    float W0;
    /// @brief Focal plane position
    float focus;
    /// @brief Beam axis position (y,z)
    float2 axis;
    /// @brief Field amplitude (omega0 * a0)
    float amp;
    /// @brief Cosine of the polarization angle
    float cos_pol;
    /// @brief Sine of the polarization angle
    float sin_pol;
};

/**
 * @brief Gets longitudinal laser envelope at a given position
 *
 * @param env       Envelope parameters
 * @param z         Position
 * @return float    Laser envelope
 */
__device__
inline float lon_env( const laser::envelope & env, const float z ) {

    if ( z > env.start ) {
        // Ahead of laser
        return 0.0f;
    } else if ( z > env.start - env.rise ) {
        // Laser rise
        const float csi = z - env.start;
        const float e = sinf( static_cast<float>(M_PI_2) * csi / env.rise );
        return e*e;
    } else if ( z > env.start - (env.rise + env.flat) ) {
        // Flat-top
        return 1.0f;
    } else if ( z > env.start - (env.rise + env.flat + env.fall) ) {
        // Laser fall
        const float csi = z - (env.start - env.rise - env.flat - env.fall);
        const float e = sinf( static_cast<float>(M_PI_2) * csi / env.fall );
        return e*e;
    }

    // Before laser
    return 0.0f;
}

/**
 * @brief Divergence correction - sets the longitudinal components (Ex, Bx)
 *        by integrating div E = div B = 0 along x, from right to left
 * 
 * @note One thread per row (iy, iz) of the local grid, each row summed
 *       sequentially (in double precision) right to left. Rows include the
 *       first upper y / z guard cell of every tile (upper wall nodes, see
 *       pulse::launch()); Bx is only computed on interior rows. Launch with
 *       a 1D grid, any size (grid-stride loop over rows).
 * 
 * @note The running sums start with the values in `recv` (contribution of
 *       the nodes to the right, 0 on the rightmost node), and the final sums
 *       are stored in `send`. Guard cells must be valid on entry.
 * 
 * @note With xext = 1 (rightmost node, non-periodic x) the Bx sum also
 *       includes the first upper x guard cell of the last tile (upper x wall
 *       node), so that div B = 0 also holds in the cell beyond it (By, Bz
 *       are set there by the laser kernel, Bx = 0 is assumed at the next
 *       node). Ex needs no extension, since Ey, Ez are 0 at the second upper
 *       x guard cell.
 * 
 * @param E_grid        E field grid
 * @param B_grid        B field grid
 * @param dx_dy         Δx / Δy
 * @param dx_dz         Δx / Δz
 * @param xext          Include the first upper x guard cell in the Bx sum
 *                      (last tile only)
 * @param recv          Initial sums (Ex for all rows, followed by Bx)
 * @param send          Final sums (Ex for all rows, followed by Bx)
 */
__global__
void lon_x_scan (
    grid::tiled3d_vec3_view<float> E_grid, 
    grid::tiled3d_vec3_view<float> B_grid,
    double const dx_dy, double const dx_dz, int const xext,
    double const * const __restrict__ recv, double * const __restrict__ send
)
{
    const uint3 nx = E_grid.tile_dims;

    // Rows include the first upper guard cell of every tile
    const int nry   = E_grid.local_ntiles.y * ( nx.y + 1 );
    const int nrz   = E_grid.local_ntiles.z * ( nx.z + 1 );
    const int nrows = nry * nrz;

    const int ystride = E_grid.tile_ystride();
    const int zstride = E_grid.tile_zstride();

    for( int row = blockIdx.x * blockDim.x + threadIdx.x; row < nrows; row += gridDim.x * blockDim.x ) {
        const int ty = ( row % nry ) / ( nx.y + 1 );
        const int iy = ( row % nry ) % ( nx.y + 1 );
        const int tz = ( row / nry ) / ( nx.z + 1 );
        const int iz = ( row / nry ) % ( nx.z + 1 );

        // Bx is only required on interior rows
        const bool inner = ( iy < (int) nx.y ) && ( iz < (int) nx.z );

        double divEx = recv[ row ];
        double divBx = recv[ nrows + row ];

        for( int tx = E_grid.local_ntiles.x - 1; tx >= 0; tx-- ) {
            float3 * const __restrict__ E = E_grid.tile_data( tx, ty, tz );
            float3 * const __restrict__ B = B_grid.tile_data( tx, ty, tz );

            const int ix0 = ( tx == (int) E_grid.local_ntiles.x - 1 ) ? nx.x - 1 + xext : nx.x - 1;
            for( int ix = ix0; ix >= 0; ix-- ) {
                const int i = ix + iy * ystride + iz * zstride;

                if ( ix < (int) nx.x ) {
                    divEx += dx_dy * ( E[ i + 1 ].y - E[ i + 1 - ystride ].y ) +
                             dx_dz * ( E[ i + 1 ].z - E[ i + 1 - zstride ].z );
                    E[ i ].x = divEx;
                }

                if ( inner ) {
                    divBx += dx_dy * ( B[ i + ystride ].y - B[ i ].y ) + 
                             dx_dz * ( B[ i + zstride ].z - B[ i ].z );
                    B[ i ].x = divBx;
                }
            }
        }

        send[ row ]         = divEx;
        send[ nrows + row ] = divBx;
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

namespace laser {
namespace kernel {

/**
 * @brief Sets plane wave laser fields
 *
 * @note Fields are set on the Yee grid: the transverse E components at x
 *       and the transverse B components at x + Δx/2. The values are set
 *       inside the tile and on the first upper guard cell along all
 *       directions (upper wall nodes); on internal tile / node boundaries
 *       these are overwritten by the guard cell update.
 *
 * @note Launch with grid( local_ntiles.x, local_ntiles.y, local_ntiles.z ),
 *       requires at least 1 upper guard cell along all directions.
 *
 * @param p                 Plane wave parameters
 * @param E_fld             E field grid
 * @param B_fld             B field grid
 * @param dx                Cell size
 */
__global__
void plane_wave(
    plane_wave_params const p,
    grid::tiled3d_vec3_view<float> E_fld, grid::tiled3d_vec3_view<float> B_fld,
    float3 const dx )
{
    const uint3 tile_idx = make_uint3( blockIdx.x, blockIdx.y, blockIdx.z );

    float3 * const __restrict__ E = E_fld.tile_data( tile_idx );
    float3 * const __restrict__ B = B_fld.tile_data( tile_idx );

    const int ix0 = ( E_fld.local_tile_start.x + tile_idx.x ) * E_fld.tile_dims.x;
    const int ystride = E_fld.tile_ystride();
    const int zstride = E_fld.tile_zstride();

    // Interior + first upper guard cell
    const int nx = E_fld.tile_dims.x + 1;
    const int ny = E_fld.tile_dims.y + 1;
    const int nz = E_fld.tile_dims.z + 1;

    for( int idx = gpu::block::thread_rank(); idx < nx * ny * nz; idx += gpu::block::num_threads() ) {
        const int ix = idx % nx;
        const int iy = ( idx / nx ) % ny;
        const int iz = idx / ( nx * ny );

        const float x   = ( ix0 + ix ) * dx.x;
        const float x_2 = ( ix0 + ix + 0.5f ) * dx.x;

        const float fld   = p.amp * lon_env( p.env, x   ) * cosf( p.k * x   );
        const float fld_2 = p.amp * lon_env( p.env, x_2 ) * cosf( p.k * x_2 );

        const int i = ix + iy * ystride + iz * zstride;

        E[ i ] = make_float3(
            0,
            +fld * p.cos_pol,
            +fld * p.sin_pol
        );

        B[ i ] = make_float3(
            0,
            -fld_2 * p.sin_pol,
            +fld_2 * p.cos_pol
        );
    }
}

} // namespace kernel
} // namespace laser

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

    const kernel::plane_wave_params p {
        get_envelope(), omega0, omega0 * a0, pol.x, pol.y
    };

    dim3 block( 64 );
    dim3 grid( E.get_local_ntiles().x, E.get_local_ntiles().y, E.get_local_ntiles().z );

    kernel::plane_wave <<< grid, block >>> (
        p, E.view(), B.view(), dx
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

namespace laser {
namespace kernel {

/**
 * @brief Gaussian beam transverse profile and phase (3D)
 * 
 * @note Paraxial Gaussian beam, amplitude W0/W(z), Gouy phase atan(z/z0)
 * 
 * @param p     Gaussian beam parameters
 * @param z     Distance from focal plane
 * @param r2    Distance from beam axis, squared
 * @return      Field profile (normalized)
 */
__device__
inline float gauss_phase( const gaussian_params & p, const float z, const float r2 ) {
    const float z0   = p.omega0 * ( p.W0 * p.W0 ) / 2;
    const float curv = 0.5f * r2 * z / ( z0*z0 + z*z );
    const float rWl2 = ( z0*z0 ) / ( z0*z0 + z*z );
    const float gouy_shift = atan2f( z, z0 );

    return sqrtf( rWl2 ) * 
        expf( - r2 * rWl2 / ( p.W0 * p.W0 ) ) * 
        cosf( p.omega0 * ( z + curv ) - gouy_shift );
}

/**
 * @brief Sets Gaussian beam laser fields (transverse components)
 * 
 * @note Fields are set on the Yee grid:
 *       E.y at (x, y + Δy/2, z), E.z at (x, y, z + Δz/2),
 *       B.y at (x + Δx/2, y, z + Δz/2), B.z at (x + Δx/2, y + Δy/2, z).
 *       The values are set inside the tile and on the first upper guard
 *       cell along all directions (see plane_wave()).
 * 
 * @note Launch with grid( local_ntiles.x, local_ntiles.y, local_ntiles.z ),
 *       requires at least 1 upper guard cell along all directions.
 * 
 * @param p                 Gaussian beam parameters
 * @param E_fld             E field grid
 * @param B_fld             B field grid
 * @param dx                Cell size
 */
__global__
void gaussian( 
    gaussian_params const p, 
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

    // Interior + first upper guard cell
    const int nx = E_fld.tile_dims.x + 1;
    const int ny = E_fld.tile_dims.y + 1;
    const int nz = E_fld.tile_dims.z + 1;

    for( int idx = gpu::block::thread_rank(); idx < nx * ny * nz; idx += gpu::block::num_threads() ) {
        const int ix = idx % nx;
        const int iy = ( idx / nx ) % ny;
        const int iz = idx / ( nx * ny );

        const float x   = ( ix0 + ix ) * dx.x;
        const float x_2 = ( ix0 + ix + 0.5f ) * dx.x;

        // Transverse positions relative to the beam axis
        const float y   = ( iy0 + iy ) * dx.y - p.axis.x;
        const float y_2 = ( iy0 + iy + 0.5f ) * dx.y - p.axis.x;
        const float z   = ( iz0 + iz ) * dx.z - p.axis.y;
        const float z_2 = ( iz0 + iz + 0.5f ) * dx.z - p.axis.y;

        const float lenv   = p.amp * lon_env( p.env, x );
        const float lenv_2 = p.amp * lon_env( p.env, x_2 );

        const int i = ix + iy * ystride + iz * zstride;

        E[ i ] = make_float3(
            0,
            +lenv * gauss_phase( p, x - p.focus, y_2 * y_2 + z * z ) * p.cos_pol,
            +lenv * gauss_phase( p, x - p.focus, y * y + z_2 * z_2 ) * p.sin_pol
        );

        B[ i ] = make_float3(
            0,
            -lenv_2 * gauss_phase( p, x_2 - p.focus, y * y + z_2 * z_2 ) * p.sin_pol,
            +lenv_2 * gauss_phase( p, x_2 - p.focus, y_2 * y_2 + z * z ) * p.cos_pol
        );
    }
}

} // namespace kernel
} // namespace laser

/**
 * @brief Launches a Gaussian pulse
 * 
 * The E and B tiled grids have only the transverse field components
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

    const kernel::gaussian_params p {
        get_envelope(), omega0, W0, focus, axis, omega0 * a0, pol.x, pol.y
    };

    dim3 block( 64 );
    dim3 grid( E.get_local_ntiles().x, E.get_local_ntiles().y, E.get_local_ntiles().z );

    kernel::gaussian <<< grid, block >>> (
        p, E.view(), B.view(), dx
    );

    // lon_x() reads neighboring cells across tile / node boundaries, so the
    // guard cells must be valid first
    E.copy_to_gc();
    B.copy_to_gc();

    return 0;
}

/**
 * @brief Sets the longitudinal field components of E and B to ensure 0
 *        divergence
 * 
 * @note Guard cells must be valid on entry. Guard cells are updated on exit.
 * 
 * @note Ex and Bx are obtained by integrating div E = div B = 0 along x, from
 *       right to left. Each row is summed sequentially in the same order
 *       for any partition or tile size: the nodes along x are processed in
 *       sequence, right to left, each one starting from the final sums of
 *       the node to its right, so that the results are bit-identical for
 *       all parallel partitions.
 * 
 * @warning The algorithm assumes 0 field at the right boundary of the box
 *          (Ex = 0 at x = (nx + 1/2) Δx and Bx = 0 at x = (nx + 1) Δx). If
 *          this is not true then the field values will be wrong.
 * 
 * @param E     E field
 * @param B     B field
 * @param dx    Cell size
 * @return      Returns 0 on success
 */
int laser::gaussian::lon_x( grid::tiled3d_vec3<float>& E, grid::tiled3d_vec3<float>& B, const float3 dx ) const {

    if ( E.gc.y.lower < 1 || E.gc.z.lower < 1 || E.gc.x.upper < 1 || E.gc.y.upper < 1 || E.gc.z.upper < 1 ) {
        util::fatal( "laser::gaussian::lon_x() requires at least 1 lower y, z guard cell and 1 upper guard cell along all directions" );
    }

    const uint3 lnt = E.get_local_ntiles();
    const size_t nrows = static_cast<size_t>( lnt.y * ( E.tile_dims.y + 1 ) ) * ( lnt.z * ( E.tile_dims.z + 1 ) );

    double * __restrict__ recvbuf = gpu::device::malloc<double>( 2 * nrows );
    double * __restrict__ sendbuf = gpu::device::malloc<double>( 2 * nrows );

    const double dx_dy = (double) dx.x / (double) dx.y;
    const double dx_dz = (double) dx.x / (double) dx.z;

    // Nodes along x are processed right to left
    const auto & part = E.get_part();
    const int3 coords = part.get_coords();
    const int  tag    = 0x300;
    MPI_Comm const comm = part.get_comm();

    if ( coords.x < (int) part.dims.x - 1 ) {
        // Note: device buffers, requires CUDA-aware MPI
        const int right = part.get_rank_coords( make_int3( coords.x + 1, coords.y, coords.z ) );
        MPI_Recv( recvbuf, 2 * nrows, MPI_DOUBLE, right, tag, comm, MPI_STATUS_IGNORE );
    } else {
        // Rightmost node, assumes 0 field at the right boundary
        gpu::device::zero( recvbuf, 2 * nrows );
    }

    // Upper x wall node (rightmost node, non-periodic x only)
    const int xext = ( coords.x == (int) part.dims.x - 1 && ! part.periodic.x ) ? 1 : 0;

    dim3 block( 64 );
    dim3 grid( ( nrows + block.x - 1 ) / block.x );
    laser::kernel::lon_x_scan <<< grid, block >>> ( 
        E.view(), B.view(), dx_dy, dx_dz, xext, recvbuf, sendbuf
    );

    if ( coords.x > 0 ) {
        // Ensure all device data is up to date
        gpu::device::sync();

        const int left = part.get_rank_coords( make_int3( coords.x - 1, coords.y, coords.z ) );
        MPI_Send( sendbuf, 2 * nrows, MPI_DOUBLE, left, tag, comm );
    }

    // Free temporary memory
    gpu::device::free( sendbuf );
    gpu::device::free( recvbuf );

    // Correct longitudinal values on guard cells
    E.copy_to_gc();
    B.copy_to_gc();

    return 0;
}

} // namespace em3d
