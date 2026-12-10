#pragma once

#include "grid/flat3d.cuh"
#include "grid/flat3d_xyz.cuh"
#include "grid/fft3d.cuh"

#include "core/gpu.cuh"
#include "util/complex.hpp"

namespace em3ds {

namespace filter {

using complex_t = util::complex64;

class digital {
    public:
    virtual std::unique_ptr<digital> clone() const = 0;
    virtual void apply( grid::flat3d<complex_t> & fld )  = 0;
    virtual void apply( grid::flat3d_xyz<complex_t> & fld ) = 0;
    virtual ~digital() = default;
};

class none : public digital {
    public:
    std::unique_ptr<digital> clone() const override {
        return std::make_unique<none>( *this );
    }

    void apply( grid::flat3d<complex_t> & ) override { /* do nothing */ };
    void apply( grid::flat3d_xyz<complex_t> & ) override { /* do nothing */ };
};

namespace kernel {

/**
 * @brief Absolute value of a global k-space mode index stored in FFT order
 *
 * @param ki    Global index (0 ... n-1)
 * @param n     Number of modes
 * @return      |mode| (0 ... n/2)
 */
__device__ inline int abs_mode( const int ki, const int n ) {
    return abs( ( 2 * ki < n ) ? ki : ( ki - n ) );
}

/**
 * @brief First local kx index to be zeroed by the lowpass filter on a k-space
 *        row (fixed ky, kz)
 *
 * @note k-space is split along ky across ranks (cuFFTMp slab layout), local
 *       data is stored as [kz][ky_local][kx]. The mask depends only on kx,
 *       |ky| and |kz|, so the Hermitian symmetry of the r2c half spectrum is
 *       preserved.
 *
 * @tparam View     flat3d_view / flat3d_xyz_view type
 * @param view      Grid view (uses local_start, local_dims and global_dims)
 * @param iy        Local ky index
 * @param iz        Local kz index
 * @param cutoff    Cutoff as a fraction of the Nyquist mode along x, y and z
 * @return          Local kx index from which all modes are zeroed (0 zeroes
 *                  the whole row, >= local_dims.x zeroes nothing)
 */
template< class View >
__device__ inline int lowpass_ix0( const View & view, const int iy, const int iz, const float3 cutoff )
{
    static_assert( ! grid::fft::kspace_transposed, "Normal k-space layout expected" );

    const int nkx = view.global_dims.x;     // nx/2 + 1 (r2c half spectrum)
    const int nky = view.global_dims.y;
    const int nkz = view.global_dims.z;

    // Global |ky|, |kz| modes
    const int ky = abs_mode( int( view.local_start.y ) + iy, nky );
    const int kz = abs_mode( int( view.local_start.z ) + iz, nkz );

    // Cutoff positions in global grid
    const int kcx = cutoff.x * ( nkx - 1 );
    const int kcy = cutoff.y * ( nky / 2 );
    const int kcz = cutoff.z * ( nkz / 2 );

    // Row above the ky or kz cutoff: zero everything
    if ( ky > kcy || kz > kcz ) return 0;

    // Otherwise zero kx > kcx, converted to a local index
    const int ix0 = kcx + 1 - int( view.local_start.x );
    return ( ix0 > 0 ) ? ix0 : 0;
}

/**
 * @brief Lowpass filter kernel for scalar k-space grids
 *
 * @note Launch with grid( local_dims.y, local_dims.z ), one block per row
 */
__global__
static void lowpass( grid::flat3d_view<complex_t> view, float3 const cutoff )
{
    const int iy  = blockIdx.x;
    const int iz  = blockIdx.y;
    const int nx  = view.local_dims.x;
    const int ix0 = lowpass_ix0( view, iy, iz, cutoff );

    complex_t * __restrict__ row = & view.d_buffer[ ( size_t( iz ) * view.local_dims.y + iy ) * nx ];

    for( int ix = ix0 + int( gpu::block::thread_rank() ); ix < nx; ix += int( gpu::block::num_threads() ) ) {
        row[ ix ] = 0;
    }
}

/**
 * @brief Lowpass filter kernel for vector (3 component) k-space grids
 *
 * @note Launch with grid( local_dims.y, local_dims.z ), one block per row
 */
__global__
static void lowpass( grid::flat3d_xyz_view<complex_t> view, float3 const cutoff )
{
    const int iy  = blockIdx.x;
    const int iz  = blockIdx.y;
    const int nx  = view.local_dims.x;
    const int ix0 = lowpass_ix0( view, iy, iz, cutoff );

    const size_t off = ( size_t( iz ) * view.local_dims.y + iy ) * nx;
    complex_t * __restrict__ x_row = & view.x_buffer[ off ];
    complex_t * __restrict__ y_row = & view.y_buffer[ off ];
    complex_t * __restrict__ z_row = & view.z_buffer[ off ];

    for( int ix = ix0 + int( gpu::block::thread_rank() ); ix < nx; ix += int( gpu::block::num_threads() ) ) {
        x_row[ ix ] = 0;
        y_row[ ix ] = 0;
        z_row[ ix ] = 0;
    }
}

} // namespace kernel

/**
 * @brief Sharp (brick-wall) spectral lowpass filter
 *
 * Zeroes all modes with kx > cutoff.x * kx_Nyquist, |ky| > cutoff.y * ky_Nyquist
 * or |kz| > cutoff.z * kz_Nyquist
 */
class lowpass : public digital {
    protected:

    /// @brief Cutoff as a fraction of the Nyquist mode, in [0,1] along each direction
    const float3 cutoff;

    template< class Grid >
    void apply_grid( Grid & fld ) {
        const uint3 ld = fld.get_local_dims();
        if ( ld.x > 0 && ld.y > 0 && ld.z > 0 ) {
            dim3 grid( ld.y, ld.z );
            kernel::lowpass <<< grid, 256 >>> ( fld.view(), cutoff );
        }
    }

    public:

    /**
     * @brief Construct a new lowpass filter
     *
     * @param cutoff    Cutoff as a fraction of the Nyquist mode along x, y
     *                  and z, must be in [0,1] (1 keeps all modes)
     */
    lowpass( const float3 cutoff ) : cutoff( cutoff ) {
        if ( cutoff.x < 0.f || cutoff.x > 1.f ||
             cutoff.y < 0.f || cutoff.y > 1.f ||
             cutoff.z < 0.f || cutoff.z > 1.f ) {
            util::fatal( "filter::lowpass: cutoff values must be in the range [0,1]" );
        }
    };

    std::unique_ptr<digital> clone() const override {
        return std::make_unique<lowpass>( *this );
    }

    void apply( grid::flat3d<complex_t> & fld ) override { apply_grid( fld ); }

    void apply( grid::flat3d_xyz<complex_t> & fld ) override { apply_grid( fld ); }
};

} // namespace filter

} // namespace em3ds
