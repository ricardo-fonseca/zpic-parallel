#pragma once

/**
 * @file field.cuh
 * @brief Adds arbitrary (spatially dependent) values to the EM fields, e.g.
 *        for setting the initial fields
 */

#include <cmath>
#include <iostream>
#include <string>

#include "emf.hpp"
#include "util/memory.cuh"
#include "util/error.hpp"

namespace em3ds {

namespace field {

/**
 * @brief Uniform field, for field::electric / field::magnetic, e.g.:
 *
 *              field::magnetic( field::uniform{ 0, 0, 0.1 } ).add( sim.emf );
 */
struct uniform {
    /// @brief Field components
    double x, y, z;

    __host__ __device__
    double3 operator()( double3 const ) const { return make_double3( x, y, z ); }
};

namespace detail {

/// @brief Fraction of the field (rms) that can be removed without a warning
inline constexpr double max_removed = 1e-3;

/**
 * @brief Sets the values of a field grid (guard cells are not set)
 *
 * @note Launch with grid( local_ntiles.x, local_ntiles.y, local_ntiles.z ).
 *
 * @tparam F        Function type
 * @param fld       Field grid
 * @param f         Function, f( x ) returns the 3 field components at position
 *                  x. All components are defined at the cell nodes.
 * @param dx        Cell size
 * @param err       (device) Error flag, set if any value is not finite
 */
template< class F >
__global__
void set( grid::tiled3d_vec3_view<float> fld, F const f, double3 const dx, int * const err )
{
    uint3 const tile_idx = make_uint3( blockIdx.x, blockIdx.y, blockIdx.z );
    int3 const nx = make_int3( fld.tile_dims.x, fld.tile_dims.y, fld.tile_dims.z );

    // Position of the tile in the global grid (cells)
    int const gx = ( fld.local_tile_start.x + tile_idx.x ) * nx.x;
    int const gy = ( fld.local_tile_start.y + tile_idx.y ) * nx.y;
    int const gz = ( fld.local_tile_start.z + tile_idx.z ) * nx.z;

    float3 * const __restrict__ data = fld.tile_data( tile_idx );
    int const ystride = fld.tile_ystride();
    int const zstride = fld.tile_zstride();

    for( int idx = gpu::block::thread_rank(); idx < nx.x * nx.y * nx.z; idx += gpu::block::num_threads() ) {
        int const ix = idx % nx.x;
        int const iy = ( idx / nx.x ) % nx.y;
        int const iz = idx / ( nx.x * nx.y );

        double3 const v = f( make_double3( ( gx + ix ) * dx.x, ( gy + iy ) * dx.y, ( gz + iz ) * dx.z ) );
        float3 const val = make_float3( v.x, v.y, v.z );
        data[ ix + iy * ystride + iz * zstride ] = val;

        if ( ! ( isfinite( val.x ) && isfinite( val.y ) && isfinite( val.z ) ) ) *err = 1;
    }
}

/**
 * @brief Removes the parts of a (k-space) field that the solver does not
 *        support
 *
 * @details Removes:
 *          - The longitudinal part, F -= k ( k.F ) / k^2, since `fEt` and `fB`
 *            must be purely transverse. The uniform part (k = 0) is kept.
 *          - The modes at the Nyquist wave number along any direction. The
 *            sign of k is not defined for these modes, so the solver cannot
 *            advance them properly.
 *
 * @note Launch with grid( local_dims.y, local_dims.z ).
 *
 * @param view      View of the k-space field data
 * @param dk        k-space cell size
 * @param nx        Global number of cells along x (real space)
 * @param d_sum     (device) Sum of |F|^2 over all modes for (0) the complete
 *                  field, (1) the longitudinal part and (2) the Nyquist modes
 */
__global__
inline void project( grid::flat3d_xyz_view<emf::complex_t> view, float3 const dk,
    int const nx, double * const __restrict__ d_sum )
{
    static_assert( ! grid::fft::kspace_transposed, "Normal k-space layout expected" );

    int const iy = blockIdx.x;
    int const iz = blockIdx.y;
    int const giy = view.local_start.y + iy;
    int const giz = view.local_start.z + iz;
    float3 const kr = grid::fft::k( make_int3( 0, giy, giz ), view.global_dims, dk );

    bool const nyquist_yz = ( 2 * giy == int( view.global_dims.y ) ) || ( 2 * giz == int( view.global_dims.z ) );

    int const lnx = view.local_dims.x;
    size_t const off = ( size_t( iz ) * view.local_dims.y + iy ) * lnx;

    emf::complex_t * const __restrict__ fx = & view.x_buffer[ off ];
    emf::complex_t * const __restrict__ fy = & view.y_buffer[ off ];
    emf::complex_t * const __restrict__ fz = & view.z_buffer[ off ];

    double sum[3] = { 0, 0, 0 };

    for( int ix = gpu::block::thread_rank(); ix < lnx; ix += gpu::block::num_threads() ) {
        int const kix = view.local_start.x + ix;
        bool const nyquist_x = ( 2 * kix == nx );

        // Real and imaginary parts, the projection is done in double precision
        double3 re = make_double3( fx[ix].real(), fy[ix].real(), fz[ix].real() );
        double3 im = make_double3( fx[ix].imag(), fy[ix].imag(), fz[ix].imag() );

        // r2c half spectrum: modes with 0 < kx < nyquist also represent -k
        double const w = ( kix == 0 || nyquist_x ) ? 1 : 2;
        double const f2 = re.x * re.x + re.y * re.y + re.z * re.z + im.x * im.x + im.y * im.y + im.z * im.z;
        sum[0] += w * f2;

        if ( nyquist_yz || nyquist_x ) {
            sum[2] += w * f2;
            re = im = make_double3( 0, 0, 0 );
        } else {
            double3 const k = make_double3( kix * double( dk.x ), kr.y, kr.z );
            double const k2 = k.x * k.x + k.y * k.y + k.z * k.z;
            if ( k2 > 0 ) {
                double const kre = k.x * re.x + k.y * re.y + k.z * re.z;
                double const kim = k.x * im.x + k.y * im.y + k.z * im.z;
                sum[1] += w * ( kre * kre + kim * kim ) / k2;

                double const a = kre / k2, b = kim / k2;
                re = make_double3( re.x - k.x * a, re.y - k.y * a, re.z - k.z * a );
                im = make_double3( im.x - k.x * b, im.y - k.y * b, im.z - k.z * b );
            }
        }

        fx[ix] = emf::complex_t( re.x, im.x );
        fy[ix] = emf::complex_t( re.y, im.y );
        fz[ix] = emf::complex_t( re.z, im.z );
    }

    for( int i = 0; i < 3; i++ ) {
        double const s = gpu::warp::reduce_add( sum[i] );
        if ( gpu::warp::thread_rank() == 0 ) gpu::device::atomic_fetch_add( & d_sum[i], s );
    }
}

/**
 * @brief Adds values to the E or B field of an EMF object
 *
 * @tparam F            Function type
 * @param emf           EMF object
 * @param fld           Real space field to modify, * emf.E or * emf.B
 * @param kfld          k-space field to modify, * emf.fEt or * emf.fB
 * @param f             Function defining the values
 * @param name          Class name, for error / warning messages
 * @param hint          Reason for removing the longitudinal part, for warning
 *                      messages
 */
template< class F >
void add_field( emf & emf, grid::tiled3d_vec3<float> & fld, grid::flat3d_xyz<emf::complex_t> & kfld,
    F const & f, std::string const & name, std::string const & hint ) {

    grid::tiled3d_vec3<float> tmp( fld.global_ntiles, fld.tile_dims, fld.gc, fld.get_part() );
    uint3 const dims = tmp.get_global_dims();

    // Get field values
    {
        double3 const dx = make_double3( double( emf.box.x ) / dims.x, double( emf.box.y ) / dims.y, double( emf.box.z ) / dims.z );
        int * d_err = gpu::device::malloc<int>( 1 );
        gpu::device::zero( d_err, 1 );

        auto const ntiles = tmp.get_local_ntiles();
        dim3 grid( ntiles.x, ntiles.y, ntiles.z );
        dim3 block( 64 );
        detail::set <<< grid, block >>> ( tmp.view(), f, dx, d_err );

        int err;
        gpu::device::memcpy_tohost( &err, d_err, 1 );
        gpu::device::free( d_err );

        if ( err ) util::fatal( name + ": the function must return finite values" );
    }

    // Transform to k-space and remove unsupported parts
    grid::fft::r2c_plan3d dft_forward( tmp );
    auto fft_tmp = dft_forward.kspace_grid3();
    dft_forward.transform( fft_tmp, tmp );

    double sum[3];
    {
        double * d_sum = gpu::device::malloc<double>( 3 );
        gpu::device::zero( d_sum, 3 );

        auto const ld = fft_tmp.get_local_dims();
        dim3 grid( ld.y, ld.z );
        detail::project <<< grid, 256 >>> ( fft_tmp.view(), grid::fft::dk( emf.box ), dims.x, d_sum );

        gpu::device::memcpy_tohost( sum, d_sum, 3 );
        gpu::device::free( d_sum );
    }
    fld.get_part().allreduce( sum, 3, MPI_SUM );

    if ( mpi::root() && sum[0] > 0 ) {
        auto warn = [&]( double const s, std::string const & msg ) {
            double const removed = std::sqrt( s / sum[0] );
            if ( removed > max_removed )
                std::cout << "(*warning*) " << name << ": removed " << 100 * removed << "% (rms) of the field, "
                          << msg << '\n';
        };
        warn( sum[1], "longitudinal part (" + hint + ")" );
        warn( sum[2], "modes at the Nyquist wave number (field not resolved by the grid)" );
    }

    // Add to the k-space field, and to the real space field. The backward
    // transform also sets the guard cells.
    kfld.add( fft_tmp );
    emf.fft_backward -> transform( tmp, fft_tmp );
    fld.add( tmp );
}

} // namespace detail

/**
 * @brief Arbitrary electric field, to be added to the E field of an EMF object
 *
 * @details The field is defined by a functor with a device call operator
 *          taking the position and returning the 3 field components, both in
 *          double precision (simulation units, global coordinates), e.g.:
 *
 *              struct wave {
 *                  double E0, k;
 *                  __device__ double3 operator()( double3 x ) const {
 *                      return { 0, E0 * sin( k * x.x ), 0 };
 *                  }
 *              };
 *              field::electric( wave{ 0.1, 2.0 } ).add( sim.emf );
 *
 *          The functor is evaluated once per cell, all components are defined
 *          at the cell nodes. E and B are defined at the same time.
 *
 * @note Only the transverse (divergence free) and uniform parts of the field
 *       are added, since the solver calculates the longitudinal part from the
 *       charge density. An electrostatic field must be set using the charge
 *       density instead. A warning is printed if more than 0.1% (rms) of the
 *       field is removed.
 *
 * @note The field must be periodic. All values must be finite, this is checked
 *       and the code stops (util::fatal()) otherwise.
 *
 * @tparam F    Function type
 */
template< class F >
class electric {
    public:

    /// @brief Field function
    const F f;

    /**
     * @brief Construct a new electric field object
     *
     * @param f     Field function, f( x ) returns E at position x
     */
    explicit electric( F const & f ) : f( f ) {}

    /**
     * @brief Adds the field to an EMF object
     *
     * @warning Collective operation, must be called by all parallel nodes.
     *
     * @param emf   EMF object
     */
    void add( emf & emf ) const {
        detail::add_field( emf, * emf.E, * emf.fEt, f, "field::electric", "set by the charge density" );
    }
};

/**
 * @brief Arbitrary magnetic field, to be added to the B field of an EMF object
 *
 * @details See field::electric for details.
 *
 * @note Any longitudinal part of the field is removed, so that div B = 0 for
 *       all modes. The uniform part is kept. A warning is printed if more than
 *       0.1% (rms) of the field is removed.
 *
 * @tparam F    Function type
 */
template< class F >
class magnetic {
    public:

    /// @brief Field function
    const F f;

    /**
     * @brief Construct a new magnetic field object
     *
     * @param f     Field function, f( x ) returns B at position x
     */
    explicit magnetic( F const & f ) : f( f ) {}

    /**
     * @brief Adds the field to an EMF object
     *
     * @warning Collective operation, must be called by all parallel nodes.
     *
     * @param emf   EMF object
     */
    void add( emf & emf ) const {
        detail::add_field( emf, * emf.B, * emf.fB, f, "field::magnetic", "div B must be 0" );
    }
};

} // namespace field

} // namespace em3ds
