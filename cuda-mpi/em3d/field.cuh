#pragma once

/**
 * @file field.cuh
 * @brief Adds arbitrary (spatially dependent) values to the EM fields, e.g.
 *        for setting the initial fields
 */

#include <cmath>
#include <string>

#include "emf.hpp"
#include "util/memory.cuh"
#include "util/error.hpp"

namespace em3d {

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

/**
 * @brief Adds the values of a function to the E or B field
 *
 * @details Each field component is evaluated at its own position in the Yee
 *          cell, i.e. the function is called 3 times per cell:
 *
 *              E.x (i+½, j, k)     B.x (i, j+½, k+½)
 *              E.y (i, j+½, k)     B.y (i+½, j, k+½)
 *              E.z (i, j, k+½)     B.z (i+½, j+½, k)
 *
 * @note Launch with grid( local_ntiles.x, local_ntiles.y, local_ntiles.z ).
 *       Guard cells are only set at the edges of the local grid, see `ext`.
 *
 * @tparam electric     Yee positions to use, E (true) or B (false)
 * @tparam F            Function type
 * @param fld           E or B field grid
 * @param f             Function, f( x ) returns the field at position x
 * @param dx            Cell size
 * @param ref           Position of the lower corner of the global grid
 * @param ext           Number of guard cells to set at the lower / upper
 *                      edges of the local grid
 * @param limit         Upper limit of the global grid position (cells),
 *                      components beyond this are not set (upper pmc walls)
 * @param err           (device) Error flag, set if any value is not finite
 */
template< bool electric, class F >
__global__
void add( grid::tiled3d_vec3_view<float> fld, F const f, float3 const dx, double3 const ref,
    bounds_3d<unsigned int> const ext, double3 const limit, int * const err )
{
    uint3 const tile_idx = make_uint3( blockIdx.x, blockIdx.y, blockIdx.z );
    uint3 const last = fld.local_ntiles - make_uint3( 1, 1, 1 );

    // Range of cells to set, relative to the tile
    int const x0 = ( tile_idx.x == 0 ) ? - static_cast<int>( ext.x.lower ) : 0;
    int const y0 = ( tile_idx.y == 0 ) ? - static_cast<int>( ext.y.lower ) : 0;
    int const z0 = ( tile_idx.z == 0 ) ? - static_cast<int>( ext.z.lower ) : 0;

    int const nx = fld.tile_dims.x + ( ( tile_idx.x == last.x ) ? ext.x.upper : 0 ) - x0;
    int const ny = fld.tile_dims.y + ( ( tile_idx.y == last.y ) ? ext.y.upper : 0 ) - y0;
    int const nz = fld.tile_dims.z + ( ( tile_idx.z == last.z ) ? ext.z.upper : 0 ) - z0;

    // Position of the tile in the global grid (cells)
    int const gx = ( fld.local_tile_start.x + tile_idx.x ) * fld.tile_dims.x;
    int const gy = ( fld.local_tile_start.y + tile_idx.y ) * fld.tile_dims.y;
    int const gz = ( fld.local_tile_start.z + tile_idx.z ) * fld.tile_dims.z;

    float3 * const __restrict__ data = fld.tile_data( tile_idx );
    int const ystride = fld.tile_ystride();
    int const zstride = fld.tile_zstride();

    // Function value at global grid position (i,j,k) (cell units)
    auto value = [&]( double const i, double const j, double const k ) {
        if ( i > limit.x || j > limit.y || k > limit.z ) return make_double3( 0, 0, 0 );
        return f( make_double3(
            fma( i, static_cast<double>( dx.x ), ref.x ),
            fma( j, static_cast<double>( dx.y ), ref.y ),
            fma( k, static_cast<double>( dx.z ), ref.z )
        ) );
    };

    // Offset of each component along its own direction (a) and along the
    // other two directions (b)
    double constexpr a = electric ? 0.5 : 0.0;
    double constexpr b = electric ? 0.0 : 0.5;

    for( int idx = gpu::block::thread_rank(); idx < nx * ny * nz; idx += gpu::block::num_threads() ) {
        int const ix = x0 + idx % nx;
        int const iy = y0 + ( idx / nx ) % ny;
        int const iz = z0 + idx / ( nx * ny );

        int const i = gx + ix;
        int const j = gy + iy;
        int const k = gz + iz;

        float3 & val = data[ ix + iy * ystride + iz * zstride ];

        // The sum is done in double precision
        val.x = val.x + value( i + a, j + b, k + b ).x;
        val.y = val.y + value( i + b, j + a, k + b ).y;
        val.z = val.z + value( i + b, j + b, k + a ).z;

        if ( ! ( isfinite( val.x ) && isfinite( val.y ) && isfinite( val.z ) ) ) *err = 1;
    }
}

/**
 * @brief Adds the values of a function to the E or B field of an EMF object
 *
 * @tparam electric     Add to the E (true) or B (false) field
 * @param emf           EMF object
 * @param f             Function, f( x ) returns the field at position x
 */
template< bool electric, class F >
void add_field( emf & emf, F const & f ) {

    auto & fld = electric ? * emf.E : * emf.B;

    // The guard cells outside open boundaries are not set by update_gc(), and
    // must also have the new values. The same happens for the components on
    // upper pmc walls (first upper guard cell), but not for the ones beyond
    // the wall (half cell positions).
    auto const bc = emf.get_bc();
    auto const & parallel = fld.get_part();
    auto const dims = fld.get_global_dims();
    bounds_3d<unsigned int> ext;
    double3 limit = make_double3( INFINITY, INFINITY, INFINITY );
    for( auto dir : coord::cart3d_all ) {
        ext[ dir ].lower = ext[ dir ].upper = 0;

        if ( parallel.on_edge( dir, edge::lower ) && bc[ dir ].lower == emf::bc::none )
            ext[ dir ].lower = fld.gc[ dir ].lower;

        if ( parallel.on_edge( dir, edge::upper ) ) {
            if ( bc[ dir ].upper == emf::bc::none ) ext[ dir ].upper = fld.gc[ dir ].upper;
            if ( bc[ dir ].upper == emf::bc::pmc  ) ext[ dir ].upper = 1;
        }
    }
    if ( bc.x.upper == emf::bc::pmc ) limit.x = dims.x;
    if ( bc.y.upper == emf::bc::pmc ) limit.y = dims.y;
    if ( bc.z.upper == emf::bc::pmc ) limit.z = dims.z;

    int * d_err = gpu::device::malloc<int>( 1 );
    gpu::device::zero( d_err, 1 );

    auto const ntiles = fld.get_local_ntiles();
    dim3 grid( ntiles.x, ntiles.y, ntiles.z );
    dim3 block( 64 );
    double3 const ref = make_double3( emf.get_moving_window().motion(), 0, 0 );
    add< electric > <<< grid, block >>> ( fld.view(), f, emf.get_dx(), ref, ext, limit, d_err );

    int err;
    gpu::device::memcpy_tohost( &err, d_err, 1 );
    gpu::device::free( d_err );

    if ( err ) {
        util::fatal( std::string( electric ? "field::electric" : "field::magnetic" ) +
            ": the field function must return finite values" );
    }

    // Update all other guard cells
    emf.update_gc();
}

} // namespace detail

/**
 * @brief Arbitrary electric field, to be added to the E field of an EMF object
 *
 * @details The field is defined by a functor with a device call operator
 *          taking the position and returning the 3 field components, both in
 *          double precision (simulation units, global coordinates, including
 *          the moving window motion), e.g.:
 *
 *              struct wave {
 *                  double E0, k;
 *                  __device__ double3 operator()( double3 x ) const {
 *                      return { 0, E0 * sin( k * x.x ), 0 };
 *                  }
 *              };
 *              field::electric( wave{ 0.1, 2.0 } ).add( sim.emf );
 *
 *          Each component is evaluated at its own position in the Yee cell
 *          (see detail::add()). E and B are defined at the same time.
 *
 * @note The functor is evaluated in all cells inside the simulation box, and
 *       in the guard cells of open boundaries. All values must be finite,
 *       this is checked and the code stops (util::fatal()) otherwise.
 *
 * @note The field is not modified in any way: div E must match the charge
 *       density (the solver preserves any difference), and the field must
 *       satisfy the boundary conditions.
 *
 * @note With a moving window the field is only added to the cells inside the
 *       window at the time of the call, not to the cells that enter the window
 *       later.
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
    void add( emf & emf ) const { detail::add_field< true >( emf, f ); }
};

/**
 * @brief Arbitrary magnetic field, to be added to the B field of an EMF
 *        object
 *
 * @details See field::electric, e.g.:
 *
 *              struct harris {
 *                  double B0, y0, L;
 *                  __device__ double3 operator()( double3 x ) const {
 *                      return { B0 * tanh( ( x.y - y0 ) / L ), 0, 0 };
 *                  }
 *              };
 *              field::magnetic( harris{ 0.5, 12.8, 1.0 } ).add( sim.emf );
 *
 * @note The field is not modified in any way: the discrete div B is only 0 to
 *       second order in the cell size, unless each component does not depend
 *       on the position along its own direction (as above). The solver
 *       preserves div B.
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
    void add( emf & emf ) const { detail::add_field< false >( emf, f ); }
};

} // namespace field

} // namespace em3d
