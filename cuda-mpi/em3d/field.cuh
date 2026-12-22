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
 * @brief Evaluates a function on global grid positions (cell units)
 *
 * @tparam F    Function type
 */
template< class F >
struct grid_func {
    /// @brief Function, f( x ) returns 3 components at position x
    F f;
    /// @brief Cell size
    double3 dx;
    /// @brief Position of the lower corner of the global grid
    double3 ref;
    /// @brief Upper limit of the grid position (cells) of the field components
    ///        to set, components beyond this are not set (upper pmc walls)
    double3 limit;

    __device__ double3 operator()( double const i, double const j, double const k ) const {
        return f( make_double3( fma( i, dx.x, ref.x ), fma( j, dx.y, ref.y ), fma( k, dx.z, ref.z ) ) );
    }

    /// @brief Checks if a field component at this position is to be set
    __device__ bool inside( double const i, double const j, double const k ) const {
        return i <= limit.x && j <= limit.y && k <= limit.z;
    }
};

/**
 * @brief Field values from a function returning the field
 *
 * @details Each field component is evaluated at its own position in the Yee
 *          cell, i.e. the function is called 3 times per cell:
 *
 *              E.x (i+½, j, k)     B.x (i, j+½, k+½)
 *              E.y (i, j+½, k)     B.y (i+½, j, k+½)
 *              E.z (i, j, k+½)     B.z (i+½, j+½, k)
 *
 * @tparam electric     Yee positions to use, E (true) or B (false)
 * @tparam F            Function type
 */
template< bool electric, class F >
struct sample {
    grid_func<F> g;

    // Offset of each component along its own direction (a) and along the
    // other two directions (b)
    static constexpr double a = electric ? 0.5 : 0.0;
    static constexpr double b = electric ? 0.0 : 0.5;

    /// @brief Field values for cell (i,j,k)
    __device__ double3 operator()( int const i, int const j, int const k ) const {
        return make_double3(
            g.inside( i + a, j + b, k + b ) ? g( i + a, j + b, k + b ).x : 0,
            g.inside( i + b, j + a, k + b ) ? g( i + b, j + a, k + b ).y : 0,
            g.inside( i + b, j + b, k + a ) ? g( i + b, j + b, k + a ).z : 0
        );
    }
};

/**
 * @brief B field values from a function returning the vector potential
 *
 * @details B is the discrete curl of A, with A.x, A.y and A.z evaluated at the
 *          positions of E.x, E.y and E.z (see detail::sample):
 *
 *              B.x (i, j+½, k+½) = [ A.z(j+1) - A.z(j) ] / Δy - [ A.y(k+1) - A.y(k) ] / Δz
 *              B.y (i+½, j, k+½) = [ A.x(k+1) - A.x(k) ] / Δz - [ A.z(i+1) - A.z(i) ] / Δx
 *              B.z (i+½, j+½, k) = [ A.y(i+1) - A.y(i) ] / Δx - [ A.x(j+1) - A.x(j) ] / Δy
 *
 * @tparam F            Function type
 */
template< class F >
struct curl {
    grid_func<F> g;

    /// @brief B field values for cell (i,j,k)
    __device__ double3 operator()( int const i, int const j, int const k ) const {
        double constexpr h = 0.5;
        double3 B = make_double3( 0, 0, 0 );

        if ( g.inside( i, j + h, k + h ) )
            B.x = ( g( i, j + 1, k + h ).z - g( i, j, k + h ).z ) / g.dx.y -
                  ( g( i, j + h, k + 1 ).y - g( i, j + h, k ).y ) / g.dx.z;

        if ( g.inside( i + h, j, k + h ) )
            B.y = ( g( i + h, j, k + 1 ).x - g( i + h, j, k ).x ) / g.dx.z -
                  ( g( i + 1, j, k + h ).z - g( i, j, k + h ).z ) / g.dx.x;

        if ( g.inside( i + h, j + h, k ) )
            B.z = ( g( i + 1, j + h, k ).y - g( i, j + h, k ).y ) / g.dx.x -
                  ( g( i + h, j + 1, k ).x - g( i + h, j, k ).x ) / g.dx.y;

        return B;
    }
};

/**
 * @brief Adds values to the E or B field
 *
 * @note Launch with grid( local_ntiles.x, local_ntiles.y, local_ntiles.z ).
 *       Guard cells are only set at the edges of the local grid, see `ext`.
 *
 * @tparam V            Field values type (detail::sample or detail::curl)
 * @param fld           E or B field grid
 * @param values        Field values, values( i, j, k ) returns the values for
 *                      global cell (i,j,k)
 * @param ext           Number of guard cells to set at the lower / upper
 *                      edges of the local grid
 * @param err           (device) Error flag, set if any value is not finite
 */
template< class V >
__global__
void add( grid::tiled3d_vec3_view<float> fld, V const values,
    bounds_3d<unsigned int> const ext, int * const err )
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

    for( int idx = gpu::block::thread_rank(); idx < nx * ny * nz; idx += gpu::block::num_threads() ) {
        int const ix = x0 + idx % nx;
        int const iy = y0 + ( idx / nx ) % ny;
        int const iz = z0 + idx / ( nx * ny );

        double3 const v = values( gx + ix, gy + iy, gz + iz );
        float3 & val = data[ ix + iy * ystride + iz * zstride ];

        // The sum is done in double precision
        val.x = val.x + v.x;
        val.y = val.y + v.y;
        val.z = val.z + v.z;

        if ( ! ( isfinite( val.x ) && isfinite( val.y ) && isfinite( val.z ) ) ) *err = 1;
    }
}

/**
 * @brief Adds values to the E or B field of an EMF object
 *
 * @tparam V            Field values type (detail::sample or detail::curl)
 * @param emf           EMF object
 * @param fld           Field to modify, * emf.E or * emf.B
 * @param f             Function defining the values
 * @param name          Class name, for error messages
 */
template< template< class > class V, class F >
void add_field( emf & emf, grid::tiled3d_vec3<float> & fld, F const & f, std::string const & name ) {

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

    float3 const dx = emf.get_dx();
    V<F> const values{ grid_func<F>{ f, make_double3( dx.x, dx.y, dx.z ),
        make_double3( emf.get_moving_window().motion(), 0, 0 ), limit } };

    int * d_err = gpu::device::malloc<int>( 1 );
    gpu::device::zero( d_err, 1 );

    auto const ntiles = fld.get_local_ntiles();
    dim3 grid( ntiles.x, ntiles.y, ntiles.z );
    dim3 block( 64 );
    detail::add <<< grid, block >>> ( fld.view(), values, ext, d_err );

    int err;
    gpu::device::memcpy_tohost( &err, d_err, 1 );
    gpu::device::free( d_err );

    if ( err ) util::fatal( name + ": the function must return finite values" );

    // Update all other guard cells
    emf.update_gc();
}

template< class F > using sample_E = sample< true, F >;
template< class F > using sample_B = sample< false, F >;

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
 *          (see detail::sample). E and B are defined at the same time.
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
    void add( emf & emf ) const { detail::add_field< detail::sample_E >( emf, * emf.E, f, "field::electric" ); }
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
 *       preserves div B, use field::vector_potential if this is an issue.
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
    void add( emf & emf ) const { detail::add_field< detail::sample_B >( emf, * emf.B, f, "field::magnetic" ); }
};

/**
 * @brief Arbitrary magnetic field, defined by its vector potential, to be
 *        added to the B field of an EMF object
 *
 * @details The functor returns the vector potential A, see field::electric,
 *          and B = ∇ × A is calculated with the finite differences of the Yee
 *          grid, so that the discrete div B is 0 (to single precision round
 *          off), e.g.:
 *
 *              struct flux_rope {
 *                  double A0, y0, z0, w;
 *                  __device__ double3 operator()( double3 x ) const {
 *                      double const r2 = ( x.y - y0 ) * ( x.y - y0 ) + ( x.z - z0 ) * ( x.z - z0 );
 *                      return { A0 * exp( - r2 / ( w * w ) ), 0, 0 };
 *                  }
 *              };
 *              field::vector_potential( flux_rope{ 1.0, 12.8, 12.8, 2.0 } ).add( sim.emf );
 *
 * @note Only B is modified. The B values are second order accurate in the cell
 *       size. With periodic boundaries B must be periodic, but A does not
 *       need to be.
 *
 * @tparam F    Function type
 */
template< class F >
class vector_potential {
    public:

    /// @brief Vector potential function
    const F f;

    /**
     * @brief Construct a new vector potential object
     *
     * @param f     Vector potential function, f( x ) returns A at position x
     */
    explicit vector_potential( F const & f ) : f( f ) {}

    /**
     * @brief Adds B = ∇ × A to an EMF object
     *
     * @warning Collective operation, must be called by all parallel nodes.
     *
     * @param emf   EMF object
     */
    void add( emf & emf ) const { detail::add_field< detail::curl >( emf, * emf.B, f, "field::vector_potential" ); }
};

} // namespace field

} // namespace em3d
