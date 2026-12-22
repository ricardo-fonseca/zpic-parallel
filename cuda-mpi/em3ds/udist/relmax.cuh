#pragma once

/**
 * @file relmax.cuh
 * @brief Relativistic Maxwellian (Maxwell-Juttner) momentum distributions,
 *        optionally boosted along x, y or z
 *
 * @details In the rest frame of the plasma f( u' ) ~ exp( - gamma' / T ), with
 *          T in units of m c^2. The plasma moves with velocity beta (units of
 *          c) in the simulation frame, where the distribution becomes
 *
 *              f( u ) ~ exp( - gamma_b ( gamma - beta u_par ) / T )
 *
 *          T is therefore the proper (rest frame) temperature, and the density
 *          set in the simulation is the density in the simulation frame.
 *
 *          The algorithm is described and tested in em3d/udist/relmax.ipynb.
 */

#include <cmath>
#include <memory>
#include <string>

#include "udist.hpp"

#include "core/dims.hpp"
#include "util/error.hpp"
#include "util/hash.hpp"
#include "util/memory.cuh"
#include "util/random.cuh"

namespace em3ds {

namespace udist {

/**
 * @brief Local parameters of a boosted relativistic Maxwellian
 *
 * @note In double precision because gamma_b is very sensitive to the rounding
 *       of beta: with a float beta, gamma_b = 1000 would become 1024
 */
struct relmax_param {
    /// @brief Proper temperature [m c^2]
    double T;
    /// @brief Boost velocity [c]
    double beta;
};

namespace detail {

constexpr uint32_t relmax_rnd_tag = "udist relmax tag"_hash;

/// @brief Maximum temperature, avoids float overflows in the rejection method
constexpr double relmax_T_max = 1e10;

/**
 * @brief Checks the distribution parameters (also false for NaN values)
 */
__host__ __device__
inline bool relmax_valid( relmax_param const p ) {
    return ( p.T >= 0 ) && ( p.T <= relmax_T_max ) && ( p.beta > -1 ) && ( p.beta < 1 );
}

/**
 * @brief sin( 2 pi u ), cos( 2 pi u )
 */
__host__ __device__
inline void sincos_2pi( float const u, float & s, float & c ) {
#ifdef __CUDA_ARCH__
    sincospif( 2.0f * u, &s, &c );
#else
    // Double precision, as accurate as sincospif() near the zeros
    s = sin( 6.283185307179586 * u ); c = cos( 6.283185307179586 * u );
#endif
}

/**
 * @brief Generates a random momentum from a boosted relativistic Maxwellian
 *
 * @details The energy is generated in the rest frame using the modified
 *          Canfield method [1]: t = gamma' - 1 is chosen from one of 4 gamma
 *          distributions, followed by a rejection step that accepts more than
 *          95% of the values for all T. The angle to the boost direction is
 *          then generated including the weight gamma / gamma' [2] required for
 *          the density to be set in the simulation frame, and the particle is
 *          boosted.
 *
 *          Each attempt uses 2 PRNG calls with counters ( i, tile, 2 * attempt
 *          + {0,1}, tag ), so the result does not depend on any other particle.
 *
 *          [1] S. Zenitani and S. Nakano, arXiv:2210.15118 (2022)
 *          [2] S. Zenitani, Phys. Plasmas 22, 042116 (2015)
 *
 * @param p         Temperature and boost, must be valid (see relmax_valid()),
 *                  otherwise the rejection method may never end
 * @param i         Particle index in tile
 * @param tile      Global tile index
 * @param key       PRNG key
 * @return float3   Momentum ( u_par, u_perp1, u_perp2 )
 */
__host__ __device__
inline float3 relmax_rand( relmax_param const p, uint32_t const i, uint32_t const tile, uint2 const key ) {

    // Envelope parameters
    constexpr float a = 0.56f;
    constexpr float b = 0.35f;
    constexpr float sqrt_2  = 1.4142135623730951f;
    constexpr float sqrt_pi = 1.7724538509055161f;

    float const T       = p.T;
    float const beta    = p.beta;
    float const gamma_b = 1.0 / sqrt( ( 1.0 - p.beta ) * ( 1.0 + p.beta ) );

    // Cumulative weights of the gamma distributions with shapes 3/2, 2, 5/2, 3
    float const sqrt_2T = sqrtf( 2 * T );
    float const w3 = sqrt_pi;
    float const w4 = w3 + a * sqrt_2T;
    float const w5 = w4 + ( 1.5f * b * sqrt_pi ) * T;
    float const w6 = w5 + 2 * T * sqrt_2T;

    // Rest frame energy, t = gamma' - 1
    float t;
    uint4 r1;
    for( uint32_t attempt = 0; ; attempt ++ ) {
        uint4 const r0 = zrandom::philox4x32( make_uint4( i, tile, 2 * attempt    , relmax_rnd_tag ), key );
        r1             = zrandom::philox4x32( make_uint4( i, tile, 2 * attempt + 1, relmax_rnd_tag ), key );

        float const sel = zrandom::u01_co_f( r0.x ) * w6;

        // x = t / T
        float x = - logf( zrandom::u01_rad_f( r0.z ) );
        if ( sel >= w3 ) x -= logf( zrandom::u01_rad_f( r0.w ) );
        if ( sel < w3 || sel >= w4 ) {
            float g = - logf( zrandom::u01_rad_f( r1.x ) );
            if ( sel < w5 ) {
                // Half-integer shapes
                float s, c;
                sincos_2pi( zrandom::u01_co_f( r1.y ), s, c );
                g *= c * c;
            }
            x += g;
        }

        t = T * x;
        float const sqrt_t = sqrtf( t );
        if ( zrandom::u01_co_f( r0.y ) * ( sqrt_2 + sqrt_t * ( a + t ) + ( b * sqrt_2 ) * t ) <
             ( 1 + t ) * sqrtf( 2 + t ) ) break;
    }

    float const u     = sqrtf( t * ( 2 + t ) );
    float const gamma = 1 + t;

    // Cosine of the angle to the boost direction, p( mu ) = ( 1 + alpha mu ) / 2
    float const alpha = beta * u / gamma;
    float const r     = zrandom::u01_co_f( r1.z );
    float const mu    = fmaxf( -1.0f, fminf( 1.0f,
        ( 4 * r - 2 + alpha ) / ( 1 + sqrtf( ( 1 - alpha ) * ( 1 - alpha ) + 4 * alpha * r ) ) ) );

    float const u_perp = u * sqrtf( ( 1 - mu ) * ( 1 + mu ) );
    float s, c;
    sincos_2pi( zrandom::u01_co_f( r1.w ), s, c );

    return make_float3( gamma_b * ( u * mu + beta * gamma ), u_perp * c, u_perp * s );
}

/**
 * @brief Converts ( par, perp1, perp2 ) to ( x, y, z ), (cyclic permutation)
 *
 * @param v     Vector components relative to direction dir
 * @param dir   Parallel direction
 */
__host__ __device__
inline float3 relmax_rotate( float3 const v, coord::cart3d const dir ) {
    switch( dir ) {
    case coord::cart3d::y : return make_float3( v.z, v.x, v.y );
    case coord::cart3d::z : return make_float3( v.y, v.z, v.x );
    default               : return v;
    }
}

/// @brief Uniform parameters
struct relmax_uniform {
    relmax_param p;
    __device__ relmax_param operator()( double3 const ) const { return p; }
};

/**
 * @brief Kernel for setting particle momenta
 *
 * @note Launch with grid( local_ntiles )
 *
 * @tparam V        Particle view type
 * @tparam F        Parameters function type
 * @param part      Particle data
 * @param f         Parameters function, f( x ) returns the local relmax_param
 * @param dx        Cell size
 * @param ref       Position of the lower corner of the global grid
 * @param dir       Boost direction
 * @param key       PRNG key
 * @param err       (device) Error flag, set if any parameters are invalid
 */
template< class V, class F >
__global__
void relmax_kernel( V const part, F const f, float3 const dx, float3 const ref,
    coord::cart3d const dir, uint2 const key, int * const err )
{
    const uint3 tile_idx = { blockIdx.x, blockIdx.y, blockIdx.z };
    const int   tile_id  = ( tile_idx.z * part.local_ntiles.y + tile_idx.y ) * part.local_ntiles.x + tile_idx.x;

    const auto  tile_off = part.tile_offset[ tile_id ];
    const auto  tile_np  = part.tile_np[ tile_id ];

    int3   const * __restrict__ const ix = &part.ix[ tile_off ];
    float3 const * __restrict__ const x  = &part.x[ tile_off ];
    float3       * __restrict__ const u  = &part.u[ tile_off ];

    uint3 const global_tile = make_uint3(
        part.local_tile_start.x + tile_idx.x,
        part.local_tile_start.y + tile_idx.y,
        part.local_tile_start.z + tile_idx.z
    );
    uint32_t const global_tile_id = ( global_tile.z * part.global_ntiles.y + global_tile.y ) * part.global_ntiles.x + global_tile.x;

    // Position of the tile in the global grid (cells)
    int3 const shift = make_int3(
        global_tile.x * part.tile_dims.x,
        global_tile.y * part.tile_dims.y,
        global_tile.z * part.tile_dims.z
    );

    for( auto i = gpu::block::thread_rank(); i < tile_np; i += gpu::block::num_threads() ) {
        // Particle position in simulation units
        double3 const pos = make_double3(
            fma( ( shift.x + ix[i].x ) + ( x[i].x + 0.5 ), static_cast<double>( dx.x ), static_cast<double>( ref.x ) ),
            fma( ( shift.y + ix[i].y ) + ( x[i].y + 0.5 ), static_cast<double>( dx.y ), static_cast<double>( ref.y ) ),
            fma( ( shift.z + ix[i].z ) + ( x[i].z + 0.5 ), static_cast<double>( dx.z ), static_cast<double>( ref.z ) )
        );

        relmax_param const p = f( pos );
        if ( relmax_valid( p ) ) {
            u[i] = relmax_rotate( relmax_rand( p, i, global_tile_id, key ), dir );
        } else {
            u[i] = make_float3( 0, 0, 0 );
            *err = 1;
        }
    }
}

/**
 * @brief Sets the momenta of all particles
 *
 * @return  true if all parameters were valid
 */
template< class P, class F >
bool relmax_set( P & part, F const & f, float3 const dx, float3 const ref,
    coord::cart3d const dir, unsigned int const seed )
{
    uint2 const rnd_key = make_uint2( 12345 + seed, 67890 );

    int * d_err = gpu::device::malloc<int>( 1 );
    gpu::device::zero( d_err, 1 );

    auto ntiles = part.get_local_ntiles();
    dim3 grid( ntiles.x, ntiles.y, ntiles.z );
    dim3 block( 64 );
    relmax_kernel <<< grid, block >>> ( part.view(), f, dx, ref, dir, rnd_key, d_err );

    int err;
    gpu::device::memcpy_tohost( &err, d_err, 1 );
    gpu::device::free( d_err );

    return err == 0;
}

} // namespace detail

/**
 * @brief Relativistic Maxwellian (Maxwell-Juttner) distribution, with uniform
 *        temperature and boost
 */
class relmax : public type {
    public:

    /// @brief Proper temperature [m c^2]
    const double T;
    /// @brief Boost velocity [c]
    const double beta;
    /// @brief Boost direction
    const coord::cart3d dir;

    /**
     * @brief Construct a new relmax distribution
     *
     * @param T         Proper temperature [m c^2], in [0,1e10]
     * @param beta      (optional) Boost velocity [c], in ]-1,1[, defaults to 0
     * @param dir       (optional) Boost direction, defaults to x
     */
    relmax( double const T, double const beta = 0, coord::cart3d const dir = coord::cart3d::x ) :
        T( T ), beta( beta ), dir( dir )
    {
        if ( ! detail::relmax_valid( relmax_param{ T, beta } ) ) {
            util::fatal( "udist::relmax: invalid parameters, T = " + std::to_string( T ) +
                " must be in [0,1e10] and beta = " + std::to_string( beta ) + " must be in ]-1,1[" );
        }
    }

    std::unique_ptr<type> clone() const override {
        return std::make_unique<relmax>( T, beta, dir );
    }

    void set( part3d::particles & part, float3 const dx, float3 const ref, unsigned int seed ) const override;
    void set( part3d_q::particles & part, float3 const dx, float3 const ref, unsigned int seed ) const override;
};

/**
 * @brief Relativistic Maxwellian (Maxwell-Juttner) distribution, with
 *        spatially resolved temperature and boost
 *
 * @details The parameters function is a functor with a device call operator
 *          taking the particle position (double precision, simulation units,
 *          global coordinates) and returning the local temperature and boost
 *          velocity, e.g.:
 *
 *              struct shear {
 *                  double T, beta, y0;
 *                  __device__ udist::relmax_param operator()( double3 x ) const {
 *                      return { T, ( x.y < y0 ) ? beta : -beta };
 *                  }
 *              };
 *              electrons.set_udist( udist::relmax_custom( shear{ 0.1, 0.9, 12.8 } ) );
 *
 * @note Use double precision for all beta calculations in the functor
 *       (including constants and data members) for large boosts, see
 *       relmax_param
 *
 * @warning T must be in [0,1e10] and beta in ]-1,1[ at all particle positions.
 *          This is checked when setting the momenta, and the code stops
 *          (util::fatal()) if any invalid value (or NaN) is found.
 *
 * @tparam F    Parameters function type
 */
template< class F >
class relmax_custom : public type {

    template< class P >
    void launch( P & part, float3 const dx, float3 const ref, unsigned int const seed ) const {
        if ( ! detail::relmax_set( part, f, dx, ref, dir, seed ) ) {
            util::fatal( "udist::relmax_custom: invalid parameters, T must be in [0,1e10] and beta in ]-1,1[" );
        }
    }

    public:

    /// @brief Parameters function
    const F f;
    /// @brief Boost direction
    const coord::cart3d dir;

    /**
     * @brief Construct a new relmax_custom distribution
     *
     * @param f         Parameters function, returns the local relmax_param
     * @param dir       (optional) Boost direction, defaults to x
     */
    relmax_custom( F const & f, coord::cart3d const dir = coord::cart3d::x ) : f( f ), dir( dir ) {}

    std::unique_ptr<type> clone() const override {
        return std::make_unique<relmax_custom<F>>( f, dir );
    }

    void set( part3d::particles & part, float3 const dx, float3 const ref, unsigned int seed ) const override {
        launch( part, dx, ref, seed );
    }

    void set( part3d_q::particles & part, float3 const dx, float3 const ref, unsigned int seed ) const override {
        launch( part, dx, ref, seed );
    }
};

} // namespace udist

} // namespace em3ds
