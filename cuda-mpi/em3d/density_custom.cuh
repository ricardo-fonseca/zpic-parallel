#pragma once

/**
 * @file density_custom.cuh
 * @brief Arbitrary density profiles, for species with an individual particle
 *        charge (species_q)
 */

#include <string>

#include "density_inject.cuh"
#include "util/memory.cuh"
#include "util/error.hpp"

namespace em3d {

namespace density {

namespace detail {

/**
 * @brief Injection mask for density::custom
 *
 * @details Returns the profile value f at the particle position (the
 *          particle weight) if f >= threshold, and 0 (no injection)
 *          otherwise. Sets `*err` if f is outside [0,1] (or NaN).
 *
 * @tparam F    Profile function type
 */
template< class F >
struct custom_mask {
    /// @brief Profile function, f( x ) in [0,1]
    F f;
    /// @brief Position of the lower corner of the global grid in simulation units
    float3 ref;
    /// @brief Cell size
    float3 dx;
    /// @brief Minimum profile value for injection
    float threshold;
    /// @brief (device) Error flag, set if f is outside [0,1]
    int * err;

    __device__
    float operator()( int3 const shift, int3 const cell, float3 const pos ) const {
        // Particle position in simulation units
        float3 const x = make_float3(
            fma( (shift.x + cell.x) + (pos.x + 0.5), static_cast<double>(dx.x), static_cast<double>(ref.x) ),
            fma( (shift.y + cell.y) + (pos.y + 0.5), static_cast<double>(dx.y), static_cast<double>(ref.y) ),
            fma( (shift.z + cell.z) + (pos.z + 0.5), static_cast<double>(dx.z), static_cast<double>(ref.z) )
        );
        float const w = f( x );
        if ( ! ( w >= 0.0f && w <= 1.0f ) ) *err = 1;
        return ( w >= threshold ) ? w : 0.0f;
    }
};

} // namespace detail

/**
 * @brief Arbitrary density profile n( x ) = n0 f( x )
 *
 * @details Particles are injected at the same positions as the uniform
 *          profile, with an individual charge q_ref f( x ) (q_ref being the
 *          reference particle charge, n0 / ppc), as long as f( x ) >=
 *          threshold (a fraction of n0); no particles are injected where
 *          f( x ) < threshold. Requires a species with individual particle
 *          charges (species_q).
 *
 *          The profile function is a functor with a device call operator
 *          taking the particle position (simulation units, global
 *          coordinates, including the moving window motion), e.g.:
 *
 *              struct ramp {
 *                  float x0, len;
 *                  __device__ float operator()( float3 x ) const {
 *                      float const s = ( x.x - x0 ) / len;
 *                      return ( s < 0 ) ? 0 : (( s < 1 ) ? s : 1 );
 *                  }
 *              };
 *              electrons.set_density( density::custom( 1.0f, ramp{ 10, 20 } ) );
 *
 * @warning f( x ) must be in [0,1] (so that |q| <= |q_ref|, as assumed by
 *          the fixed64 current accumulators); this is checked after each
 *          injection, and the code stops (util::fatal()) if any value
 *          outside this range (or NaN) is found.
 *
 * @tparam F    Profile function type
 */
template< class F >
class custom : public profile {

    /**
     * @brief Injects particles (np == nullptr) or counts the particles to be
     *        injected (np != nullptr), checking the profile values
     */
    template< class P >
    void launch( P & part, uint3 const ppc, float3 const dx, float3 const ref,
        bounds_3d<unsigned int> range, int * np, float const q_ref ) const
    {
        int * d_err = gpu::device::malloc<int>( 1 );
        gpu::device::zero( d_err, 1 );

        detail::launch_mask( detail::custom_mask<F>{ f, ref, dx, threshold, d_err },
            part, ppc, range, np, q_ref );

        int err;
        gpu::device::memcpy_tohost( &err, d_err, 1 );
        gpu::device::free( d_err );

        if ( err ) util::fatal( "density::custom: profile function values must be in [0,1]" );
    }

    [[noreturn]] void no_charge() const {
        util::fatal( "density::custom requires a species with individual particle charges (species_q)" );
    }

    public:

    /// @brief Profile function
    const F f;

    /// @brief Minimum profile value (fraction of n0) for injecting particles
    const float threshold;

    /**
     * @brief Construct a new custom profile
     *
     * @param n0            Reference density
     * @param f             Profile function, f( x ) in [0,1]
     * @param threshold     Minimum value of f( x ) for injecting particles,
     *                      in [0,1], defaults to 1e-3
     */
    custom( float const n0, F const & f, float const threshold = 1e-3f ) :
        profile( n0 ), f( f ), threshold( threshold )
    {
        if ( ! ( threshold >= 0 && threshold <= 1 ) ) {
            util::fatal( "density::custom: invalid threshold (" + std::to_string( threshold ) +
                "), must be in [0,1]" );
        }
    }

    std::unique_ptr<profile> clone() const override {
        return std::make_unique<custom<F>>( n0, f, threshold );
    }

    void inject( part3d::particles &, uint3 const, float3 const, float3 const, bounds_3d<unsigned int> ) const override {
        no_charge();
    }

    void np_inject( part3d::particles &, uint3 const, float3 const, float3 const, bounds_3d<unsigned int>, int * ) const override {
        no_charge();
    }

    void inject( part3d_q::particles & part, uint3 const ppc, float3 const dx, float3 const ref,
        bounds_3d<unsigned int> range, float const q_ref ) const override
    {
        launch( part, ppc, dx, ref, range, nullptr, q_ref );
    }

    void np_inject( part3d_q::particles & part, uint3 const ppc, float3 const dx, float3 const ref,
        bounds_3d<unsigned int> range, int * np ) const override
    {
        launch( part, ppc, dx, ref, range, np, 0 );
    }
};

} // namespace density

} // namespace em3d
