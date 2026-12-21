#pragma once

#include <cmath>
#include <memory>

#include "util/memory.cuh"
#include "part3d/particles.hpp"
#include "part3d/particles_q.hpp"

namespace em3ds {

/**
 * @brief Particle data (view) types with an individual particle charge
 *        (quantity `q`, e.g. part3d_q)
 */
template< class V >
concept has_charge = requires( V const & v ) { v.q; };

namespace density {

    /**
     * @brief Base class for plasma density profiles
     *
     * All injection methods share the same arguments:
     *
     * @param part      Particle data object
     * @param ppc       Number of particles per cell
     * @param dx        Cell size
     * @param ref       Position of the lower corner of the global grid in
     *                  simulation units
     * @param range     Cell range in which to inject, in local cell coordinates,
     *                  inclusive on both ends
     *
     * `np_inject()` writes the number of particles that `inject()` would add to
     * each tile into `np` (one int per local tile, device memory). The two
     * methods are guaranteed to use exactly the same injection test.
     *
     * Profiles inject into both particle types: part3d (uniform particle charge)
 * and part3d_q (individual particle charge). For part3d_q, `inject()` takes
 * the reference particle charge `q_ref` (the charge of a particle at density
 * n0), and particles are injected with charge `q_ref` times the profile value
 * at the particle position (1 for the uniform / step / slab / sphere profiles,
 * see density::custom for arbitrary profiles).
 *
 * @note Particles are injected in the same order as the 2D code: inside
     *       each tile the flat candidate index is `n = ppc_idx * vol + cell_idx`
     *       (particle-in-cell index slowest), with
     *       `ppc_idx = ( i2 * ppc.y + i1 ) * ppc.x + i0` and
     *       `cell_idx = ( k * ny + j ) * nx + i` over the injection range
     *       clipped to the tile.
     */
    class profile {
        public:

        ///@brief Reference density
        const float n0;

        profile(float const n0) : n0(std::abs(n0)) {};

        virtual std::unique_ptr<profile> clone() const = 0;

        virtual void inject( part3d::particles & part, uint3 const ppc, float3 const dx, float3 const ref, bounds_3d<unsigned int> range ) const = 0;

        virtual void np_inject( part3d::particles & part, uint3 const ppc, float3 const dx, float3 const ref, bounds_3d<unsigned int> range, int * np ) const = 0;

        virtual void inject( part3d_q::particles & part, uint3 const ppc, float3 const dx, float3 const ref, bounds_3d<unsigned int> range, float const q_ref ) const = 0;

        virtual void np_inject( part3d_q::particles & part, uint3 const ppc, float3 const dx, float3 const ref, bounds_3d<unsigned int> range, int * np ) const = 0;

        virtual ~ profile() = default;
    };

    /**
     * @brief Zero density (no particles), used to disable injection
     *
     */
    class none : public profile {

        public:

        none( float const n0) : profile( n0 ) { };

        std::unique_ptr<profile> clone() const override {
            return std::make_unique<none>( n0 );
        };
        void inject( part3d::particles & part, uint3 const ppc, float3 const dx, float3 const ref, bounds_3d<unsigned int> range ) const override {
            // no injection
        };
        void np_inject( part3d::particles & part, uint3 const ppc, float3 const dx, float3 const ref, bounds_3d<unsigned int> range, int * np ) const override {
            // no injection
            auto ntiles = part.get_local_ntiles();
            gpu::device::zero(np, static_cast<size_t>( ntiles.x ) * ntiles.y * ntiles.z );
        };
        void inject( part3d_q::particles & part, uint3 const ppc, float3 const dx, float3 const ref, bounds_3d<unsigned int> range, float const q_ref ) const override {
            // no injection
        };
        void np_inject( part3d_q::particles & part, uint3 const ppc, float3 const dx, float3 const ref, bounds_3d<unsigned int> range, int * np ) const override {
            // no injection
            auto ntiles = part.get_local_ntiles();
            gpu::device::zero(np, static_cast<size_t>( ntiles.x ) * ntiles.y * ntiles.z );
        };
    };

    /**
     * @brief Uniform plasma density
     *
     */
    class uniform : public profile {

        public:

        uniform( float const n0 ) : profile(n0) { };

        std::unique_ptr<profile> clone() const override {
            return std::make_unique<uniform>( n0 );
        };
        void inject( part3d::particles & part, uint3 const ppc, float3 const dx, float3 const ref, bounds_3d<unsigned int> range ) const override;
        void np_inject( part3d::particles & part, uint3 const ppc, float3 const dx, float3 const ref, bounds_3d<unsigned int> range, int * np ) const override;
        void inject( part3d_q::particles & part, uint3 const ppc, float3 const dx, float3 const ref, bounds_3d<unsigned int> range, float const q_ref ) const override;
        void np_inject( part3d_q::particles & part, uint3 const ppc, float3 const dx, float3 const ref, bounds_3d<unsigned int> range, int * np ) const override;
    };

    /**
     * @brief step (Heaviside) plasma density
     *
     * Uniform plasma density for positions >= `pos`. Can be set in the x, y
     * or z coordinates
     */
    class step : public profile {
        public:

        ///@brief step position
        const float pos;
        ///@brief step direction
        const coord::cart3d dir;

        step( coord::cart3d dir, float const n0, float const pos ) : profile(n0), pos(pos), dir(dir) {};

        std::unique_ptr<profile> clone() const override {
            return std::make_unique<step>( dir, n0, pos );
        };

        void inject( part3d::particles & part, uint3 const ppc, float3 const dx, float3 const ref, bounds_3d<unsigned int> range ) const override;
        void np_inject( part3d::particles & part, uint3 const ppc, float3 const dx, float3 const ref, bounds_3d<unsigned int> range, int * np ) const override;
        void inject( part3d_q::particles & part, uint3 const ppc, float3 const dx, float3 const ref, bounds_3d<unsigned int> range, float const q_ref ) const override;
        void np_inject( part3d_q::particles & part, uint3 const ppc, float3 const dx, float3 const ref, bounds_3d<unsigned int> range, int * np ) const override;
    };

    /**
     * @brief slab plasma density
     *
     * Uniform plasma density for positions in [`begin`, `end`). Can be set in
     * the x, y or z coordinates
     *
     */
    class slab : public profile {
        public:

        ///@brief slab begin position
        const float begin;
        ///@brief slab end position
        const float end;
        ///@brief slab direction
        const coord::cart3d dir;

        slab( coord::cart3d dir, float const n0, float begin, float end ) : profile(n0), begin(begin), end(end), dir(dir) {};

        std::unique_ptr<profile> clone() const override {
            return std::make_unique<slab>( dir, n0, begin, end );
        };

        void inject( part3d::particles & part, uint3 const ppc, float3 const dx, float3 const ref, bounds_3d<unsigned int> range ) const override;
        void np_inject( part3d::particles & part, uint3 const ppc, float3 const dx, float3 const ref, bounds_3d<unsigned int> range, int * np ) const override;
        void inject( part3d_q::particles & part, uint3 const ppc, float3 const dx, float3 const ref, bounds_3d<unsigned int> range, float const q_ref ) const override;
        void np_inject( part3d_q::particles & part, uint3 const ppc, float3 const dx, float3 const ref, bounds_3d<unsigned int> range, int * np ) const override;
    };

    /**
     * @brief sphere plasma density
     *
     * Uniform plasma density for positions strictly inside a sphere of radius
     * `radius` centered about `center`
     *
     */
    class sphere : public profile {
        public:

        ///@brief sphere center position
        const float3 center;
        ///@brief sphere radius
        const float radius;

        sphere( float const n0, float3 center, float radius ) : profile(n0), center(center), radius(radius) {};

        std::unique_ptr<profile> clone() const override {
            return std::make_unique<sphere>( n0, center, radius );
        };
        void inject( part3d::particles & part, uint3 const ppc, float3 const dx, float3 const ref, bounds_3d<unsigned int> range ) const override;
        void np_inject( part3d::particles & part, uint3 const ppc, float3 const dx, float3 const ref, bounds_3d<unsigned int> range, int * np ) const override;
        void inject( part3d_q::particles & part, uint3 const ppc, float3 const dx, float3 const ref, bounds_3d<unsigned int> range, float const q_ref ) const override;
        void np_inject( part3d_q::particles & part, uint3 const ppc, float3 const dx, float3 const ref, bounds_3d<unsigned int> range, int * np ) const override;
    };

}

} // namespace em3ds
