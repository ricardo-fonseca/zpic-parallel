#pragma once

#include <memory>

#include "part3d/particles.hpp"
#include "part3d/particles_q.hpp"

namespace em3d {

namespace udist {

    /**
     * @brief Base class for momentum distributions
     *
     */
    class type {
        public:
        virtual std::unique_ptr<type> clone() const = 0;

        /**
         * @brief Sets the momentum of all particles
         *
         * @param part      Particle data
         * @param dx        Cell size
         * @param ref       Position of the lower corner of the global grid in
         *                  simulation units (e.g. moving window motion)
         * @param seed      PRNG seed (e.g. species id)
         */
        virtual void set( part3d::particles & part, float3 const dx, float3 const ref, unsigned int seed ) const = 0;
        virtual void set( part3d_q::particles & part, float3 const dx, float3 const ref, unsigned int seed ) const = 0;

        /**
         * @brief Checks if the distribution can be used with a moving window
         *        (along x), see species_t::initialize()
         *
         * @note Only possible for particles at rest, or for a cold beam moving
         *       forward
         */
        virtual bool moving_window() const { return false; }

        virtual ~type() = default;
    };
    
    /**
     * @brief No momentum distribution, all particles are set to u = 0
     * 
     */
    class none : public type {
        public:
        std::unique_ptr<type> clone() const override { 
            return std::make_unique<none>();
        };
        bool moving_window() const override { return true; }
        void set( part3d::particles & part, float3 const dx, float3 const ref, unsigned int seed ) const override ;
        void set( part3d_q::particles & part, float3 const dx, float3 const ref, unsigned int seed ) const override ;
    };

    /**
     * @brief Cold momentum distribution, all particles are set to u = ufl
     * 
     */
    class cold : public type {
        public:
        const float3 ufl;
        cold( float3 const ufl ) : ufl(ufl) {};
        std::unique_ptr<type> clone() const override { 
            return std::make_unique<cold>(ufl);
        };
        bool moving_window() const override {
            return ufl.x > 0 || ( ufl.x == 0 && ufl.y == 0 && ufl.z == 0 );
        }
        void set( part3d::particles & part, float3 const dx, float3 const ref, unsigned int seed ) const override ;
        void set( part3d_q::particles & part, float3 const dx, float3 const ref, unsigned int seed ) const override ;
    };

    class thermal : public type {
        public:
        const float3 uth;
        const float3 ufl;
        thermal( float3 const uth, float3 const ufl ) : uth(uth), ufl(ufl) {};
        thermal( float3 const uth ) : uth(uth), ufl( make_float3(0,0,0) ) {};

        std::unique_ptr<type> clone() const override { 
            return std::make_unique<thermal>(uth, ufl);
        };
        void set( part3d::particles & part, float3 const dx, float3 const ref, unsigned int seed ) const override ;
        void set( part3d_q::particles & part, float3 const dx, float3 const ref, unsigned int seed ) const override ;
    };

    class thermal_corr : public type {
        
        public:
        const float3 uth;
        const float3 ufl;
        const int npmin;
        thermal_corr( float3 const uth, float3 const ufl, int const npmin = 2 ) : uth(uth), ufl(ufl), npmin(npmin) {
            if ( npmin <= 1 ) {
                util::fatal( "Invalid npmin (" + std::to_string(npmin) + ") parameter, must be > 1" );
            }
        };

        std::unique_ptr<type> clone() const override { 
            return std::make_unique<thermal_corr>(uth, ufl,npmin);
        };
        void set( part3d::particles & part, float3 const dx, float3 const ref, unsigned int seed ) const override ;
        void set( part3d_q::particles & part, float3 const dx, float3 const ref, unsigned int seed ) const override ;
    };
}

} // namespace em3d
