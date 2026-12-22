#pragma once

#include <memory>

#include "cyl_part/particles.hpp"

namespace q3d {

namespace udist {

    class type {
        public:
        virtual std::unique_ptr<type> clone() const = 0;
        virtual void set( cyl_part::particles & part, unsigned int seed ) const = 0;

        /**
         * @brief Checks if the distribution can be used with a moving window
         *        (along z), see species::initialize()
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
        void set( cyl_part::particles & part, unsigned int seed ) const override ;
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
            return ufl.z > 0 || ( ufl.x == 0 && ufl.y == 0 && ufl.z == 0 );
        }
        void set( cyl_part::particles & part, unsigned int seed ) const override ;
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
        void set( cyl_part::particles & part, unsigned int seed ) const override ;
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
        void set( cyl_part::particles & part, unsigned int seed ) const override ;
    };
}

} // namespace q3d
