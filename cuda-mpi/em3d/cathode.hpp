#pragma once

#include <cstdint>
#include <limits>

#include "species.hpp"

namespace em3d {

/**
 * @brief Cathode: species continuously injected from an x wall
 * 
 * Particles are injected from the lower or upper x wall with fluid
 * (generalized) velocity `ufl` pointing into the box, and an optional
 * thermal spread `uth`. Injection is active for start <= t < end. If
 * start < 0 the region the flow would have filled by t = 0 is loaded with
 * particles at initialization.
 * 
 * The injection wall must use an open (absorbing) species boundary, particles
 * returning to the cathode are removed. The emf / current boundary at the
 * wall may be `none` (open) or emf `pec` / current `pec_absorbing`
 * (conducting cathode). The other boundaries are unrestricted.
 */
class cathode : public species {

private:

    /// @brief Velocity (beta) of cathode flow (always > 0)
    double vel;

    /// @brief Number of stream particles (per ppc.y * ppc.z and per wall cell)
    ///        injected so far
    uint64_t inj_count;

    /**
     * @brief Total number of stream particles that have crossed the wall
     *        up to time t
     * 
     * @param t             Simulation time
     * @return uint64_t     Number of particles (per ppc.y * ppc.z and per wall cell)
     */
    uint64_t n_crossed( double const t ) const;

    /**
     * @brief Sort particles over tiles, injecting new cathode particles
     *        if required
     * 
     * @note Calls particles -> tile_sort() exactly once on every rank
     * 
     * @param J     Current density to deposit the current of the injected
     *              particles to. Use nullptr to skip deposition.
     * @param bnd_checked   The particles leaving their tiles were tracked by
     *              the advance kernel (see species::push_move()), passed to
     *              tile_sort()
     */
    void sort_inject( grid::tiled3d_vec3<float> * const J, bool const bnd_checked = false );

    /**
     * @brief Checks that the injection wall uses an open boundary
     * 
     * @note Calls util::fatal() otherwise
     * 
     * @param test_bc   Boundary conditions to check
     */
    void validate_wall_bc( species::bc_type const & test_bc ) const {
        auto const wall_bc = ( wall == edge::lower ) ? test_bc.x.lower : test_bc.x.upper;
        if ( wall_bc != species::bc::open ) {
            util::fatal( "cathode " + name + ": the injection wall (x " + edge::name( wall ) +
                ") must use an open boundary, found " + species::bc::name( wall_bc ) );
        }
    }

    /**
     * @brief Checks that the field / current boundaries at the injection wall
     *        are compatible with an open (absorbing) species boundary: either
     *        emf / current none, or emf pec / current pec_absorbing
     * 
     * @note Calls util::fatal() otherwise
     * 
     * @param fld   EM fields (may be nullptr)
     * @param J     Electric current density
     */
    void validate_fld_bc( emf const * const fld, current const & J ) const;

public:

    /// @brief Generalized velocity of cathode flow (always > 0, direction
    ///        is set by the wall)
    const float ufl;

    /// @brief Wall to inject particles from
    edge::pos wall;

    /// @brief Time to start cathode injection
    double start;

    /// @brief Time to end cathode injection
    double end;

    /// @brief Temperature of injected particles
    float3 uth;

    /// @brief Reference density for cathode
    float n0;

    /**
     * @brief Deposit the current of injected particles (defaults to true)
     * 
     * @note When true, the current of the segment each new particle travels
     *       inside the box (from the wall to its injection position) is
     *       deposited, so that the continuity equation holds for injected
     *       particles. When false particles appear with no associated current
     *       (used by the tests as a control).
     */
    bool inj_current;

    /**
     * @brief Construct a new cathode object
     * 
     * @param name      Cathode name
     * @param m_q       Mass over charge ratio
     * @param ppc       Number of particles per cell
     * @param wall      Wall to inject particles from (edge::lower or edge::upper)
     * @param ufl       Fluid generalized velocity (sign is ignored)
     */
    cathode( std::string const name, float const m_q, uint3 const ppc,
        edge::pos const wall, float const ufl );

    /**
     * @brief Initialize data structures and inject initial particles (if start < 0)
     * 
     * @param box_              Global simulation box size
     * @param global_ntiles     Global number of tiles
     * @param tile_dims         Individual tile grid size
     * @param dt_               Time step
     * @param id_               Species unique identifier
     * @param parallel          Parallel configuration
     * @param moving_window     Must be false (cathodes cannot be used with
     *                          a moving window)
     */
    void initialize( float3 const box_, uint3 const global_ntiles, uint3 const tile_dims,
        double const dt_, int const id_, mpi::cart3d & parallel, bool const moving_window ) override;

    /**
     * @brief Free stream particles 1 timestep and inject new particles
     * 
     */
    void advance() override;

    /**
     * @brief Advance positions 1 timestep (no momentum update), deposit
     *        current and inject new particles
     * 
     * @param current   Electric current density
     */
    void advance( current & current ) override;

    /**
     * @brief Advance particles 1 iteration, deposit current and inject new
     *        particles
     * 
     * @param emf       EM fields
     * @param current   Electric current density
     */
    void advance( emf const & emf, current & current ) override;

    /**
     * @brief Sets the boundary condition type
     * 
     * @note The injection wall must use species::bc::open boundaries
     * 
     * @param new_bc    New boundary conditions
     */
    void set_bc( species::bc_type new_bc ) override {
        validate_wall_bc( new_bc );
        species::set_bc( new_bc );
    }

    void set_density( density::profile const & ) override {
        util::fatal( "cathodes do not support the set_density() method,"
                    " use the n0 parameter instead" );
    }

    void set_udist( udist::type const & ) override {
        util::fatal( "cathodes do not support the set_udist() method,"
                    " use the uth parameter instead" );
    }
};

} // namespace em3d
