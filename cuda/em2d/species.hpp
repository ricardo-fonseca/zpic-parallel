#pragma once

#include <string>
#include <memory>
#include <cmath>

#include "util/error.hpp"
#include "part2d/particles.hpp"

#include "emf.hpp"
#include "current.hpp"
#include "moving_window.hpp"

#include "density.hpp"
#include "udist.hpp"

namespace part2d {

/**
 * @brief Particle quantity identifiers (for gather)
 * 
 */
enum class quantity { x, y, ux, uy, uz };
}

namespace em2d {

namespace phasespace {
    enum class quantity { x = 0, y, ux, uy, uz };

    inline void qinfo( quantity q, std::string & name, std::string & label, std::string & units ) {
        switch(q) {
        case quantity::x :
            name = "x"; label = "x"; units = "c/\\omega_n";
            break;
        case quantity::y :
            name = "y"; label = "y"; units = "c/\\omega_n";
            break;
        case quantity::ux :
            name = "ux"; label = "u_x"; units = "c";
            break;
        case quantity::uy :
            name = "uy"; label = "u_y"; units = "c";
            break;
        case quantity::uz :
            name = "uz"; label = "u_z"; units = "c";
            break;
        }
    }
}

/**
 * @brief Charged particles class
 * 
 */
class species {

public:

    enum class pusher{ boris = 0, euler };

    /**
     * @brief Boundary condition types
     * 
     * @note Reflecting boundaries must be used together with emf / current
     *       pec or pmc walls (the current fold assumes particle reflection),
     *       and open boundaries with emf / current `none` boundaries or
     *       emf pec / current pec_absorbing walls.
     */
    struct bc {
        enum type { open = 0, periodic, reflecting };

        /**
         * @brief Name of boundary condition type
         * 
         * @param t                 Boundary condition type
         * @return std::string      Name of boundary condition type
         */
        static std::string name( const type t ) {
            switch( t ) {
                case open:       return "open";
                case periodic:   return "periodic";
                case reflecting: return "reflecting";
            }
            return "-";
        }
    };
    using bc_type = bounds_2d<bc::type>;

protected:

    /// @brief Unique species identifier
    int id;

    /// @brief Number of particles per cell
    uint2 ppc;

    /// @brief reference particle charge
    float q;

    /// @brief Cell size
    float2 dx;

    /// @brief Simulation box size
    float2 box;

    /// @brief Time step
    double dt;

    /// @brief Iteration
    int iter;

     /// @brief Particle data buffer
    part2d::particles *particles;

    /// @brief Secondary data buffer to speed up some calculations
    part2d::particles *tmp;

    /// @brief Particle tile sort aux. data
    part2d::particle_sort *sort;

    /// @brief Initial density profile
    std::unique_ptr<density::profile> density;

    /// @brief Initial velocity distribution
    std::unique_ptr<udist::type> udist;

    /// @brief Number of particles being injected
    int * np_inj;

    /**
     * @brief Process (physical) boundary conditions
     * 
     */
    void process_bc();

private:

    /// @brief Boundary condition
    species::bc_type bc;

    /// @brief Simulation grid periodic boundaries (set on initialize)
    int2 periodic;

    /// @brief Moving window information
    moving_window mov_window;

    /// @brief Total species energy on device
    double * d_energy;

    /// @brief Total number of particles moved
    unsigned long long * d_nmove;


    /**
     * @brief Periodic flags (x,y) corresponding to the current bc
     * 
     * @return int2 
     */
    int2 bc_periodic() const {
        return make_int2(
            bc.x.lower == species::bc::periodic,
            bc.y.lower == species::bc::periodic
        );
    }

    /**
     * @brief Validate boundary conditions against the grid periodicity
     * 
     * @note Calls util::fatal() on invalid combinations
     * 
     * @param test_bc   Boundary conditions to validate
     * @param periodic  Simulation grid periodic boundaries
     */
    void validate_bc( const species::bc_type & test_bc, const int2 periodic ) const {

        if ( (test_bc.x.lower == species::bc::periodic) || (test_bc.x.upper == species::bc::periodic) ) {
            if ( test_bc.x.lower != test_bc.x.upper ) {
                util::fatal( "species boundary type mismatch along x."
                            " When choosing periodic boundaries both lower and upper types"
                            " must be set to species::bc::periodic." );
            }
        }

        if ( (test_bc.y.lower == species::bc::periodic) || (test_bc.y.upper == species::bc::periodic) ) {
            if ( test_bc.y.lower != test_bc.y.upper ) {
                util::fatal( "species boundary type mismatch along y."
                            " When choosing periodic boundaries both lower and upper types"
                            " must be set to species::bc::periodic." );
            }
        }

        // Test against grid periodicity (both ways)
        if ( ! periodic.x && test_bc.x.lower == species::bc::periodic ) {
            util::fatal( "Periodic x boundaries require a periodic x grid.");
        }

        if ( ! periodic.y && test_bc.y.lower == species::bc::periodic ) {
            util::fatal( "Periodic y boundaries require a periodic y grid.");
        }

        if ( periodic.x && test_bc.x.lower != species::bc::periodic ) {
            util::fatal( "Only periodic x boundaries are supported with periodic x grids.");
        }

        if ( periodic.y && test_bc.y.lower != species::bc::periodic ) {
            util::fatal( "Only periodic y boundaries are supported with periodic y grids.");
        }

        // The moving window requires open x boundaries
        if ( mov_window.active() &&
             ( test_bc.x.lower != species::bc::open || test_bc.x.upper != species::bc::open ) ) {
            util::fatal( "With a moving window both x boundaries must be species::bc::open." );
        }
    }

    /**
     * @brief Update particle objects from bc
     *
     * @note Assumes bc have been validated
     */
    void update_bc( ) {
        // Update particles and tmp objects, if initialized
        int2 periodic = bc_periodic();
        if ( particles ) particles -> set_periodic( periodic );
        if ( tmp )  tmp -> set_periodic( periodic );
    };

public:

    /**
     * @brief Deposit 1D phasespace density
     * 
     * @param d_data    Data buffer
     * @param q         Quantity for axis
     * @param range     Value range
     * @param size      Number of grid points
     */
    void dep_phasespace( float * const d_data, 
        const phasespace::quantity q, float2 range, const int size ) const;

    /**
     * @brief Deposit 2D phasespace density
     * 
     * @param d_data    Data buffer
     * @param quant0    axis 0 quantity
     * @param range0    axis 0 value range
     * @param size0     axis 0 number of points
     * @param quant1    axis 1 quantity
     * @param range1    axis 1 value range
     * @param size1     axis 1 number of points
     */
    void dep_phasespace( float * const d_data,
        const phasespace::quantity quant0, float2 range0, const int size0,
        const phasespace::quantity quant1, float2 range1, const int size1 ) const;

    /// @brief Species name
    const std::string name;

    /// @brief  Mass over charge ratio
    const float m_q;

    /// @brief Type of particle pusher to use
    species::pusher push_type;

    /**
     * @brief Construct a new Species object
     * 
     * @param name  Name for the species object (used for diagnostics)
     * @param m_q   Mass over charge ratio
     * @param ppc   Number of particles per cell
     */
    species( std::string const name, float const m_q, uint2 const ppc ):
    ppc(ppc), name(name), m_q(m_q)
    {

        // Validate parameters
        if ( m_q == 0 ) {
            util::fatal( "Invalid m_q value (0.0) must be not 0" );
        }

        if ( ppc.x < 1 || ppc.y < 1 ) {
            util::fatal( "Invalid ppc value (" + to_string(ppc) + 
                "), must be >= 1 in all directions" );
        }

        // Set default parameters
        density   = std::make_unique<density::uniform>( 1.0 );
        udist     = std::make_unique<udist::none>();
        // Upon initialization, open boundaries on periodic domains will be replaced
        bc = species::bc_type (species::bc::open);
        periodic = make_int2( 0, 0 );
        push_type = species::pusher::boris;

        // Nullify pointers to data structures
        particles = nullptr;
        tmp = nullptr;
        sort = nullptr;
        np_inj = nullptr;

        // Invalidate parameters that will be set on initialize
        id = 0;
        q = 0;
        dx = {0, 0};
        box = { 0, 0 };
        iter = -1;

        d_energy = nullptr;
        d_nmove = nullptr;
    }

    /**
     * @brief Copy constructor
     * 
     */
    species( const species & ) = delete;
    
    /**
     * @brief Move constructor
     * 
     */
    species( species && ) = delete;

    /**
     * @brief Initialize data structures and inject initial particle distribution
     * 
     * @param box               Global simulation box size
     * @param ntiles            Number of tiles
     * @param tile_dims         Individual tile grid size
     * @param dt                Time step
     * @param id                Species unique identifier
     * @param periodic          Periodic boundaries (x,y)
     */
    virtual void initialize( float2 const box_, uint2 const ntiles, uint2 const tile_dims,
    double const dt_, int const id_, int2 const periodic );

    /**
     * @brief Destroy the Species object
     * 
     */
    virtual ~species() {
        gpu::device::free( np_inj );
        gpu::device::free( d_energy );
        gpu::device::free( d_nmove );

        delete( tmp );
        delete( sort );
        delete( particles );
    };

    /**
     * @brief Set the density profile object
     * 
     * @param new_density   New density object to be cloned
     */
    virtual void set_density( density::profile const & new_density ) {
        density = new_density.clone();

        // Recompute charge normalization factor in case initialize()
        // has already been called
        q = copysign( density->n0 , m_q ) / (ppc.x * ppc.y);
    }

    /**
     * @brief Get the density object
     * 
     * @return density::profile& 
     */
    density::profile & get_density() {
        return * density;
    }

    /**
     * @brief Get the density object (read only)
     * 
     * @return const density::profile& 
     */
    const density::profile & get_density() const {
        return * density;
    }

    /**
     * @brief Set the velocity distribution object
     * 
     * @param new_udist     New udist object to be cloned
     */
    virtual void set_udist( udist::type const & new_udist ) {
        udist = new_udist.clone();
    }

    /**
     * @brief Get the udist object
     * 
     * @return udist::type& 
     */
    udist::type & get_udist() {
        return *udist;
    }

    /**
     * @brief Get the udist object (read only)
     * 
     * @return const udist::type& 
     */
    const udist::type & get_udist() const {
        return *udist;
    }

    /**
     * @brief Sets the boundary condition type
     * 
     * @note Virtual so that derived classes (e.g. cathode) can restrict the
     *       allowed boundary conditions
     * 
     * @param new_bc 
     */
    virtual void set_bc( species::bc_type new_bc ) {

        // Store new values
        bc = new_bc;

        // If initialized, update other objects
        if ( particles ) {
            validate_bc( new_bc, periodic );
            update_bc( );
        }
    }

    /**
     * @brief Get the current boundary condition types
     * 
     * @return species::bc_type 
     */
    species::bc_type get_bc( ) const noexcept { return bc; }

    /**
     * @brief Turns on the moving window algorithm
     * 
     * Sets both x boundaries to species::bc::open.
     * 
     * @note Must be called after initialize() (which sets the cell size) and
     *       before the simulation starts (iter = 0); calls util::fatal()
     *       otherwise or if the x boundaries are periodic.
     */
    void set_moving_window() { 
        if ( iter != 0 ) {
            util::fatal( "set_moving_window() must be called after initialize() and before the first iteration" );
        }

        if ( bc.x.lower == species::bc::periodic ) {
            util::fatal( "Unable to set_moving_window() with periodic x boundaries" );
        }

        mov_window.init( dx.x );

        // Correct boundary conditions
        auto new_bc = bc;
        new_bc.x.lower = new_bc.x.upper = species::bc::open;
        set_bc( new_bc );
    }

    /**
     * @brief Inject particles in the specified range of the simulation
     * 
     * @param range     Range in which to inject particles
     */
    virtual void inject( bounds_2d<unsigned int> range ){

        /// @brief position of lower corner of global grid in simulation units
        float2 global_ref{static_cast<float>(mov_window.motion()),0};

        density -> inject( *particles, ppc, dx, global_ref, range );
    }

    /**
     * @brief Inject particles in the complete simulation box
     * 
     */
    void inject() {
        inject( particles -> grid_range() );
    }


    /**
     * @brief Gets number of particles that will be injected per tile
     * 
     * Although the routine only considers injection in a specific range, the
     * number of particles to be injected is calculated on all tiles (returning
     * zero on those, as expected)
     *
     * @param range     Range in which to inject particles
     * @param np        Device pointer to number of particles to be injected per tile
     */
    virtual void np_inject( bounds_2d<unsigned int> range, int * np ) {

        /// @brief position of lower corner of global grid in simulation units
        float2 global_ref{ static_cast<float>(mov_window.motion()),0};

        density -> np_inject( *particles, ppc, dx, global_ref, range, np );
    }

    /**
     * @brief Advance particle velocities
     * 
     * @param E     Electric field
     * @param B     Magnetic field
     */
    void push( grid::tiled2d_vec3<float> const & E, grid::tiled2d_vec3<float> const & B );

    /**
     * @brief Move particles (advance positions) and deposit current/charge
     * 
     * @param current   Electric current density
     * @param shift     (optional) Cell index shift applied after the move
     */
    void move( grid::tiled2d_vec3<float> & current, int2 const shift = make_int2(0,0) );

    /**
     * @brief Move particles (advance positions) without depositing current
     * 
     */
    void move( int2 const shift = make_int2(0,0) );

    /**
     * @brief Free stream particles 1 timestep
     * 
     * @note Particles are free-streamed (no momentum update), no current is deposited.
     *       Used mostly for debug purposes.
     * 
     */
    virtual void advance() {

        // Advance positions
        move();

        // Process physical boundary conditions
        process_bc();
        
        // Sort particles according to tile
        particles -> tile_sort( *tmp, *sort );

        // Increase internal iteration number
        iter++;
    }

    /**
     * @brief Advance particle positions 1 timestep (no momentum update)
     * 
     * This routine will:
     * 1. Advance positions and deposit current
     * 2. Process boundary conditions
     * 3. Sort particles according to tiles
     * 
     * @param current   Electric current density
     */
    virtual void advance( current &current ) {

        // Advance positions and deposit current
        move( * current.J );

        // Process physical boundary conditions
        process_bc();

        // Sort particles according to tile
        particles -> tile_sort( *tmp, *sort );

        // Increase internal iteration number
        iter++;
    }

    /**
    * @brief Advance particles 1 iteration
    * 
    * This routine will:
    * 1. Advance momenta
    * 2. Advance positions and deposit current
    * 3. Process boundary conditions
    * 4. Sort particles according to tiles
    * 
    * @param emf       EM fields
    * @param current   Electric current density
    */
    virtual void advance( emf const &emf, current &current ){

        // Advance momenta
        push( * emf.E, * emf.B );

        // Advance positions and deposit current
        move( * current.J );

        // Process physical boundary conditions
        process_bc();

        // Sort particles according to tile
        particles -> tile_sort( *tmp, *sort );

        // Increase internal iteration number
        iter++;
    }

    /**
    * @brief Advance particles 1 iteration
    * 
    * This routine will:
    * 1. Advance momenta
    * 2. Advance positions and deposit current
    * 3. Process boundary conditions
    * 4. Handle moving window algorithm
    * 5. Sort particles according to tiles
    * 
    * @note The window move is checked at time (iter+1)*dt, i.e. the same
    *       time used by emf::advance() and current::advance() after their
    *       iteration counter is incremented
    * 
    * @param emf       EM fields
    * @param current   Electric current density
    */
    virtual void advance_mov_window( emf const &emf, current &current ){

        // Advance momenta
        push( * emf.E, * emf.B );

        if ( mov_window.needs_move((iter+1) * dt ) ) {
            // Advance positions, deposit current and shift particles
            move( * current.J, make_int2(-1,0) );

            // Process boundary conditions
            process_bc();

            // Advance moving window. This must be done before injecting, so
            // that the new particles are injected at the shifted position
            mov_window.advance();

            // Find range where new particles need to be injected (upper x edge)
            auto grid_dims = particles -> get_grid_dims();
            bounds_2d<unsigned int> range;
            range.x = { grid_dims.x - 1, grid_dims.x - 1 };
            range.y = { 0, grid_dims.y - 1 };
        
            // Count new particles to be injected
            np_inject( range, np_inj );

            // Sort particles over tiles, leaving room for new particles to be injected
            particles -> tile_sort( *tmp, *sort, np_inj );

            // Inject new particles
            inject( range );

        } else {
            // Advance positions and deposit current
            move( * current.J );

            // Process physical boundary conditions
            process_bc();

            // Sort particles according to tile
            particles -> tile_sort( *tmp, *sort );
        }

        // Increase internal iteration number
        iter++;
    }

    /**
     * @brief Deposit species charge
     * 
     * @param charge    Charge density grid
     */
    void deposit_charge( grid::tiled2d<float> &charge ) const;

    /**
     * @brief Returns total time centered kinetic energy
     * 
     * @note The energy is computed during push(); the value refers to the
     *       last push and is not updated by advance( current & )
     * 
     * @return double 
     */
    double get_energy() const {
        double energy;
        gpu::device::memcpy_tohost( &energy, d_energy, 1 );
        
        // Normalize and return
        return energy * q * m_q * dx.x * dx.y;
    }

    /**
     * @brief Returns total number of particles moved
     * 
     * @return uint64_t
     */
    unsigned long long get_nmove() const {
        unsigned long long nmove;
        gpu::device::memcpy_tohost( &nmove, d_nmove, 1 );
        return nmove;
    }

    /**
     * @brief Gets the number of iterations
     * 
     * @return auto 
     */
    auto get_iter() const {
        return iter;
    }

    /**
     * @brief Get the time step
     * 
     * @return double 
     */
    double get_dt() const noexcept { return dt; }

    /**
     * @brief Get the simulation box size
     * 
     * @return float2 
     */
    float2 get_box() const noexcept { return box; }

    /**
     * @brief Get the cell size
     * 
     * @return float2 
     */
    float2 get_dx() const noexcept { return dx; }

    /**
     * @brief Get the number of tiles (0 before initialize())
     * 
     * @return uint2 
     */
    uint2 get_grid_ntiles() const noexcept { return particles ? particles -> get_grid_ntiles() : make_uint2( 0, 0 ); }

    /**
     * @brief Get the tile dimensions (0 before initialize())
     * 
     * @return uint2 
     */
    uint2 get_tile_dims() const noexcept { return particles ? particles -> get_tile_dims() : make_uint2( 0, 0 ); }

    /**
     * @brief Get the distance moved by the moving window (0 if not active)
     * 
     * @return double 
     */
    double get_motion() const noexcept { return mov_window.motion(); }

    /**
     * @brief Returns the maximum number of particles per tile
     * 
     * @return auto 
     */
    uint32_t tile_np_max() const {
        return particles -> tile_np_max();
    }

    /**
     * @brief Returns the total number of particles
     * 
     * @return uint64_t     Number of particles
     */
    uint64_t total_np() const {
        return particles -> total_np();
    }

    /**
    * @brief Gather data from a specific particle quantity in a device buffer, scaling values
    * 
    * @warning This expects the particle buffer to be compact, it will fail if 
    *          called with a non-compact buffer.
    *
    * @param quant     Quantity to gather
    * @param d_data    Output data buffer, assumed to have size >= np
    * @param scale     Scale factor for data
    */
    void gather( part2d::quantity quant, float * const __restrict__ d_data,
        const float2 scale = make_float2( 1, 0 ) ) const;

    /**
     * @brief Save particle data to file
     * 
     * @note Saves positions and velocities for all particles in simulation units
     */
    void save() const;

    /**
     * @brief Save charge density for species to file
     * 
     */
    void save_charge() const;

    /**
     * @brief Save 1D phasespace density to file
     * 
     * @param quant     Phasespace quantity
     * @param range     Value range
     * @param size      Number of grid points
     */
    void save_phasespace ( 
        phasespace::quantity quant, float2 const range, int const size ) const;

    /**
     * @brief Save 2D phasespace density to file
     * 
     * @param quant0    axis 0 quantity
     * @param range0    axis 0 value range
     * @param size0     axis 0 number of points
     * @param quant1    axis 1 quantity
     * @param range1    axis 1 value range
     * @param size1     axis 1 number of points
     */
    void save_phasespace ( 
        phasespace::quantity quant0, float2 const range0, int const size0,
        phasespace::quantity quant1, float2 const range1, int const size1 ) const;

    /**
     * @brief Print information on the number of particles per tile
     * 
     * @warning Used for debug purposes only
     * 
     * @param msg   (optional) Message to print before printing particle information
     */
    void info_np( std::string msg = "" ) {
        particles->info_np( msg );
    }
};

} // namespace em2d
