#pragma once

#include <string>
#include <memory>
#include <cmath>

#include "parallel/partition.hpp"
#include "part/deposit_acc.cuh"
#include "cyl_part/particles.hpp"

#include "emf.hpp"
#include "current.hpp"
#include "moving_window.hpp"

#include "density.hpp"
#include "udist.hpp"

namespace cyl_part {

/**
 * @brief Particle quantity identifiers (for gather)
 * 
 */
enum class quantity { z, r, cos_th, sin_th, q, ux, uy, uz };
}

namespace q3d {

namespace phasespace {
    enum class quantity { z = 0, r, ux, uy, uz };

    static inline void qinfo( quantity q, std::string & name, std::string & label, std::string & units ) {
        switch(q) {
        case quantity::z :
            name = "z"; label = "z"; units = "c/\\omega_n";
            break;
        case quantity::r :
            name = "r"; label = "r"; units = "c/\\omega_n";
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

    using complex_t = util::complex64;

    enum class pusher{ boris = 0, euler };

    /**
     * @brief Boundary condition types
     * 
     * @note Reflecting boundaries must be used together with emf / current
     *       pec or pmc walls (the current fold assumes particle reflection),
     *       and open boundaries with emf / current `none` boundaries or
     *       emf pec / current pec_absorbing walls. This is checked by
     *       simulation::validate_bc().
     */
    struct bc {
        enum type { open = 0, comm, axial, periodic, reflecting };

        /**
         * @brief Return string name of boundary condition type
         *
         * @param t                 Boundary condition type
         * @return std::string      Name of boundary condition type
         */
        static std::string name( const type t ) {
            switch( t ) {
                case open:       return "open";
                case comm:       return "comm";
                case axial:      return "axial";
                case periodic:   return "periodic";
                case reflecting: return "reflecting";
            }
            return "-";
        }
    };
    using bc_type = bounds_2d<bc::type>;

protected:

    /// @brief Number of cylindrical modes (including fundamental mode)
    int nmodes;

    /// @brief Unique species identifier
    int id;

    /// @brief Number of particles per cell(z,r,θ)
    uint3 ppc;

    /// @brief reference particle charge
    float q_ref;

    /// @brief Cell size
    float2 dx;

    /// @brief Simulation box size
    float2 box;

    /// @brief Time step
    double dt;

     /// @brief Iteration
    int iter;

     /// @brief Particle data buffer
    cyl_part::particles *particles;

    /// @brief Secondary data buffer to speed up some calculations
    cyl_part::particles *tmp;

    /// @brief Particle tile sort aux. data
    part2d::particle_sort *sort;

    /// @brief Initial density profile
    std::unique_ptr<density::profile> density;

    /// @brief Initial velocity distribution
    std::unique_ptr<udist::type> udist;

    /// @brief Number of particles being injected
    int * np_inj;

    /**
     * @brief Checks that the species was initialized (i.e. that it has
     *        particle data), before using the particles
     *
     * @note Calls util::fatal() otherwise
     *
     * @param func      Name of the calling method, for the error message
     */
    void check_init( char const * const func ) const {
        // iter is set to -1 on construction, and to 0 by initialize()
        if ( iter < 0 ) {
            util::fatal( "species " + name + ": " + func + "() called before the species was initialized,"
                " call simulation::init() first" );
        }
    }

    /**
     * @brief Checks that the species was not initialized yet, before changing
     *        parameters that are only used by initialize()
     *
     * @note Calls util::fatal() otherwise
     *
     * @param func      Name of the calling method, for the error message
     */
    void check_not_init( char const * const func ) const {
        if ( iter >= 0 ) {
            util::fatal( "species " + name + ": " + func + "() called after the species was initialized,"
                " it must be called before simulation::init()" );
        }
    }

    /**
     * @brief Process (physical) boundary conditions
     * 
     */
    void process_bc();

private:

    /// @brief Boundary condition (global values)
    species::bc_type global_bc;

    /// @brief Boundary condition (local rank values)
    species::bc_type local_bc;

    /// @brief Moving window information
    moving_window mov_window;

    /// @brief Total species energy on device
    double * d_energy;

    /// @brief Total number of particles moved
    unsigned long long * d_nmove;

    /**
     * @brief Periodic flags (x,y) corresponding to the current global_bc
     * 
     * @return int2 
     */
    int2 global_periodic() const {
        return make_int2(
            global_bc.x.lower == species::bc::periodic,
            global_bc.y.lower == species::bc::periodic
        );
    }

    /**
     * @brief Validate boundary conditions against the parallel partition
     * 
     * @note Calls util::fatal() on invalid combinations
     * 
     * @param test_bc   Global boundary conditions to validate
     */
    void validate_bc( const species::bc_type & test_bc, const mpi::cart2d & parallel ) const {

        if ( test_bc.x.lower == species::bc::comm || test_bc.x.upper == species::bc::comm ||
             test_bc.y.lower == species::bc::comm || test_bc.y.upper == species::bc::comm  ) {
            util::fatal( "invalid species boundary type, bc::comm is for internal use only");
        }

        if ( (test_bc.x.lower == species::bc::periodic) || (test_bc.x.upper == species::bc::periodic) ) {
            if ( test_bc.x.lower != test_bc.x.upper ) {
                util::fatal( "species boundary type mismatch along x."
                            " When choosing periodic boundaries both lower and upper types"
                            " must be set to species::bc::periodic." );
            }
        }

        if ( (test_bc.y.lower == species::bc::periodic) || (test_bc.y.upper == species::bc::periodic) ) {
            util::fatal( "Periodic boundaries along radial direction are not allowed" );
        }

        if ( test_bc.y.lower != species::bc::axial) {
            util::fatal( "Lower radial boundary must be set to species::bc::axial" );
        }

        // Test against parallel partition (both ways)
        if ( ! parallel.periodic.x && test_bc.x.lower == species::bc::periodic ) {
            util::fatal( "Periodic x boundaries require a periodic x parallel partition.");
        }

        if ( parallel.periodic.x && test_bc.x.lower != species::bc::periodic ) {
            util::fatal( "Only periodic x boundaries are supported with periodic x parallel partitions.");
        }

        // The moving window requires open x boundaries
        if ( mov_window.active() &&
             ( test_bc.x.lower != species::bc::open || test_bc.x.upper != species::bc::open ) ) {
            util::fatal( "With a moving window both x boundaries must be species::bc::open." );
        }
    }

    /**
     * @brief Update values of local_bc from global_bc
     *
     * @note Assumes global_bc have been validated
     */
    void update_bc( const mpi::cart2d & parallel ) {
        // update local rank boundary conditions
        local_bc = global_bc;
        if ( ! parallel.on_edge( coord::cart2d::x, edge::lower ) ) local_bc.x.lower = species::bc::comm;
        if ( ! parallel.on_edge( coord::cart2d::x, edge::upper ) ) local_bc.x.upper = species::bc::comm;
        if ( ! parallel.on_edge( coord::cart2d::y, edge::lower ) ) local_bc.y.lower = species::bc::comm;
        if ( ! parallel.on_edge( coord::cart2d::y, edge::upper ) ) local_bc.y.upper = species::bc::comm;
    };

    /**
     * @brief Deposit 1D phasespace density
     * 
     * @param d_data    Data buffer
     * @param q         Quantity for axis
     * @param range     Value range
     * @param size      Number of grid points
     */
    void dep_phasespace( float * const d_data, 
        phasespace::quantity q, float2 range, unsigned const size ) const;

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
        phasespace::quantity quant0, float2 range0, unsigned const size0,
        phasespace::quantity quant1, float2 range1, unsigned const size1 ) const;

public:

     /// @brief Species name
    const std::string name;

     /// @brief  Mass over charge ratio
    const float m_q;

    /// @brief Type of particle pusher to use
    species::pusher push_type;

    /**
     * @brief Current accumulation in the move / deposit kernels (see acc::)
     *
     * - fixed64: 64 bit fixed point shared memory accumulator
     *   (deposit_fixed64_bits fractional bits, in units of get_q_max()),
     *   using 2 native 32 bit atomics per value. Particles are processed in
     *   sets of at most deposit_max_np particles to avoid overflow.
     * - fp32: float shared memory accumulator (float atomics are CAS loops
     *   on sm_80)
     */
    using deposit = acc::type;

    /// @brief Number of fractional bits of the fixed64 current accumulator,
    ///        the unit is get_q_max() 2^-bits
    static constexpr int deposit_fixed64_bits = 46;

    /**
     * @brief Maximum number of particles per fixed64 accumulator set
     *
     * @note A single particle adds at most 12 |q| <= 12 q_max to any value
     *       (J_θ of modes m > 0, at most 4 |q| from each of the 3 trajectory
     *       segments), so sets of at most ( 2^(63 - bits) - 1 ) / 12
     *       particles cannot overflow, rounded down to a multiple of the
     *       warp size (10912 for 46 bits)
     */
    static constexpr int deposit_fixed64_max_np =
        ( acc::fixed64_t< deposit_fixed64_bits >::max_np / 12 / gpu::warp_size ) * gpu::warp_size;

    /// @brief Current accumulation in the move / deposit kernels (defaults to
    ///        deposit::fixed64)
    species::deposit deposit_type;

    /**
     * @brief Use the fused push / move / deposit kernel in push_move()
     *        (default), if possible (see use_fused()): 1 or 2 modes, and
     *        enough shared memory. Otherwise, or if false, push_move() uses
     *        the general kernels for any number of modes, push() (push_n)
     *        and move() (deposit_m for the modes m > 0, move_deposit_0);
     *        false is used by the tests to check them with 1 or 2 modes.
     */
    bool fused_push;

    /**
     * @brief Tracking of the particles leaving their tiles in the move /
     *        deposit kernels, so that the sort can skip bnd_check()
     *
     * - off:   not tracked, tile_sort() uses bnd_check()
     * - loop:  tracked inside the particle loop
     * - after: tracked in a second loop over the (new) cell indices after
     *          the particle loop, in the same kernel
     */
    enum class exit_track { off = 0, loop, after };

    /**
     * @brief Default tile exit tracking mode
     *
     * @note Tracking gives no gain in the LWFA benchmark (2 modes, 2048 x 256
     *       cells, 16 x 16 tiles, A100), GPart/s, off / loop / after:
     *       - fixed64, fused:        4.44 / 4.33 / 4.34
     *       - fixed64, push + move:  4.45 / 4.31 / 4.44 (1 / 2 mode push +
     *                                move kernels, since removed)
     *       - fp32, fused:           3.57 / 3.63 / 3.58
     *       - fp32, push + move:     3.42 / 3.43 / 3.39
     */
    static constexpr exit_track default_exit_track = exit_track::off;

    /**
     * @brief Tile exit tracking mode (see exit_track), used if possible (see
     *        track_exit())
     */
    exit_track tile_exit_mode;

    /**
     * @brief Block size for the fused push / move / deposit kernel (see
     *        push_move()): 128, 256, 384 or 512, or 0 (default) to use
     *        opt_push_block( deposit_type )
     */
    int push_block;

    /**
     * @brief Default block size for the fused push / move / deposit kernel,
     *        per accumulator type
     *
     * @note LWFA benchmark on an A100 (2 modes, 2048 x 256 cells, 16 x 16
     *       tiles, Euler pusher), block size 128 / 256 / 384 / 512, and the
     *       separate 1 / 2 mode push + move kernels (since removed, the
     *       fused kernel is faster):
     *       - fixed64, 256 / 384 / 512: 4.88 / 5.39 / 5.43 GPart/s, push +
     *         move 5.01 (32 / 92 bytes of spills at 384 / 512)
     *       - earlier, with a case by case trajectory split (see
     *         kernel::for_each_segment()):
     *         - fixed64: 3.88 / 4.39 / 4.44 / 4.41 GPart/s, push + move 4.44
     *         - fp32:    2.79 / 2.84 / 3.33 / 3.58 GPart/s, push + move 3.42
     *       (2 modes, Euler: 128 / 121 / 80 / 64 registers)
     *
     * @param d     Current deposit accumulator
     * @return      Block size
     */
    static constexpr int opt_push_block( deposit const ) {
        return 512;
    }

    /// @brief Maximum number of particles deposited per accumulator set
    ///        (deposit::fixed64 only). Must be in [1, deposit_fixed64_max_np],
    ///        defaults to deposit_fixed64_max_np; smaller values are used to
    ///        test the set processing.
    int deposit_max_np;

    /**
     * @brief Construct a new Species object
     * 
     * @param name  Name for the species object (used for diagnostics)
     * @param m_q   Mass over charge ratio
     * @param ppc   Number of particles per cell
     */
    species( std::string const name, float const m_q, uint3 const ppc ):
    ppc(ppc), name(name), m_q(m_q)
    {
        // Validate parameters
        if ( m_q == 0 ) {
            util::fatal( "Invalid m_q value (0.0) must be not 0" );
        }

        if ( ppc.x < 1 || ppc.y < 1 || ppc.z < 1 ) {
            util::fatal( "Invalid ppc value (" + to_string(ppc) + 
                "), must be >= 1 in all directions" );
        }

        // Set default parameters
        density   = std::make_unique<density::uniform>( 1.0 );
        udist     = std::make_unique<udist::none>();
        
        // Upon initialization, open boundaries on periodic domains will be replaced
        global_bc = species::bc_type (species::bc::open);
        global_bc.y.lower = species::bc::axial; 
        
        push_type = species::pusher::boris;
        deposit_type   = species::deposit::fixed64;
        deposit_max_np = deposit_fixed64_max_np;
        fused_push     = true;
        tile_exit_mode = default_exit_track;
        push_block     = 0;

        // Nullify pointers to data structures
        particles = nullptr;
        tmp = nullptr;
        sort = nullptr;
        np_inj = nullptr;

        // Invalidate parameters that will be set on initialize
        nmodes = 0;
        id = 0;
        q_ref = 0;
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
     * @param nmodes            Number of cylindrical modes (including fundamental mode)
     * @param box               Global simulation box size
     * @param global_ntiles     Global number of tiles
     * @param tile_dims         Individual tile grid size
     * @param dt                Time step
     * @param id                Species unique identifier
     * @param parallel          Parallel configuration
     * @param moving_window     Use a moving window along z (requires
     *                          species::bc::open z boundaries, the default
     *                          for non periodic z, and particles initially at
     *                          rest or a cold beam moving forward, i.e. no
     *                          temperature). Particles injected by the window
     *                          are at rest, so the density of a beam must be 0
     *                          ahead of the window.
     */
    virtual void initialize( const int nmodes, float2 const box_, uint2 const global_ntiles, uint2 const tile_dims,
    double const dt_, int const id_, mpi::cart2d & parallel, bool const moving_window );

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
     * @brief Get the number of cylindrical modes (including fundamental mode )
     * 
     * @return int 
     */
    int get_nmodes() const { check_init( "get_nmodes" ); return nmodes; }

    /**
     * @brief Set the density profile object
     * 
     * @note Calls util::fatal() if the species was already initialized
     *
     * @param new_density   New density object to be cloned
     */
    virtual void set_density( density::profile const & new_density ) {
        check_not_init( "set_density" );
        density = new_density.clone();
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
     * @note Calls util::fatal() if the species was already initialized
     *
     * @param new_udist     New udist object to be cloned
     */
    virtual void set_udist( udist::type const & new_udist ) {
        check_not_init( "set_udist" );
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
     * @note Calls util::fatal() if the species was already initialized. The
     *       values are validated by initialize().
     *
     * @param new_bc 
     */
    void set_bc( species::bc_type new_bc ) {
        check_not_init( "set_bc" );
        global_bc = new_bc;
    }

    /**
     * @brief Get the current boundary condition types
     * 
     * @return species::bc_type 
     */
    species::bc_type get_bc( ) const noexcept { return global_bc; }

    /**
     * @brief Moving window information
     */
    moving_window const & get_moving_window() const noexcept { return mov_window; }

    /**
     * @brief Inject particles in the specified range of the simulation
     * 
     * @param range     Range in which to inject particles
     */
    virtual void inject( bounds_2d<unsigned int> range ){

        /// @brief position of lower corner of global grid in simulation units
        float2 global_ref{static_cast<float>(mov_window.motion()),0};

        density -> inject( *particles, copysign( 1.0f, m_q ), ppc, dx, global_ref, range );
    }

    /**
     * @brief Inject particles in the complete simulation box
     * 
     */
    void inject() {
        inject( particles -> local_range() );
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
     * @param emf   EM Field
     */
    void push( cyl_modes::tiled_cyl3<float> & E, cyl_modes::tiled_cyl3<float> & B );

    /**
     * @brief Move particles (advance positions) and deposit current/charge
     * 
     * @note If track_exit() is true the kernel also tracks the particles
     *       leaving their tiles (part2d::tile_exit), and the following
     *       tile_sort() must be called with `bnd_checked = true`, i.e. with
     *       the return value of this function
     *
     * @param current   Electric current density
     * @param shift     (optional) Cell index shift applied after the move
     * @return          `true` if the particles leaving their tiles were tracked
     */
    bool move( cyl_modes::tiled_cyl3<float> & current, int2 const shift = make_int2(0,0) );

    /**
     * @brief Checks if move() / push_move() track the particles leaving
     *        their tiles (part2d::tile_exit), so that tile_sort() can skip
     *        bnd_check()
     *
     * @note Not possible with reflecting boundaries: process_bc() changes the
     *       cell of the reflected particles after the kernel. Uses the global
     *       boundary conditions, so the result is the same on all nodes.
     *
     * @return  `true` if tile_exit_mode is not exit_track::off and no
     *          boundary is species::bc::reflecting
     */
    bool track_exit() const {
        auto const refl = []( bc::type const t ) { return t == bc::reflecting; };
        return tile_exit_mode != exit_track::off &&
            ! ( refl( global_bc.x.lower ) || refl( global_bc.x.upper ) ||
                refl( global_bc.y.lower ) || refl( global_bc.y.upper ) );
    }

    /**
     * @brief Move particles (advance positions) without depositing current
     * 
     */
    void move( int2 const shift = make_int2(0,0) );

    /**
     * @brief Checks if push_move() can use the fused push / move / deposit
     *        kernel
     *
     * @param E     Electric field
     * @param B     Magnetic field
     * @param J     Electric current density
     */
    bool use_fused( cyl_modes::tiled_cyl3<float> & E, cyl_modes::tiled_cyl3<float> & B,
        cyl_modes::tiled_cyl3<float> & J ) const;

    /**
     * @brief Advance particle momenta, move particles and deposit current
     *        (fused kernel if possible, see use_fused())
     *
     * @note If track_exit() is true the kernel also tracks the particles
     *       leaving their tiles, and the following tile_sort() must be
     *       called with `bnd_checked = true` (the return value)
     *
     * @param E         Electric field
     * @param B         Magnetic field
     * @param J         Electric current density
     * @param shift     (optional) Cell index shift applied after the move
     * @return          `true` if the particles leaving their tiles were tracked
     */
    bool push_move( cyl_modes::tiled_cyl3<float> & E, cyl_modes::tiled_cyl3<float> & B,
        cyl_modes::tiled_cyl3<float> & J, int2 const shift = make_int2(0,0) );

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
        bool const checked = move( * current.J );

        // Process physical boundary conditions
        process_bc();

        // Sort particles according to tile
        particles -> tile_sort( *tmp, *sort, nullptr, checked );

        // Increase internal iteration number
        iter++;
    }

    /**
    * @brief Advance particles 1 iteration
    * 
    * This routine will:
    * 1. Advance momenta, positions and deposit current (push_move())
    * 2. Process boundary conditions
    * 3. Handle moving window algorithm (if active)
    * 4. Sort particles according to tiles
    * 
    * @note The window move is checked at time (iter+1)*dt, i.e. the same
    *       time used by emf::advance() and current::advance() after their
    *       iteration counter is incremented
    * 
    * @param emf       EM fields
    * @param current   Electric current density
    */
    virtual void advance( emf const &emf, current &current ){

        if ( mov_window.needs_move((iter+1) * dt ) ) {
            // Advance momenta, positions, deposit current and shift particles
            bool const checked = push_move( * emf.E, * emf.B, * current.J, make_int2(-1,0) );

            // Process boundary conditions
            process_bc();

            // Advance moving window. This must be done before injecting, so
            // that the new particles are injected at the shifted position
            mov_window.advance();

            // Upper x edge node needs to inject new particles
            if ( particles -> parallel.on_edge( coord::cart2d::x, edge::upper ) ) {
                // Find range where new particles need to be injected
                auto local_dims = particles -> get_local_dims();
                bounds_2d<unsigned int> range;
                range.x = { local_dims.x - 1, local_dims.x - 1 };
                range.y = { 0, local_dims.y - 1 };
            
                // Count new particles to be injected
                np_inject( range, np_inj );

                // Sort particles over tiles, leaving room for new particles to be injected
                particles -> tile_sort( *tmp, *sort, np_inj, checked );

                // Inject new particles
                inject( range );
            } else {
                particles -> tile_sort( *tmp, *sort, nullptr, checked );
            }

        } else {
            // Advance momenta, positions and deposit current
            bool const checked = push_move( * emf.E, * emf.B, * current.J );

            // Process physical boundary conditions
            process_bc();

            // Sort particles according to tile
            particles -> tile_sort( *tmp, *sort, nullptr, checked );
        }

        // Increase internal iteration number
        iter++;
    }

    /**
     * @brief Deposit charge density (mode 0)
     * 
     * @param charge0   Charge density grid
     */
    void deposit_charge_0( grid::tiled2d<float> &charge ) const;

    /**
     * @brief Deposit charge density (high order mode)
     * 
     * @param m         Cylindrical mode to deposit (1 to 4)
     * @param charge    Charge density grid (complex)
     */
    void deposit_charge_m( const int m, grid::tiled2d<complex_t> &charge ) const;

    /**
     * @brief Returns total time centered kinetic energy
     * 
     * @note The energy is computed during push(); the value refers to the
     *       last push and is not updated by advance( current & )
     * 
     * @return double 
     */
    double get_energy() const {
        check_init( "get_energy" );
        double energy;
        gpu::device::memcpy_tohost( &energy, d_energy, 1 );
        
        // Normalize and return
        return energy * m_q * dx.x * dx.y * 2 * M_PI;
    }


    /**
     * @brief Returns total number of particles moved on local node
     * 
     * @return uint64_t
     */
    unsigned long long get_nmove() const {
        check_init( "get_nmove" );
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
     * @brief Returns the maximum number of particles per tile
     * 
     * @return auto 
     */
    uint32_t tile_np_max() const {
        check_init( "tile_np_max" );
        return particles -> tile_np_max();
    }

    /**
     * @brief Returns the (node) local number of particles
     * 
     * @return uint64_t     Local number of particles
     */
    uint64_t local_np() const {
        check_init( "local_np" );
        return particles -> local_np();
    }

    /**
     * @brief Gets global number of particles
     * @note By default, the correct result is only returned on root node
     * 
     * @param all           Return result on all parallel nodes (defaults to false)
     * @return uint64_t     Global number of particles
     */
    uint64_t global_np( bool all = false ) {
        check_init( "global_np" );
        return particles -> global_np( all );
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
    void gather( cyl_part::quantity quant, float * const __restrict__ d_data,
        const float2 scale = make_float2( 1, 0 ) ) const;

    /**
     * @brief Save particle data to file
     * 
     * @note Saves positions and velocities for all particles in simulation units
     */
    void save() const;

    /**
     * @brief Save charge density mode for species to file
     * 
     * @param m     Cylindrical mode to deposit (0 to 4)
     */
    void save_charge(const unsigned m) const;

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
        check_init( "info_np" );
        particles->info_np( msg );
    }

    /**
     * @brief Gets the particle data object
     *
     * @warning Used for debug / test purposes only
     *
     * @return cyl_part::particles&
     */
    cyl_part::particles & get_particles() const { check_init( "get_particles" ); return * particles; }

    /**
     * @brief Upper bound of the particle charge, |q| < q_max
     *
     * @details Particles are injected with charge q = q_ref Δr r, where r
     *          (cell units) is the radial position (r < N_r, the global
     *          number of radial cells), or α q_ref Δr r (α < 1) in the axial
     *          cell (see density::), so that |q| < q_max = |q_ref| Δr N_r.
     *          Particles keep their charge when they move. This is the unit
     *          of the fixed64 current accumulator (see deposit_type).
     *
     * @note Uses the current density profile (q_ref); returns 1 if q_ref is
     *       0 (no particles)
     *
     * @return float    q_max
     */
    float get_q_max() const {
        check_init( "get_q_max" );
        float const q_max = std::abs( q_ref ) * dx.y *
            ( particles -> get_global_ntiles().y * particles -> get_tile_dims().y );
        return ( q_max > 0 ) ? q_max : 1.0f;
    }

    /**
     * @brief Validates particle data
     * 
     * @details In case of invalid particle data prints out an error message and aborts
     *          the program
     * 
     * @param msg   Message to print in case of error
     * @param over  Amount of extra cells indices beyond limit allowed. Used
     *              when checking the buffer before tile_sort(). Defaults to 0
     */
    void validate( std::string msg, int const over = 0 ) {
        check_init( "validate" );
        particles -> validate( msg, over );
    }
};

} // namespace q3d
