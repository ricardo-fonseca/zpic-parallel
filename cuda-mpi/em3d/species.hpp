#pragma once

#include <string>
#include <memory>
#include <cmath>
#include <utility>

#include "parallel/partition.hpp"
#include "part3d/particles.hpp"
#include "part3d/particles_q.hpp"
#include "part/deposit_acc.cuh"

#include "emf.hpp"
#include "current.hpp"

#include "density/density.hpp"
#include "udist/udist.hpp"
#include "moving_window.hpp"

namespace part3d {

/**
 * @brief Particle quantity identifiers (for gather)
 *
 * @note `q` is the individual particle charge (species_q); for species with
 *       a single charge it is the species reference charge
 */
enum class quantity { x, y, z, ux, uy, uz, q };
}

namespace em3d {

namespace phasespace {
    /**
     * @brief Phasespace quantities
     *
     * @note 2D phasespaces require the 2nd quantity to be indexed higher than
     *       the 1st one
     */
    enum class quantity { x = 0, y, z, ux, uy, uz };

    /**
     * @brief Get name, label and units for a phasespace quantity
     *
     * @param q         Phasespace quantity
     * @param name      (out) Name
     * @param label     (out) Label (for plots)
     * @param units     (out) Units
     */
    inline void qinfo( quantity q, std::string & name, std::string & label, std::string & units ) {
        switch(q) {
        case quantity::x :
            name = "x"; label = "x"; units = "c/\\omega_n";
            break;
        case quantity::y :
            name = "y"; label = "y"; units = "c/\\omega_n";
            break;
        case quantity::z :
            name = "z"; label = "z"; units = "c/\\omega_n";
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
 * @brief Charged particles, base class
 *
 * @details Holds everything that does not depend on the particle data type:
 *          the parameters (name, m_q, ppc, density profile, velocity
 *          distribution, boundary conditions, pusher and deposit types), the
 *          moving window and the diagnostic counters, together with the
 *          interface used by the simulation class. The implementation is
 *          given by species_t<P>, P being the particle data class.
 *
 * @note Port of the em2d species class.
 */
class species_base {

public:

    enum class pusher{ boris = 0, euler };

    /**
     * @brief Current accumulation in the move / deposit kernel
     *
     * - fixed64 (default): 64 bit fixed point shared memory accumulators, in
     *   units of |q| 2^-deposit_fixed64_bits (~ 8.9e-16 |q|), using two 32 bit
     *   native atomics (see acc::fixed64). The result does not depend on the
     *   order of the atomic operations. Particles are processed in sets of at
     *   most deposit_max_np particles to avoid overflow.
     * - fp32: float shared memory accumulators (see acc::fp32), using float
     *   atomics (compare-and-swap loops on sm_80), and half the shared
     *   memory.
     */
    using deposit = acc::type;

    /**
     * @brief Number of fractional bits of the 64 bit fixed point shared
     *        memory accumulators (deposit::fixed64)
     *
     * @note A single particle contributes less than |q| to any node / current
     *       component, i.e. less than 2^deposit_fixed64_bits units: the
     *       current of each trajectory segment is q Δx_i / Δt (the segment
     *       displacement times q / Δt) times a time averaged weight
     *       < S_j S_k > <= 1, the segments of a particle move in the same
     *       direction along each axis, and their displacements add up to the
     *       particle displacement, so the contributions of a particle to a
     *       node add up to less than |q v_i| < |q| (|v| < 1). The
     *       accumulators therefore cannot overflow when adding at most
     *       2^(63 - deposit_fixed64_bits) - 1 particles (see
     *       deposit_fixed_max_np).
     */
    static constexpr int deposit_fixed64_bits = acc::fixed64::bits;

    /**
     * @brief Maximum number of particles accumulated in shared memory (fixed
     *        point, deposit::fixed64) before adding the values to the global
     *        grids
     *
     * @note 2^(63 - deposit_fixed64_bits) - 1 = 8191 (no overflow), rounded
     *       down to a multiple of the warp size (acc::fixed64::max_np)
     */
    static constexpr int deposit_fixed_max_np = acc::fixed64::max_np;

    /**
     * @brief Boundary condition types
     *
     * @note Reflecting boundaries must be used together with emf / current
     *       pec or pmc walls (the current fold assumes particle reflection),
     *       and open boundaries with emf / current `none` boundaries or
     *       emf pec / current pec_absorbing walls.
     */
    struct bc {
        enum type { open = 0, comm, periodic, reflecting };

        /**
         * @brief Name of boundary condition type
         *
         * @param t                 Boundary condition type
         * @return std::string      Name of boundary condition type
         */
        static std::string name( const type t ) {
            switch( t ) {
                case open:       return "open";
                case comm:       return "comm";
                case periodic:   return "periodic";
                case reflecting: return "reflecting";
            }
            return "-";
        }
    };
    using bc_type = bounds_3d<bc::type>;

protected:

    /// @brief Unique species identifier
    int id;

    /// @brief Number of particles per cell
    uint3 ppc;

    /// @brief reference particle charge
    float q;

    /// @brief Cell size
    float3 dx;

    /// @brief Simulation box size
    float3 box;

    /// @brief Time step
    double dt;

    /// @brief Iteration
    int iter;

    /// @brief Initial density profile
    std::unique_ptr<density::profile> density;

    /// @brief Initial velocity distribution
    std::unique_ptr<udist::type> udist;

    /// @brief Number of particles being injected
    int * np_inj;

    /// @brief Moving window information
    moving_window mov_window;

    /// @brief Boundary condition (global values)
    species_base::bc_type global_bc;

    /// @brief Boundary condition (local rank values)
    species_base::bc_type local_bc;

    /// @brief Total species energy on device
    double * d_energy;

    /// @brief Total number of particles moved
    unsigned long long * d_nmove;

    /// @brief Total number of trajectory segments deposited (if count_seg is set)
    unsigned long long * d_nseg;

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
     * @brief Periodic flags (x,y,z) corresponding to the current global_bc
     *
     * @return int3
     */
    int3 global_periodic() const {
        return make_int3(
            global_bc.x.lower == species_base::bc::periodic,
            global_bc.y.lower == species_base::bc::periodic,
            global_bc.z.lower == species_base::bc::periodic
        );
    }

    /**
     * @brief Validate boundary conditions against the parallel partition
     *
     * @note Calls util::fatal() on invalid combinations
     *
     * @param test_bc   Global boundary conditions to validate
     */
    void validate_bc( const species_base::bc_type & test_bc, const mpi::cart3d & parallel ) const {

        bounds<bc::type> const axis_bc[3] = { test_bc.x, test_bc.y, test_bc.z };
        int const par_periodic[3] = { parallel.periodic.x, parallel.periodic.y, parallel.periodic.z };
        char const axis[3] = { 'x', 'y', 'z' };

        for( int i = 0; i < 3; i++ ) {
            if ( axis_bc[i].lower == species_base::bc::comm || axis_bc[i].upper == species_base::bc::comm ) {
                util::fatal( "invalid species boundary type, bc::comm is for internal use only");
            }
        }

        for( int i = 0; i < 3; i++ ) {
            if ( (axis_bc[i].lower == species_base::bc::periodic) || (axis_bc[i].upper == species_base::bc::periodic) ) {
                if ( axis_bc[i].lower != axis_bc[i].upper ) {
                    util::fatal( std::string("species boundary type mismatch along ") + axis[i] + "."
                                " When choosing periodic boundaries both lower and upper types"
                                " must be set to species::bc::periodic." );
                }
            }

            // Test against parallel partition (both ways)
            if ( ! par_periodic[i] && axis_bc[i].lower == species_base::bc::periodic ) {
                util::fatal( std::string("Periodic ") + axis[i] + " boundaries require a periodic " +
                             axis[i] + " parallel partition." );
            }

            if ( par_periodic[i] && axis_bc[i].lower != species_base::bc::periodic ) {
                util::fatal( std::string("Only periodic ") + axis[i] + " boundaries are supported with periodic " +
                             axis[i] + " parallel partitions." );
            }
        }

        // The moving window requires open x boundaries
        if ( mov_window.active() &&
             ( test_bc.x.lower != species_base::bc::open || test_bc.x.upper != species_base::bc::open ) ) {
            util::fatal( "With a moving window both x boundaries must be species::bc::open." );
        }
    }

public:

    /// @brief Species name
    const std::string name;

    /// @brief  Mass over charge ratio
    const float m_q;

    /// @brief Type of particle pusher to use
    species_base::pusher push_type;

    /// @brief Count the number of trajectory segments deposited (see get_nseg())
    bool count_seg;

    /// @brief Current accumulation in the move / deposit kernel (defaults to
    /// deposit::fixed64)
    species_base::deposit deposit_type;

    /**
     * @brief Maximum number of particles accumulated in shared memory before
     *        adding the values to the global grids, in the move / deposit
     *        kernel (deposit::fixed64 only)
     *
     * @note Defaults to (and must not be larger than) deposit_fixed_max_np.
     *       Smaller values are only useful for testing.
     */
    int deposit_max_np;

    /**
     * @brief Construct a new Species object
     *
     * @param name  Name for the species object (used for diagnostics)
     * @param m_q   Mass over charge ratio
     * @param ppc   Number of particles per cell
     */
    species_base( std::string const name, float const m_q, uint3 const ppc ):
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
        global_bc = species_base::bc_type (species_base::bc::open);
        local_bc  = global_bc;
        push_type = species_base::pusher::boris;
        deposit_type = species_base::deposit::fixed64;
        deposit_max_np = deposit_fixed_max_np;
        count_seg  = false;

        // Nullify pointers to data structures
        np_inj = nullptr;

        // Invalidate parameters that will be set on initialize
        id = 0;
        q = 0;
        dx = make_float3( 0, 0, 0 );
        box = make_float3( 0, 0, 0 );
        dt = 0;
        iter = -1;

        d_energy = nullptr;
        d_nmove = nullptr;
        d_nseg = nullptr;
    }

    species_base( const species_base & ) = delete;
    species_base( species_base && ) = delete;
    species_base & operator=( const species_base & ) = delete;
    species_base & operator=( species_base && ) = delete;

    /**
     * @brief Initialize data structures and inject initial particle distribution
     *
     * @param box               Global simulation box size
     * @param global_ntiles     Global number of tiles
     * @param tile_dims         Individual tile grid size
     * @param dt                Time step
     * @param id                Species unique identifier
     * @param parallel          Parallel configuration
     * @param moving_window     Use a moving window along x (requires
     *                          species_base::bc::open x boundaries, the default
     *                          for non periodic x, and particles initially at
     *                          rest or a cold beam moving forward, i.e. no
     *                          temperature). Particles injected by the window
     *                          are at rest, so the density of a beam must be 0
     *                          ahead of the window.
     */
    virtual void initialize( float3 const box_, uint3 const global_ntiles, uint3 const tile_dims,
    double const dt_, int const id_, mpi::cart3d & parallel, bool const moving_window ) = 0;

    /**
     * @brief Destroy the Species object
     *
     */
    virtual ~species_base() {
        gpu::device::free( np_inj );
        gpu::device::free( d_energy );
        gpu::device::free( d_nmove );
        gpu::device::free( d_nseg );
    };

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

    /// @brief Get the density object
    density::profile & get_density() { return * density; }

    /// @brief Get the density object (read only)
    const density::profile & get_density() const { return * density; }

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

    /// @brief Get the udist object
    udist::type & get_udist() { return *udist; }

    /// @brief Get the udist object (read only)
    const udist::type & get_udist() const { return *udist; }

    /**
     * @brief Sets the boundary condition type
     *
     * @note Virtual so that derived classes (e.g. cathode) can restrict the
     *       allowed boundary conditions
     * @note Calls util::fatal() if the species was already initialized. The
     *       values are validated by initialize().
     *
     * @param new_bc
     */
    virtual void set_bc( species_base::bc_type new_bc ) = 0;

    /**
     * @brief Get the current boundary condition types
     *
     * @return species_base::bc_type
     */
    species_base::bc_type get_bc( ) const noexcept { return global_bc; }

    /**
     * @brief Get the moving window object
     *
     * @return moving_window const&
     */
    moving_window const & get_moving_window() const noexcept { return mov_window; }

    /**
     * @brief Checks if push_move() can track the particles leaving their
     *        tiles (part3d::tile_exit), so that tile_sort() can skip
     *        bnd_check()
     *
     * @note Not possible with reflecting boundaries: process_bc() changes the
     *       cell of the reflected particles after the kernel. Uses the global
     *       boundary conditions, so the result is the same on all nodes.
     *
     * @return  `true` if no boundary is species_base::bc::reflecting
     */
    bool track_exit() const {
        auto const refl = []( bc::type const t ) { return t == bc::reflecting; };
        return ! ( refl( global_bc.x.lower ) || refl( global_bc.x.upper ) ||
                   refl( global_bc.y.lower ) || refl( global_bc.y.upper ) ||
                   refl( global_bc.z.lower ) || refl( global_bc.z.upper ) );
    }

    /**
     * @brief Free stream particles 1 timestep
     *
     * @note Particles are free-streamed (no momentum update), no current is
     *       deposited. Used mostly for debug purposes.
     */
    virtual void advance() = 0;

    /**
     * @brief Advance particle positions 1 timestep (no momentum update) and
     *        deposit current
     *
     * @param current   Electric current density
     */
    virtual void advance( current &current ) = 0;

    /**
     * @brief Advance particles 1 iteration (including the moving window, if
     *        used)
     *
     * @param emf       EM fields
     * @param current   Electric current density
     */
    virtual void advance( emf const &emf, current &current ) = 0;

    /**
     * @brief Deposit species charge
     *
     * @param charge    Charge density grid
     */
    virtual void deposit_charge( grid::tiled3d<float> &charge ) const = 0;

    /**
     * @brief Save particle data to file
     *
     * @warning Collective operation, must be called by all parallel nodes.
     */
    virtual void save() const = 0;

    /**
     * @brief Save charge density for species to file
     *
     * @warning Collective operation, must be called by all parallel nodes.
     */
    virtual void save_charge() const = 0;

    /**
     * @brief Save 1D phasespace density to file
     *
     * @warning Collective operation, must be called by all parallel nodes.
     *
     * @param quant     Phasespace quantity
     * @param range     Value range
     * @param size      Number of grid points
     */
    virtual void save_phasespace (
        phasespace::quantity quant, float2 const range, int const size ) const = 0;

    /**
     * @brief Save 2D phasespace density to file
     *
     * @warning Collective operation, must be called by all parallel nodes.
     *
     * @param quant0    axis 0 quantity
     * @param range0    axis 0 value range
     * @param size0     axis 0 number of points
     * @param quant1    axis 1 quantity
     * @param range1    axis 1 value range
     * @param size1     axis 1 number of points
     */
    virtual void save_phasespace (
        phasespace::quantity quant0, float2 const range0, int const size0,
        phasespace::quantity quant1, float2 const range1, int const size1 ) const = 0;

    /**
     * @brief Returns total time centered kinetic energy
     *
     * @note The energy is computed during push_move(); the value refers to
     *       the last push and is not updated by advance( current & )
     *
     * @return double
     */
    double get_energy() const {
        check_init( "get_energy" );
        double energy;
        gpu::device::memcpy_tohost( &energy, d_energy, 1 );

        // Normalize and return
        return energy * q * m_q * dx.x * dx.y * dx.z;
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
     * @brief Returns total number of trajectory segments deposited on local node
     * 
     * @note Only counted while count_seg is set
     * 
     * @return uint64_t
     */
    unsigned long long get_nseg() const {
        check_init( "get_nseg" );
        unsigned long long nseg;
        gpu::device::memcpy_tohost( &nseg, d_nseg, 1 );
        return nseg;
    }

    /// @brief Gets the number of iterations
    auto get_iter() const { return iter; }

    /// @brief Reference particle charge
    float get_q() const { check_init( "get_q" ); return q; }

    /// @brief Returns the maximum number of particles per tile
    virtual uint32_t tile_np_max() const = 0;

    /// @brief Returns the (node) local number of particles
    virtual uint64_t local_np() const = 0;

    /**
     * @brief Gets global number of particles
     * @note By default, the correct result is only returned on root node
     *
     * @param all           Return result on all parallel nodes (defaults to false)
     * @return uint64_t     Global number of particles
     */
    virtual uint64_t global_np( bool all = false ) = 0;
};

/**
 * @brief Charged particles class, templated on the particle data class
 *
 * @note All the particle data structures and kernels are templated on the
 *       particle class P (e.g. part3d::particles), so that species with
 *       additional particle quantities share the same implementation.
 *       Instantiated explicitly in species.cu.
 *
 * @tparam P    Particle data class
 */
template< class P >
class species_t : public species_base {

protected:

    /// @brief Particle data buffer
    P *particles;

    /// @brief Secondary data buffer to speed up some calculations
    P *tmp;

    /// @brief Particle tile sort aux. data
    part3d::particle_sort *sort;

    /**
     * @brief Process (physical) boundary conditions
     *
     */
    void process_bc();

private:

    /**
     * @brief Update values of local_bc from global_bc
     *
     * @note Assumes global_bc have been validated
     */
    void update_bc( const mpi::cart3d & parallel ) {
        // update local rank boundary conditions
        local_bc = global_bc;
        if ( ! parallel.on_edge( coord::cart3d::x, edge::lower ) ) local_bc.x.lower = species_base::bc::comm;
        if ( ! parallel.on_edge( coord::cart3d::x, edge::upper ) ) local_bc.x.upper = species_base::bc::comm;
        if ( ! parallel.on_edge( coord::cart3d::y, edge::lower ) ) local_bc.y.lower = species_base::bc::comm;
        if ( ! parallel.on_edge( coord::cart3d::y, edge::upper ) ) local_bc.y.upper = species_base::bc::comm;
        if ( ! parallel.on_edge( coord::cart3d::z, edge::lower ) ) local_bc.z.lower = species_base::bc::comm;
        if ( ! parallel.on_edge( coord::cart3d::z, edge::upper ) ) local_bc.z.upper = species_base::bc::comm;
    };

public:

    /// @brief Particle data view type (kernel arguments)
    using view_type = decltype( std::declval< P & >().view() );

    /**
     * @brief Construct a new Species object
     *
     * @param name  Name for the species object (used for diagnostics)
     * @param m_q   Mass over charge ratio
     * @param ppc   Number of particles per cell
     */
    species_t( std::string const name, float const m_q, uint3 const ppc ):
        species_base( name, m_q, ppc ),
        particles( nullptr ), tmp( nullptr ), sort( nullptr ) {}

    species_t( const species_t & ) = delete;
    species_t( species_t && ) = delete;
    species_t & operator=( const species_t & ) = delete;
    species_t & operator=( species_t && ) = delete;

    /**
     * @brief Initialize data structures and inject initial particle distribution
     *
     * @param box               Global simulation box size
     * @param global_ntiles     Global number of tiles
     * @param tile_dims         Individual tile grid size
     * @param dt                Time step
     * @param id                Species unique identifier
     * @param parallel          Parallel configuration
     * @param moving_window     Use a moving window along x (requires
     *                          species_base::bc::open x boundaries, the default
     *                          for non periodic x, and particles initially at
     *                          rest or a cold beam moving forward, i.e. no
     *                          temperature). Particles injected by the window
     *                          are at rest, so the density of a beam must be 0
     *                          ahead of the window.
     */
    void initialize( float3 const box_, uint3 const global_ntiles, uint3 const tile_dims,
    double const dt_, int const id_, mpi::cart3d & parallel, bool const moving_window ) override;

    /**
     * @brief Destroy the Species object
     *
     */
    ~species_t() override {
        delete( tmp );
        delete( sort );
        delete( particles );
    };

    /**
     * @brief Sets the boundary condition type
     *
     * @note Virtual so that derived classes (e.g. cathode) can restrict the
     *       allowed boundary conditions
     * @note Calls util::fatal() if the species was already initialized. The
     *       values are validated by initialize().
     *
     * @param new_bc
     */
    void set_bc( species_base::bc_type new_bc ) override {
        check_not_init( "set_bc" );
        global_bc = new_bc;
    }

    /**
     * @brief Inject particles in the specified range of the simulation
     *
     * @param range     Range in which to inject particles
     */
    virtual void inject( bounds_3d<unsigned int> range ){

        /// @brief position of lower corner of global grid in simulation units
        float3 const global_ref = make_float3( mov_window.motion(), 0, 0 );

        if constexpr ( has_charge< view_type > ) {
            // Individual particle charge, q is the reference charge
            density -> inject( *particles, ppc, dx, global_ref, range, q );
        } else {
            density -> inject( *particles, ppc, dx, global_ref, range );
        }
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
    virtual void np_inject( bounds_3d<unsigned int> range, int * np ) {

        /// @brief position of lower corner of global grid in simulation units
        float3 const global_ref = make_float3( mov_window.motion(), 0, 0 );

        density -> np_inject( *particles, ppc, dx, global_ref, range, np );
    }

    /**
     * @brief Advance particle momenta, move particles (advance positions),
     *        deposit current and (optionally) shift particle cell indices, in
     *        a single (fused) kernel
     *
     * @note E, B and current must use the same tiling (guard cells)
     * @note If track_exit() is true the kernel also tracks the particles
     *       leaving their tiles (part3d::tile_exit), and the following
     *       tile_sort() must be called with `bnd_checked = true`, i.e. with
     *       the return value of this function
     *
     * @param E         Electric field
     * @param B         Magnetic field
     * @param current   Electric current density
     * @param shift     (optional) Cell index shift applied after the move
     * @return          `true` if the particles leaving their tiles were tracked
     */
    bool push_move( grid::tiled3d_vec3<float> const & E, grid::tiled3d_vec3<float> const & B,
        grid::tiled3d_vec3<float> & current, int3 const shift = make_int3(0,0,0) );

    /**
     * @brief Move particles (advance positions) and deposit current
     *
     * @param current   Electric current density
     * @param shift     (optional) Cell index shift applied after the move
     */
    void move( grid::tiled3d_vec3<float> & current, int3 const shift = make_int3(0,0,0) );

    /**
     * @brief Move particles (advance positions) without depositing current
     *
     */
    void move( int3 const shift = make_int3(0,0,0) );

    /**
     * @brief Free stream particles 1 timestep
     *
     * @note Particles are free-streamed (no momentum update), no current is deposited.
     *       Used mostly for debug purposes.
     *
     */
    void advance() override {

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
    void advance( current &current ) override {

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
    * @brief Advance particles 1 iteration (including the moving window, if
    *        used)
    *
    * This routine will:
    * 1. Advance momenta, advance positions and deposit current (single
    *    kernel, see push_move()), shifting particles 1 cell left if a window
    *    move is due
    * 2. Process boundary conditions
    * 3. If the window moved, inject new particles in the rightmost x cell
    *    layer (upper x edge ranks only)
    * 4. Sort particles according to tiles
    *
    * @note The window move is checked at time (iter+1)*dt, i.e. the same
    *       time used by emf::advance() and current::advance() after their
    *       iteration counter is incremented
    *
    * @param emf       EM fields
    * @param current   Electric current density
    */
    void advance( emf const &emf, current &current ) override {

        if ( mov_window.needs_move( (iter+1) * dt ) ) {
            // Advance momenta, advance positions, deposit current and shift
            // particles
            bool const checked = push_move( * emf.E, * emf.B, * current.J, make_int3(-1,0,0) );

            // Process boundary conditions
            process_bc();

            // Advance moving window. This must be done before injecting, so
            // that the new particles are injected at the shifted position
            mov_window.advance();

            // Upper x edge node needs to inject new particles
            if ( particles -> parallel.on_edge( coord::cart3d::x, edge::upper ) ) {
                // Find range where new particles need to be injected
                auto local_dims = particles -> get_local_dims();
                bounds_3d<unsigned int> range;
                range.x = { local_dims.x - 1, local_dims.x - 1 };
                range.y = { 0, local_dims.y - 1 };
                range.z = { 0, local_dims.z - 1 };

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
            // Advance momenta, advance positions and deposit current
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
     * @brief Deposit species charge
     *
     * @param charge    Charge density grid
     */
    void deposit_charge( grid::tiled3d<float> &charge ) const override;

    /**
     * @brief Deposit 1D phasespace density (local particles only)
     *
     * @note Output data is zeroed before deposition. Spatial ranges are
     *       relative to the moving window, i.e. in [0, box]. Used by
     *       save_phasespace(). With individual particle charges (species_q)
     *       each particle is weighted by q_i / q, so that the phasespace
     *       is a charge density.
     *
     * @param d_data    Device data buffer, size >= size
     * @param quant     Quantity for axis
     * @param range     Value range
     * @param size      Number of grid points
     */
    void dep_phasespace( float * const d_data,
        const phasespace::quantity quant, float2 range, const int size ) const;

    /**
     * @brief Deposit 2D phasespace density (local particles only)
     *
     * @note Output data is zeroed before deposition; quant1 must be indexed
     *       higher than quant0 (nothing is deposited otherwise). Data is stored
     *       with quant0 varying fastest. Spatial ranges are relative to the
     *       moving window, i.e. in [0, box]. Used by save_phasespace().
     *
     * @param d_data    Device data buffer, size >= size0 * size1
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

    /**
     * @brief Gather data from a specific particle quantity in a device
     *        buffer, scaling values
     *
     * @note Values are returned as `scale.x * val + scale.y`; positions
     *       (val) are in cell units, relative to the global grid (moving
     *       window) origin. Particles are stored in the same order as in the
     *       particle buffer, i.e. d_data[ tile_offset + i ]. The charge
     *       (`part3d::quantity::q`) is the individual particle charge for
     *       species_q, and the reference charge (get_q()) otherwise.
     *
     * @warning This expects the particle buffer to be compact, it will fail if
     *          called with a non-compact buffer.
     *
     * @param quant     Quantity to gather
     * @param d_data    Output data buffer, assumed to have size >= np
     * @param scale     Scale factor for data
     */
    void gather( part3d::quantity quant, float * const __restrict__ d_data,
        const float2 scale = make_float2( 1, 0 ) ) const;

    /**
     * @brief Save particle data to file
     *
     * @note Saves positions (lab frame, i.e. including the moving window
     *       motion) and generalized velocities for all particles in
     *       simulation units, and the individual particle charges for
     *       species_q, to PARTICLES/<name>/particles-<name>-<iter>.zdf
     *
     * @warning Collective operation, must be called by all parallel nodes.
     */
    void save() const override;

    /**
     * @brief Save charge density for species to file
     *
     * @note Saves to CHARGE/<name>/<name>-charge-<iter>.zdf
     *
     * @warning Collective operation, must be called by all parallel nodes.
     */
    void save_charge() const override;

    /**
     * @brief Save 1D phasespace density to file
     *
     * @note Spatial ranges are relative to the moving window ([0, box]), the
     *       file axis is written in the lab frame. Saves to
     *       PHASESPACE/<name>/<name>-<q>-<iter>.zdf
     *
     * @warning Collective operation, must be called by all parallel nodes.
     *
     * @param quant     Phasespace quantity
     * @param range     Value range
     * @param size      Number of grid points
     */
    void save_phasespace (
        phasespace::quantity quant, float2 const range, int const size ) const override;

    /**
     * @brief Save 2D phasespace density to file
     *
     * @note quant1 must be indexed higher than quant0 (the phasespace is not
     *       saved otherwise). Spatial ranges are relative to the moving window
     *       ([0, box]), the file axes are written in the lab frame. Saves to
     *       PHASESPACE/<name>/<name>-<q0><q1>-<iter>.zdf
     *
     * @warning Collective operation, must be called by all parallel nodes.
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
        phasespace::quantity quant1, float2 const range1, int const size1 ) const override;

    /// @brief Returns the maximum number of particles per tile
    uint32_t tile_np_max() const override { check_init( "tile_np_max" ); return particles -> tile_np_max(); }

    /// @brief Returns the (node) local number of particles
    uint64_t local_np() const override { check_init( "local_np" ); return particles -> local_np(); }

    /**
     * @brief Gets global number of particles
     * @note By default, the correct result is only returned on root node
     *
     * @param all           Return result on all parallel nodes (defaults to false)
     * @return uint64_t     Global number of particles
     */
    uint64_t global_np( bool all = false ) override {
        check_init( "global_np" );
        return particles -> global_np( all );
    }

    /**
     * @brief Access to the particle data (e.g. for tests)
     */
    P & get_particles() const { check_init( "get_particles" ); return * particles; }
};

/**
 * @brief Charged particles class (uniform reference particle charge)
 */
using species = species_t< part3d::particles >;

/**
 * @brief Charged particles class with an individual particle charge
 *
 * @details Each particle has its own charge q_i = q f, f in [0,1], q being
 *          the reference particle charge (n0 / ppc, see get_q()); used for
 *          arbitrary density profiles (see density::custom). The energy
 *          diagnostic, current and charge deposits are weighted by q_i / q.
 */
using species_q = species_t< part3d_q::particles >;

} // namespace em3d
