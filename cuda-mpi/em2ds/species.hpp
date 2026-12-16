#pragma once

#include <string>
#include <memory>
#include <cmath>

#include "parallel/partition.hpp"
#include "part2d/particles.hpp"
#include "part/deposit_acc.cuh"

#include "emf.hpp"
#include "current.hpp"
#include "charge.hpp"

#include "density.hpp"
#include "udist.hpp"

namespace part2d {

/**
 * @brief Particle quantity identifiers (for gather)
 * 
 */
enum class quantity { x, y, ux, uy, uz };
}

namespace em2ds {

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
    struct bc { enum type { open = 0, comm, periodic, reflecting }; };

    /**
     * @brief Current / charge accumulation in the move / deposit kernel (see
     *        acc::)
     *
     * - fixed64: 64 bit fixed point shared memory accumulators, in units of
     *   |q| 2^-50, using 2 native 32 bit atomics per value. The result does
     *   not depend on the order of the atomic operations. A single particle
     *   adds at most |q| to any node / current component (the current is
     *   q v times the node weights, with |v| < 1 and weights <= 1; the charge
     *   is q times the node weights), so particles are processed in sets of
     *   at most deposit_max_np (<= acc::fixed64::max_np) particles to avoid
     *   overflow.
     * - fp32: float shared memory accumulators (float atomics are CAS loops
     *   on sm_80), but half the shared memory.
     */
    using deposit = acc::type;
    using bc_type = bounds_2d<bc::type>;

protected:

     /// @brief Unique species identifier
    int id;

    /// @brief Nunber of particles per cell
    uint2 ppc;

    /// @brief reference particle charge
    float q;

    /// @brief Cell dize
    float2 dx;

    /// @brief Simulation box size
    float2 box;

    /// @brief Time step
    float dt;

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

    /// @brief Boundary condition (global values)
    species::bc_type global_bc;

    /// @brief Boundary condition (local rank values)
    species::bc_type local_bc;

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
            if ( test_bc.y.lower != test_bc.y.upper ) {
                util::fatal( "species boundary type mismatch along y."
                            " When choosing periodic boundaries both lower and upper types"
                            " must be set to species::bc::periodic." );
            }
        }

        // Issue warning for reflecting boundaries
        if ( mpi::root() ) {
            if ( test_bc.x.lower == species::bc::reflecting || test_bc.x.upper == species::bc::reflecting ||
                 test_bc.y.lower == species::bc::reflecting || test_bc.y.upper == species::bc::reflecting ) {
                std::cout << "(*warning*) Reflecting species bc only fold particles,"
                             " the spectral field solve remains periodic\n";
            }
        }

        // Test against parallel partition
        if ( ! parallel.periodic.x && test_bc.x.lower == species::bc::periodic ) {
            util::fatal( "Periodic x boundaries require a periodic x parallel partition.");
        }

        if ( ! parallel.periodic.y && test_bc.y.lower == species::bc::periodic ) {
            util::fatal( "Periodic y boundaries require a periodic y parallel partition.");
        }
    }

    /**
     * @brief Update values of local_bc and other objects from global_bc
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

        // Update particles, tmp and sort objects, if initialized
        int2 periodic = global_periodic();
        if ( particles ) particles -> set_periodic( periodic );
        if ( tmp )  tmp -> set_periodic( periodic );
        if ( sort ) sort -> update_neighbors( parallel, periodic );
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

public:

     /// @brief Species name
    const std::string name;

     /// @brief  Mass over charge ratio
    const float m_q;

    /// @brief Type of particle pusher to use
    species::pusher push_type;

    /// @brief Current / charge accumulation in the move / deposit kernel
    ///        (defaults to deposit::fixed64)
    species::deposit deposit_type;

    /// @brief Maximum number of particles deposited per accumulator set
    ///        (deposit::fixed64 only). Must be in [1, acc::fixed64::max_np],
    ///        defaults to acc::fixed64::max_np; smaller values are used to
    ///        test the set processing.
    int deposit_max_np;

    /**
     * @brief Block size for the fused push / move / deposit kernel (see
     *        push_move()): 256, 384 or 512, or 0 (default) to use
     *        opt_push_block( deposit_type )
     */
    int push_block;

    /**
     * @brief Default block size for the fused push / move / deposit kernel,
     *        per accumulator type
     *
     * @note Shared memory use (E, B, current and charge tiles) limits the
     *       kernel to 2 (fixed64) or 3 (fp32) blocks per SM, see species.cu.
     *       Weibel benchmark on an A100 (16 x 16 tiles of 32 x 32), block
     *       size 256 / 384 / 512:
     *       - fixed64: 9.26 / 10.42 / 11.01 GPart/s (512: 64 registers, no
     *         spills)
     *       - fp32:    7.16 /  8.18 /  8.39 GPart/s (512: 40 registers, 44 /
     *         48 bytes of spills)
     *       512 is the best for both (em2d: 384 for fp32).
     *
     * @param d     Current / charge deposit accumulator
     * @return      Block size
     */
    static constexpr int opt_push_block( [[maybe_unused]] deposit const d ) {
        return 512;
    }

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
        global_bc = species::bc_type (species::bc::periodic);
        push_type = species::pusher::boris;
        deposit_type   = species::deposit::fixed64;
        deposit_max_np = acc::fixed64::max_np;
        push_block     = 0;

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
     * @param global_ntiles     Global number of tiles
     * @param tile_dims         Individutal tile grid size
     * @param dt                Time step
     * @param id                Species unique identifier
     * @param parallel          Parallel configuration
     */
    virtual void initialize( float2 const box_, uint2 const global_ntiles, uint2 const tile_dims,
    float const dt_, int const id_, mpi::cart2d & parallel );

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
     * @return UDistribution::Type& 
     */
    udist::type & get_udist() {
        return *udist;
    } 

    /**
     * @brief Sets the boundary condition type
     * 
     * @param new_bc 
     */
    void set_bc( species::bc_type new_bc ) {

        // Store new values
        global_bc = new_bc;

        // If initialized, update local_bc and other objects
        if ( particles ) {
            const auto & parallel = particles -> get_parallel();
            validate_bc( new_bc, parallel );
            update_bc( parallel );
        }
    }

    /**
     * @brief Get the current boundary condition types
     * 
     * @return species::bc_type 
     */
    species::bc_type get_bc( ) const noexcept { return global_bc; }


    /**
     * @brief Inject particles in the complete simulation box
     * 
     */
    virtual void inject() {

        /// @brief position of lower corner of global grid in simulation units
        float2 global_ref{0,0};

        density -> inject( *particles, ppc, dx, global_ref, particles -> local_range() );
    }

    /**
     * @brief Inject particles in the specified range of the simulation
     * 
     * @param range     Range in which to inject particles
     */
    virtual void inject( bounds_2d<unsigned int> range ){

        /// @brief position of lower corner of global grid in simulation units
        float2 global_ref{0,0};

        density -> inject( *particles, ppc, dx, global_ref, range );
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
        float2 global_ref{0,0};

        density -> np_inject( *particles, ppc, dx, global_ref, range, np );
    }

    /**
     * @brief Advance particle momenta, move particles (advance positions) and
     *        deposit current / charge in a single (fused) kernel
     *
     * @note Current and charge are accumulated on existing data. The particle
     *       energy (time centered) is computed in the push, see get_energy().
     *       E, B, current and charge must use the same tiling (guard cells).
     * @note If track_exit() is true the kernel also tracks the particles
     *       leaving their tiles (part2d::tile_exit), and the following
     *       tile_sort() must be called with `bnd_checked = true`, i.e. with
     *       the return value of this function
     *
     * @param E         Electric field
     * @param B         Magnetic field
     * @param current   Electric current density
     * @param charge    Electric charge density
     * @return          `true` if the particles leaving their tiles were tracked
     */
    bool push_move( grid::tiled2d_vec3<float> const & E, grid::tiled2d_vec3<float> const & B,
        grid::tiled2d_vec3<float> & current, grid::tiled2d<float> & charge );

    /**
     * @brief Checks if push_move() can track the particles leaving their
     *        tiles (part2d::tile_exit), so that tile_sort() can skip
     *        bnd_check()
     *
     * @note Not possible with reflecting boundaries: process_bc() changes the
     *       cell of the reflected particles after the kernel. Uses the global
     *       boundary conditions, so the result is the same on all nodes.
     *
     * @return  `true` if no boundary is species::bc::reflecting
     */
    bool track_exit() const {
        auto const refl = []( bc::type const t ) { return t == bc::reflecting; };
        return ! ( refl( global_bc.x.lower ) || refl( global_bc.x.upper ) ||
                   refl( global_bc.y.lower ) || refl( global_bc.y.upper ) );
    }

    /**
     * @brief Move particles (advance positions) and deposit current/charge
     * 
     * @param current   Electric current density
     */
    void move( grid::tiled2d_vec3<float> & current, grid::tiled2d<float> & charge );

    /**
     * @brief Move particles (advance positions) without depositing current
     * 
     */
    void move();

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
     * @brief Free stream particles 1 timestep
     * 
     * This routine will:
     * 1. Advance positions and deposit current
     * 2. Process boundary conditions
     * 3. Sort particles according to tiles
     * 
     * @param current   Electric current density
     * @param charge    Electric charge density
     */
    virtual void advance( current &current, charge &charge ) {

        // Advance positions and deposit current/charge
        move( * current.J, * charge.rho );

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
    * 1. Advance momenta, advance positions and deposit current / charge
    *    (fused kernel, see push_move())
    * 2. Process boundary conditions
    * 3. Sort particles according to tiles
    * 
    * @param emf        EM fields
    * @param current    Electric durrent density
    * @param charge     Electric charge density
    */
    virtual void advance( emf const &emf, current &current, charge &charge ){

        // Advance momenta, advance positions and deposit current / charge
        bool const checked = push_move( * emf.E, * emf.B, * current.J, * charge.rho );

        // Process physical boundary conditions
        process_bc();

        // Sort particles according to tile
        particles -> tile_sort( *tmp, *sort, nullptr, checked );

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
     * @return double 
     */
    double get_energy() const {
        double energy;
        gpu::device::memcpy_tohost( &energy, d_energy, 1 );
        
        // Normalize and return
        return energy * q * m_q * dx.x * dx.y;
    }

    /**
     * @brief Particle charge (simulation units)
     *
     * @return float
     */
    float get_q() const { return q; }

    /**
     * @brief Returns total number of particles moved on local node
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
     * @brief Returns the maximum number of particles per tile
     * 
     * @return auto 
     */
    uint32_t tile_np_max() const {
        return particles -> tile_np_max();
    }

    /**
     * @brief Returns the (node) local number of particles
     * 
     * @return uint64_t     Local number of particles
     */
    uint64_t local_np() const {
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
    void info_np() {
        particles->info_np();
    }

    /**
     * @brief Access to the particle data (e.g. for tests)
     */
    part2d::particles & get_particles() const { return * particles; }
};

} // namespace em2ds
