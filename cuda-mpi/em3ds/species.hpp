#pragma once

#include <string>
#include <memory>
#include <cmath>

#include "parallel/partition.hpp"
#include "part3d/particles.hpp"

#include "emf.hpp"
#include "current.hpp"
#include "charge.hpp"

#include "density.hpp"
#include "udist.hpp"

namespace part3d {

/**
 * @brief Particle quantity identifiers (for gather)
 *
 */
enum class quantity { x, y, z, ux, uy, uz };
}

namespace em3ds {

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
 * @brief Charged particles class
 *
 * @note 3D version of the em2ds species class. The field solve is spectral,
 *       so all fields (and the current / charge deposited by the particles)
 *       are defined at the cell nodes. Only periodic boundaries are
 *       supported.
 */
class species {

public:

    enum class pusher{ boris = 0, euler };

    /**
     * @brief Current / charge accumulation in the move / deposit kernel
     *
     * - fixed64 (default): 64 bit fixed point shared memory accumulators, in
     *   units of |q| 2^-deposit_fixed64_bits (~ 8.9e-16 |q|), using two 32 bit
     *   native atomics (ATOMS.ADD: low order word, then the high order word
     *   plus the carry, if not 0). Contributions >= 2^-(deposit_fixed64_bits - 24) |q|
     *   (~ 1.5e-8 |q|) are summed exactly (the float value is an integer
     *   number of units), smaller ones are rounded to |q| 2^-deposit_fixed64_bits.
     *   The result does not depend on the order of the atomic operations.
     *   Particles are processed in sets of at most deposit_max_np particles
     *   to avoid overflow.
     * - fp32: float shared memory accumulators. Float shared memory atomic
     *   additions are compare-and-swap loops on sm_80 (ATOMS.CAST.SPIN),
     *   slower (Weibel benchmark on an A100: 3.93 vs 4.83 GPart/s), but uses
     *   half the shared memory.
     */
    enum class deposit{ fixed64 = 0, fp32 };

    /**
     * @brief Number of fractional bits of the 64 bit fixed point shared
     *        memory accumulators (deposit::fixed64)
     *
     * @note Contributions are stored as llrint( value * 2^deposit_fixed64_bits / |q| ).
     *       A single particle contributes at most |q| to any node / current
     *       component (|v| < 1, weights <= 1), i.e. at most
     *       2^deposit_fixed64_bits units, so the accumulators cannot overflow
     *       when adding at most 2^(63 - deposit_fixed64_bits) - 1 particles
     *       (see deposit_fixed_max_np). The scaled float value of a
     *       contribution >= 2^-(deposit_fixed64_bits - 24) |q| (~ 1.5e-8 |q|)
     *       is an integer, i.e. it is added exactly.
     */
    static constexpr int deposit_fixed64_bits = 50;

    /**
     * @brief Maximum number of particles accumulated in shared memory (fixed
     *        point, deposit::fixed64) before adding the values to the global
     *        grids
     *
     * @note 2^(63 - deposit_fixed64_bits) - 1 = 8191 (no overflow), rounded
     *       down to a multiple of the warp size. This is twice the number of
     *       particles per tile and species in the Weibel benchmark (8^3 cells,
     *       8 particles per cell); denser tiles are processed in several sets.
     */
    static constexpr int deposit_fixed_max_np = ( ( ( 1 << ( 63 - deposit_fixed64_bits ) ) - 1 ) / 32 ) * 32;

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

    /// @brief Particle data buffer
    part3d::particles *particles;

    /// @brief Secondary data buffer to speed up some calculations
    part3d::particles *tmp;

    /// @brief Particle tile sort aux. data
    part3d::particle_sort *sort;

    /// @brief Initial density profile
    std::unique_ptr<density::profile> density;

    /// @brief Initial velocity distribution
    std::unique_ptr<udist::type> udist;

    /// @brief Number of particles being injected
    int * np_inj;

private:

    /// @brief Total species energy on device
    double * d_energy;

    /// @brief Total number of particles moved
    unsigned long long * d_nmove;

public:

    /// @brief Species name
    const std::string name;

    /// @brief  Mass over charge ratio
    const float m_q;

    /// @brief Type of particle pusher to use
    species::pusher push_type;

    /// @brief Current / charge accumulation in the move / deposit kernel
    /// (defaults to deposit::fixed64)
    species::deposit deposit_type;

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
        push_type = species::pusher::boris;
        deposit_type = species::deposit::fixed64;
        deposit_max_np = deposit_fixed_max_np;

        // Nullify pointers to data structures
        particles = nullptr;
        tmp = nullptr;
        sort = nullptr;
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
    }

    species( const species & ) = delete;
    species( species && ) = delete;
    species & operator=( const species & ) = delete;
    species & operator=( species && ) = delete;

    /**
     * @brief Initialize data structures and inject initial particle distribution
     *
     * @note The parallel partition must be periodic along all directions
     *
     * @param box               Global simulation box size
     * @param global_ntiles     Global number of tiles
     * @param tile_dims         Individual tile grid size
     * @param dt                Time step
     * @param id                Species unique identifier
     * @param parallel          Parallel configuration
     */
    virtual void initialize( float3 const box_, uint3 const global_ntiles, uint3 const tile_dims,
        double const dt_, int const id_, mpi::cart3d & parallel );

    /**
     * @brief Destroy the Species object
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
        q = copysign( density->n0 , m_q ) / (ppc.x * ppc.y * ppc.z);
    }

    /// @brief Get the density object
    density::profile & get_density() { return * density; }

    /// @brief Get the density object (read only)
    const density::profile & get_density() const { return * density; }

    /**
     * @brief Set the velocity distribution object
     *
     * @param new_udist     New udist object to be cloned
     */
    virtual void set_udist( udist::type const & new_udist ) {
        udist = new_udist.clone();
    }

    /// @brief Get the udist object
    udist::type & get_udist() { return *udist; }

    /// @brief Get the udist object (read only)
    const udist::type & get_udist() const { return *udist; }

    /**
     * @brief Inject particles in the specified range of the simulation
     *
     * @param range     Range in which to inject particles
     */
    virtual void inject( bounds_3d<unsigned int> range ){

        /// @brief position of lower corner of global grid in simulation units
        float3 const global_ref = make_float3( 0, 0, 0 );

        density -> inject( *particles, ppc, dx, global_ref, range );
    }

    /**
     * @brief Inject particles in the complete simulation box
     */
    void inject() {
        inject( particles -> local_range() );
    }

    /**
     * @brief Gets number of particles that will be injected per tile
     *
     * @note Although the routine only considers injection in a specific
     *       range, the number of particles to be injected is calculated on
     *       all tiles (returning zero on those, as expected)
     *
     * @param range     Range in which to inject particles
     * @param np        Device pointer to number of particles to be injected per tile
     */
    virtual void np_inject( bounds_3d<unsigned int> range, int * np ) {

        /// @brief position of lower corner of global grid in simulation units
        float3 const global_ref = make_float3( 0, 0, 0 );

        density -> np_inject( *particles, ppc, dx, global_ref, range, np );
    }

    /**
     * @brief Move particles (advance positions) and deposit current / charge
     *
     * @note The current is deposited at the time centered position, the
     *       charge at the final position (both at the cell nodes). Values are
     *       accumulated on existing data.
     *
     * @param current   Electric current density
     * @param charge    Electric charge density
     */
    void move( grid::tiled3d_vec3<float> & current, grid::tiled3d<float> & charge );

    /**
     * @brief Advance particle velocities, move particles and deposit current /
     *        charge in a single (fused) kernel
     *
     * @note Fields are interpolated from the cell nodes (no staggering).
     *       Positions are advanced and current / charge deposited with the
     *       new velocities, as in move( current, charge ), reading / writing
     *       the particle data only once. Values are accumulated on existing
     *       data.
     * @note Also tracks the particles leaving their tiles (see
     *       part3d::tile_exit), so the following tile_sort() must be called
     *       with `bnd_checked = true`.
     *
     * @param E         Electric field
     * @param B         Magnetic field
     * @param current   Electric current density
     * @param charge    Electric charge density
     */
    void push_move( grid::tiled3d_vec3<float> const & E, grid::tiled3d_vec3<float> const & B,
        grid::tiled3d_vec3<float> & current, grid::tiled3d<float> & charge );

    /**
     * @brief Move particles (advance positions) without depositing current
     */
    void move();

    /**
     * @brief Free stream particles 1 timestep
     *
     * @note Particles are free-streamed (no momentum update), no current is
     *       deposited. Used mostly for debug purposes.
     */
    virtual void advance() {

        // Advance positions
        move();

        // Sort particles according to tile
        particles -> tile_sort( *tmp, *sort );

        // Increase internal iteration number
        iter++;
    }

    /**
     * @brief Free stream particles 1 timestep, depositing current / charge
     *
     * This routine will:
     * 1. Advance positions and deposit current / charge
     * 2. Sort particles according to tiles
     *
     * @param current   Electric current density
     * @param charge    Electric charge density
     */
    virtual void advance( current &current, charge &charge ) {

        // Advance positions and deposit current/charge
        move( * current.J, * charge.rho );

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
     * 2. Advance positions and deposit current / charge
     * 3. Sort particles according to tiles
     *
     * @param emf       EM fields
     * @param current   Electric current density
     * @param charge    Electric charge density
     */
    virtual void advance( emf const &emf, current &current, charge &charge ){

        // Advance momenta and positions, deposit current/charge (also tracks
        // particles leaving their tiles)
        push_move( * emf.E, * emf.B, * current.J, * charge.rho );

        // Sort particles according to tile (boundary check already done)
        particles -> tile_sort( *tmp, *sort, nullptr, true );

        // Increase internal iteration number
        iter++;
    }

    /**
     * @brief Deposit species charge
     *
     * @note Charge is accumulated on existing data, call add_from_gc()
     *       afterwards
     *
     * @param charge    Charge density grid
     */
    void deposit_charge( grid::tiled3d<float> &charge ) const;

    /**
     * @brief Deposit 1D phasespace density (local particles only)
     *
     * @note Output data is zeroed before deposition. Used by
     *       save_phasespace().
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
     *       with quant0 varying fastest. Used by save_phasespace().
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
     *       (val) are in cell units, relative to the global grid origin.
     *       Particles are stored in the same order as in the particle buffer,
     *       i.e. d_data[ tile_offset + i ].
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
     * @note Saves positions and generalized velocities for all particles in
     *       simulation units, to PARTICLES/<name>/particles-<name>-<iter>.zdf
     * @warning Collective operation, must be called by all parallel nodes.
     */
    void save() const;

    /**
     * @brief Save charge density for species to file
     *
     * @note Saves to CHARGE/<name>/<name>-charge-<iter>.zdf
     * @warning Collective operation, must be called by all parallel nodes.
     */
    void save_charge() const;

    /**
     * @brief Save 1D phasespace density to file
     *
     * @note Saves to PHASESPACE/<name>/<name>-<q>-<iter>.zdf
     * @warning Collective operation, must be called by all parallel nodes.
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
     * @note quant1 must be indexed higher than quant0 (the phasespace is not
     *       saved otherwise). Saves to
     *       PHASESPACE/<name>/<name>-<q0><q1>-<iter>.zdf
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
        phasespace::quantity quant1, float2 const range1, int const size1 ) const;

    /**
     * @brief Returns total time centered kinetic energy (local node)
     *
     * @note The energy is computed during push_move(); the value refers to
     *       the last push
     *
     * @return double
     */
    double get_energy() const {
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
        unsigned long long nmove;
        gpu::device::memcpy_tohost( &nmove, d_nmove, 1 );
        return nmove;
    }

    /// @brief Gets the number of iterations
    auto get_iter() const { return iter; }

    /// @brief Reference particle charge
    float get_q() const { return q; }

    /// @brief Returns the maximum number of particles per tile
    uint32_t tile_np_max() const { return particles -> tile_np_max(); }

    /// @brief Returns the (node) local number of particles
    uint64_t local_np() const { return particles -> local_np(); }

    /**
     * @brief Gets global number of particles
     *
     * @note By default, the correct result is only returned on root node
     *
     * @param all           Return result on all parallel nodes (defaults to false)
     * @return uint64_t     Global number of particles
     */
    uint64_t global_np( bool all = false ) {
        return particles -> global_np( all );
    }

    /**
     * @brief Access to the particle data (e.g. for tests)
     */
    part3d::particles & get_particles() const { return * particles; }
};

} // namespace em3ds
