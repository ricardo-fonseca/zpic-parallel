#pragma once

#include <cmath>
#include <vector>
#include <algorithm>

#include "core/vec_types.cuh"
#include "parallel/mpi.hpp"
#include "parallel/partition.hpp"
#include "core/gpu.cuh"
#include "grid/fft.cuh"
#include "zpic_startup.hpp"

#include "emf.hpp"
#include "charge.hpp"
#include "current.hpp"
#include "species.hpp"
#include "laser.hpp"
#include "density/custom.cuh"
#include "udist/relmax.cuh"
#include "field.cuh"

namespace em3ds {

/// @brief Startup requirements for zpic::init(): NVSHMEM is used by the FFTs,
///        and the parallel partition is always (1, 1, P)
inline bool const startup_set = zpic::detail::set_startup( {
    .init            = []() { grid::fft::init(); },
    .finalize        = []() { grid::fft::cleanup(); },
    .fixed_partition = true
} );

/**
 * @brief Print out system information
 *
 * @note Only root node prints any information
 */
inline void sys_info() {
    if ( mpi::root() ) {

        std::cout << "MPI running on " << mpi::size() << " processes\n";

        gpu::print_info();
    }
}

/**
 * @brief EM3Ds simulation (3D spectral, periodic boundaries)
 *
 * @note The FFTs require NVSHMEM to be initialized (grid::fft::init())
 *       before the simulation object is created, and the simulation object
 *       must be destroyed before grid::fft::cleanup() is called. User
 *       simulations don't need to call these, zpic::init() takes care of it.
 */
class simulation {

    public:

    /**
     * @brief CFL time limit from cell size
     *
     * @note The PSATD field solver has no CFL stability limit, this limit is
     *       imposed by the particle push (see emf::emf())
     *
     * @param dx        Cell size
     * @return float    CFL time limit
     */
    static float courant( const float3 dx ) {
        return std::sqrt( 1.0f/( 1.0f/(dx.x*dx.x) + 1.0f/(dx.y*dx.y) + 1.0f/(dx.z*dx.z) ) );
    }

    /**
     * @brief CFL time limit from number of tiles, tile size and simulation box size
     *
     * @param ntiles    Number of tiles
     * @param nx        Number of cells per tile
     * @param box       Simulation box size (global)
     * @return float    CFL time limit
     */
    static float courant( const uint3 ntiles, const uint3 nx, const float3 box ) {
        float3 dx = make_float3(
            box.x / ( nx.x * ntiles.x ),
            box.y / ( nx.y * ntiles.y ),
            box.z / ( nx.z * ntiles.z ) );
        return courant(dx);
    }

    private:

    /// @brief number of iterations
    unsigned int iter;

    /// @brief Simulation was initialized, see init()
    bool initialized = false;

    /// @brief Iteration of the stored energy diagnostic data (-1 if none),
    ///        see advance( energy )
    long energy_iter = -1;

    /// @brief Field energy (global, per component) at iteration energy_iter
    double3 fld_ene_E = double3{0}, fld_ene_B = double3{0};

    public:

    /// @brief Global number of tiles
    const uint3 global_ntiles;
    /// @brief Tile grid dimensions
    const uint3 tile_dims;
    /// @brief Global simulation box size
    const float3 box;
    /// @brief Time step
    const double dt;

    /// @brief MPI parallel partition
    mpi::cart3d parallel;

    /// @brief EM fields
    em3ds::emf emf;
    /// @brief Electric current density
    em3ds::current current;
    /// @brief Charge density
    em3ds::charge charge;

    /// @brief Vector of particle species
    std::vector< em3ds::species_base * > species;

    /**
     * @brief Construct a new simulation object
     *
     * @note Boundaries are periodic along all directions. The parallel
     *       partition is (1, 1, P), where P is the number of MPI processes;
     *       global_ntiles.z must be divisible by P.
     * @note Collective
     *
     * After setting all the simulation parameters and adding the species,
     * call init() before the first advance().
     *
     * @param global_ntiles     Global number of tiles
     * @param tile_dims         Individual tile grid size
     * @param box               Global simulation box size
     * @param dt                Time step
     */
    simulation( const uint3 global_ntiles, const uint3 tile_dims, const float3 box, const double dt ):
        iter(0),
        global_ntiles( global_ntiles ), tile_dims( tile_dims ), box( box ), dt( dt ),
        parallel( make_uint3( 1, 1, mpi::size() ) ),
        emf( global_ntiles, tile_dims, box, dt, parallel ),
        current( global_ntiles, tile_dims, box, dt, parallel ),
        charge( global_ntiles, tile_dims, box, dt, parallel ) {
    }

    simulation( const simulation & ) = delete;
    simulation( simulation && ) = delete;

    /**
     * @brief Destroy the simulation object
     *
     * @warning Collective (frees NVSHMEM symmetric memory)
     */
    ~simulation() { };

    /**
     * @brief Adds particle species to the simulation
     *
     * @note The species is only initialized (creating its particles) by
     *       init(), so its parameters may still be changed after this call.
     *       The simulation stores a pointer to the species, which must exist
     *       while the simulation is being used.
     *
     * @note Calls util::fatal() if the simulation was already initialized
     *
     * @param s     Particle species
     */
    void add_species( em3ds::species_base & s ) {
        if ( initialized ) {
            util::fatal( "simulation::add_species(): species " + s.name +
                " must be added before calling simulation::init()" );
        }
        species.push_back( &s );
    }

    /**
     * @brief Initializes the simulation: initializes all species, in the
     *        order they were added, creating their particles
     *
     * @note Must be called once, after setting all the simulation parameters
     *       and adding all species, and before the first advance(). Calls
     *       util::fatal() if called more than once.
     * @note The density and momentum distribution of the species cannot be
     *       changed after this call.
     *
     * @warning Collective operation, must be called by all parallel nodes.
     */
    void init() {
        if ( initialized ) util::fatal( "simulation::init() can only be called once" );

        // Species ids (used by the RNG) start at 1
        int id = 0;
        for ( auto & sp : species ) {
            sp -> initialize( box, global_ntiles, tile_dims, dt, ++id, parallel );
        }

        initialized = true;
    }

    /**
     * @brief Checks if the simulation was initialized, see init()
     *
     * @return  `true` if init() was called
     */
    bool is_initialized() const { return initialized; }

    /**
     * @brief Gets a pointer to a specific species object
     *
     * @param name                species name
     * @return species* (nullptr if not found)
     */
    em3ds::species_base * get_species( const std::string & name ) {
        auto it = std::find_if( species.begin(), species.end(),
            [&name]( const auto & s ) { return s->name == name; } );
        return ( it != species.end() ) ? *it : nullptr;
    }

    /**
     * @brief Advance simulation 1 iteration
     *
     * @note Collective
     *
     * @param energy    (optional) Compute the energy diagnostic for this
     *                  iteration: the field energy is computed before the
     *                  particle advance, at the same time as the (time
     *                  centered) particle energy computed in the particle
     *                  push. Use energy_info() / get_energy() after the
     *                  advance. Defaults to false.
     */
    void advance( bool const energy = false ) {

        if ( ! initialized ) {
            util::fatal( "simulation::advance(): simulation::init() must be called before the first iteration" );
        }

        // Field energy (time n) for the energy diagnostic. The particle
        // energy is computed in the push, time centered at the same time
        if ( energy ) {
            emf.get_energy( fld_ene_E, fld_ene_B );
            energy_iter = iter;
        }

        // Zero global current and charge
        current.zero( );
        charge.zero( );

        // Advance all species
        for ( auto & sp : species ) {
            sp -> advance( emf, current, charge );
        }

        // Update current / charge guard cells, transform to k-space and filter
        current.advance( );
        charge.advance( );

        // Advance EM fields
        emf.advance( current, charge );

        iter++;
    }

    /**
     * @brief Get current iteration value
     *
     * @return unsigned int     Iteration
     */
    unsigned int get_iter() const { return iter; };

    /**
     * @brief Get current simulation time
     *
     * @return double   simulation time
     */
    double get_t() const { return iter * double(dt); };

    /**
     * @brief Checks if energy diagnostic data is available, i.e. if the last
     *        iteration was advanced with advance( true )
     *
     * @return  `true` if the data is available
     */
    bool has_energy() const {
        return energy_iter >= 0 && static_cast<unsigned long>( energy_iter ) + 1 == iter;
    }

    /**
     * @brief Iteration of the energy diagnostic data (iter - 1, the time
     *        level of the fields before the last particle advance)
     *
     * @return long     Iteration, -1 if no data is available
     */
    long get_energy_iter() const { return has_energy() ? energy_iter : -1; }

    /**
     * @brief Get global energy values (particle energy per species and field
     *        energy per component), time centered at iteration
     *        get_energy_iter()
     *
     * @note Requires the last iteration to be advanced with advance( true ),
     *       calls util::fatal() otherwise
     * @note Collective, the values are returned on all nodes
     *
     * @param part_ene  (out) Kinetic energy of each species
     * @param ene_E     (out) Electric field energy (per component)
     * @param ene_B     (out) Magnetic field energy (per component)
     */
    void get_energy( std::vector<double> & part_ene, double3 & ene_E, double3 & ene_B ) {
        if ( ! has_energy() ) {
            util::fatal( "simulation::get_energy(): no energy data, the last iteration must be advanced with advance( true )" );
        }

        part_ene.resize( species.size() );
        for ( unsigned i = 0; i < species.size(); i++ )
            part_ene[i] = species[i] -> get_energy();
        if ( ! part_ene.empty() )
            parallel.allreduce( part_ene.data(), part_ene.size(), mpi::sum );

        // Stored field energy (emf::get_energy() returns global values)
        ene_E = fld_ene_E;
        ene_B = fld_ene_B;
    }

    /**
     * @brief Print global energy diagnostic
     *
     * @note The energies are time centered at the time level of the fields
     *       before the last particle advance (n = iter - 1): the last
     *       iteration must be advanced with advance( true )
     * @note must be called by all MPI nodes
     */
    void energy_info() {

        if ( ! has_energy() ) {
            if ( parallel.root() ) {
                std::cout << "(*warning*) energy_info(): no energy data at n = " << iter
                          << ", use advance( true ) in the previous iteration\n";
            }
            return;
        }

        std::vector<double> part_ene;
        double3 ene_E, ene_B;
        get_energy( part_ene, ene_E, ene_B );

        if ( parallel.root() ) {
            std::cout << "(*info*) Energy at n = " << energy_iter << ", t = " << energy_iter * double(dt)  << '\n';

            double total_part = 0;
            for ( unsigned i = 0; i < species.size(); i++ ) {
                std::cout << "(*info*) " << species[i]->name << " = " << part_ene[i] << '\n';
                total_part += part_ene[i];
            }

            if ( species.size() > 1 )
                std::cout << "(*info*) Total particle energy = " << total_part << '\n';

            double const efld = ene_E.x + ene_E.y + ene_E.z;
            double const bfld = ene_B.x + ene_B.y + ene_B.z;

            std::cout << "(*info*) Electric field = " << efld << '\n';
            std::cout << "(*info*) Magnetic field = " << bfld << '\n';
            std::cout << "(*info*) total = " << total_part + efld + bfld << '\n';
        }
    }

    /**
     * @brief Returns total number of particles moved
     *
     * @note The default behavior is to only return the global result on the
     *       root MPI node.
     *
     * @param all           (optional) Set to true to return value on all MPI
     *                      nodes, defaults to false
     * @return uint64_t
     */
    uint64_t get_nmove( bool all = false ) {
        uint64_t nmove = 0;
        for ( auto & sp : species )
            nmove += sp -> get_nmove();

        if ( all ) {
            parallel.allreduce( &nmove, 1, mpi::sum );
        } else {
            parallel.reduce( &nmove, 1, mpi::sum );
        }

        return nmove;
    }
};

} // namespace em3ds
