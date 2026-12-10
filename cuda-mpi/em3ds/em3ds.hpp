#pragma once

#include <cmath>
#include <vector>
#include <algorithm>

#include "core/vec_types.cuh"
#include "parallel/mpi.hpp"
#include "parallel/partition.hpp"
#include "core/gpu.cuh"

#include "emf.hpp"
#include "charge.hpp"
#include "current.hpp"
#include "species.hpp"

namespace em3ds {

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
 *       must be destroyed before grid::fft::cleanup() is called.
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
    std::vector< em3ds::species * > species;

    /**
     * @brief Construct a new simulation object
     *
     * @note Boundaries are periodic along all directions. The parallel
     *       partition is (1, 1, P), where P is the number of MPI processes;
     *       global_ntiles.z must be divisible by P.
     * @note Collective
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
     * @param s     Particle species
     */
    void add_species( em3ds::species & s ) {
        species.push_back( &s );
        s.initialize( box, global_ntiles, tile_dims, dt, species.size(), parallel );
    }

    /**
     * @brief Gets a pointer to a specific species object
     *
     * @param name                species name
     * @return species* (nullptr if not found)
     */
    em3ds::species * get_species( const std::string & name ) {
        auto it = std::find_if( species.begin(), species.end(),
            [&name]( const auto & s ) { return s->name == name; } );
        return ( it != species.end() ) ? *it : nullptr;
    }

    /**
     * @brief Advance simulation 1 iteration
     *
     * @note Collective
     */
    void advance( ) {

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
     * @brief Get global energy values
     *
     * @note Collective, the values are returned on all nodes. The particle
     *       kinetic energy is time centered, i.e. it refers to the previous
     *       half time step
     *
     * @param part_ene  (out) Kinetic energy of each species
     * @param ene_E     (out) Electric field energy (per component)
     * @param ene_B     (out) Magnetic field energy (per component)
     */
    void get_energy( std::vector<double> & part_ene, double3 & ene_E, double3 & ene_B ) {
        part_ene.resize( species.size() );
        for ( unsigned i = 0; i < species.size(); i++ )
            part_ene[i] = species[i] -> get_energy();
        if ( ! part_ene.empty() )
            parallel.allreduce( part_ene.data(), part_ene.size(), mpi::sum );

        // emf::get_energy() already returns global values
        emf.get_energy( ene_E, ene_B );
    }

    /**
     * @brief Print global energy diagnostic
     *
     * @note must be called by all MPI nodes
     */
    void energy_info() {

        std::vector<double> part_ene;
        double3 ene_E, ene_B;
        get_energy( part_ene, ene_E, ene_B );

        if ( parallel.root() ) {
            std::cout << "(*info*) Energy at n = " << iter << ", t = " << iter * double(dt)  << '\n';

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
