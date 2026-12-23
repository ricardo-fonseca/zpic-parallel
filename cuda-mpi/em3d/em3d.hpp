#pragma once

#include <cmath>
#include <vector>
#include <string>
#include <algorithm>

#include "core/vec_types.cuh"
#include "parallel/mpi.hpp"
#include "parallel/partition.hpp"
#include "core/gpu.cuh"
#include "core/axes.hpp"

#include "emf.hpp"
#include "current.hpp"
#include "species.hpp"
#include "cathode.hpp"
#include "laser.hpp"
#include "density/custom.cuh"
#include "udist/relmax.cuh"
#include "field.cuh"

namespace em3d {

/**
 * @brief Print out system information
 *
 * @note Only root node prints any information
 *
 */
inline void sys_info() {
    if ( mpi::root() ) {

        std::cout << "MPI running on " << mpi::size() << " processes\n";

        gpu::print_info();
    }
}

/**
 * @brief EM3D simulation
 *
 * @note Port of the em2d simulation class.
 */
class simulation {

    public:

    /**
    * @brief CFL time limit from cell size
    *
    * @note This uses the stability limit from field solver
    *
    * @param dx        Cell size
    * @return float    CFL time limit
    */
    static float courant( const float3 dx ) {
        return em3d::emf::courant(dx);
    }

    /**
    * @brief CFL time limit number cells and box size
    *
    * @param gnx       Global number of cells
    * @param box       Simulation box size (global)
    * @return float    CFL time limit
    */
    static float courant( const uint3 gnx, const float3 box  ) {
        float3 dx = make_float3( box.x/gnx.x, box.y/gnx.y, box.z/gnx.z );
        return courant(dx);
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

    /// @brief Field energy (local, per component) at iteration energy_iter
    double3 fld_ene_E = double3{0}, fld_ene_B = double3{0};

    /**
     * @brief Stores the field energy of the current fields (energy
     *        diagnostic), before the particle advance
     *
     * @note The particle energy is computed in the particle push, time
     *       centered at the same time as the fields before the advance
     */
    void store_fld_energy() {
        emf.get_energy( fld_ene_E, fld_ene_B );
        energy_iter = iter;
    }

    /**
     * @brief Checks the axis types (the moving window is only allowed along x)
     *
     * @note Calls util::fatal() on invalid values
     *
     * @param axes  Axis types
     * @return      The same axis types
     */
    static axes3 check_axes( axes3 const axes ) {
        if ( axes.y == axis_type::moving_window || axes.z == axis_type::moving_window ) {
            util::fatal( "simulation: the moving window is only supported along x" );
        }
        return axes;
    }

    public:

    /// @brief Global number of tiles
    const uint3 global_ntiles;
    /// @brief Tile grid dimensions
    const uint3 tile_dims;
    /// @brief Global simulation box size
    const float3 box;
    /// @brief Time step
    const double dt;
    /// @brief Axis types (periodic, bounded or moving window)
    const axes3 axes;

    /// @brief MPI parallel partition
    mpi::cart3d parallel;

    /// @brief EM fields
    em3d::emf emf;
    /// @brief Electric current density
    em3d::current current;

    /// @brief Vector of particle species (any particle data type)
    std::vector <em3d::species_base*> species;

    /**
     * @brief Construct a new simulation object
     *
     * The axis types are set at construction, since they determine the
     * parallel partition (periodic or not) and the moving window (x axis
     * only). The default is periodic along all axes:
     *
     *      em3d::simulation sim( ntiles, tile_dims, box, dt, partition,
     *          { .x = axis_type::moving_window } );
     *
     * Bounded axes use emf::bc::none / current::bc::none /
     * species::bc::open boundaries by default; use the set_bc() methods
     * for other boundary types.
     *
     * After setting all the simulation parameters and adding the species,
     * call init() before the first advance().
     *
     * @param global_ntiles     Global number of tiles
     * @param tile_dims         Individual tile grid size
     * @param box               Global simulation box size
     * @param dt                Time step
     * @param partition         Parallel partition (number of parallel nodes in each direction)
     * @param axes              (optional) Axis types, defaults to periodic
     *                          along x, y and z
     */
    simulation( const uint3 global_ntiles, const uint3 tile_dims, const float3 box, const double dt,
        const uint3 partition, axes3 const axes = {} ):
        iter(0),
        global_ntiles( global_ntiles ), tile_dims( tile_dims ), box( box ), dt( dt ),
        axes( check_axes( axes ) ),
        parallel( partition, make_int3( axes.x == axis_type::periodic, axes.y == axis_type::periodic,
            axes.z == axis_type::periodic ) ),
        emf( global_ntiles, tile_dims, box, dt, parallel, axes.x == axis_type::moving_window ),
        current( global_ntiles, tile_dims, box, dt, parallel, axes.x == axis_type::moving_window ) {
    }

    simulation( const simulation & ) = delete;
    simulation( simulation && ) = delete;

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
    void add_species( em3d::species_base & s ) {
        if ( initialized ) {
            util::fatal( "simulation::add_species(): species " + s.name +
                " must be added before calling simulation::init()" );
        }
        species.push_back( &s );
    }

    /**
     * @brief Initializes the simulation: checks the boundary conditions (see
     *        validate_bc()) and initializes all species, in the order they
     *        were added, creating their particles
     *
     * @note Must be called once, after setting all the simulation parameters
     *       and adding all species, and before the first advance(). Calls
     *       util::fatal() if called more than once.
     * @note The boundary conditions, and the density and momentum
     *       distribution of the species, cannot be changed after this call.
     *
     * @warning Collective operation, must be called by all parallel nodes.
     */
    void init() {
        if ( initialized ) util::fatal( "simulation::init() can only be called once" );

        // Check all boundary conditions before creating any particles
        validate_bc();

        // The field and current boundaries can no longer be changed (species
        // check this themselves)
        emf.lock_bc();
        current.lock_bc();

        // Species ids (used by the RNG) start at 1
        int id = 0;
        for ( auto & sp : species ) {
            sp -> initialize( box, global_ntiles, tile_dims, dt, ++id, parallel,
                axes.x == axis_type::moving_window );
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
     * @return species_base* (nullptr if not found)
     */
    em3d::species_base * get_species( const std::string & name ) {
        auto it = std::find_if( species.begin(), species.end(),
            [&name]( const auto & s ) { return s->name == name; } );
        return ( it != species.end() ) ? *it : nullptr;
    }

    const em3d::species_base * get_species( const std::string & name ) const {
        auto it = std::find_if( species.begin(), species.end(),
            [&name]( const auto & s ) { return s->name == name; } );
        return ( it != species.end() ) ? *it : nullptr;
    }

    /**
     * @brief Checks that the species, field and current boundary conditions
     *        are consistent
     *
     * On every global edge:
     * | current          | emf      | species    |
     * |------------------|----------|------------|
     * | none             | none     | open       |
     * | periodic         | periodic | periodic   |
     * | pec              | pec      | reflecting |
     * | pmc              | pmc      | reflecting |
     * | pec_absorbing    | pec      | open       |
     *
     * Periodic boundaries are validated against the parallel partition by
     * each object.
     *
     * @note Calls util::fatal() on invalid combinations. This is called by
     *       init(), after which the boundary conditions cannot be changed.
     */
    void validate_bc() const {

        auto const emf_bc = emf.get_bc();
        auto const current_bc = current.get_bc();

        for( auto dir : coord::cart3d_all ) {
            for( auto pos : edge::all ) {
                std::string const loc = coord::name( dir ) + " " + edge::name( pos );

                // Get current bc
                auto const j = current_bc[ dir ][ pos ];

                // Get required emf bc
                em3d::emf::bc::type emf_req;
                switch( j ) {
                case em3d::current::bc::none:
                    emf_req = em3d::emf::bc::none; break;
                case em3d::current::bc::pmc:
                    emf_req = em3d::emf::bc::pmc; break;
                case em3d::current::bc::pec_absorbing:
                case em3d::current::bc::pec:
                    emf_req = em3d::emf::bc::pec; break;
                default:
                    continue;   // periodic
                }

                auto const e = emf_bc[ dir ][ pos ];
                if ( e != emf_req ) {
                    util::fatal( "emf (" + em3d::emf::bc::name( e ) + ") and current (" +
                        em3d::current::bc::name( j ) + ") boundary types do not match on the " +
                        loc + " edge" );
                }

                // Get required species bc
                em3d::species_base::bc::type sp_req;
                switch( j ) {
                case em3d::current::bc::none:
                case em3d::current::bc::pec_absorbing:
                    sp_req = em3d::species_base::bc::open; break;
                case em3d::current::bc::pec:
                case em3d::current::bc::pmc:
                    sp_req = em3d::species_base::bc::reflecting; break;
                default:
                    continue;   // periodic
                }

                for( auto const * sp : species ) {
                    auto const s = sp -> get_bc()[ dir ][ pos ];
                    if ( s != sp_req ) {
                        util::fatal( "species " + sp -> name + ": the " + loc + " edge is " +
                            em3d::species_base::bc::name( s ) + ", but the current boundary (" +
                            em3d::current::bc::name( j ) + ") requires " + em3d::species_base::bc::name( sp_req ) );
                    }
                }
            }
        }
    }

    /**
     * @brief Advance simulation 1 iteration (including the moving window,
     *        if used)
     *
     * @note Calls util::fatal() if the simulation was not initialized, see
     *       init()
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

        // Field energy (time n) for the energy diagnostic
        if ( energy ) store_fld_energy();

        // Zero global current
        current.zero();

        // Advance all species
        for ( auto & sp : species ) {
            sp -> advance( emf, current );
        }

        // Update current edge values and guard cells
        current.advance();

        // Advance EM fields
        emf.advance( current );

        iter++;
    }

    /**
     * @brief Get current iteration value
     *
     * @return unsigned int     Iteration
     */
    unsigned int get_iter() { return iter; };

    /**
     * @brief Get current simulation time
     *
     * @return double   Simulation time
     */
    double get_t() { return iter * dt; };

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
     * @brief Gets the global energy diagnostic data (particle energy per
     *        species and field energy per component), time centered at
     *        iteration get_energy_iter()
     *
     * @note Requires the last iteration to be advanced with advance( true ),
     *       calls util::fatal() otherwise
     * @note Collective operation, must be called by all MPI nodes
     *
     * @param part_ene      (out) Particle energy of each species
     * @param ene_E         (out) Electric field energy (per component)
     * @param ene_B         (out) Magnetic field energy (per component)
     */
    void get_energy( std::vector<double> & part_ene, double3 & ene_E, double3 & ene_B ) {
        if ( ! has_energy() ) {
            util::fatal( "simulation::get_energy(): no energy data, the last iteration must be advanced with advance( true )" );
        }

        part_ene.resize( species.size() );
        for( size_t i = 0; i < species.size(); i++ ) part_ene[i] = species[i] -> get_energy();
        if ( part_ene.size() > 0 ) parallel.allreduce( part_ene.data(), part_ene.size(), mpi::sum );

        // MPI does not natively support MPI_SUM for double3
        double ene_fld[6] = { fld_ene_E.x, fld_ene_E.y, fld_ene_E.z, fld_ene_B.x, fld_ene_B.y, fld_ene_B.z };
        parallel.allreduce( ene_fld, 6, mpi::sum );
        ene_E = make_double3( ene_fld[0], ene_fld[1], ene_fld[2] );
        ene_B = make_double3( ene_fld[3], ene_fld[4], ene_fld[5] );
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
            std::cout << "(*info*) Energy at n = " << energy_iter << ", t = " << energy_iter * dt  << '\n';

            double total_part = 0;
            for( size_t i = 0; i < species.size(); i++ ) {
                std::cout << "(*info*) " << species[i] -> name << " = " << part_ene[i] << '\n';
                total_part += part_ene[i];
            }

            if ( species.size() > 1 )
                std::cout << "(*info*) Total particle energy = " << total_part << '\n';

            std::cout << "(*info*) Electric field = " << ene_E.x + ene_E.y + ene_E.z << '\n';
            std::cout << "(*info*) Magnetic field = " << ene_B.x + ene_B.y + ene_B.z << '\n';
            std::cout << "(*info*) total = " << total_part + ene_E.x + ene_E.y + ene_E.z +
                                                ene_B.x + ene_B.y + ene_B.z << '\n';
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

    /**
     * @brief Returns total number of trajectory segments deposited
     * 
     * @note Only counted for species with count_seg set. The default behavior
     *       is to only return the global result on the root MPI node.
     * 
     * @param all           (optional) Set to true to return value on all MPI
     *                      nodes, defaults to false
     * @return uint64_t 
     */
    uint64_t get_nseg( bool all = false ) {
        uint64_t nseg = 0;
        for ( auto & sp : species ) 
            nseg += sp -> get_nseg();
        
        if ( all ) {
            parallel.allreduce( &nseg, 1, mpi::sum );
        } else {
            parallel.reduce( &nseg, 1, mpi::sum );
        }

        return nseg;
    }
};

} // namespace em3d
