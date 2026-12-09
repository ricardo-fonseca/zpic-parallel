#pragma once

#include <cmath>
#include <vector>
#include <string>
#include <algorithm>

#include "core/vec_types.cuh"
#include "parallel/mpi.hpp"
#include "parallel/partition.hpp"
#include "core/gpu.cuh"

#include "emf.hpp"
#include "current.hpp"
#include "species.hpp"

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
    em3d::emf emf;
    /// @brief Electric current density
    em3d::current current;

    /// @brief Vector of particle species
    std::vector <em3d::species*> species;

    /**
     * @brief Construct a new simulation object
     *
     * @note Global periodic boundaries are set to true
     *
     * @param global_ntiles     Global number of tiles
     * @param tile_dims         Individual tile grid size
     * @param box               Global simulation box size
     * @param dt                Time step
     * @param partition         Parallel partition (number of parallel nodes in each direction)
     */
    simulation( const uint3 global_ntiles, const uint3 tile_dims, const float3 box, const double dt,
        const uint3 partition ):
        iter(0),
        global_ntiles( global_ntiles ), tile_dims( tile_dims ), box( box ), dt( dt ),
        parallel( partition ),
        emf( global_ntiles, tile_dims, box, dt, parallel ),
        current( global_ntiles, tile_dims, box, dt, parallel ) {
    }

    /**
     * @brief Construct a new simulation object
     *
     * @param global_ntiles     Global number of tiles
     * @param tile_dims         Individual tile grid size
     * @param box               Global simulation box size
     * @param dt                Time step
     * @param partition         Parallel partition (number of parallel nodes in each direction)
     * @param periodic          Global periodic boundaries
     */
    simulation( const uint3 global_ntiles, const uint3 tile_dims, const float3 box, const double dt,
        const uint3 partition, const int3 periodic ):
        iter(0),
        global_ntiles( global_ntiles ), tile_dims( tile_dims ), box( box ), dt( dt ),
        parallel( partition, periodic ),
        emf( global_ntiles, tile_dims, box, dt, parallel ),
        current( global_ntiles, tile_dims, box, dt, parallel ) {
    }

    simulation( const simulation & ) = delete;
    simulation( simulation && ) = delete;

    ~simulation() { };

    /**
     * @brief Adds particle species to the simulation
     *
     * @param s     Particle species
     */
    void add_species( em3d::species & s ) {
        species.push_back( &s );
        s.initialize( box, global_ntiles, tile_dims, dt, species.size(), parallel );
    }

    /**
     * @brief Gets a pointer to a specific species object
     *
     * @param name                species name
     * @return species* (nullptr if not found)
     */
    em3d::species * get_species( const std::string & name ) {
        auto it = std::find_if( species.begin(), species.end(),
            [&name]( const auto & s ) { return s->name == name; } );
        return ( it != species.end() ) ? *it : nullptr;
    }

    const em3d::species * get_species( const std::string & name ) const {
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
     * @note Calls util::fatal() on invalid combinations. This is a cheap host
     *       side check, that could be called at every iteration so that
     *       boundary conditions may be changed at any time.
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
                em3d::species::bc::type sp_req;
                switch( j ) {
                case em3d::current::bc::none:
                case em3d::current::bc::pec_absorbing:
                    sp_req = em3d::species::bc::open; break;
                case em3d::current::bc::pec:
                case em3d::current::bc::pmc:
                    sp_req = em3d::species::bc::reflecting; break;
                default:
                    continue;   // periodic
                }

                for( auto const * sp : species ) {
                    auto const s = sp -> get_bc()[ dir ][ pos ];
                    if ( s != sp_req ) {
                        util::fatal( "species " + sp -> name + ": the " + loc + " edge is " +
                            em3d::species::bc::name( s ) + ", but the current boundary (" +
                            em3d::current::bc::name( j ) + ") requires " + em3d::species::bc::name( sp_req ) );
                    }
                }
            }
        }
    }

    /**
     * @brief Advance simulation 1 iteration
     *
     */
    void advance() {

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
     * @brief Turns on the moving window algorithm for all simulation objects
     *
     * Sets the x boundaries to emf::bc::none, current::bc::none and
     * species::bc::open. Must be called after all species have been added and
     * before the first iteration. Use advance_mov_window() to advance the
     * simulation.
     */
    void set_moving_window() {
        emf.set_moving_window();
        current.set_moving_window();
        for ( auto & sp : species )
            sp -> set_moving_window();
    }

    /**
     * @brief Advance simulation 1 iteration using a moving window
     *
     */
    void advance_mov_window() {

        // Zero global current
        current.zero();

        // Advance all species
        for ( auto & sp : species ) {
            sp -> advance_mov_window( emf, current );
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
     * @brief Print global energy diagnostic
     * @note must be called by all MPI nodes
     */
    void energy_info() {
        if ( parallel.root() ) {
            std::cout << "(*info*) Energy at n = " << iter << ", t = " << iter * dt  << '\n';
        }

        double part_ene = 0;
        for ( auto & sp : species ) {
            double kin = sp -> get_energy();
            parallel.reduce( &kin, 1, mpi::sum );

            if ( parallel.root() )
                std::cout << "(*info*) " << sp->name << " = " << kin << '\n';

            part_ene += kin;
        }

        if ( species.size() > 1 && parallel.root() )
            std::cout << "(*info*) Total particle energy = " << part_ene << '\n';

        double3 ene_E, ene_B;
        emf.get_energy( ene_E, ene_B );

        // MPI does not natively support MPI_SUM for double3
        double ene_fld[6] = {ene_E.x,ene_E.y,ene_E.z,ene_B.x, ene_B.y, ene_B.z};

        parallel.reduce( ene_fld, 6, mpi::sum );

        if ( parallel.root() ) {
            std::cout << "(*info*) Electric field = " << ene_fld[0] + ene_fld[1] + ene_fld[2] << '\n';
            std::cout << "(*info*) Magnetic field = " << ene_fld[3] + ene_fld[4] + ene_fld[5] << '\n';

            double total = part_ene;
            for( int i = 0; i < 6; i++ ) total += ene_fld[i];
            std::cout << "(*info*) total = " << total << '\n';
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
