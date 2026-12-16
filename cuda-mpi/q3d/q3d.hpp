#pragma once

#include <cmath>
#include <vector>

#include "core/vec_types.cuh"
#include "parallel/mpi.hpp"
#include "parallel/partition.hpp"
#include "core/gpu.cuh"

#include "emf.hpp"
#include "current.hpp"
#include "species.hpp"

namespace q3d {

/**
 * @brief Print out system information
 *
 * @note Only root node prints any information
 * 
 */
inline void sys_info() {
    if ( mpi::root() ) {

        std::cout << "MPI running on " << mpi::size() << " processes\n";

        char name[MPI_MAX_PROCESSOR_NAME];
        int len; MPI_Get_processor_name(name, &len);
        std::cout << "GPU devices on rank 0 (" << name << "):\n";
        gpu::print_info();
    }
}

/**
 * @brief Q3D simulation
 * 
 */
class simulation {

    public:

    /**
    * @brief CFL time limit from cell size
    *
    * @note Returns the CFL limit from the emf solver
    * 
    * @param m         Number of cylindrical modes (including mode 0)
    * @param dx        Cell size
    * @return float    CFL time limit
    */
    static float courant( const unsigned m, const float2 dx ) {
        return emf::courant( m, dx );
    }

    /**
    * @brief CFL time limit number cells and box size 
    * 
    * @param global_dims    Global number of cells
    * @param box            Simulation box size (global)
    * @return float         CFL time limit
    */
    static float courant( const unsigned m, const uint2 global_dims, const float2 box  ) {
        float2 dx = make_float2( box.x/global_dims.x, box.y/global_dims.y);
        return courant(m, dx);
    }

    /**
    * @brief CFL time limit from number of tiles, tile size and simulation box size
    * 
    * @param ntiles    Number of tiles
    * @param nx        Number of cells per tile
    * @param box       Simulation box size (global)
    * @return float    CFL time limit
    */
    static float courant( const unsigned m, const uint2 ntiles, const uint2 tile_dims, const float2 box ) {
        float2 dx = make_float2( box.x / ( tile_dims.x * ntiles.x ), box.y / ( tile_dims.y * ntiles.y ) );
        return courant(m, dx);
    }

    private:

    /// @brief number of iterations
    unsigned int iter = 0;

    /// @brief Iteration of the stored energy diagnostic data (-1 if none),
    ///        see advance( energy )
    long energy_iter = -1;

    /// @brief Field energy (local, per mode and component) at iteration
    ///        energy_iter
    std::vector< cyl_double3 > fld_ene_E, fld_ene_B;

    /**
     * @brief Stores the field energy of the current fields (energy
     *        diagnostic), before the particle advance
     *
     * @note The particle energy is computed in the particle push, time
     *       centered at the same time as the fields before the advance
     */
    void store_fld_energy() {
        fld_ene_E.resize( nmodes );
        fld_ene_B.resize( nmodes );
        for( int m = 0; m < nmodes; m++ ) emf.get_energy( fld_ene_E[m], fld_ene_B[m], m );
        energy_iter = iter;
    }

    public:

    /// @brief Number of cylindrical modes
    const int nmodes;
    /// @brief Global number of tiles
    const uint2 global_ntiles;
    /// @brief Tile grid dimensions
    const uint2 tile_dims;
    /// @brief Global simulation box size
    const float2 box;
    /// @brief Time step
    const float dt;

    /// @brief MPI parallel partition
    mpi::cart2d parallel;

    /// @brief EM fields
    q3d::emf emf;
    /// @brief Electric current density
    q3d::current current;

    /// @brief Vector of particle species
    std::vector< q3d::species * > species;

    /**
     * @brief Construct a new simulation object
     * 
     * @note Global periodic boundaries are set to true
     * 
     * @param nmodes            Number of cylindrical modes
     * @param global_ntiles     Global number of tiles
     * @param nx                Individual tile grid size
     * @param box               Global simulation box size
     * @param dt                Time step
     * @param partition         Parallel partition (number of parallel nodes in each direction)
     * @param periodic_z        Use periodic boundaries along z
     */
    simulation( int const nmodes, const uint2 global_ntiles, const uint2 tile_dims, const float2 box, const float dt, 
        const uint2 partition, int periodic_z = 0 ):
        nmodes(nmodes), 
        global_ntiles( global_ntiles ), tile_dims( tile_dims ), box( box ), dt( dt ), 
        parallel( partition, make_int2( periodic_z, 0 ) ),
        emf( nmodes, global_ntiles, tile_dims, box, dt, parallel ),
        current( nmodes, global_ntiles, tile_dims, box, dt, parallel ) {
    }

    /**
     * @brief Copy constructor
     * 
     */
    simulation( const simulation & ) = delete;
    
    /**
     * @brief Move constructor
     * 
     */
    simulation( simulation && ) = delete;

    /**
     * @brief Destroy the simulation object
     * 
     */
    ~simulation() {
    };

    /**
     * @brief Turns on the moving window algorithm
     * 
     */
    void set_moving_window() {
        emf.set_moving_window();
        current.set_moving_window();
        for ( auto sp : species )
            sp->set_moving_window();
    }

    /**
     * @brief Adds particle species to the simulation
     *
     * @param s     Particle species 
     */
    void add_species( class species & s ) {
        species.push_back( &s );
        s.initialize( nmodes, box, global_ntiles, tile_dims, dt, species.size(), parallel );
    }

    /**
     * @brief Gets a pointer to a specific species object
     * 
     * @param name                species name
     * @return species* (nullptr if not found)
     */
    class species * get_species( const std::string & name ) {
        auto it = std::find_if( species.begin(), species.end(),
            [&name]( const auto & s ) { return s->name == name; } );
        return ( it != species.end() ) ? *it : nullptr;
    }

    const class species * get_species( const std::string & name ) const {
        auto it = std::find_if( species.begin(), species.end(),
            [&name]( const auto & s ) { return s->name == name; } );
        return ( it != species.end() ) ? *it : nullptr;
    }

    /**
     * @brief Advance simulation 1 iteration
     *
     * @param energy    (optional) Compute the energy diagnostic for this
     *                  iteration: the field energy is computed before the
     *                  field advance, at the same time as the (time
     *                  centered) particle energy computed in the particle
     *                  push. Use energy_info() / get_energy() after the
     *                  advance. Defaults to false.
     */
    void advance( bool const energy = false ) {

        // Field energy (time n) for the energy diagnostic
        if ( energy ) store_fld_energy();

        // Zero global current
        current.zero();

        // Advance all species
        for ( auto sp : species ) {
            sp -> advance( emf, current );
        }

        // Update current edge values and guard cells
        current.advance();

        // Advance EM fields
        emf.advance( current );

        iter++;
    }

    /**
     * @brief Advance simulation 1 iteration using a moving window
     *
     * @param energy    (optional) Compute the energy diagnostic for this
     *                  iteration, see advance(). Defaults to false.
     */
    void advance_mov_window( bool const energy = false ) {

        // Field energy (time n) for the energy diagnostic
        if ( energy ) store_fld_energy();

        // Zero global current
        current.zero( );

        // Advance all species
        for ( auto sp : species ) {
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
    unsigned int get_iter() const { return iter; };

    /**
     * @brief Get current simulation time
     * 
     * @return double   Simulation time
     */
    double get_t() const { return iter * double(dt); };

    /**
     * @brief Checks if energy diagnostic data is available, i.e. if the last
     *        iteration was advanced with advance( true ) (or
     *        advance_mov_window( true ))
     *
     * @return true     Energy data is available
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
     *        species and field energy per mode and component), time
     *        centered at iteration get_energy_iter()
     *
     * @note Requires the last iteration to be advanced with advance( true )
     *       (or advance_mov_window( true )), calls util::fatal() otherwise
     * @note Collective operation, must be called by all MPI nodes
     *
     * @param part_ene      (out) Particle energy of each species
     * @param ene_E         (out) Electric field energy (per mode and component)
     * @param ene_B         (out) Magnetic field energy (per mode and component)
     */
    void get_energy( std::vector<double> & part_ene,
        std::vector< cyl_double3 > & ene_E, std::vector< cyl_double3 > & ene_B ) const {
        if ( ! has_energy() ) {
            util::fatal( "simulation::get_energy(): no energy data, the last iteration must be advanced with advance( true )" );
        }

        part_ene.resize( species.size() );
        for( size_t i = 0; i < species.size(); i++ ) part_ene[i] = species[i] -> get_energy();
        if ( part_ene.size() > 0 ) parallel.allreduce( part_ene.data(), part_ene.size(), mpi::sum );

        // MPI does not natively support MPI_SUM for cyl_double3
        std::vector<double> ene_fld( 6 * nmodes );
        for( int m = 0; m < nmodes; m++ ) {
            ene_fld[ 6*m + 0 ] = fld_ene_E[m].z; ene_fld[ 6*m + 1 ] = fld_ene_E[m].r; ene_fld[ 6*m + 2 ] = fld_ene_E[m].th;
            ene_fld[ 6*m + 3 ] = fld_ene_B[m].z; ene_fld[ 6*m + 4 ] = fld_ene_B[m].r; ene_fld[ 6*m + 5 ] = fld_ene_B[m].th;
        }
        parallel.allreduce( ene_fld.data(), ene_fld.size(), mpi::sum );

        ene_E.resize( nmodes );
        ene_B.resize( nmodes );
        for( int m = 0; m < nmodes; m++ ) {
            ene_E[m] = cyl_double3{ ene_fld[ 6*m + 0 ], ene_fld[ 6*m + 1 ], ene_fld[ 6*m + 2 ] };
            ene_B[m] = cyl_double3{ ene_fld[ 6*m + 3 ], ene_fld[ 6*m + 4 ], ene_fld[ 6*m + 5 ] };
        }
    }

    /**
     * @brief Print global energy diagnostic
     *
     * @note The energies are time centered at the time level of the fields
     *       before the last particle advance (n = iter - 1): the last
     *       iteration must be advanced with advance( true ) (or
     *       advance_mov_window( true ))
     * @note must be called by all MPI nodes
     */
    void energy_info() const {
        if ( ! has_energy() ) {
            if ( parallel.root() ) {
                std::cout << "(*warning*) energy_info(): no energy data at n = " << iter
                          << ", use advance( true ) in the previous iteration\n";
            }
            return;
        }

        std::vector<double> part_ene;
        std::vector< cyl_double3 > ene_E, ene_B;
        get_energy( part_ene, ene_E, ene_B );

        if ( parallel.root() ) {
            std::cout << "(*info*) Energy at n = " << energy_iter << ", t = " << energy_iter * double(dt)  << '\n';

            double total_part = 0;
            for( size_t i = 0; i < species.size(); i++ ) {
                std::cout << "(*info*) " << species[i] -> name << " = " << part_ene[i] << '\n';
                total_part += part_ene[i];
            }

            if ( species.size() > 1 )
                std::cout << "(*info*) Total particle energy = " << total_part << '\n';

            std::cout << "(*info*) EMF energy\n";

            double total_E = 0, total_B = 0;
            for( int m = 0; m < nmodes; m++ ) {
                double const eE = ene_E[m].z + ene_E[m].r + ene_E[m].th;
                double const eB = ene_B[m].z + ene_B[m].r + ene_B[m].th;
                std::cout << "(*info*) Mode " << m << '\n'
                          << "(*info*) Electric field("<< m << ") = " << eE << '\n'
                          << "(*info*) Magnetic field("<< m << ") = " << eB << '\n';
                total_E += eE;
                total_B += eB;
            }

            if ( nmodes > 1 ) {
                std::cout << "(*info*) Total (all modes)\n"
                          << "(*info*) Electric field " << total_E << '\n'
                          << "(*info*) Magnetic field " << total_B << '\n';
            }

            std::cout << "(*info*) total = " << total_part + total_E + total_B << '\n';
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
        for ( auto sp : species ) 
            nmove += sp -> get_nmove();
        
        if ( all ) {
            parallel.allreduce( &nmove, 1, mpi::sum );
        } else {
            parallel.reduce( &nmove, 1, mpi::sum );
        }

        return nmove;
    }
};

} // namespace q3d
