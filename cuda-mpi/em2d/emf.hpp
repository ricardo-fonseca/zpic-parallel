#pragma once

#include "core/vec_types.cuh"
#include "core/bounds.hpp"

#include "grid/tiled2d_vec3.cuh"
#include "moving_window.hpp"
#include "parallel/partition.hpp"
#include "current.hpp"

#include <cmath>
#include <ostream>
#include <sstream>
#include <string>

namespace em2d {

/**
 * @brief Electro-magnetic fields (FDTD based solver)
 * 
 */
class emf {
    public:

    enum class quantity {e = 0, b};
    /**
     * @brief Boundary condition types
     * 
     */
    struct bc { 
        enum type { none = 0, periodic, pec, pmc };

        /**
         * @brief Name of boundary condition type
         * 
         * @param t                 Boundary condition type
         * @return std::string      Name of boundary condition type
         */
        static std::string name( const type t ) {
            switch( t ) {
                case none:      return "none";
                case periodic:  return "periodic";
                case pec:       return "pec";
                case pmc:       return "pmc";
            }
            return "-";
        }
    };
    using bc_type = bounds_2d<bc::type>;

    /**
    * @brief CFL time limit from cell size
    * 
    * @param dx        Cell size
    * @return float    CFL time limit
    */
    static float courant( const float2 dx ) {
        return std::sqrt( 1.0f/( 1.0f/(dx.x*dx.x) + 1.0f/(dx.y*dx.y) ) );
    }

    private:

    /// @brief Boundary condition (global values)
    emf::bc_type global_bc;

    /// @brief Boundary condition (local rank values)
    emf::bc_type local_bc;

    /// @brief cell size
    const float2 dx;

    /// @brief time step
    const double dt;

    /// @brief Iteration number
    int iter = 0;

    /// @brief Device buffer for field energy calculations (6 values)
    double * d_energy = nullptr;

    /// @brief Moving window information
    moving_window mov_window;

    /// @brief Boundary conditions can no longer be changed, see lock_bc()
    bool bc_locked = false;

    /**
     * @brief Process boundary conditions
     *
     */
    void process_bc( );

    /// @brief Check if a boundary type is a conducting wall (pec or pmc)
    static bool is_conducting( emf::bc::type t ) noexcept {
        return t == emf::bc::pec || t == emf::bc::pmc;
    }

    /**
     * @brief Validate boundary conditions against the parallel partition,
     *        moving window and tile size
     * 
     * @note Calls util::fatal() on invalid combinations
     * 
     * @param test_bc   Boundary conditions to validate
     */
    void validate_bc( const emf::bc_type & test_bc ) const {

        // Periodic boundaries must be set on both sides
        if ( (test_bc.x.lower == emf::bc::periodic) || (test_bc.x.upper == emf::bc::periodic) ) {
            if ( test_bc.x.lower != test_bc.x.upper ) {
                util::fatal( "EMF boundary type mismatch along x."
                            " When choosing periodic boundaries both lower and upper types"
                            " must be set to emf::bc::periodic." );
            }
        }

        if ( (test_bc.y.lower == emf::bc::periodic) || (test_bc.y.upper == emf::bc::periodic) ) {
            if ( test_bc.y.lower != test_bc.y.upper ) {
                util::fatal( "EMF boundary type mismatch along y."
                            " When choosing periodic boundaries both lower and upper types"
                            " must be set to emf::bc::periodic." );
            }
        }

        // Boundary periodicity must match partition periodicity (both ways)
        const auto & part = E -> get_part();

        if ( part.periodic.x && test_bc.x.lower != emf::bc::periodic ) {
            util::fatal( "Only periodic x boundaries are supported with periodic x parallel partitions.");
        }

        if ( part.periodic.y && test_bc.y.lower != emf::bc::periodic ) {
            util::fatal( "Only periodic y boundaries are supported with periodic y parallel partitions.");
        }

        if ( ! part.periodic.x && test_bc.x.lower == emf::bc::periodic ) {
            util::fatal( "Periodic x boundaries require a periodic x parallel partition.");
        }

        if ( ! part.periodic.y && test_bc.y.lower == emf::bc::periodic ) {
            util::fatal( "Periodic y boundaries require a periodic y parallel partition.");
        }

        // The moving window requires open x boundaries
        if ( mov_window.active() &&
             ( test_bc.x.lower != emf::bc::none || test_bc.x.upper != emf::bc::none ) ) {
            util::fatal( "With a moving window both x boundaries must be emf::bc::none." );
        }

        // Wall boundaries touch cells -1..1 at the lower edge and nx-2..nx+1
        // at the upper edge; with tiles narrower than 3 cells the lower and
        // upper edge blocks of the bc kernels would overlap when local_ntiles == 1
        if ( ( is_conducting( test_bc.x.lower ) || is_conducting( test_bc.x.upper ) ) && E -> tile_dims.x < 3 ) {
            util::fatal( "PEC / PMC x boundaries require tile_dims.x >= 3." );
        }

        if ( ( is_conducting( test_bc.y.lower ) || is_conducting( test_bc.y.upper ) ) && E -> tile_dims.y < 3 ) {
            util::fatal( "PEC / PMC y boundaries require tile_dims.y >= 3." );
        }
    }

    /**
     * @brief Move simulation window if needed
     * 
     */
    void move_window( );

    /**
     * @brief True if the window moves at the end of the next time step and
     *        the shift is done in the Yee kernels (see yee_shift)
     */
    bool yee_shift_due() const {
        return yee_shift && mov_window.needs_move( ( iter + 1 ) * dt );
    }

    public:

    /// @brief Electric field
    grid::tiled2d_vec3<float> * E = nullptr;
    /// @brief Magnetic field
    grid::tiled2d_vec3<float> * B = nullptr;
    /// @brief Simulation box size
    const float2 box;

    /**
     * @brief Construct a new EMF object
     * 
     * @param global_ntiles     Global number of tiles
     * @param tile_dims         Individual tile size
     * @param box               Global simulation box size
     * @param dt                Time step
     * @param parallel          Parallel partition 
     * @param moving_window     (optional) Use a moving window along x,
     *                          defaults to false. Requires non periodic x
     *                          boundaries (emf::bc::none, the default), and
     *                          uses 3 upper x guard cells (see yee_shift)
     */
    emf( uint2 const global_ntiles, uint2 const tile_dims, float2 const box,
        double const dt, mpi::cart2d & parallel, bool const moving_window = false ) : 
        dx( make_float2( box.x / ( tile_dims.x * global_ntiles.x ), box.y / ( tile_dims.y * global_ntiles.y ) ) ),
        dt( dt ), box(box)
    {
        // Verify Courant condition
        auto cour = courant(dx);
        if ( dt >=  cour){
            std::ostringstream msg;
            msg << "Invalid timestep, courant condition violation."
                << " For the current resolution " << dx
                << " the maximum timestep is dt = " << cour;
            util::fatal( msg.str() );
        }

        // Guard cells (1 below, 2 above)
        // These are required for the Yee solver AND for field interpolation
        // The moving window shift in the Yee kernels requires 3 upper x
        // guard cells (see kernel::yee_store())
        bounds_2d<unsigned int> gc;
        gc.x = { 1, moving_window ? 3u : 2u };
        gc.y = {1,2};

        E = new grid::tiled2d_vec3<float> ( global_ntiles, tile_dims, gc, parallel );
        E -> name = "Electric field";

        B = new grid::tiled2d_vec3<float> ( global_ntiles, tile_dims, gc, parallel );
        B -> name = "Magnetic field";

        // Check shared memory buffer
        // E and B tiles (including guard cells) are loaded into shared memory for
        // field interpolation
        auto local_mem_size = gpu::block::shared_mem_size();
        if ( local_mem_size < 2 * E->tile_vol * sizeof( float3 ) ) {
            std::ostringstream msg;
            msg << "Tile size too large " << tile_dims << " (plus guard cells),"
                << " insufficient local memory (" << local_mem_size << " B) for EMF object.";
            util::fatal( msg.str() );
        }

        // Zero fields
        E -> zero();
        B -> zero();

        // Moving window along x
        if ( moving_window ) {
            if ( parallel.periodic.x ) util::fatal( "emf: the moving window requires non periodic x boundaries" );
            mov_window.init( dx.x );
        }

        // Default boundary conditions follow the partition periodicity:
        // periodic where the partition is periodic, none otherwise
        emf::bc_type default_bc = emf::bc_type (emf::bc::periodic);
        if ( ! parallel.periodic.x ) default_bc.x.lower = default_bc.x.upper = emf::bc::none;
        if ( ! parallel.periodic.y ) default_bc.y.lower = default_bc.y.upper = emf::bc::none;
        set_bc( default_bc );

        // Reserve device memory for energy diagnostic
        d_energy = gpu::device::malloc<double>( 6 );
    }
    
    emf( const emf& ) = delete;
    emf& operator=( const emf& ) = delete;

    /**
     * @brief Destroy the EMF object
     * 
     */
    ~emf() {
        delete (E);
        delete (B);
        gpu::device::free( d_energy );
    }

    /**
     * @brief Stream extraction
     * 
     * @param os 
     * @param obj 
     * @return std::ostream& 
     */
    friend std::ostream& operator<<(std::ostream& os, const emf & obj) {
        return os << "EMF object";
    }

    /**
     * @brief Get the iteration number
     * 
     * @return int
     */
    int get_iter() const noexcept { return iter; }

    /**
     * @brief Get the type of global boundary conditions
     * 
     * @return emf::bc_type 
     */
    emf::bc_type get_bc( ) const noexcept { return global_bc; }

    /**
     * @brief Set the boundary conditions
     * 
     * @note Calls util::fatal() if called after simulation::init()
     *
     * @param new_bc    New boundary condition values
     */
    void set_bc( emf::bc_type new_bc ) {

        if ( bc_locked ) {
            util::fatal( "emf::set_bc() must be called before simulation::init()" );
        }

        // Validate parameters
        validate_bc( new_bc );

        // Store new values
        local_bc = global_bc = new_bc;

        // Correct local rank values
        const auto & part = E -> get_part();
        if ( ! part.on_edge( coord::cart2d::x, edge::lower ) ) local_bc.x.lower = emf::bc::none;
        if ( ! part.on_edge( coord::cart2d::x, edge::upper ) ) local_bc.x.upper = emf::bc::none;
        if ( ! part.on_edge( coord::cart2d::y, edge::lower ) ) local_bc.y.lower = emf::bc::none;
        if ( ! part.on_edge( coord::cart2d::y, edge::upper ) ) local_bc.y.upper = emf::bc::none;
    }

    /**
     * @brief Prevents any further changes to the boundary conditions, called
     *        by simulation::init()
     */
    void lock_bc() noexcept { bc_locked = true; }

    /**
     * @brief Get the moving window object
     *
     * @return moving_window const&
     */
    /**
     * @brief Do the moving window shift in the Yee kernels (default)
     *
     * Each tile writes its new values shifted left by one cell when the
     * window moves (see kernel::yee_store()), instead of a separate
     * grid::tiled2d::x_shift_left() and x guard cell update (false). The
     * result is the same, bit for bit. Both use the 3 upper x guard cells of
     * a moving window simulation.
     */
    bool yee_shift = true;

    moving_window const & get_moving_window() const noexcept { return mov_window; }

    /**
     * @brief Updates all guard cells after the field values have been
     *        modified directly (e.g. laser injection)
     *
     * @details Copies the guard cell values between tiles / nodes (including
     *          periodic boundaries) and applies the boundary conditions, so
     *          that the guard cells outside conducting walls hold the image
     *          values. Only the values inside the tiles need to be set before
     *          calling this function, with one exception: the field components
     *          located exactly on an upper PMC wall (tangential E and normal
     *          B) are in the first upper guard cell and are not image values
     *          (they are evolved by the Yee solver), so they must also be set
     *          by the caller.
     *
     * @note Guard cells on open (none) boundaries are not modified
     *
     * @warning Collective operation, must be called by all parallel nodes.
     */
    void update_gc( );

    /**
     * @brief Advance EM field 1 iteration assuming no current
     * 
     */
    void advance( );
    
    /**
     * @brief Advance EM field 1 iteration
     * 
     * @note `current` must already have been advanced (i.e. boundary conditions and filtering)
     * 
     * @param current   Current density
     */    
    void advance( current & current );

    /**
     * @brief Save EM field component to file
     * 
     * @param quant     Which field to save (E, or B)
     * @param fc        Which field component to save (x, y or z)
     */
    void save( const emf::quantity quant, const fcomp::cart fc ) const;
    
    /**
     * @brief Get local EM field energy
     * 
     * @note The energy is recalculated each time this routine is called
     * 
     * @param ene_E     Electric field energy (per component)
     * @param ene_B     Magnetic field energy (per component)
     */
    void get_energy( double3 & ene_E, double3 & ene_B ) const;
};

} // namespace em2d
