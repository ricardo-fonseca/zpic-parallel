#pragma once

#include <memory>

#include "grid/tiled2d_vec3.cuh"

#include "filter.hpp"
#include "moving_window.hpp"

namespace em2d {


class current {

    public:

    /**
     * @brief Boundary condition types
     * 
     * @note Values match emf::bc, and the current boundary conditions must
     *       match the field boundary conditions; current::bc::pec_absorbing
     *       has no emf counterpart and is used with emf::bc::pec.
     * 
     * - none:      open boundary, no processing
     * - periodic:  periodic boundary (handled by the grid guard cell updates)
     * - pec, pmc:  conducting wall with reflecting particles. The current
     *              deposited beyond the wall is folded back into the domain
     *              (particle reflection), and the guard cells / wall node are
     *              set from the image currents of the wall type:
     *              pec - normal J even, tangential J odd, tangential J = 0 on the wall node
     *              pmc - normal J odd, tangential J even, tangential J doubled on the wall node
     * - pec_absorbing: conducting (pec) wall with absorbing particles (e.g. a
     *              conducting cathode). The current deposited beyond the wall
     *              is discarded (no fold), the guard cells / wall node are set
     *              as for pec. Must be used with open species boundaries.
     * 
     * There is no absorbing pmc wall: a pmc wall is a symmetry plane, so
     * particles leaving the domain are always matched by incoming images.
     */
    struct bc {
        enum type { none = 0, periodic, pec, pmc, pec_absorbing };

        /**
         * @brief Name of boundary condition type
         * 
         * @param t                 Boundary condition type
         * @return std::string      Name of boundary condition type
         */
        static std::string name( const type t ) {
            switch( t ) {
                case none:          return "none";
                case periodic:      return "periodic";
                case pec:           return "pec";
                case pmc:           return "pmc";
                case pec_absorbing: return "pec_absorbing";
            }
            return "-";
        }
    };
    using bc_type = bounds_2d<bc::type>;

    private:

    /// @brief Simulation box size
    const float2 box;
    
    /// @brief Time step
    const double dt;

    /// @brief Moving window information
    moving_window mov_window;

    /// @brief Boundary condition (global values)
    current::bc_type global_bc;

    /// @brief Boundary condition (local rank values)
    current::bc_type local_bc;

    /// @brief Iteration number
    int iter = 0;

    /**
     * @brief Digital filter
     * 
     * @note Owned by this object, use set_filter() to replace it
     */
    std::unique_ptr<filter::digital> filter;

    /**
     * @brief Check if boundary condition is a conducting wall
     * 
     * @param t     Boundary condition type
     * @return      True if t is PEC, PMC or PEC (absorbing), false otherwise
     */
    static bool is_conducting( current::bc::type t ) noexcept {
        return t == current::bc::pec || t == current::bc::pmc || t == current::bc::pec_absorbing;
    }


    /**
     * @brief Apply wall (pec / pmc) boundary conditions on local physical edges
     * 
     * @param fold  `true`: fold the current deposited in the guard cells beyond
     *              the wall back into the domain, apply the wall node image
     *              correction and set the guard cells from the image currents.
     *              Use exactly once per time step, after add_from_gc() /
     *              copy_to_gc().
     *              `false`: only set the guard cells from the image currents
     *              (idempotent). Use after a filter pass.
     */
    void process_bc( const bool fold );

    /**
     * @brief Validate boundary conditions against the parallel partition,
     *        moving window and tile size
     * 
     * @note Calls util::fatal() on invalid combinations
     * 
     * @param test_bc   Boundary conditions to validate
     */
    void validate_bc( const current::bc_type & test_bc ) const {

        // Periodic boundaries must be set on both sides
        if ( (test_bc.x.lower == current::bc::periodic) || (test_bc.x.upper == current::bc::periodic) ) {
            if ( test_bc.x.lower != test_bc.x.upper ) {
                util::fatal( "Current boundary type mismatch along x."
                            " When choosing periodic boundaries both lower and upper types"
                            " must be set to current::bc::periodic." );
            }
        }

        if ( (test_bc.y.lower == current::bc::periodic) || (test_bc.y.upper == current::bc::periodic) ) {
            if ( test_bc.y.lower != test_bc.y.upper ) {
                util::fatal( "Current boundary type mismatch along y."
                            " When choosing periodic boundaries both lower and upper types"
                            " must be set to current::bc::periodic." );
            }
        }

        // Boundary periodicity must match partition periodicity (both ways)
        const auto & part = J -> get_part();

        if ( part.periodic.x && test_bc.x.lower != current::bc::periodic ) {
            util::fatal( "Only periodic x boundaries are supported with periodic x parallel partitions.");
        }

        if ( part.periodic.y && test_bc.y.lower != current::bc::periodic ) {
            util::fatal( "Only periodic y boundaries are supported with periodic y parallel partitions.");
        }

        if ( ! part.periodic.x && test_bc.x.lower == current::bc::periodic ) {
            util::fatal( "Periodic x boundaries require a periodic x parallel partition.");
        }

        if ( ! part.periodic.y && test_bc.y.lower == current::bc::periodic ) {
            util::fatal( "Periodic y boundaries require a periodic y parallel partition.");
        }

        // The moving window requires open x boundaries
        if ( mov_window.active() &&
             ( test_bc.x.lower != current::bc::none || test_bc.x.upper != current::bc::none ) ) {
            util::fatal( "With a moving window both x boundaries must be current::bc::none." );
        }

        // Wall boundaries touch cells -1..1 at the lower edge and nx-2..nx+1
        // at the upper edge; with tiles narrower than 4 cells the lower and upper
        // edge blocks of the bc kernels would overlap when local_ntiles == 1
        if ( ( is_conducting( test_bc.x.lower ) || is_conducting( test_bc.x.upper ) ) && J -> tile_dims.x < 4 ) {
            util::fatal( "PEC / PMC x boundaries require tile_dims.x >= 4." );
        }

        if ( ( is_conducting( test_bc.y.lower ) || is_conducting( test_bc.y.upper ) ) && J -> tile_dims.y < 4 ) {
            util::fatal( "PEC / PMC y boundaries require tile_dims.y >= 4." );
        }

        // The upper wall node is on the first upper guard cell, and the image
        // currents use the second one
        if ( ( is_conducting( test_bc.x.upper ) && J -> gc.x.upper < 2 ) ||
             ( is_conducting( test_bc.y.upper ) && J -> gc.y.upper < 2 ) ) {
            util::fatal( "PEC / PMC upper boundaries require at least 2 upper guard cells." );
        }
    }

    public:

    /**
     * @brief Current density
     * 
     * @note Owned by this object
     */
    grid::tiled2d_vec3<float> * J = nullptr;

    /**
     * @brief Construct a new Current object
     * 
     * @param global_ntiles     Global number of tiles
     * @param tile_dims         Individual tile size
     * @param box               Global simulation box size
     * @param dt                Time step
     * @param parallel          Parallel partition 
     * @param moving_window     (optional) Use a moving window along x,
     *                          defaults to false. Requires non periodic x
     *                          boundaries (current::bc::none, the default)
     */
    current( uint2 const global_ntiles, uint2 const tile_dims, float2 const box, double const dt,
        mpi::cart2d & parallel, bool const moving_window = false ):
        box(box), 
        dt(dt)
    {
        // Guard cells (1 below, 2 above)
        bounds_2d<unsigned int> gc;
        gc.x = {1,2};
        gc.y = {1,2};

        J = new grid::tiled2d_vec3<float> ( global_ntiles, tile_dims, gc, parallel );
        J -> name = "Current density";

        // Zero initial current
        // This is only relevant for diagnostics, current is always zeroed before deposition
        J -> zero();

        // Moving window along x
        if ( moving_window ) {
            if ( parallel.periodic.x ) util::fatal( "current: the moving window requires non periodic x boundaries" );
            mov_window.init( box.x, J -> get_global_dims().x );
        }

        // Default boundary conditions follow the partition periodicity:
        // periodic where the partition is periodic, none otherwise
        current::bc_type default_bc = current::bc_type (current::bc::periodic);
        if ( ! parallel.periodic.x ) default_bc.x.lower = default_bc.x.upper = current::bc::none;
        if ( ! parallel.periodic.y ) default_bc.y.lower = default_bc.y.upper = current::bc::none;
        set_bc( default_bc );

        // Disable filtering by default
        filter = std::make_unique<filter::none>( );
        filter_passes.clear();
    };
    
    current( const current& ) = delete;
    current& operator=( const current& ) = delete;

    /**
     * @brief Destroy the Current object
     * 
     */
    ~current() {
        delete (J);
    }

    /**
     * @brief Get the type of global boundary conditions
     * 
     * @return current::bc_type
     */
    current::bc_type get_bc( ) const noexcept { return global_bc; }

    /**
     * @brief Set the boundary conditions
     * 
     * @note Must match the field (emf) boundary conditions
     * 
     * @param new_bc    New boundary condition values
     */
    void set_bc( current::bc_type new_bc ) {

        // Validate parameters
        validate_bc( new_bc );

        // Store new values
        local_bc = global_bc = new_bc;

        // Correct local rank values
        const auto & part = J -> get_part();
        if ( ! part.on_edge( coord::cart2d::x, edge::lower ) ) local_bc.x.lower = current::bc::none;
        if ( ! part.on_edge( coord::cart2d::x, edge::upper ) ) local_bc.x.upper = current::bc::none;
        if ( ! part.on_edge( coord::cart2d::y, edge::lower ) ) local_bc.y.lower = current::bc::none;
        if ( ! part.on_edge( coord::cart2d::y, edge::upper ) ) local_bc.y.upper = current::bc::none;
    }

    /**
     * @brief Get the moving window object
     *
     * @return moving_window const&
     */
    moving_window const & get_moving_window() const noexcept { return mov_window; }

    /**
     * @brief Replace the digital filter
     * 
     * @note Stores a copy (via clone()); the caller keeps ownership of
     *       `new_filter`
     * 
     * @param new_filter    New filter object
     */
    void set_filter( const filter::digital & new_filter ) {
        filter = new_filter.clone();
        filter_passes = filter -> get_passes();
    }

    /**
     * @brief Get the current digital filter
     * 
     * @return const filter::digital& 
     */
    const filter::digital & get_filter() const noexcept { return *filter; }

    /**
     * @brief Implementation of a filter along x, see apply_filter()
     *
     * All give the same result (bit for bit), the other filter directions
     * always use `pass`:
     * - pass:      one kernel per pass, all guard cells and wall images are
     *              updated after every pass (filter::digital::apply(),
     *              reference, kept for testing)
     * - x_gc:      one kernel per pass, only the x guard cells (and the x
     *              wall images) are updated between passes
     * - x_fused:   all passes in a single kernel, if possible (see
     *              filter_fused()), otherwise x_gc
     */
    enum class filter_impl { pass, x_gc, x_fused };

    /// @brief Implementation of a filter along x (default x_fused)
    filter_impl filter_mode = filter_impl::x_fused;

    /// @brief Maximum number of passes of the fused x filter
    static constexpr int filter_x_max_passes = 16;

    /**
     * @brief Returns true if apply_filter() uses the fused x filter kernel
     *
     * @note Requires filter_mode = x_fused, a filter along x with at most
     *       filter_x_max_passes passes, and fewer passes than the tile size
     *       along x, a single rank along x (the neighbouring tiles must all
     *       be local), and enough shared memory.
     */
    bool filter_fused() const;

    /**
     * @brief Apply the digital filter
     * 
     * @note Every pass also processes the first upper guard column / row
     *       (upper wall nodes), and the wall images are refreshed after
     *       every pass. Guard cells and images must be valid on entry (see
     *       advance()).
     *
     * @note For a filter along x only, see filter_mode and current.cu.
     */
    void apply_filter();

    /**
     * @brief Advances electric current density 1 time step
     * 
     * The routine will:
     * 1. Add up current deposited on guard cells
     * 2. Apply physical boundary conditions
     * 3. Apply filtering
     * 
     */
    void advance();

    /**
     * @brief Zero electric current values
     * 
     */
    void zero() {
        J -> zero();
    }

    /**
     * @brief Save electric current data to diagnostic file
     * 
     * @note With pmc walls the tangential current on the wall nodes is the
     *       image-corrected (doubled) value seen by the field solver
     * 
     * @param jc    Current component to save
     */
    void save( fcomp::cart const jc ) const;

    private:

    /// @brief Kernel passes of the filter (filter -> get_passes())
    std::vector< filter::digital::kernel3 > filter_passes;

    /**
     * @brief Device scratch buffer (edge columns of all tiles) for the fused
     *        x filter, grown as needed
     */
    struct scratch_buffer {
        char * ptr = nullptr;
        std::size_t size = 0;

        scratch_buffer() = default;
        scratch_buffer( const scratch_buffer & ) = delete;
        scratch_buffer & operator=( const scratch_buffer & ) = delete;
        ~scratch_buffer() { gpu::device::free( ptr ); }

        /// @brief Get a buffer of at least n bytes
        char * get( std::size_t const n ) {
            if ( n > size ) {
                gpu::device::free( ptr );
                ptr  = gpu::device::malloc<char>( n );
                size = n;
            }
            return ptr;
        }
    } filter_scratch;

    /// @brief Shared memory available per block (bytes, 0 - not queried yet)
    mutable std::size_t filter_shm_limit = 0;

    /// @brief Shared memory needed by the fused x filter kernel (bytes)
    std::size_t filter_x_shm() const;

    /// @brief All passes of the x filter in a single kernel
    void apply_filter_x_fused();
};

} // namespace em2d
