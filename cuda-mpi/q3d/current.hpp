#pragma once

#include <memory>
#include <string>
#include <utility>

#include "moving_window.hpp"
#include "filter.hpp"

#include "cyl_modes/tiled_cyl3.cuh"

namespace q3d {


class current {

    public:

    /**
     * @brief Boundary condition types
     * 
     * @note Values match emf::bc, and the current boundary conditions must
     *       match the field boundary conditions; current::bc::pec_absorbing
     *       must be used with emf::bc::pec.
     * 
     * - none:      open boundary, no processing
     * - axial:     axial boundary
     * - periodic:  periodic boundary (handled by the grid guard cell updates)
     * - pec, pmc:  conducting wall with reflecting particles. The current
     *              deposited beyond the wall is folded back into the domain
     *              (particle reflection), and the guard cells / wall node are
     *              set from the image currents of the wall type:
     *              pec - normal J even, tangential J odd, tangential J = 0 on the wall node
     *              pmc - normal J odd, tangential J even, tangential J doubled on the wall node
     * - pec_absorbing: conducting (pec) wall with absorbing particles, must be
     *              used with open species boundaries. Uses the pec image
     *              currents, but the current deposited beyond the wall is
     *              discarded (not folded back into the domain).
     */
    struct bc {
        enum type { none = 0, axial, periodic, pec, pmc, pec_absorbing };

        /**
         * @brief Return string name of boundary condition type
         *
         * @param t                 Boundary condition type
         * @return std::string      Name of boundary condition type
         */
        static std::string name( const type t ) {
            switch( t ) {
                case none:          return "none";
                case axial:         return "axial";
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

    /// @brief Number of cylindrical modes (including fundamental mode)
    const int nmodes;

    /// @brief Simulation box size
    const float2 box;

    /// @brief cell size
    const float2 dx;
    
    /// @brief time step
    float dt;

    /// @brief Moving window information
    moving_window mov_window;

    /// @brief Boundary conditions can no longer be changed, see lock_bc()
    bool bc_locked = false;

    /// @brief Boundary condition (global values)
    current::bc_type global_bc;

    /// @brief Boundary condition (local rank values)
    current::bc_type local_bc;

    /// @brief Iteration number
    int iter;

    /// @brief Digital filter
    filter::digital filter;

    /**
     * @brief Check if boundary condition is a conducting wall (pec, pmc or
     *        pec_absorbing)
     * 
     * @param t     Boundary condition tyoe
     * @return      True if t is a conducting wall, false otherwise
     */
    static bool is_conducting( current::bc::type t ) noexcept {
        return t == current::bc::pec || t == current::bc::pmc || t == current::bc::pec_absorbing;
    }

    /**
     * @brief Fold the current deposited beyond the walls / axis back into the
     *        domain and normalize for ring particles (all modes)
     * 
     * @note Use exactly once per time step, on the raw deposit: after
     *       add_from_gc() and before copy_to_gc()
     */
    void fold_and_normalize();

    /**
     * @brief Set the wall / axis image currents in the guard cells (all modes)
     * 
     * @note Idempotent. Use after copy_to_gc() on the normalized current, and
     *       after every filter pass.
     */
    void set_images();

    /**
     * @brief Validate boundary conditions against the parallel partition,
     *        moving window and tile size
     * 
     * @note Calls util::fatal() on invalid combinations
     * 
     * @param test_bc   Global boundary conditions to validate
     */
    void validate_bc( const current::bc_type & test_bc ) const {

        if ( (test_bc.y.lower == current::bc::periodic) || (test_bc.y.upper == current::bc::periodic) ) {
            util::fatal( "Periodic boundaries along radial direction are not allowed" );
        }

        if ( test_bc.y.lower != current::bc::axial) {
            util::fatal( "Lower radial boundary must be set to current::bc::axial" );
        }

        if ( test_bc.y.upper == current::bc::axial ||
             test_bc.x.lower == current::bc::axial || test_bc.x.upper == current::bc::axial ) {
            util::fatal( "current::bc::axial is only valid for the lower radial boundary" );
        }

        // Periodic boundaries must be set on both sides
        if ( (test_bc.x.lower == current::bc::periodic) || (test_bc.x.upper == current::bc::periodic) ) {
            if ( test_bc.x.lower != test_bc.x.upper ) {
                util::fatal( "Current boundary type mismatch along x."
                            " When choosing periodic boundaries both lower and upper types"
                            " must be set to current::bc::periodic." );
            }
        }

        // Boundary periodicity must match partition periodicity (both ways)
        const auto & part = J -> get_part();

        if ( part.periodic.x && test_bc.x.lower != current::bc::periodic ) {
            util::fatal( "Only periodic x boundaries are supported with periodic x parallel partitions.");
        }

        if ( ! part.periodic.x && test_bc.x.lower == current::bc::periodic ) {
            util::fatal( "Periodic x boundaries require a periodic x parallel partition.");
        }

        // The moving window requires open x boundaries
        if ( mov_window.active() &&
             ( test_bc.x.lower != current::bc::none || test_bc.x.upper != current::bc::none ) ) {
            util::fatal( "With a moving window both x boundaries must be current::bc::none." );
        }

        // Tile size / guard cells required by the boundary kernels (see current.cu)
        const auto tile_dims = J -> get_tile_dims();
        const auto gc        = J -> mode0().gc;

        if ( tile_dims.y < 3 || gc.y.lower < 1 ) {
            util::fatal( "The axial boundary requires tile_dims.y >= 3 and at least 1 lower r guard cell" );
        }

        if ( ( is_conducting( test_bc.x.lower ) || is_conducting( test_bc.x.upper ) ) &&
             ( tile_dims.x < 4 || gc.x.upper < 2 ) ) {
            util::fatal( "pec / pmc z boundaries require tile_dims.x >= 4 and at least 2 upper z guard cells" );
        }

        if ( is_conducting( test_bc.y.upper ) && ( tile_dims.y < 4 || gc.y.upper < 2 ) ) {
            util::fatal( "pec / pmc r boundaries require tile_dims.y >= 4 and at least 2 upper r guard cells" );
        }
    }

    public:

    /**
     * @brief Current density
     * 
     * @note Owned by this object
     */
    std::unique_ptr< cyl_modes::tiled_cyl3<float> > J;

    /**
     * @brief Construct a new Current object
     * 
     * @param nmodes        Number of cylindrical modes (>= 1)
     * @param global_ntiles Global number of tiles in z,r direction
     * @param tile_dims     Tile size (#cells)
     * @param box           Simulation box size (sim. units)
     * @param dt            Time step
     * @param parallel      Parallel partition
     * @param moving_window (optional) Use a moving window along z, defaults
     *                      to false. Requires non periodic z boundaries,
     *                      sets both z boundaries to current::bc::none
     */
    current( const unsigned nmodes, uint2 const global_ntiles, uint2 const tile_dims, float2 const box, double const dt,
        const mpi::cart2d & parallel, bool const moving_window = false ):
        nmodes( nmodes ),
        box(box),
        dx( make_float2( box.x / ( tile_dims.x * global_ntiles.x ), box.y / ( tile_dims.y * global_ntiles.y ) ) ),
        dt(dt),
        iter(0)
    {
        // Guard cells (1 below, 2 above)
        bounds_2d<unsigned int> gc;
        gc.x = {1,2};
        gc.y = {1,2};

        J = std::make_unique< cyl_modes::tiled_cyl3<float> >( nmodes, global_ntiles, tile_dims, gc, parallel );
        J -> set_name( "Current" );

        // Moving window along z
        if ( moving_window ) {
            if ( parallel.periodic.x ) util::fatal( "current: the moving window requires non periodic z boundaries" );
            mov_window.init( box.x, J -> get_global_dims().x );
        }

        // Zero initial current
        // This is only relevant for diagnostics, current is always zeroed before deposition
        J -> zero();

        // Set default boundary conditions
        current::bc_type default_bc = current::bc_type (current::bc::none);
        default_bc.y.lower = current::bc::axial;
        if ( parallel.periodic.x ) default_bc.x.lower = default_bc.x.upper = current::bc::periodic;
        set_bc( default_bc );

        // Filtering is disabled by default (filter is default constructed empty)
    };

    /**
     * @brief Get the number of modes (including mode 0)
     * 
     * @return auto 
     */
    int get_nmodes() const { return J -> get_nmodes(); };

    /**
     * @brief Get mode 0 cyl. grid (real)
     * 
     * @return auto& 
     */
    auto & mode0() {
        return J -> mode0();
    }

    const auto & mode0() const {
        return J -> mode0();
    }

    /**
     * @brief Get mode m > 0 cyl. grid (complex)
     * 
     * @param m 
     * @return auto& 
     */
    auto & mode( int m ) {
        return J -> mode( m );
    }

    const auto & mode( int m ) const {
        return std::as_const( *J ).mode( m );
    }

    /**
     * @brief Get the boundary conditions
     * 
     * @return current::bc_type 
     */
    current::bc_type get_bc( ) const noexcept { return global_bc; }

    /**
     * @brief Set the boundary conditions
     * 
     * @note Must match the field (emf) boundary conditions
     * 
     * @note Calls util::fatal() if called after simulation::init()
     *
     * @param new_bc    New boundary condition values
     */
    void set_bc( current::bc_type new_bc ) {

        if ( bc_locked ) {
            util::fatal( "current::set_bc() must be called before simulation::init()" );
        }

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
     * @brief Prevents any further changes to the boundary conditions, called
     *        by simulation::init()
     */
    void lock_bc() noexcept { bc_locked = true; }

    /**
     * @brief Advances electric current density 1 time step
     * 
     * The routine will:
     * 1. Update the guard cells
     * 2. Fold the current deposited beyond walls / axis (raw deposit) and
     *    normalize grid values for ring particles
     * 3. Update guard cells and set the wall / axis images
     * 4. Apply digital filtering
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
     * @brief Save current density to file
     * 
     * @param jc        Which current component to save (r, θ or z)
     * @param m         Mode
     */
    void save( const fcomp::cyl jc, unsigned m );

    /**
     * @brief Moving window information
     */
    moving_window const & get_moving_window() const noexcept { return mov_window; }

    /**
     * @brief Set the current filter to apply
     * 
     * @param new_filter 
     */
    void set_filter( filter::digital const & new_filter ) {
        filter = new_filter;
    }

    /**
     * @brief Get the current filter
     */
    const filter::digital & get_filter() const noexcept { return filter; }

    /**
     * @brief Implementation of a filter along z, see apply_filter()
     *
     * All give the same result (bit for bit), the other filter directions
     * always use `pass`:
     * - pass:      one kernel per pass, all guard cells and images are
     *              updated after every pass (reference, kept for testing)
     * - z_gc:      one kernel per pass, only the z guard cells (and the z
     *              wall images) are updated between passes
     * - z_fused:   all passes in a single kernel per mode, if possible (see
     *              filter_fused()), otherwise z_gc
     */
    enum class filter_impl { pass, z_gc, z_fused };

    /// @brief Implementation of a filter along z (default z_fused)
    filter_impl filter_mode = filter_impl::z_fused;

    /// @brief Maximum number of passes of the fused z filter
    static constexpr int filter_z_max_passes = 16;

    /**
     * @brief Returns true if apply_filter() uses the fused z filter kernel
     *
     * @note Requires filter_mode = z_fused, a filter along z with at most
     *       filter_z_max_passes passes, and fewer passes than the tile size
     *       along z, a single rank along z (the neighbouring tiles must all
     *       be local), and enough shared memory.
     */
    bool filter_fused() const;

    /**
     * @brief Apply digital filter to all modes
     * 
     * @note Every pass also processes the first upper guard column / row
     *       (upper wall nodes), and the wall / axis images are refreshed
     *       after every pass. Guard cells and images must be valid on entry
     *       (see advance()).
     *
     * @note For a filter along z only, see filter_mode and current.cu.
     */
    void apply_filter();

    private:

    /**
     * @brief Device scratch buffer (edge columns of all tiles) for the fused
     *        z filter, grown as needed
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

    /// @brief Shared memory needed by the fused z filter kernel for the mode m grid (bytes)
    std::size_t filter_z_shm( int m ) const;

    /// @brief All passes of the (z) filter in a single kernel per mode
    void apply_filter_z_fused();
};

} // namespace q3d
