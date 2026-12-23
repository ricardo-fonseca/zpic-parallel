#pragma once

#include <memory>
#include <string>

#include "core/bounds.hpp"
#include "grid/tiled3d_vec3.cuh"
#include "parallel/partition.hpp"

#include "filter.hpp"
#include "moving_window.hpp"

namespace em3d {

/**
 * @brief Electric current density
 *
 * @details The current density components are stored at the same positions
 *          as the E field components (see em3d::emf):
 *
 *          Jx (i+1/2, j, k), Jy (i, j+1/2, k), Jz (i, j, k+1/2)
 *
 *          The current is deposited by the species (see em3d::dep in species.cu)
 *          on each tile, including guard cells. advance() adds up the
 *          current deposited on guard cells, applies the physical boundary
 *          conditions and filters the result.
 */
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

    using bc_type = bounds_3d<bc::type>;

    private:

    /// @brief Simulation box size
    const float3 box;

    /// @brief Time step
    const double dt;

    /// @brief Boundary condition (global values)
    current::bc_type global_bc;

    /// @brief Boundary condition (local rank values)
    current::bc_type local_bc;

    /// @brief Iteration number
    int iter = 0;

    /// @brief Moving window information
    moving_window mov_window;

    /// @brief Boundary conditions can no longer be changed, see lock_bc()
    bool bc_locked = false;

    /// @brief Digital filter (default none)
    filter::digital filter;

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
     * @brief Validate boundary conditions against the parallel partition
     *        and tile size
     *
     * @note Calls util::fatal() on invalid combinations
     *
     * @param test_bc   Boundary conditions to validate
     */
    void validate_bc( const current::bc_type & test_bc ) const {
        char const axis[] = { 'x', 'y', 'z' };
        bc::type const lower[] = { test_bc.x.lower, test_bc.y.lower, test_bc.z.lower };
        bc::type const upper[] = { test_bc.x.upper, test_bc.y.upper, test_bc.z.upper };
        const auto & part = J -> get_part();
        int const periodic[] = { part.periodic.x, part.periodic.y, part.periodic.z };
        unsigned int const tdims[]    = { J -> tile_dims.x, J -> tile_dims.y, J -> tile_dims.z };
        unsigned int const gc_upper[] = { J -> gc.x.upper, J -> gc.y.upper, J -> gc.z.upper };

        for( int i = 0; i < 3; i++ ) {
            // Periodic boundaries must be set on both sides
            if ( ( lower[i] == current::bc::periodic ) || ( upper[i] == current::bc::periodic ) ) {
                if ( lower[i] != upper[i] ) {
                    util::fatal( std::string( "Current boundary type mismatch along " ) + axis[i] + "."
                                " When choosing periodic boundaries both lower and upper types"
                                " must be set to current::bc::periodic." );
                }
            }

            // Boundary periodicity must match partition periodicity (both ways)
            if ( periodic[i] && lower[i] != current::bc::periodic ) {
                util::fatal( std::string( "Only periodic " ) + axis[i] +
                    " boundaries are supported with periodic " + axis[i] + " parallel partitions." );
            }
            if ( ! periodic[i] && lower[i] == current::bc::periodic ) {
                util::fatal( std::string( "Periodic " ) + axis[i] +
                    " boundaries require a periodic " + axis[i] + " parallel partition." );
            }

            // Wall boundaries touch cells -1..1 at the lower edge and n-2..n+1
            // at the upper edge; with tiles narrower than 4 cells the lower and
            // upper edge blocks of the bc kernels would overlap when
            // local_ntiles == 1
            if ( ( is_conducting( lower[i] ) || is_conducting( upper[i] ) ) && tdims[i] < 4 ) {
                util::fatal( std::string( "PEC / PMC " ) + axis[i] + " boundaries require tile_dims." + axis[i] + " >= 4." );
            }

            // The upper wall node is on the first upper guard cell, and the image
            // currents use the second one
            if ( is_conducting( upper[i] ) && gc_upper[i] < 2 ) {
                util::fatal( "PEC / PMC upper boundaries require at least 2 upper guard cells." );
            }
        }

        // The moving window requires open x boundaries
        if ( mov_window.active() &&
             ( test_bc.x.lower != current::bc::none || test_bc.x.upper != current::bc::none ) ) {
            util::fatal( "With a moving window both x boundaries must be current::bc::none." );
        }
    }

    public:

    /**
     * @brief Current density
     */
    std::unique_ptr< grid::tiled3d_vec3<float> > J;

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
    current( uint3 const global_ntiles, uint3 const tile_dims, float3 const box, double const dt,
        const mpi::cart3d & parallel, bool const moving_window = false ) :
        box(box),
        dt(dt)
    {
        // Guard cells (1 below, 2 above)
        bounds_3d<unsigned int> gc;
        gc.x = {1,2};
        gc.y = {1,2};
        gc.z = {1,2};

        J = std::make_unique< grid::tiled3d_vec3<float> >( global_ntiles, tile_dims, gc, parallel );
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
        if ( ! parallel.periodic.z ) default_bc.z.lower = default_bc.z.upper = current::bc::none;
        set_bc( default_bc );
    };

    current( const current& ) = delete;
    current& operator=( const current& ) = delete;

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
        if ( ! part.on_edge( coord::cart3d::x, edge::lower ) ) local_bc.x.lower = current::bc::none;
        if ( ! part.on_edge( coord::cart3d::x, edge::upper ) ) local_bc.x.upper = current::bc::none;
        if ( ! part.on_edge( coord::cart3d::y, edge::lower ) ) local_bc.y.lower = current::bc::none;
        if ( ! part.on_edge( coord::cart3d::y, edge::upper ) ) local_bc.y.upper = current::bc::none;
        if ( ! part.on_edge( coord::cart3d::z, edge::lower ) ) local_bc.z.lower = current::bc::none;
        if ( ! part.on_edge( coord::cart3d::z, edge::upper ) ) local_bc.z.upper = current::bc::none;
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
    moving_window const & get_moving_window() const noexcept { return mov_window; }

    /**
     * @brief Replace the digital filter
     *
     * @note Stores a copy of `new_filter`
     *
     * @param new_filter    New filter object
     */
    void set_filter( const filter::digital & new_filter ) {
        filter = new_filter;
    }

    /**
     * @brief Get the current digital filter
     *
     * @return const filter::digital&
     */
    const filter::digital & get_filter() const noexcept { return filter; }

    /**
     * @brief Testing only: apply a filter along x one pass at a time, with
     *        all guard cells and wall images updated after every pass
     *        (filter::digital::apply(), as for the other filter
     *        directions), instead of the fused kernel (default false)
     *
     * @note Both give the same result, bit for bit (see apply_filter()).
     *       Used as the reference by the unit tests.
     */
    bool filter_by_pass = false;

    /// @brief Maximum number of passes of the fused x filter
    static constexpr int filter_x_max_passes = 16;

    /**
     * @brief Returns true if apply_filter() uses the fused x filter kernel
     *
     * @note Requires a filter along x with at most filter_x_max_passes
     *       passes, and fewer passes than the tile size along x, a single
     *       rank along x (the neighbouring tiles must all be local), and
     *       enough shared memory.
     */
    bool filter_fused() const;

    /**
     * @brief Apply the digital filter
     *
     * @note Every pass also processes the first upper guard cells (upper
     *       wall nodes), and the wall images are refreshed after every pass.
     *       Guard cells and images must be valid on entry (see advance()).
     *
     * @note For a filter along x, see current.cu.
     */
    void apply_filter();

    /**
     * @brief Get the iteration number
     *
     * @return int
     */
    int get_iter() const noexcept { return iter; }

    /**
     * @brief Advances electric current density 1 time step
     *
     * The routine will:
     * 1. Add up current deposited on guard cells
     * 2. Apply physical boundary conditions
     * 3. Apply filtering
     *
     * @warning Collective operation, must be called by all parallel nodes.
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

} // namespace em3d
