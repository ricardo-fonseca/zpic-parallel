#pragma once

#include "util/error.hpp"

#include "grid/tiled2d_vec3.cuh"
#include "grid/fft2d.cuh"

#include "filter.cuh"

namespace em2ds {


class current {

    public:

    // Complex values to use
    using complex_t = util::complex64;

    enum class quantity { j = 0, fj };
    struct bc {
        enum type { none = 0, periodic, reflecting };
    };
    using bc_type = bounds_2d<bc::type>;

    private:

    /// @brief Simulation box size
    const float2 box;
    
    /// @brief time step
    float dt;

    /// @brief Boundary condition
    current::bc_type bc;

    /// @brief Iteration number
    int iter;

    /// @brief FFT plan
    grid::fft::r2c_plan * fft_forward = nullptr;

    /**
     * @brief Process boundary conditions
     * 
     */
    void process_bc();

    /**
     * @brief Validate boundary conditions against the grid periodicity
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

        // Boundary periodicity must match grid periodicity (both ways)
        const auto periodic = J -> get_grid_periodic();

        if ( periodic.x && test_bc.x.lower != current::bc::periodic ) {
            util::fatal( "Only periodic x boundaries are supported with periodic x grids.");
        }

        if ( periodic.y && test_bc.y.lower != current::bc::periodic ) {
            util::fatal( "Only periodic y boundaries are supported with periodic y grids.");
        }

        if ( ! periodic.x && test_bc.x.lower == current::bc::periodic ) {
            util::fatal( "Periodic x boundaries require a periodic x grid.");
        }

        if ( ! periodic.y && test_bc.y.lower == current::bc::periodic ) {
            util::fatal( "Periodic y boundaries require a periodic y grid.");
        }

        // Issue warning for reflecting boundaries
        if ( test_bc.x.lower == current::bc::reflecting || test_bc.x.upper == current::bc::reflecting ||
             test_bc.y.lower == current::bc::reflecting || test_bc.y.upper == current::bc::reflecting ) {
            std::cout << "(*warning*) Reflecting current bc only fold guard cell current,"
                         " the spectral field solve remains periodic\n";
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
     * @brief Current density k-space (filtered)
     * 
     * @note Owned by this object, allocated by `fft_forward`
     */
    grid::flat2d_xyz<complex_t> * fJ = nullptr;

    /**
     * @brief Filtering parameters
     * 
     * @note Owned by this object, use set_filter() to replace it
     */
    std::unique_ptr<filter::digital> filter;

    /**
     * @brief Construct a new Current object
     * 
     * @param grid_ntiles       Number of tiles
     * @param tile_dims         Individual tile size
     * @param box               Simulation box size
     * @param dt                Time step
     * @param periodic          Periodic boundaries (x,y)
     */
    current( uint2 const grid_ntiles, uint2 const tile_dims, float2 const box, float const dt, int2 const periodic ):
        box(box), 
        dt(dt)
    {
        // Guard cells (1 below, 2 above)
        bounds_2d<unsigned int> gc;
        gc.x = {1,2};
        gc.y = {1,2};

        J = new grid::tiled2d_vec3<float> ( grid_ntiles, tile_dims, gc, periodic );
        J -> name = "Current density";

        fft_forward = new grid::fft::r2c_plan( *J );

        fJ = fft_forward -> new_kspace_grid3();

        // Zero initial current
        // This is only relevant for diagnostics, current is always zeroed before deposition
        J -> zero();

        // Default boundary conditions follow the grid periodicity:
        // periodic where the grid is periodic, none otherwise
        current::bc_type default_bc = current::bc_type (current::bc::periodic);
        if ( ! periodic.x ) default_bc.x.lower = default_bc.x.upper = current::bc::none;
        if ( ! periodic.y ) default_bc.y.lower = default_bc.y.upper = current::bc::none;
        set_bc( default_bc );

        // Set default filtering
        filter = std::make_unique<filter::lowpass>( make_float2( 0.5, 0.5 ) );

        // Reset iteration number
        iter = 0;
    };
    
    current( const current& ) = delete;
    current& operator=( const current& ) = delete;

    /**
     * @brief Destroy the Current object
     * 
     */
    ~current() {
        delete (J);

        delete (fJ);
        delete( fft_forward );
    }

    /**
     * @brief Get the type of boundary conditions
     * 
     * @return current::bc_type
     */
    current::bc_type get_bc( ) const noexcept { return bc; }

    /**
     * @brief Get the iteration number
     * 
     * @return int 
     */
    int get_iter() const noexcept { return iter; }

    /**
     * @brief Get the time step
     * 
     * @return double 
     */
    double get_dt() const noexcept { return dt; }

    /**
     * @brief Get the simulation box size
     * 
     * @return float2 
     */
    float2 get_box() const noexcept { return box; }

    /**
     * @brief Set the boundary conditions
     * 
     * @warning The field solve is spectral and therefore periodic. Reflecting
     *          boundaries only fold guard cell current back into the domain;
     *          the fields computed from `fJ` still see a periodic domain.
     * 
     * @param new_bc    New boundary condition values
     */
    void set_bc( current::bc_type new_bc ) {

        // Validate parameters
        validate_bc( new_bc );

        // Store new values
        bc = new_bc;
    }

    /**
     * @brief Replace the digital filter
     * 
     * @note Stores a copy (via clone()) and deletes the previous filter; the
     *       caller keeps ownership of `new_filter`
     * 
     * @param new_filter    New filter object
     */
    void set_filter( const filter::digital & new_filter ) {
        filter = new_filter.clone();
    }

    /**
     * @brief Advances electric current density 1 time step
     * 
     * The routine will:
     * 1. Add up current deposited on guard cells
     * 2. Apply physical boundary conditions
     * 3. Get the Fourier transform of the current
     * 4. Apply spectral filtering
     * 
     * @note Filtering is applied to `fJ` only, `J` remains unfiltered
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
     * @note `J` is saved unfiltered, `fJ` is saved filtered, with ky
     *       rotated so that the ky axis is monotonic
     * 
     * @param quant     Which quantity to save (j or fj)
     * @param jc        Current component to save
     */
    void save( const quantity quant, const fcomp::cart jc );
};

} // namespace em2ds
