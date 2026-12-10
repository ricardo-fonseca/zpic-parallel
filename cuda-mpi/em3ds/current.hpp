#pragma once

#include "grid/tiled3d_vec3.cuh"
#include "grid/fft3d.cuh"

#include "filter.cuh"

namespace em3ds {

class current {

    public:

    // Complex values to use
    using complex_t = util::complex64;

    enum class quantity { j = 0, fj };

    private:

    /// @brief Simulation box size
    const float3 box;

    /// @brief time step
    float dt;

    /// @brief Iteration number
    int iter;

    /**
     * @brief FFT plan
     *
     * @note `fJ` holds NVSHMEM symmetric memory and a reference to this
     *       plan's k-space partition, so it must be destroyed before the
     *       plan (see destructor)
     */
    grid::fft::r2c_plan3d * fft_forward = nullptr;

    public:

    /**
     * @brief Current density
     *
     * @note Owned by this object
     */
    grid::tiled3d_vec3<float> * J = nullptr;

    /**
     * @brief Current density k-space (filtered)
     *
     * @note Owned by this object. Symmetric (NVSHMEM) allocation created by
     *       `fft_forward`
     */
    grid::flat3d_xyz<complex_t> * fJ = nullptr;

    /**
     * @brief Filtering parameters
     *
     * @note Owned by this object, use set_filter() to replace it
     */
    std::unique_ptr<filter::digital> filter;

    /**
     * @brief Construct a new Current object
     *
     * @note The field solve is spectral, so only periodic boundaries are
     *       supported, and the parallel partition must be periodic along all
     *       directions.
     * @note The FFT requires the parallel partition to be split along z only
     *       (`parallel.dims = (1, 1, P)`), with each rank holding a whole
     *       number of tile layers that matches the cuFFTMp slab distribution;
     *       in practice `global_ntiles.z` must be divisible by P
     * @note Collective (creates a cuFFTMp plan and symmetric allocations)
     *
     * @param global_ntiles     Global number of tiles
     * @param tile_dims         Individual tile size
     * @param box               Global simulation box size
     * @param dt                Time step
     * @param parallel          Parallel partition
     */
    current( uint3 const global_ntiles, uint3 const tile_dims, float3 const box, float const dt, mpi::cart3d & parallel ):
        box(box),
        dt(dt)
    {
        if ( ! ( parallel.periodic.x && parallel.periodic.y && parallel.periodic.z ) ) {
            util::fatal( "em3ds::current: only periodic boundaries are supported, the parallel"
                         " partition must be periodic along x, y and z" );
        }

        // Guard cells (1 below, 2 above)
        bounds_3d<unsigned int> gc;
        gc.x = {1,2};
        gc.y = {1,2};
        gc.z = {1,2};

        J = new grid::tiled3d_vec3<float> ( global_ntiles, tile_dims, gc, parallel );
        J -> name = "Current density";

        fft_forward = new grid::fft::r2c_plan3d( *J );

        fJ = fft_forward -> new_kspace_grid3();

        // Zero initial current
        // This is only relevant for diagnostics, current is always zeroed before deposition
        J -> zero();

        // Set default filtering
        filter = std::make_unique<filter::lowpass>( make_float3( 0.5, 0.5, 0.5 ) );

        // Reset iteration number
        iter = 0;
    };

    current( const current& ) = delete;
    current& operator=( const current& ) = delete;

    /**
     * @brief Destroy the Current object
     *
     * @warning Collective: `fJ` is freed with nvshmem_free(), so all ranks
     *          must destroy their current objects together, and before
     *          grid::fft::cleanup() is called
     */
    ~current() {
        delete (J);

        // Order matters: fJ (symmetric memory, references the plan's
        // k-space partition) must be destroyed before the FFT plan
        delete (fJ);
        delete( fft_forward );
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
     * 1. Add up current deposited on guard cells (periodic)
     * 2. Get the Fourier transform of the current
     * 3. Apply spectral filtering
     *
     * @note Filtering is applied to `fJ` only, `J` remains unfiltered
     * @note Collective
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
     * @brief Get the iteration number
     */
    int get_iter() const { return iter; }

    /**
     * @brief Save electric current data to diagnostic file
     *
     * @note `J` is saved unfiltered, `fJ` is saved filtered, with ky and kz
     *       rotated so that the k axes are monotonic
     * @note Collective
     *
     * @param quant     Which quantity to save (j or fj)
     * @param jc        Current component to save
     */
    void save( const quantity quant, const fcomp::cart jc );
};

} // namespace em3ds
