#pragma once

#include "grid/tiled3d.cuh"
#include "grid/fft3d.cuh"

#include "filter.cuh"

namespace em3ds {

class charge {

    public:

    using complex_t = util::complex64;

    enum class quantity  { rho = 0, frho };

    private:

    /// @brief Simulation box size
    float3 box;

    /// @brief time step
    float dt;

    /// @brief Iteration number
    int iter;

    /**
     * @brief FFT plan
     *
     * @note `frho` holds NVSHMEM symmetric memory and a reference to this
     *       plan's k-space partition, so it must be destroyed before the
     *       plan (see destructor)
     */
    grid::fft::r2c_plan3d * fft_forward;

    public:

    /**
     * @brief Charge density
     *
     * @note Owned by this object
     */
    grid::tiled3d<float> * rho;

    /**
     * @brief Charge density k-space (filtered)
     *
     * @note Owned by this object. Symmetric (NVSHMEM) allocation created by
     *       `fft_forward`
     */
    grid::flat3d<complex_t> * frho;

    /**
     * @brief Neutralizing background
     *
     * @note Defaults to `nullptr` (no background). If set, ownership is
     *       transferred to this object, which will delete it. Must have the
     *       same tiling as `rho`
     */
    grid::tiled3d<float> * neutral;

    /**
     * @brief Filtering parameters
     *
     * @note Owned by this object, use set_filter() to replace it
     */
    std::unique_ptr<filter::digital> filter;

    /**
     * @brief Construct a new Charge object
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
    charge( uint3 const global_ntiles, uint3 const tile_dims, float3 const box, float const dt, mpi::cart3d & parallel ):
        box(box),
        dt(dt)
    {
        if ( ! ( parallel.periodic.x && parallel.periodic.y && parallel.periodic.z ) ) {
            util::fatal( "em3ds::charge: only periodic boundaries are supported, the parallel"
                         " partition must be periodic along x, y and z" );
        }

        // Guard cells (1 below, 2 above)
        bounds_3d<unsigned int> gc;
        gc.x = {1,2};
        gc.y = {1,2};
        gc.z = {1,2};

        rho = new grid::tiled3d<float> ( global_ntiles, tile_dims, gc, parallel );
        rho -> name = "Charge";

        fft_forward = new grid::fft::r2c_plan3d( *rho );
        frho = fft_forward -> new_kspace_grid();

        // Zero initial charge
        // This is only relevant for diagnostics, charge should always be zeroed before deposition
        rho -> zero();

        // Set default filtering
        filter = std::make_unique<filter::lowpass>( make_float3( 0.5, 0.5, 0.5 ) );

        // Reset iteration number
        iter = 0;

        // Default is not to have a neutralizing background
        neutral = nullptr;
    };

    charge( const charge& ) = delete;
    charge& operator=( const charge& ) = delete;

    /**
     * @brief Destroy the Charge object
     *
     * @warning Collective: `frho` is freed with nvshmem_free(), so all ranks
     *          must destroy their charge objects together, and before
     *          grid::fft::cleanup() is called
     */
    ~charge() {
        delete (rho);
        delete (neutral);

        // Order matters: frho (symmetric memory, references the plan's
        // k-space partition) must be destroyed before the FFT plan
        delete (frho);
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
     * @brief Advance charge
     *
     * @note This will i) add up charge deposited on guard cells (periodic),
     *       ii) add the neutralizing background, iii) Fourier transform and
     *       iv) filter.
     * @note Filtering is applied to `frho` only, `rho` remains unfiltered
     * @note Collective
     */
    void advance();

    /**
     * @brief Zero charge density values
     *
     */
    void zero() {
        rho -> zero();
    }

    /**
     * @brief Get the iteration number
     */
    int get_iter() const { return iter; }

    /**
     * @brief Save charge density to disk
     *
     * @note `rho` is saved unfiltered, `frho` is saved filtered, with ky and
     *       kz rotated so that the k axes are monotonic
     * @note Collective
     *
     * @param quant     Which quantity to save (rho or frho)
     */
    void save( const quantity quant );
};

} // namespace em3ds
