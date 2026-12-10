#pragma once

#include "core/vec_types.cuh"
#include "core/bounds.hpp"

#include "grid/tiled3d_vec3.cuh"
#include "grid/flat3d_xyz.cuh"
#include "grid/fft3d.cuh"

#include "current.hpp"
#include "charge.hpp"
#include "util/complex.hpp"

#include <string>

namespace em3ds {

/**
 * @brief Electro-magnetic fields (spectral PSATD solver)
 *
 * The field state is kept in k-space (`fEt`, `fB`); the real space fields
 * `E` and `B` are recomputed from it on every advance. All fields are
 * initialized to zero; initial fields, if any, must be set directly in
 * k-space by the caller (see e.g. laser::pulse::add()).
 *
 * @note All real space field components are defined at the cell nodes (no
 *       staggering)
 */
class emf {

    public:

    using complex_t = util::complex64;

    enum class quantity { e = 0, b, fe, fet, fb };

    private:

    /// @brief cell size
    const float3 dx;

    /// @brief time step
    const double dt;

    /// @brief Iteration number
    int iter;

    /// @brief Device buffer for field energy calculations (6 values)
    double * d_energy = nullptr;

    public:

    /// @brief Electric field
    grid::tiled3d_vec3<float> * E = nullptr;
    /// @brief Magnetic field
    grid::tiled3d_vec3<float> * B = nullptr;
    /// @brief Simulation box size
    const float3 box;

    /**
     * @brief Fourier transform of Electric field (transverse + longitudinal)
     *
     * @note Only updated by advance( current, charge )
     */
    grid::flat3d_xyz<complex_t> * fE = nullptr;
    /// @brief Fourier transform of transverse Electric field (field state)
    grid::flat3d_xyz<complex_t> * fEt = nullptr;
    /// @brief Fourier transform of Magnetic field (field state)
    grid::flat3d_xyz<complex_t> * fB = nullptr;

    /**
     * @brief FFT plan
     *
     * @note `fE`, `fEt` and `fB` hold NVSHMEM symmetric memory and a reference
     *       to this plan's k-space partition, so they must be destroyed
     *       before the plan (see destructor)
     */
    grid::fft::c2r_plan3d * fft_backward = nullptr;

    /**
     * @brief Construct a new EMF object
     *
     * @note The FFT requires the parallel partition to be split along z only
     *       (`parallel.dims = (1, 1, P)`), with each rank holding a whole
     *       number of tile layers that matches the cuFFTMp slab distribution;
     *       in practice `global_ntiles.z` must be divisible by P. Only
     *       periodic partitions are supported.
     * @note Collective (creates a cuFFTMp plan and symmetric allocations)
     *
     * @param global_ntiles     Global number of tiles
     * @param tile_dims         Individual tile size
     * @param box               Global simulation box size
     * @param dt                Time step
     * @param parallel          Parallel partition
     */
    emf( uint3 const global_ntiles, uint3 const tile_dims, float3 const box, double const dt, mpi::cart3d & parallel );

    emf( const emf& ) = delete;
    emf& operator=( const emf& ) = delete;

    /**
     * @brief Destroy the EMF object
     *
     * @warning Collective: the k-space grids are freed with nvshmem_free(), so
     *          all ranks must destroy their emf objects together, and before
     *          grid::fft::cleanup() is called
     */
    ~emf() {
        delete (E);
        delete (B);

        // Order matters: the k-space grids (symmetric memory, referencing the
        // plan's k-space partition) must be destroyed before the FFT plan
        delete (fE);
        delete (fEt);
        delete (fB);

        delete( fft_backward );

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
     * @brief Get the cell size
     *
     * @return float3
     */
    float3 get_dx() const noexcept { return dx; }

    /**
     * @brief Get the time step
     *
     * @return double
     */
    double get_dt() const noexcept { return dt; }

    /**
     * @brief Advance EM field 1 iteration assuming no current or charge
     *
     * @note Only `fEt` and `fB` are advanced; `fE` is not updated, and `E`
     *       is set from `fEt`
     * @note Collective
     */
    void advance( );

    /**
     * @brief Advance EM field 1 iteration
     *
     * @note `current` and `charge` must already have been advanced (i.e.
     *       `fJ` and `frho` must be up to date)
     * @note Collective
     *
     * @param current   Electric current density
     * @param charge    Electric charge density
     */
    void advance( current & current, charge & charge );

    /**
     * @brief Save EM field component to file
     *
     * @note k-space data (`fE`, `fEt`, `fB`) is saved with ky and kz
     *       rotated so that the k axes are monotonic. `fE` is only updated
     *       by advance( current, charge )
     * @note Collective
     *
     * @param quant     Which field to save (E, B, fE, fEt or fB)
     * @param fc        Which field component to save (x, y or z)
     */
    void save( quantity const quant, const fcomp::cart fc ) const;

    /**
     * @brief Get EM field energy
     *
     * @note The energy is recalculated each time this routine is called
     * @warning Collective: values are summed over all parallel nodes
     *
     * @param ene_E     Electric field energy (per component)
     * @param ene_B     Magnetic field energy (per component)
     */
    void get_energy( double3 & ene_E, double3 & ene_B ) const;
};

} // namespace em3ds
