#pragma once

/**
 * @file zpic_startup.hpp
 * @brief Startup requirements of a simulation code, used by zpic::init()
 *
 * Codes that need more than MPI and the GPU (e.g. the spectral codes, that need
 * NVSHMEM for the FFTs) set these values in their main header, e.g. em3ds.hpp:
 *
 *      inline bool const startup_set = zpic::detail::set_startup( {
 *          .init            = []() { grid::fft::init(); },
 *          .finalize        = []() { grid::fft::cleanup(); },
 *          .fixed_partition = true
 *      } );
 *
 * This only has an effect in programs that use zpic.hpp, that may be included
 * before or after the main header of the code.
 */

namespace zpic {

namespace detail {

/// @brief Startup requirements of the simulation code
struct startup_info {
    /// @brief Called by zpic::init(), after initializing MPI and the GPU
    void (*init)() = nullptr;
    /// @brief Called when the program ends, before finalizing MPI
    void (*finalize)() = nullptr;
    /// @brief The parallel partition is set by the code, and cannot be chosen
    ///        by the user (option -p and zpic::partition())
    bool fixed_partition = false;
};

/// @brief Values for the current code (initialized at compile time, so they
///        can be set while initializing other global variables)
inline constinit startup_info startup;

/**
 * @brief Sets the startup requirements of the simulation code
 *
 * @param info      Startup requirements
 * @return          Always true, allows calling this function to initialize a
 *                  global variable
 */
inline bool set_startup( startup_info const & info ) {
    startup = info;
    return true;
}

} // namespace detail

} // namespace zpic
