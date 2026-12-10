#pragma once

/**
 * @file fft.cuh
 * @brief Common definitions for the cuFFTMp based FFT classes (fft2d.cuh,
 *        fft3d.cuh): complex type, error checking and NVSHMEM initialization
 */

#include <string>

#include <cufftmp/cufftMp.h>

#include <nvshmem.h>
#include <nvshmemx.h>

#include "../parallel/parallel.hpp"
#include "../util/complex.hpp"

namespace grid {

namespace fft {

using complex_t = util::complex64;

static_assert( sizeof( complex_t ) == sizeof( cufftComplex ),
    "complex_t must be layout compatible with cufftComplex" );

namespace detail {

/// @brief Communicator used to initialize NVSHMEM (must outlive NVSHMEM)
inline MPI_Comm nvshmem_comm = MPI_COMM_NULL;

/**
 * @brief Returns a string containing the name of an error code in the enum. 
 *
 * If the error code is not recognized, “unrecognized error code” is returned.
 * 
 * @param error             Error code to convert to string
 * @return const char*      pointer to a NULL-terminated string
 */
inline const char* getCufftErrStr(cufftResult error) {
  switch (error) {
    case CUFFT_SUCCESS:
      return "The cuFFT operation was successful.";
    case CUFFT_INVALID_PLAN:
      return "cuFFT was passed an invalid plan handle.";
    case CUFFT_ALLOC_FAILED:
      return "cuFFT failed to allocate GPU or CPU memory.";
    case CUFFT_INVALID_VALUE:
      return "User specified an invalid pointer or parameter.";
    case CUFFT_INTERNAL_ERROR:
      return "Driver or internal cuFFT library error.";
    case CUFFT_EXEC_FAILED:
      return "Failed to execute an FFT on the GPU.";
    case CUFFT_SETUP_FAILED:
      return "The cuFFT library failed to initialize.";
    case CUFFT_INVALID_SIZE:
      return "User specified an invalid transform size.";
    case CUFFT_INVALID_DEVICE:
      return "Execution of a plan was on different GPU than plan creation.";
    case CUFFT_NO_WORKSPACE:
      return "No workspace has been provided prior to plan execution.";
    case CUFFT_NOT_IMPLEMENTED:
      return "Function does not implement functionality for parameters given.";
    case CUFFT_NOT_SUPPORTED:
      return "Operation is not supported for parameters given.";
    default:
      return "Unknown error.";
  }
}

}

// The CUFFT_CHECK macro definition
#define CUFFT_CHECK(call)                                                    \
    do {                                                                     \
        cufftResult status = (call);                                         \
        if (status != CUFFT_SUCCESS) {                                       \
            util::fatal( std::string( #call ) + " failed with " + ::grid::fft::detail::getCufftErrStr( status ) ); \
        }                                                                    \
    } while (0)

/**
 * @brief Initialize NVSHMEM on `comm`. Call after cudaSetDevice() and before
 *        creating any symmetric grid or cuFFTMp plan.
 */
inline void init( MPI_Comm comm = MPI_COMM_WORLD ) {
    detail::nvshmem_comm = comm;
    nvshmemx_init_attr_t attr = NVSHMEMX_INIT_ATTR_INITIALIZER;
    attr.mpi_comm = static_cast<void *>( & detail::nvshmem_comm );

    nvshmemx_init_attr( NVSHMEMX_INIT_WITH_MPI_COMM, & attr );
}

/**
 * @brief Finalize NVSHMEM. All symmetric grids and plans must be destroyed.
 */
inline void cleanup( ) {
    nvshmem_finalize();
}

/**
 * @brief kspace grid layout
 *
 * @note cuFFTMp does not used a transposed layout (unlike FFTW)
 */
inline constexpr bool kspace_transposed = false;

} // namespace fft

} // namespace grid
