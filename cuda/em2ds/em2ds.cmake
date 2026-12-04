# --------------------------------------------------------------------------- #
# em2ds.cmake
#
# CMake description of the cuda (single GPU) em2ds code (2D electromagnetic PIC, spectral solver),
# used e.g. by the Python wrapper. Include it from a CMake project, at
# directory scope (see ../common/common.cmake), with:
#
#   include( <path to cuda/em2ds>/em2ds.cmake )
#
# Creates the static library target zpic_cuda_em2ds (alias zpic::cuda::em2ds)
# with all the em2ds sources except main.cu, together with the shared code
# (common/) and the serial ZDF library. Linking against it provides all the
# required include directories, compile definitions and libraries:
#
#   target_link_libraries( my_target PRIVATE zpic::cuda::em2ds )
#
# Also defines:
#   ZPIC_CUDA_EM2DS_DIR            Directory holding this file
#   ZPIC_CUDA_EM2DS_SOURCES        Code sources (without main.cu)
#   ZPIC_CUDA_EM2DS_MAIN           main.cu (for building the standalone executable)
#
# Keep the source list in sync with SOURCE in the Makefile.
# --------------------------------------------------------------------------- #

include_guard( GLOBAL )

set( ZPIC_CUDA_EM2DS_DIR "${CMAKE_CURRENT_LIST_DIR}" )

include( "${ZPIC_CUDA_EM2DS_DIR}/../common/common.cmake" )
include( "${ZPIC_CUDA_EM2DS_DIR}/../../zdf/zdf.cmake" )

set( ZPIC_CUDA_EM2DS_SOURCES
    emf.cu laser.cu current.cu charge.cu
    udist.cu density.cu species.cu
    part2d/particles.cu
)
list( TRANSFORM ZPIC_CUDA_EM2DS_SOURCES PREPEND "${ZPIC_CUDA_EM2DS_DIR}/" )

set( ZPIC_CUDA_EM2DS_MAIN "${ZPIC_CUDA_EM2DS_DIR}/main.cu" )

if ( NOT TARGET zpic_cuda_em2ds )
    add_library( zpic_cuda_em2ds STATIC
        ${ZPIC_CUDA_EM2DS_SOURCES}
        ${ZPIC_CUDA_COMMON_SOURCES}
        ${ZDF_SOURCES}
    )
    add_library( zpic::cuda::em2ds ALIAS zpic_cuda_em2ds )

    target_include_directories( zpic_cuda_em2ds PUBLIC
        "${ZPIC_CUDA_EM2DS_DIR}"
        ${ZPIC_CUDA_COMMON_INCLUDE_DIRS}
        ${ZDF_INCLUDE_DIRS}
    )

    zpic_cuda_target_defaults( zpic_cuda_em2ds )

    # cuFFT
    zpic_cuda_find_cufft( _cufft_found )
    if ( NOT _cufft_found )
        message( FATAL_ERROR "em2ds: cuFFT library not found (set CUDAToolkit_ROOT)" )
    endif()
    target_link_libraries( zpic_cuda_em2ds PUBLIC zpic::cuda::cufft )
endif()
