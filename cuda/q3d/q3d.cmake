# --------------------------------------------------------------------------- #
# q3d.cmake
#
# CMake description of the cuda (single GPU) q3d code (quasi-3D electromagnetic PIC, cylindrical modes),
# used e.g. by the Python wrapper. Include it from a CMake project, at
# directory scope (see ../common/common.cmake), with:
#
#   include( <path to cuda/q3d>/q3d.cmake )
#
# Creates the static library target zpic_cuda_q3d (alias zpic::cuda::q3d)
# with all the q3d sources except main.cu, together with the shared code
# (common/) and the serial ZDF library. Linking against it provides all the
# required include directories, compile definitions and libraries:
#
#   target_link_libraries( my_target PRIVATE zpic::cuda::q3d )
#
# Also defines:
#   ZPIC_CUDA_Q3D_DIR              Directory holding this file
#   ZPIC_CUDA_Q3D_SOURCES          Code sources (without main.cu)
#   ZPIC_CUDA_Q3D_MAIN             main.cu (for building the standalone executable)
#
# Keep the source list in sync with SOURCE in the Makefile.
# --------------------------------------------------------------------------- #

include_guard( GLOBAL )

set( ZPIC_CUDA_Q3D_DIR "${CMAKE_CURRENT_LIST_DIR}" )

include( "${ZPIC_CUDA_Q3D_DIR}/../common/common.cmake" )
include( "${ZPIC_CUDA_Q3D_DIR}/../../zdf/zdf.cmake" )

set( ZPIC_CUDA_Q3D_SOURCES
    current.cu emf.cu laser.cu
    udist.cu density.cu species.cu
    cyl_part/particles.cu
)
list( TRANSFORM ZPIC_CUDA_Q3D_SOURCES PREPEND "${ZPIC_CUDA_Q3D_DIR}/" )

set( ZPIC_CUDA_Q3D_MAIN "${ZPIC_CUDA_Q3D_DIR}/main.cu" )

if ( NOT TARGET zpic_cuda_q3d )
    add_library( zpic_cuda_q3d STATIC
        ${ZPIC_CUDA_Q3D_SOURCES}
        ${ZPIC_CUDA_COMMON_SOURCES}
        ${ZDF_SOURCES}
    )
    add_library( zpic::cuda::q3d ALIAS zpic_cuda_q3d )

    target_include_directories( zpic_cuda_q3d PUBLIC
        "${ZPIC_CUDA_Q3D_DIR}"
        ${ZPIC_CUDA_COMMON_INCLUDE_DIRS}
        ${ZDF_INCLUDE_DIRS}
    )

    zpic_cuda_target_defaults( zpic_cuda_q3d )
endif()
