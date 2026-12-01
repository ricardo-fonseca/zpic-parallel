# --------------------------------------------------------------------------- #
# backends.cmake
#
# Selects the backends to build (ZPIC_BACKENDS):
#
#   openmp    CPU version (../openmp), always available
#   cuda      single GPU version (../cuda), requires a CUDA compiler (nvcc)
#
# If ZPIC_BACKENDS is not set it defaults to "openmp", plus "cuda" when a
# CUDA compiler is found, so a machine without nvcc gets an openmp only
# build. Asking explicitly for cuda without a CUDA compiler is an error.
# --------------------------------------------------------------------------- #

include_guard( GLOBAL )

include( CheckLanguage )

set( ZPIC_ALL_BACKENDS openmp cuda )

if ( NOT DEFINED ZPIC_BACKENDS )
    set( _backends openmp )
    check_language( CUDA )
    if ( CMAKE_CUDA_COMPILER )
        list( APPEND _backends cuda )
    endif()
    set( ZPIC_BACKENDS "${_backends}" CACHE STRING "ZPIC backends to build (openmp, cuda)" )
    set( _zpic_backends_explicit OFF )
else()
    set( _zpic_backends_explicit ON )
endif()

foreach( backend IN LISTS ZPIC_BACKENDS )
    if ( NOT backend IN_LIST ZPIC_ALL_BACKENDS )
        message( FATAL_ERROR "Invalid backend '${backend}' in ZPIC_BACKENDS, "
            "expected one of: ${ZPIC_ALL_BACKENDS}" )
    endif()
endforeach()

if ( "cuda" IN_LIST ZPIC_BACKENDS )
    # TODO: the CMake description of the cuda codes (cuda/common/common.cmake
    # and cuda/<code>/<code>.cmake) is added in the next step. Until then the
    # cuda backend is skipped.
    if ( NOT EXISTS "${ZPIC_ROOT}/cuda/common/common.cmake" )
        if ( _zpic_backends_explicit )
            message( WARNING "The cuda backend is not supported yet, skipping it" )
        else()
            message( STATUS "CUDA compiler found, but the cuda backend is not supported yet" )
        endif()
        list( REMOVE_ITEM ZPIC_BACKENDS cuda )
    else()
        check_language( CUDA )
        if ( NOT CMAKE_CUDA_COMPILER )
            message( FATAL_ERROR "ZPIC_BACKENDS includes cuda but no CUDA compiler was "
                "found (set CMAKE_CUDA_COMPILER or put nvcc in the PATH)" )
        endif()
        enable_language( CUDA )
    endif()
endif()

if ( NOT ZPIC_BACKENDS )
    message( FATAL_ERROR "No ZPIC backends to build" )
endif()
