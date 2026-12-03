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
endif()

foreach( backend IN LISTS ZPIC_BACKENDS )
    if ( NOT backend IN_LIST ZPIC_ALL_BACKENDS )
        message( FATAL_ERROR "Invalid backend '${backend}' in ZPIC_BACKENDS, "
            "expected one of: ${ZPIC_ALL_BACKENDS}" )
    endif()
endforeach()

if ( "cuda" IN_LIST ZPIC_BACKENDS )
    # CUDA C++20 requires CMake >= 3.25.2 (see ../cuda/common/common.cmake).
    # Checked here too, before enabling CUDA, to suggest the openmp only build
    if ( CMAKE_VERSION VERSION_LESS 3.25.2 )
        message( FATAL_ERROR "The cuda backend requires CMake 3.25.2 or later, found "
            "${CMAKE_VERSION} (${CMAKE_COMMAND}). Update CMake (e.g. `pip install --upgrade "
            "cmake`, or the Kitware APT repository on Ubuntu), then `make clean` and rebuild; "
            "or build the openmp backend only, e.g.\n"
            "    pip install . -Ccmake.define.ZPIC_BACKENDS=openmp" )
    endif()
    check_language( CUDA )
    if ( NOT CMAKE_CUDA_COMPILER )
        message( FATAL_ERROR "ZPIC_BACKENDS includes cuda but no CUDA compiler was "
            "found (set CMAKE_CUDA_COMPILER or put nvcc in the PATH)" )
    endif()
    enable_language( CUDA )
endif()

if ( NOT ZPIC_BACKENDS )
    message( FATAL_ERROR "No ZPIC backends to build" )
endif()
