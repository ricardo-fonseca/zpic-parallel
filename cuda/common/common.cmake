# --------------------------------------------------------------------------- #
# common.cmake
#
# CMake counterpart of common.mk: sources, include paths and default build
# settings shared by the cuda (single GPU) codes. Include it from a CMake
# project with:
#
#   include( <path to cuda/common>/common.cmake )
#
# Enables the CUDA language (and C, for the ZDF library) if the project has
# not done so already. This must happen at directory scope, so include this
# file (and the <code>.cmake files that include it) at directory scope, not
# from inside a function.
#
# Defines:
#   ZPIC_CUDA_COMMON_DIR            Directory holding this file
#   ZPIC_CUDA_COMMON_SOURCES        Shared compiled sources (currently none)
#   ZPIC_CUDA_COMMON_INCLUDE_DIRS   Include directories
#
#   zpic_cuda_target_defaults( <target> )
#       Applies the default settings to a target: C++20 / CUDA C++20, GPU
#       architecture, position independent code (so it can be linked into a
#       shared library, e.g. a Python module).
#
#   zpic_cuda_find_cufft( <out_var> )
#       Looks for the cuFFT library and, if found, creates the imported
#       target zpic::cuda::cufft. Sets <out_var> to TRUE / FALSE.
#
# Options / cache variables:
#   ZPIC_CUDA_ARCH   GPU architectures, in CMAKE_CUDA_ARCHITECTURES syntax
#                    (e.g. 80, "80;90", native). Default 80 (A100), as the
#                    Makefiles (-arch=sm_80).
#
# Headers are included with their subdirectory prefix, e.g.
#   #include "grid/grid.cuh"
# --------------------------------------------------------------------------- #

include_guard( GLOBAL )

set( ZPIC_CUDA_COMMON_DIR "${CMAKE_CURRENT_LIST_DIR}" )

# Shared compiled sources
set( ZPIC_CUDA_COMMON_SOURCES "" )

set( ZPIC_CUDA_COMMON_INCLUDE_DIRS "${ZPIC_CUDA_COMMON_DIR}" )

set( ZPIC_CUDA_ARCH "80" CACHE STRING
    "GPU architectures (CMAKE_CUDA_ARCHITECTURES syntax, e.g. 80, \"80;90\", native)" )

# CMake passes the C++20 flag (CUDA_STANDARD 20) to nvcc from version 3.25.2;
# older versions fail at generation time with 'requires the language dialect
# "CUDA20"'
set( ZPIC_CUDA_CMAKE_MINIMUM "3.25.2" )
if ( CMAKE_VERSION VERSION_LESS ZPIC_CUDA_CMAKE_MINIMUM )
    message( FATAL_ERROR "The cuda codes require CMake ${ZPIC_CUDA_CMAKE_MINIMUM} or later "
        "(CUDA C++20), found ${CMAKE_VERSION} (${CMAKE_COMMAND})" )
endif()

# Languages: CUDA for the codes, C for the ZDF library
get_property( _zpic_languages GLOBAL PROPERTY ENABLED_LANGUAGES )
if ( NOT "CUDA" IN_LIST _zpic_languages )
    enable_language( CUDA )
endif()
if ( NOT "C" IN_LIST _zpic_languages )
    enable_language( C )
endif()
unset( _zpic_languages )

# The code is C++20, which nvcc supports from CUDA 12.0
if ( CMAKE_CUDA_COMPILER_ID STREQUAL "NVIDIA" AND CMAKE_CUDA_COMPILER_VERSION VERSION_LESS 12.0 )
    message( FATAL_ERROR "The cuda codes require CUDA 12.0 or later (C++20), found nvcc "
        "${CMAKE_CUDA_COMPILER_VERSION} (${CMAKE_CUDA_COMPILER})" )
endif()

function( zpic_cuda_target_defaults target )

    set_target_properties( ${target} PROPERTIES
        CXX_STANDARD 20
        CXX_STANDARD_REQUIRED ON
        CXX_EXTENSIONS OFF
        CUDA_STANDARD 20
        CUDA_STANDARD_REQUIRED ON
        CUDA_EXTENSIONS OFF
        CUDA_ARCHITECTURES "${ZPIC_CUDA_ARCH}"
        POSITION_INDEPENDENT_CODE ON
    )

    # Quiet warnings expected from the code base (host compiler)
    target_compile_options( ${target} PRIVATE
        $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-Wno-unknown-pragmas>
    )

    # Plain list of the compiler flags set here (for build information)
    set_property( TARGET ${target} PROPERTY ZPIC_FLAGS "" )
    set_property( TARGET ${target} PROPERTY ZPIC_CUDA_ARCH "${ZPIC_CUDA_ARCH}" )

endfunction()

function( zpic_cuda_find_cufft out_var )

    if ( TARGET zpic::cuda::cufft )
        set( ${out_var} TRUE PARENT_SCOPE )
        return()
    endif()

    find_package( CUDAToolkit QUIET )

    if ( TARGET CUDA::cufft )
        add_library( zpic::cuda::cufft INTERFACE IMPORTED GLOBAL )
        set_property( TARGET zpic::cuda::cufft PROPERTY INTERFACE_LINK_LIBRARIES CUDA::cufft )
        set( ${out_var} TRUE PARENT_SCOPE )
        return()
    endif()

    # Fallback for toolkits without the unversioned libraries, e.g. the
    # NVIDIA pip wheels (nvidia-cufft), which only ship libcufft.so.<N>, so
    # that FindCUDAToolkit does not create CUDA::cufft
    set( _hints ${CUDAToolkit_ROOT} $ENV{CUDAToolkit_ROOT} ${CUDAToolkit_LIBRARY_ROOT} )
    if ( CMAKE_CUDA_COMPILER )
        get_filename_component( _bin "${CMAKE_CUDA_COMPILER}" DIRECTORY )
        get_filename_component( _root "${_bin}" DIRECTORY )
        list( APPEND _hints "${_root}" )
    endif()

    find_library( ZPIC_CUFFT_LIBRARY
        NAMES cufft libcufft.so.13 libcufft.so.12 libcufft.so.11
        HINTS ${_hints} PATH_SUFFIXES lib64 lib lib/x64 )
    find_path( ZPIC_CUFFT_INCLUDE_DIR cufft.h
        HINTS ${_hints} ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES} PATH_SUFFIXES include )

    if ( ZPIC_CUFFT_LIBRARY AND ZPIC_CUFFT_INCLUDE_DIR )
        # This directory is usually one of the CUDA implicit link directories,
        # which CMake leaves out of the runtime search path, and it is not on
        # the system library path: add it explicitly
        get_filename_component( _libdir "${ZPIC_CUFFT_LIBRARY}" DIRECTORY )
        add_library( zpic::cuda::cufft SHARED IMPORTED GLOBAL )
        set_target_properties( zpic::cuda::cufft PROPERTIES
            IMPORTED_LOCATION "${ZPIC_CUFFT_LIBRARY}"
            INTERFACE_INCLUDE_DIRECTORIES "${ZPIC_CUFFT_INCLUDE_DIR}"
            INTERFACE_LINK_OPTIONS "LINKER:-rpath,${_libdir}" )
        set( ${out_var} TRUE PARENT_SCOPE )
    else()
        set( ${out_var} FALSE PARENT_SCOPE )
    endif()

endfunction()
