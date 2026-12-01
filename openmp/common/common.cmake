# --------------------------------------------------------------------------- #
# common.cmake
#
# CMake counterpart of common.mk: sources, include paths and default build
# settings shared by the openmp codes. Include it from a CMake project with:
#
#   include( <path to openmp/common>/common.cmake )
#
# Defines:
#   ZPIC_OPENMP_COMMON_DIR            Directory holding this file
#   ZPIC_OPENMP_COMMON_SOURCES        Shared compiled sources (currently none)
#   ZPIC_OPENMP_COMMON_INCLUDE_DIRS   Include directories
#
#   zpic_openmp_target_defaults( <target> )
#       Applies the default settings to a target: C++20, OpenMP, position
#       independent code (so it can be linked into a shared library, e.g. a
#       Python module) and SIMD support.
#
# Options / cache variables:
#   ZPIC_SIMD     SIMD extensions: AUTO (default), AVX2, AVX512, NEON, SVE or
#                 NONE. AUTO selects NEON on ARM64 and AVX2 on x86_64.
#   ZPIC_NATIVE   Add -march=native (default OFF, the result may not run on
#                 other machines).
#
# Headers are included with their subdirectory prefix, e.g.
#   #include "grid/grid.hpp"
# --------------------------------------------------------------------------- #

include_guard( GLOBAL )

set( ZPIC_OPENMP_COMMON_DIR "${CMAKE_CURRENT_LIST_DIR}" )

# Shared compiled sources
set( ZPIC_OPENMP_COMMON_SOURCES "" )

set( ZPIC_OPENMP_COMMON_INCLUDE_DIRS "${ZPIC_OPENMP_COMMON_DIR}" )

set( ZPIC_SIMD "AUTO" CACHE STRING "SIMD extensions: AUTO, AVX2, AVX512, NEON, SVE or NONE" )
set_property( CACHE ZPIC_SIMD PROPERTY STRINGS AUTO AVX2 AVX512 NEON SVE NONE )

option( ZPIC_NATIVE "Compile with -march=native" OFF )

find_package( OpenMP REQUIRED COMPONENTS CXX )

function( zpic_openmp_target_defaults target )

    target_compile_features( ${target} PUBLIC cxx_std_20 )
    set_target_properties( ${target} PROPERTIES
        CXX_EXTENSIONS OFF
        POSITION_INDEPENDENT_CODE ON
    )

    target_link_libraries( ${target} PUBLIC OpenMP::OpenMP_CXX )

    # Quiet warnings expected from the code base
    target_compile_options( ${target} PRIVATE
        $<$<COMPILE_LANGUAGE:CXX>:-Wno-unknown-pragmas>
        $<$<AND:$<COMPILE_LANGUAGE:CXX>,$<CXX_COMPILER_ID:Clang,AppleClang>>:-Wno-vla-cxx-extension>
    )

    # Plain list of the compiler flags set here (for build information)
    set( _flags "" )

    if ( ZPIC_NATIVE )
        target_compile_options( ${target} PRIVATE -march=native )
        list( APPEND _flags -march=native )
    endif()

    # SIMD support
    set( _simd "${ZPIC_SIMD}" )
    if ( _simd STREQUAL "AUTO" )
        if ( CMAKE_SYSTEM_PROCESSOR MATCHES "^(arm64|aarch64|ARM64)$" )
            set( _simd "NEON" )
        elseif ( CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64|amd64)$" )
            set( _simd "AVX2" )
        else()
            set( _simd "NONE" )
        endif()
    endif()

    if ( _simd STREQUAL "AVX2" )
        target_compile_definitions( ${target} PUBLIC USE_AVX2 )
        target_compile_options( ${target} PUBLIC $<$<COMPILE_LANGUAGE:CXX>:-mavx2 -mfma> )
        list( APPEND _flags -mavx2 -mfma )
    elseif ( _simd STREQUAL "AVX512" )
        target_compile_definitions( ${target} PUBLIC USE_AVX512 )
        target_compile_options( ${target} PUBLIC $<$<COMPILE_LANGUAGE:CXX>:-mavx512f> )
        list( APPEND _flags -mavx512f )
    elseif ( _simd STREQUAL "NEON" )
        target_compile_definitions( ${target} PUBLIC USE_NEON )
    elseif ( _simd STREQUAL "SVE" )
        target_compile_definitions( ${target} PUBLIC USE_SVE )
        target_compile_options( ${target} PUBLIC $<$<COMPILE_LANGUAGE:CXX>:-msve-vector-bits=512> )
        list( APPEND _flags -msve-vector-bits=512 )
    elseif ( NOT _simd STREQUAL "NONE" )
        message( FATAL_ERROR "Invalid ZPIC_SIMD value: ${ZPIC_SIMD}" )
    endif()

    set_property( TARGET ${target} PROPERTY ZPIC_SIMD "${_simd}" )
    set_property( TARGET ${target} PROPERTY ZPIC_FLAGS "${_flags}" )

endfunction()
