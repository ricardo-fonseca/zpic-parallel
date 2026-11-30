cmake_minimum_required( VERSION 3.20 )

project( zpic_python LANGUAGES C CXX )

# --------------------------------------------------------------------------- #
# ZPIC Python wrapper (openmp version)
#
# Meant to be built through scikit-build-core, i.e. `pip install .`, see
# README.md. Each code is described by ../<code>/<code>.cmake, which creates
# the zpic::<code> static library target from the original sources (no
# copies or links are needed). Each code becomes the extension module
# zpic.<code>._core
# --------------------------------------------------------------------------- #

if ( NOT SKBUILD )
    message( WARNING
        "This CMakeLists.txt is intended to be built via scikit-build-core "
        "(i.e. `pip install .`). Direct cmake invocation may work but is not the "
        "supported path." )
endif()

# Codes to wrap. em2ds is skipped (with a warning) if FFTW is not found.
set( ZPIC_CODES "em2d;em2ds;q3d" CACHE STRING "ZPIC codes to wrap" )

# Location of the openmp codes (this file is in openmp/python)
set( ZPIC_OPENMP_DIR "${CMAKE_CURRENT_SOURCE_DIR}/.." CACHE PATH "Location of the ZPIC openmp codes" )

# --- Python + nanobind ---
find_package( Python 3.9 COMPONENTS Interpreter Development.Module REQUIRED )

execute_process(
    COMMAND "${Python_EXECUTABLE}" -m nanobind --cmake_dir
    OUTPUT_STRIP_TRAILING_WHITESPACE
    OUTPUT_VARIABLE nanobind_DIR )
find_package( nanobind CONFIG REQUIRED )

# --- One extension module per code ---
set( ZPIC_BUILT_CODES "" )

foreach( code IN LISTS ZPIC_CODES )

    if ( code STREQUAL "em2ds" )
        # em2ds requires FFTW (single precision)
        find_path( FFTW_INCLUDE_DIR fftw3.h
            HINTS ${FFTW_ROOT} $ENV{FFTW_ROOT} /opt/homebrew /usr/local PATH_SUFFIXES include )
        find_library( FFTW3F_LIBRARY NAMES fftw3f
            HINTS ${FFTW_ROOT} $ENV{FFTW_ROOT} /opt/homebrew /usr/local PATH_SUFFIXES lib )
        if ( NOT FFTW_INCLUDE_DIR OR NOT FFTW3F_LIBRARY )
            message( WARNING "FFTW (single precision) not found, skipping em2ds (set FFTW_ROOT)" )
            continue()
        endif()
    endif()

    include( "${ZPIC_OPENMP_DIR}/${code}/${code}.cmake" )

    # Raise C++ exceptions instead of aborting on fatal errors, so that errors
    # (e.g. invalid parameters) do not terminate the Python session
    target_compile_definitions( zpic_${code} PUBLIC ZPIC_FATAL_THROWS )

    # Build information
    string( TOUPPER "${CMAKE_BUILD_TYPE}" _bt )
    get_target_property( _flags zpic_${code} ZPIC_FLAGS )
    if ( NOT _flags )
        set( _flags "" )
    endif()
    string( REPLACE ";" " " _flags "${_flags}" )
    string( STRIP "${CMAKE_CXX_FLAGS} ${CMAKE_CXX_FLAGS_${_bt}} ${_flags}" ZPIC_COMPILE_OPTIONS )

    get_target_property( _defs zpic_${code} COMPILE_DEFINITIONS )
    if ( NOT _defs )
        set( _defs "" )
    endif()
    get_target_property( _idefs zpic_${code} INTERFACE_COMPILE_DEFINITIONS )
    if ( _idefs )
        list( APPEND _defs ${_idefs} )
        list( REMOVE_DUPLICATES _defs )
    endif()
    string( REPLACE ";" " " ZPIC_COMPILE_DEFS "${_defs}" )

    get_target_property( ZPIC_SIMD zpic_${code} ZPIC_SIMD )
    set( ZPIC_CODE             "${code}" )
    set( ZPIC_BUILD_TYPE       "${CMAKE_BUILD_TYPE}" )
    set( ZPIC_COMPILER_ID      "${CMAKE_CXX_COMPILER_ID}" )
    set( ZPIC_COMPILER_VERSION "${CMAKE_CXX_COMPILER_VERSION}" )
    set( ZPIC_CXX_STANDARD     "20" )

    configure_file(
        "${CMAKE_CURRENT_SOURCE_DIR}/src/common/build_info.h.in"
        "${CMAKE_CURRENT_BINARY_DIR}/${code}/build_info.h"
        @ONLY )

    # Extension module zpic.<code>._core
    nanobind_add_module(
        ${code}_core                # target name
        STABLE_ABI                  # stable ABI (Python >= 3.12), ignored otherwise
        NB_STATIC                   # link nanobind statically into the extension
        NB_DOMAIN zpic_${code}      # separate type registry: the codes share C++
                                    # types (e.g. coord::cart) bound differently
        src/${code}/bindings.cpp
    )
    set_target_properties( ${code}_core PROPERTIES
        OUTPUT_NAME _core
        LIBRARY_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/${code}" )
    target_link_libraries( ${code}_core PRIVATE zpic::${code} )
    target_include_directories( ${code}_core PRIVATE
        "${CMAKE_CURRENT_BINARY_DIR}/${code}"
        "${CMAKE_CURRENT_SOURCE_DIR}/src/common" )

    install( TARGETS ${code}_core LIBRARY DESTINATION zpic/${code} )

    list( APPEND ZPIC_BUILT_CODES ${code} )
endforeach()

message( STATUS "ZPIC Python wrapper, codes: ${ZPIC_BUILT_CODES}" )
