cmake_minimum_required( VERSION 3.20 )

project( zpic_python LANGUAGES C CXX )

# --------------------------------------------------------------------------- #
# ZPIC Python wrapper
#
# Meant to be built through scikit-build-core, i.e. `pip install .`, see
# README.md. Builds every code in ZPIC_CODES for every backend in
# ZPIC_BACKENDS (see cmake/backends.cmake). Each code is described by
# ../<backend>/<code>/<code>.cmake, which creates the zpic::<backend>::<code>
# static library target from the original sources (no copies or links are
# needed), and becomes the extension module zpic.<backend>.<code>._core
# --------------------------------------------------------------------------- #

if ( NOT SKBUILD )
    message( WARNING
        "This CMakeLists.txt is intended to be built via scikit-build-core "
        "(i.e. `pip install .`). Direct cmake invocation may work but is not the "
        "supported path." )
endif()

# The NVIDIA HPC SDK compiler (nvc++) is not supported for the wrapper:
# nanobind supports GCC, Clang and MSVC only, and nvc++ also rejects some of
# the non-ASCII identifiers used in the codes. Note that the nvhpc
# environment module sets CC=nvc and CXX=nvc++, which CMake picks up.
if ( CMAKE_CXX_COMPILER_ID STREQUAL "NVHPC" )
    message( FATAL_ERROR
        "The ZPIC Python wrapper cannot be compiled with nvc++ "
        "(${CMAKE_CXX_COMPILER}). Select GCC or Clang through the CC and CXX "
        "environment variables (the nvhpc module sets them to nvc / nvc++), e.g.\n"
        "    make clean && CC=gcc CXX=g++ pip install .\n"
        "The compiler is cached on the first configuration, so remove the "
        "build directory (make clean) before changing it." )
endif()

# Location of this wrapper and of the zpic-parallel repository
set( ZPIC_PYTHON_DIR "${CMAKE_CURRENT_SOURCE_DIR}" )
set( ZPIC_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/.." CACHE PATH "Location of the zpic-parallel repository" )

# Codes to wrap. Codes whose dependencies are missing (e.g. FFTW for the
# openmp em2ds) are skipped with a warning.
set( ZPIC_CODES "em2d;em2ds;q3d" CACHE STRING "ZPIC codes to wrap" )

# Keep the location of external libraries (e.g. FFTW outside the system
# library path) in the installed extensions
set( CMAKE_INSTALL_RPATH_USE_LINK_PATH ON )

list( APPEND CMAKE_MODULE_PATH "${CMAKE_CURRENT_SOURCE_DIR}/cmake" )
include( backends )
include( zpic_module )

# --- Python + nanobind ---
find_package( Python 3.9 COMPONENTS Interpreter Development.Module REQUIRED )

execute_process(
    COMMAND "${Python_EXECUTABLE}" -m nanobind --cmake_dir
    OUTPUT_STRIP_TRAILING_WHITESPACE
    OUTPUT_VARIABLE nanobind_DIR )
find_package( nanobind CONFIG REQUIRED )

# --- One extension module per backend and code ---
set( ZPIC_BUILT "" )

foreach( backend IN LISTS ZPIC_BACKENDS )
    # Shared settings and helpers of the backend (at directory scope, see
    # cmake/zpic_module.cmake)
    include( "${ZPIC_ROOT}/${backend}/common/common.cmake" )
    foreach( code IN LISTS ZPIC_CODES )
        zpic_check_code( ${backend} ${code} _ok )
        if ( _ok )
            # Must be included at directory scope, see cmake/zpic_module.cmake
            include( "${ZPIC_ROOT}/${backend}/${code}/${code}.cmake" )
            zpic_add_code_module( ${backend} ${code} )
            list( APPEND ZPIC_BUILT "${backend}.${code}" )
        endif()
    endforeach()
endforeach()

# CUDA runtime queries (zpic.cuda._runtime), used by the backend selection
if ( "cuda" IN_LIST ZPIC_BACKENDS )
    zpic_add_cuda_runtime()
endif()

message( STATUS "ZPIC Python wrapper, backends: ${ZPIC_BACKENDS}; modules: ${ZPIC_BUILT}" )
