# --------------------------------------------------------------------------- #
# zdf.cmake
#
# CMake counterpart of zdf.mk: sources and include paths for the ZDF library
# (C/C++ interface). Include it from a CMake project with:
#
#   include( <path to zdf>/zdf.cmake )
#
# Defines:
#   ZDF_DIR              Directory holding this file
#   ZDF_SOURCES          Serial I/O sources, no MPI dependency (all codes)
#   ZDF_PAR_SOURCES      Parallel MPI I/O sources, require mpi.h (MPI codes only)
#   ZDF_INCLUDE_DIRS     Include directories
#
# Headers are included without a prefix, e.g. #include "zdf.hpp"
# --------------------------------------------------------------------------- #

include_guard( GLOBAL )

set( ZDF_DIR "${CMAKE_CURRENT_LIST_DIR}" )

set( ZDF_SOURCES     "${ZDF_DIR}/zdf.c" )
set( ZDF_PAR_SOURCES "${ZDF_DIR}/zdf-parallel.c" )

set( ZDF_INCLUDE_DIRS "${ZDF_DIR}" )
