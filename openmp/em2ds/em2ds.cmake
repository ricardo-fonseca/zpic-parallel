# --------------------------------------------------------------------------- #
# em2ds.cmake
#
# CMake description of the em2ds code (2D electromagnetic PIC, spectral solver), used e.g. by the Python
# wrapper. Include it from a CMake project with:
#
#   include( <path to openmp/em2ds>/em2ds.cmake )
#
# Creates the static library target zpic_openmp_em2ds (alias zpic::openmp::em2ds)
# with all the em2ds sources except main.cpp, together with the shared code
# (common/) and the serial ZDF library. Linking against it provides all the
# required include directories, compile definitions and libraries:
#
#   target_link_libraries( my_target PRIVATE zpic::openmp::em2ds )
#
# Also defines:
#   ZPIC_OPENMP_EM2DS_DIR             Directory holding this file
#   ZPIC_OPENMP_EM2DS_SOURCES         Code sources (without main.cpp)
#   ZPIC_OPENMP_EM2DS_MAIN            main.cpp (for building the standalone executable)
#
# Keep the source list in sync with SOURCE in the Makefile.
# --------------------------------------------------------------------------- #

include_guard( GLOBAL )

set( ZPIC_OPENMP_EM2DS_DIR "${CMAKE_CURRENT_LIST_DIR}" )

include( "${ZPIC_OPENMP_EM2DS_DIR}/../common/common.cmake" )
include( "${ZPIC_OPENMP_EM2DS_DIR}/../../zdf/zdf.cmake" )

set( ZPIC_OPENMP_EM2DS_SOURCES
    emf.cpp laser.cpp current.cpp charge.cpp
    udist.cpp density.cpp species.cpp
    part2d/particles.cpp
)
list( TRANSFORM ZPIC_OPENMP_EM2DS_SOURCES PREPEND "${ZPIC_OPENMP_EM2DS_DIR}/" )

set( ZPIC_OPENMP_EM2DS_MAIN "${ZPIC_OPENMP_EM2DS_DIR}/main.cpp" )

if ( NOT TARGET zpic_openmp_em2ds )
    add_library( zpic_openmp_em2ds STATIC
        ${ZPIC_OPENMP_EM2DS_SOURCES}
        ${ZPIC_OPENMP_COMMON_SOURCES}
        ${ZDF_SOURCES}
    )
    add_library( zpic::openmp::em2ds ALIAS zpic_openmp_em2ds )

    target_include_directories( zpic_openmp_em2ds PUBLIC
        "${ZPIC_OPENMP_EM2DS_DIR}"
        ${ZPIC_OPENMP_COMMON_INCLUDE_DIRS}
        ${ZDF_INCLUDE_DIRS}
    )

    zpic_openmp_target_defaults( zpic_openmp_em2ds )

    # FFTW (single precision)
    find_path( FFTW_INCLUDE_DIR fftw3.h
        HINTS ${FFTW_ROOT} $ENV{FFTW_ROOT} /opt/homebrew /usr/local PATH_SUFFIXES include )
    find_library( FFTW3F_LIBRARY NAMES fftw3f
        HINTS ${FFTW_ROOT} $ENV{FFTW_ROOT} /opt/homebrew /usr/local PATH_SUFFIXES lib )
    if ( NOT FFTW_INCLUDE_DIR OR NOT FFTW3F_LIBRARY )
        message( FATAL_ERROR "em2ds: FFTW (single precision) not found, set FFTW_ROOT" )
    endif()
    target_include_directories( zpic_openmp_em2ds PUBLIC "${FFTW_INCLUDE_DIR}" )

    # Optional multi-threaded FFTW transforms (see common/grid/fft2d.hpp)
    option( ZPIC_FFTW_THREADS "Use multi-threaded FFTW transforms" OFF )
    if ( ZPIC_FFTW_THREADS )
        find_library( FFTW3F_OMP_LIBRARY NAMES fftw3f_omp
            HINTS ${FFTW_ROOT} $ENV{FFTW_ROOT} /opt/homebrew /usr/local PATH_SUFFIXES lib )
        if ( NOT FFTW3F_OMP_LIBRARY )
            message( FATAL_ERROR "em2ds: ZPIC_FFTW_THREADS requires the fftw3f_omp library" )
        endif()
        target_compile_definitions( zpic_openmp_em2ds PUBLIC USE_FFTW_THREADS )
        target_link_libraries( zpic_openmp_em2ds PUBLIC "${FFTW3F_OMP_LIBRARY}" )
    endif()
    target_link_libraries( zpic_openmp_em2ds PUBLIC "${FFTW3F_LIBRARY}" )
endif()
