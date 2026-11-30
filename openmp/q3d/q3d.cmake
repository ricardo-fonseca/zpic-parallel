# --------------------------------------------------------------------------- #
# q3d.cmake
#
# CMake description of the q3d code (quasi-3D electromagnetic PIC, cylindrical modes), used e.g. by the Python
# wrapper. Include it from a CMake project with:
#
#   include( <path to openmp/q3d>/q3d.cmake )
#
# Creates the static library target zpic_q3d (alias zpic::q3d) with all the
# q3d sources except main.cpp, together with the shared code (common/)
# and the serial ZDF library. Linking against it provides all the required
# include directories, compile definitions and libraries:
#
#   target_link_libraries( my_target PRIVATE zpic::q3d )
#
# Also defines:
#   ZPIC_Q3D_DIR          Directory holding this file
#   ZPIC_Q3D_SOURCES      Code sources (without main.cpp)
#   ZPIC_Q3D_MAIN         main.cpp (for building the standalone executable)
#
# Keep the source list in sync with SOURCE in the Makefile.
# --------------------------------------------------------------------------- #

include_guard( GLOBAL )

set( ZPIC_Q3D_DIR "${CMAKE_CURRENT_LIST_DIR}" )

include( "${ZPIC_Q3D_DIR}/../common/common.cmake" )
include( "${ZPIC_Q3D_DIR}/../../zdf/zdf.cmake" )

set( ZPIC_Q3D_SOURCES
    emf.cpp laser.cpp current.cpp
    udist.cpp density.cpp species.cpp
    cyl_part/particles.cpp
)
list( TRANSFORM ZPIC_Q3D_SOURCES PREPEND "${ZPIC_Q3D_DIR}/" )

set( ZPIC_Q3D_MAIN "${ZPIC_Q3D_DIR}/main.cpp" )

if ( NOT TARGET zpic_q3d )
    add_library( zpic_q3d STATIC
        ${ZPIC_Q3D_SOURCES}
        ${ZPIC_COMMON_SOURCES}
        ${ZDF_SOURCES}
    )
    add_library( zpic::q3d ALIAS zpic_q3d )

    target_include_directories( zpic_q3d PUBLIC
        "${ZPIC_Q3D_DIR}"
        ${ZPIC_COMMON_INCLUDE_DIRS}
        ${ZDF_INCLUDE_DIRS}
    )

    zpic_target_defaults( zpic_q3d )
endif()
