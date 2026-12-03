# --------------------------------------------------------------------------- #
# zpic_module.cmake
#
# Helpers to build the extension module of one code for one backend.
#
#   zpic_check_code( <backend> <code> <out_var> )
#       Sets <out_var> to TRUE if <code> can be built for <backend>: the
#       CMake description ../<backend>/<code>/<code>.cmake and the bindings
#       src/<code>/bindings.cpp exist, and the external
#       dependencies are found (FFTW for openmp em2ds, cuFFT for cuda em2ds).
#       Otherwise issues a warning and sets <out_var> to FALSE. Requires the
#       backend's common.cmake to have been included (for the cuFFT check).
#
#   zpic_add_code_module( <backend> <code> )
#       Builds src/<code>/bindings.cpp (shared by all backends) into the extension
#       module zpic.<backend>.<code>._core, linked against the
#       zpic::<backend>::<code> library, and installs it together with the
#       code's Python layer (python/codes/<code>) in zpic/<backend>/<code>.
#
# The code library itself is created by including <code>.cmake, which must
# be done by the caller *at directory scope* before zpic_add_code_module():
# <code>.cmake and the files it includes (common.cmake, zdf.cmake) use
# include_guard( GLOBAL ) and set plain variables, so including them from
# inside a function would leave those variables undefined for the next code.
# --------------------------------------------------------------------------- #

include_guard( GLOBAL )

function( zpic_check_code backend code out_var )
    set( ${out_var} FALSE PARENT_SCOPE )

    if ( NOT EXISTS "${ZPIC_ROOT}/${backend}/${code}/${code}.cmake" )
        message( WARNING "${backend}/${code}: ${backend}/${code}/${code}.cmake not found, skipping" )
        return()
    endif()

    if ( NOT EXISTS "${ZPIC_PYTHON_DIR}/src/${code}/bindings.cpp" )
        message( WARNING "${backend}/${code}: bindings (src/${code}/bindings.cpp) not found, skipping" )
        return()
    endif()

    if ( backend STREQUAL "cuda" AND code STREQUAL "em2ds" )
        # em2ds requires cuFFT
        zpic_cuda_find_cufft( _cufft_found )
        if ( NOT _cufft_found )
            message( WARNING "cuda/em2ds: cuFFT not found, skipping (set CUDAToolkit_ROOT)" )
            return()
        endif()
    endif()

    if ( backend STREQUAL "openmp" AND code STREQUAL "em2ds" )
        # em2ds requires FFTW (single precision)
        find_path( FFTW_INCLUDE_DIR fftw3.h
            HINTS ${FFTW_ROOT} $ENV{FFTW_ROOT} /opt/homebrew /usr/local PATH_SUFFIXES include )
        find_library( FFTW3F_LIBRARY NAMES fftw3f
            HINTS ${FFTW_ROOT} $ENV{FFTW_ROOT} /opt/homebrew /usr/local PATH_SUFFIXES lib )
        if ( NOT FFTW_INCLUDE_DIR OR NOT FFTW3F_LIBRARY )
            message( WARNING "openmp/em2ds: FFTW (single precision) not found, skipping (set FFTW_ROOT)" )
            return()
        endif()
    endif()

    set( ${out_var} TRUE PARENT_SCOPE )
endfunction()

function( zpic_add_code_module backend code )

    set( lib  zpic_${backend}_${code} )
    set( mod  zpic_${backend}_${code}_core )
    set( bdir "${CMAKE_CURRENT_BINARY_DIR}/${backend}/${code}" )

    if ( NOT TARGET ${lib} )
        message( FATAL_ERROR "${backend}/${code}.cmake did not create the ${lib} target" )
    endif()

    # Raise C++ exceptions instead of aborting on fatal errors, so that errors
    # (e.g. invalid parameters) do not terminate the Python session
    target_compile_definitions( ${lib} PUBLIC ZPIC_FATAL_THROWS )

    # Build information
    string( TOUPPER "${CMAKE_BUILD_TYPE}" _bt )
    get_target_property( _flags ${lib} ZPIC_FLAGS )
    if ( NOT _flags )
        set( _flags "" )
    endif()
    string( REPLACE ";" " " _flags "${_flags}" )
    if ( backend STREQUAL "cuda" )
        set( _lang CUDA )
    else()
        set( _lang CXX )
    endif()
    string( STRIP "${CMAKE_${_lang}_FLAGS} ${CMAKE_${_lang}_FLAGS_${_bt}} ${_flags}" ZPIC_COMPILE_OPTIONS )

    get_target_property( _defs ${lib} COMPILE_DEFINITIONS )
    if ( NOT _defs )
        set( _defs "" )
    endif()
    get_target_property( _idefs ${lib} INTERFACE_COMPILE_DEFINITIONS )
    if ( _idefs )
        list( APPEND _defs ${_idefs} )
        list( REMOVE_DUPLICATES _defs )
    endif()
    string( REPLACE ";" " " ZPIC_COMPILE_DEFS "${_defs}" )

    # Backend specific target: SIMD extensions (openmp) or GPU architectures (cuda)
    if ( backend STREQUAL "cuda" )
        set( ZPIC_TARGET_NAME "GPU arch" )
        get_target_property( ZPIC_TARGET ${lib} CUDA_ARCHITECTURES )
        string( REPLACE ";" " " ZPIC_TARGET "${ZPIC_TARGET}" )
        set( ZPIC_COMPILER_ID      "${CMAKE_CUDA_COMPILER_ID}" )
        set( ZPIC_COMPILER_VERSION
            "${CMAKE_CUDA_COMPILER_VERSION} (host ${CMAKE_CUDA_HOST_COMPILER_ID} ${CMAKE_CXX_COMPILER_VERSION})" )
        if ( NOT CMAKE_CUDA_HOST_COMPILER_ID )
            set( ZPIC_COMPILER_VERSION
                "${CMAKE_CUDA_COMPILER_VERSION} (host ${CMAKE_CXX_COMPILER_ID} ${CMAKE_CXX_COMPILER_VERSION})" )
        endif()
    else()
        set( ZPIC_TARGET_NAME "SIMD" )
        get_target_property( ZPIC_TARGET ${lib} ZPIC_SIMD )
        if ( NOT ZPIC_TARGET )
            set( ZPIC_TARGET "NONE" )
        endif()
        set( ZPIC_COMPILER_ID      "${CMAKE_CXX_COMPILER_ID}" )
        set( ZPIC_COMPILER_VERSION "${CMAKE_CXX_COMPILER_VERSION}" )
    endif()
    set( ZPIC_CODE             "${code}" )
    set( ZPIC_BACKEND          "${backend}" )
    set( ZPIC_BUILD_TYPE       "${CMAKE_BUILD_TYPE}" )
    set( ZPIC_CXX_STANDARD     "20" )

    configure_file(
        "${ZPIC_PYTHON_DIR}/src/common/build_info.h.in"
        "${bdir}/build_info.h"
        @ONLY )

    # Bindings source, shared by all backends. The cuda codes' headers hold
    # CUDA kernels, so for cuda the bindings are compiled by nvcc, through a
    # generated .cu file that includes the shared source (a source file has a
    # single language in a CMake directory)
    set( src "${ZPIC_PYTHON_DIR}/src/${code}/bindings.cpp" )
    if ( backend STREQUAL "cuda" )
        file( CONFIGURE OUTPUT "${bdir}/bindings.cu"
            CONTENT "// Generated by zpic_module.cmake: ${code} bindings for the cuda backend\n#include \"@src@\"\n"
            @ONLY )
        set( src "${bdir}/bindings.cu" )
    endif()

    # Extension module zpic.<backend>.<code>._core
    nanobind_add_module(
        ${mod}
        STABLE_ABI                      # stable ABI (Python >= 3.12), ignored otherwise
        NB_STATIC                       # link nanobind statically into the extension
        NB_DOMAIN zpic_${backend}_${code}   # separate type registry: codes and backends
                                        # share C++ types (e.g. coord::cart) bound
                                        # differently, and objects must not be mixed
        "${src}"
    )
    set_target_properties( ${mod} PROPERTIES
        OUTPUT_NAME _core
        LIBRARY_OUTPUT_DIRECTORY "${bdir}" )
    target_link_libraries( ${mod} PRIVATE zpic::${backend}::${code} )
    if ( backend STREQUAL "cuda" )
        # The bindings are a CUDA source: same language settings as the code
        # (C++20, GPU architecture), and hidden symbols as nanobind sets for C++
        zpic_cuda_target_defaults( ${mod} )
        set_target_properties( ${mod} PROPERTIES CUDA_VISIBILITY_PRESET hidden )
    endif()
    target_include_directories( ${mod} PRIVATE
        "${bdir}"
        "${ZPIC_PYTHON_DIR}/src/common"
        "${ZPIC_PYTHON_DIR}/src/${backend}" )

    # Install the extension and the (backend independent) Python layer of the
    # code side by side, as the package zpic.<backend>.<code>
    install( TARGETS ${mod} LIBRARY DESTINATION zpic/${backend}/${code} )
    install( DIRECTORY "${ZPIC_PYTHON_DIR}/python/codes/${code}/"
        DESTINATION zpic/${backend}/${code}
        FILES_MATCHING PATTERN "*.py"
        PATTERN "__pycache__" EXCLUDE )

endfunction()

# --------------------------------------------------------------------------- #
#   zpic_add_cuda_runtime()
#       Builds src/cuda/runtime.cu into zpic.cuda._runtime: CUDA runtime
#       queries (number of devices, ...) used by the backend selection,
#       independent of the codes. The CUDA runtime is linked statically (the
#       CMake default), so it loads on machines without the CUDA toolkit and
#       reports no devices when there is no driver or GPU.
# --------------------------------------------------------------------------- #
function( zpic_add_cuda_runtime )
    set( mod  zpic_cuda_runtime )
    set( bdir "${CMAKE_CURRENT_BINARY_DIR}/cuda" )

    nanobind_add_module(
        ${mod}
        STABLE_ABI
        NB_STATIC
        NB_DOMAIN zpic_cuda_runtime
        "${ZPIC_PYTHON_DIR}/src/cuda/runtime.cu"
    )
    zpic_cuda_target_defaults( ${mod} )
    set_target_properties( ${mod} PROPERTIES
        CUDA_VISIBILITY_PRESET hidden
        OUTPUT_NAME _runtime
        LIBRARY_OUTPUT_DIRECTORY "${bdir}" )

    install( TARGETS ${mod} LIBRARY DESTINATION zpic/cuda )
endfunction()
