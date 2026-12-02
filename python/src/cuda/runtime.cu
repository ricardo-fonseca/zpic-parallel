/**
 * @file runtime.cu
 * @brief CUDA runtime queries (zpic.cuda._runtime)
 *
 * @note Used by the backend selection ('auto' picks cuda only if a GPU is
 *       visible) without importing any of the codes. Every function must
 *       work, and report no devices, on machines without a GPU or a CUDA
 *       driver: errors are returned, never raised, and the CUDA error state
 *       is cleared. The CUDA runtime is linked statically, so the module
 *       imports without the CUDA toolkit installed.
 */

#include <nanobind/nanobind.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/tuple.h>
#include <nanobind/stl/vector.h>

#include <cuda_runtime.h>

#include <string>
#include <tuple>
#include <vector>

namespace nb = nanobind;
using namespace nb::literals;

namespace {

/// @brief Number of visible devices, 0 on any error (no driver, no GPU, ...)
int device_count() {
    int n = 0;
    if ( cudaGetDeviceCount( &n ) != cudaSuccess ) {
        (void) cudaGetLastError();
        n = 0;
    }
    return n;
}

/// @brief Why no device is visible ("" if there are devices)
std::string status() {
    int n = 0;
    cudaError_t err = cudaGetDeviceCount( &n );
    (void) cudaGetLastError();
    if ( err != cudaSuccess ) return cudaGetErrorString( err );
    if ( n == 0 ) return "no CUDA devices";
    return "";
}

/// @brief (name, compute capability, global memory [bytes], multiprocessors) per device
std::vector< std::tuple< std::string, std::tuple<int,int>, std::size_t, int > > devices() {
    std::vector< std::tuple< std::string, std::tuple<int,int>, std::size_t, int > > list;
    const int n = device_count();
    for ( int i = 0; i < n; i++ ) {
        cudaDeviceProp prop;
        if ( cudaGetDeviceProperties( &prop, i ) != cudaSuccess ) {
            (void) cudaGetLastError();
            continue;
        }
        list.emplace_back( prop.name, std::make_tuple( prop.major, prop.minor ),
            prop.totalGlobalMem, prop.multiProcessorCount );
    }
    return list;
}

/// @brief CUDA version as (major, minor), from the CUDA encoding 1000 * major + 10 * minor
std::tuple<int,int> version( int v ) { return { v / 1000, ( v % 1000 ) / 10 }; }

}

NB_MODULE(_runtime, m) {
    m.doc() = "CUDA runtime queries for the zpic cuda backend (safe without a GPU or driver).";

    m.def( "device_count", &device_count,
        "Number of visible CUDA devices (0 if there is no GPU or CUDA driver)" );
    m.def( "status", &status,
        "Reason why no CUDA device is visible, or an empty string if there are devices" );
    m.def( "devices", &devices,
        "Visible devices, as a list of (name, (major, minor), memory [bytes], multiprocessors)" );
    m.def( "runtime_version", []() { return version( CUDART_VERSION ); },
        "Version of the CUDA runtime the backend was built with, (major, minor)" );
    m.def( "driver_version", []() {
            int v = 0;
            if ( cudaDriverGetVersion( &v ) != cudaSuccess ) { (void) cudaGetLastError(); v = 0; }
            return version( v );
        }, "Latest CUDA version supported by the installed driver, (major, minor); (0, 0) if no driver" );
}
