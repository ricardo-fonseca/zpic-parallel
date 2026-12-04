#pragma once

/**
 * @file nb_backend.hpp
 * @brief Backend specific helpers for the nanobind bindings (cuda version)
 *
 * @note Bindings include this file, not nb_common.hpp. It provides the
 *       backend vector types and memory routines required by nb_common.hpp,
 *       and the helpers that depend on where the grid data lives: here it
 *       is in device memory, so data is first gathered into a temporary
 *       device buffer and then copied into the host buffer owned by the
 *       NumPy array.
 *
 * @note All kernels run on the default stream, so the (blocking) copy to
 *       host also waits for the kernels that produced the data.
 */

#include "core/vec_types.cuh"
#include "util/memory.cuh"

#include "nb_common.hpp"

namespace zpic_nb {

/**
 * @brief Temporary device buffer (RAII)
 *
 * @tparam T    Data type
 */
template< class T >
class device_buffer {
    T * ptr = nullptr;
    std::size_t n = 0;

public:
    explicit device_buffer( std::size_t n ) :
        ptr( gpu::device::malloc<T>( n > 0 ? n : 1 ) ), n( n ) {}

    ~device_buffer() { gpu::device::free( ptr ); }

    device_buffer( const device_buffer & ) = delete;
    device_buffer & operator=( const device_buffer & ) = delete;

    T * get() const { return ptr; }
    std::size_t size() const { return n; }

    /// @brief Copy the buffer contents into a new host buffer
    std::unique_ptr<T[]> to_host() const {
        auto buf = new_buffer<T>( n );
        if ( n > 0 ) gpu::device::memcpy_tohost( buf.get(), ptr, n );
        return buf;
    }
};

/**
 * @brief Wrap a pinned host buffer allocated with gpu::host::malloc() (e.g.
 *        by grid::fft::kspace_to_host()) as a 2D complex array
 *
 * @note The array takes ownership of the buffer
 */
inline carray2d wrap_carray2d( util::complex<float> * p, std::size_t ny, std::size_t nx ) {
    const std::size_t shape[2] = { ny, nx };
    nb::capsule owner( p, []( void * q ) noexcept {
        try { gpu::host::free( static_cast< util::complex<float> * >( q ) ); } catch ( ... ) {}
    } );
    return carray2d( reinterpret_cast< std::complex<float> * >( p ), 2, shape, owner );
}

/**
 * @brief New 1D array of n values, written by `fill( T * d_data )`
 *
 * @note `d_data` is device memory (same interface as the openmp version,
 *       where it is host memory)
 */
template< class F >
array1d fill_array1d( std::size_t n, F && fill ) {
    device_buffer<float> d( n );
    if ( n > 0 ) fill( d.get() );
    return make_array1d( d.to_host(), n );
}

/**
 * @brief New 2D array of shape (ny, nx), written by `fill( T * d_data )`
 *
 * @note `d_data` is device memory (same interface as the openmp version,
 *       where it is host memory)
 */
template< class F >
array2d fill_array2d( std::size_t ny, std::size_t nx, F && fill ) {
    device_buffer<float> d( ny * nx );
    if ( ny * nx > 0 ) fill( d.get() );
    return make_array2d( d.to_host(), ny, nx );
}

/**
 * @brief New 2D complex array of shape (ny, nx), written by `fill( T * d_data )`
 */
template< class F >
carray2d fill_carray2d( std::size_t ny, std::size_t nx, F && fill ) {
    device_buffer< util::complex<float> > d( ny * nx );
    if ( ny * nx > 0 ) fill( d.get() );
    return make_carray2d( d.to_host(), ny, nx );
}

/**
 * @brief Gather a vector grid component (real) into a new (ny, nx) array
 *
 * @tparam G    Grid type (e.g. grid::tiled2d_vec3<float3>)
 * @tparam FC   Field component type
 */
template< class G, class FC >
array2d gather_component( const G * grid, FC fc ) {
    if ( grid == nullptr ) throw std::runtime_error( "grid is not allocated" );
    const auto dims = grid -> get_grid_dims();
    return fill_array2d( dims.y, dims.x, [&]( float * d ) { grid -> gather( fc, d ); } );
}

/**
 * @brief Gather a vector grid component (complex) into a new (ny, nx) array
 */
template< class G, class FC >
carray2d gather_component_c( const G * grid, FC fc ) {
    if ( grid == nullptr ) throw std::runtime_error( "grid is not allocated" );
    const auto dims = grid -> get_grid_dims();
    return fill_carray2d( dims.y, dims.x, [&]( util::complex<float> * d ) { grid -> gather( fc, d ); } );
}

/**
 * @brief Gather a scalar grid (real) into a new (ny, nx) array
 */
template< class G >
array2d gather_scalar( const G & grid ) {
    const auto dims = grid.get_grid_dims();
    return fill_array2d( dims.y, dims.x, [&]( float * d ) { grid.gather( d ); } );
}

/**
 * @brief Gather a scalar grid (complex) into a new (ny, nx) array
 */
template< class G >
carray2d gather_scalar_c( const G & grid ) {
    const auto dims = grid.get_grid_dims();
    return fill_carray2d( dims.y, dims.x, [&]( util::complex<float> * d ) { grid.gather( d ); } );
}

} // namespace zpic_nb
