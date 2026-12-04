#pragma once

/**
 * @file nb_backend.hpp
 * @brief Backend specific helpers for the nanobind bindings (openmp version)
 *
 * @note Bindings include this file, not nb_common.hpp. It provides the
 *       backend vector types and memory routines required by nb_common.hpp,
 *       and the helpers that depend on where the grid data lives: here it
 *       is in host memory, so grids gather directly into the buffer owned
 *       by the NumPy array.
 */

#include "core/vec_types.hpp"
#include "util/memory.hpp"

#include "nb_common.hpp"

namespace zpic_nb {

/// @brief Wrap a buffer allocated with memory::malloc() as a 2D complex array
inline carray2d wrap_carray2d( util::complex<float> * p, std::size_t ny, std::size_t nx ) {
    const std::size_t shape[2] = { ny, nx };
    nb::capsule owner( p, []( void * q ) noexcept { memory::free( static_cast< util::complex<float> * >( q ) ); } );
    return carray2d( reinterpret_cast< std::complex<float> * >( p ), 2, shape, owner );
}

/**
 * @brief New 1D array of n values, written by `fill( float * data )`
 *
 * @note `data` is host memory (in the cuda version it is device memory, so
 *       bindings using these helpers are the same for both backends)
 */
template< class F >
array1d fill_array1d( std::size_t n, F && fill ) {
    auto buf = new_buffer( n );
    if ( n > 0 ) fill( buf.get() );
    return make_array1d( std::move( buf ), n );
}

/**
 * @brief New 2D array of shape (ny, nx), written by `fill( float * data )`
 */
template< class F >
array2d fill_array2d( std::size_t ny, std::size_t nx, F && fill ) {
    auto buf = new_buffer( ny * nx );
    if ( ny * nx > 0 ) fill( buf.get() );
    return make_array2d( std::move( buf ), ny, nx );
}

/**
 * @brief Gather a vector grid component (real) into a new (ny, nx) array
 * 
 * @tparam G    Grid type (e.g. grid::tiled2d_vec3<float>, grid::tiled_cyl3<float>)
 * @tparam FC   Field component type
 */
template< class G, class FC >
array2d gather_component( const G * grid, FC fc ) {
    if ( grid == nullptr ) throw std::runtime_error( "grid is not allocated" );
    const auto dims = grid -> get_grid_dims();
    auto buf = new_buffer( static_cast<std::size_t>( dims.x ) * dims.y );
    grid -> gather( fc, buf.get() );
    return make_array2d( std::move( buf ), dims.y, dims.x );
}

/**
 * @brief Gather a vector grid component (complex) into a new (ny, nx) array
 */
template< class G, class FC >
carray2d gather_component_c( const G * grid, FC fc ) {
    if ( grid == nullptr ) throw std::runtime_error( "grid is not allocated" );
    const auto dims = grid -> get_grid_dims();
    auto buf = new_buffer< util::complex<float> >( static_cast<std::size_t>( dims.x ) * dims.y );
    grid -> gather( fc, buf.get() );
    return make_carray2d( std::move( buf ), dims.y, dims.x );
}

/**
 * @brief Gather a scalar grid (real) into a new (ny, nx) array
 */
template< class G >
array2d gather_scalar( const G & grid ) {
    const auto dims = grid.get_grid_dims();
    auto buf = new_buffer( static_cast<std::size_t>( dims.x ) * dims.y );
    grid.gather( buf.get() );
    return make_array2d( std::move( buf ), dims.y, dims.x );
}

/**
 * @brief Gather a scalar grid (complex) into a new (ny, nx) array
 */
template< class G >
carray2d gather_scalar_c( const G & grid ) {
    const auto dims = grid.get_grid_dims();
    auto buf = new_buffer< util::complex<float> >( static_cast<std::size_t>( dims.x ) * dims.y );
    grid.gather( buf.get() );
    return make_carray2d( std::move( buf ), dims.y, dims.x );
}

} // namespace zpic_nb
