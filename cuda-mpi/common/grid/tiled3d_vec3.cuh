#pragma once

/**
 * @file tiled3d_vec3.cuh
 * @brief Tiled 3D grid of vec3 values (e.g. E, B or J fields)
 *
 * @details 3D version of grid::tiled2d_vec3: a grid::tiled3d< vec3<S> > with
 *          routines for gathering / scattering / saving individual
 *          components.
 */

#include "tiled3d.cuh"
#include "../core/vec_types.cuh"

namespace grid {

template< typename S >
using tiled3d_vec3_view = grid::tiled3d_view< vec3<S> >;

namespace kernel {
namespace tiled3d_vec3 {

/**
 * @brief Output buffer index of local cell (ix,iy,iz) of tile `tile_idx`
 */
__device__ inline size_t out_index( uint3 const tile_idx, uint3 const tile_dims,
    unsigned int const idx, uint3 const stride ) {
    const auto ix = idx % tile_dims.x;
    const auto iy = ( idx / tile_dims.x ) % tile_dims.y;
    const auto iz = idx / ( tile_dims.x * tile_dims.y );
    return ( tile_idx.z * tile_dims.z + iz ) * static_cast<size_t>( stride.z ) +
           ( tile_idx.y * tile_dims.y + iy ) * static_cast<size_t>( stride.y ) +
           ( tile_idx.x * tile_dims.x + ix ) * static_cast<size_t>( stride.x );
}

/**
 * @brief Gather a single field component from all local tiles
 *
 * @note Launch with grid( local_ntiles.x, local_ntiles.y, local_ntiles.z )
 */
template< fcomp::cart fc, typename S, typename V >
__global__
void gather_fcomp(
    S * const __restrict__ d_out, uint3 const out_stride,
    const tiled3d_view<V> tiles )
{
    const uint3 tile_idx = make_uint3( blockIdx.x, blockIdx.y, blockIdx.z );
    const V * const __restrict__ tdata = tiles.tile_data( tile_idx );
    const auto tile_dims = tiles.tile_dims;

    kernel::tiled3d::box_for( make_uint3(0,0,0), tile_dims, tiles.tile_ystride(), tiles.tile_zstride(),
        [&]( unsigned int const off, unsigned int const idx ) {
            const auto out_idx = out_index( tile_idx, tile_dims, idx, out_stride );
            if constexpr ( fc == fcomp::x ) d_out[ out_idx ] = tdata[ off ].x;
            if constexpr ( fc == fcomp::y ) d_out[ out_idx ] = tdata[ off ].y;
            if constexpr ( fc == fcomp::z ) d_out[ out_idx ] = tdata[ off ].z;
        }
    );
}

/**
 * @brief Gather all field components from all local tiles into separate
 *        buffers
 *
 * @note Launch with grid( local_ntiles.x, local_ntiles.y, local_ntiles.z )
 */
template< typename S, typename V >
__global__
void gather(
    S * const __restrict__ out_x,
    S * const __restrict__ out_y,
    S * const __restrict__ out_z,
    uint3 const out_stride,
    const tiled3d_view<V> tiles )
{
    const uint3 tile_idx = make_uint3( blockIdx.x, blockIdx.y, blockIdx.z );
    const V * const __restrict__ tdata = tiles.tile_data( tile_idx );
    const auto tile_dims = tiles.tile_dims;

    kernel::tiled3d::box_for( make_uint3(0,0,0), tile_dims, tiles.tile_ystride(), tiles.tile_zstride(),
        [&]( unsigned int const off, unsigned int const idx ) {
            const auto out_idx = out_index( tile_idx, tile_dims, idx, out_stride );
            out_x[ out_idx ] = tdata[ off ].x;
            out_y[ out_idx ] = tdata[ off ].y;
            out_z[ out_idx ] = tdata[ off ].z;
        }
    );
}

/**
 * @brief Scatter all field components from separate buffers into all local
 *        tiles, including guard cells, multiplying them by a scale factor
 *
 * @details Guard cells inside the local grid, or along the directions where
 *          the local grid is periodic (`periodic`), are also set (see
 *          kernel::tiled3d::ext_for()); the other guard cells (other parallel
 *          nodes, global non-periodic edges) are not changed.
 *
 * @note Launch with grid( local_ntiles.x, local_ntiles.y, local_ntiles.z )
 */
template< typename S2, typename S3, typename V >
__global__
void scatter(
    S2 const * const __restrict__ in_x,
    S2 const * const __restrict__ in_y,
    S2 const * const __restrict__ in_z,
    S3 const scale,
    uint3 const in_stride,
    int3 const periodic,
    tiled3d_view<V> tiles )
{
    const uint3 tile_idx = make_uint3( blockIdx.x, blockIdx.y, blockIdx.z );
    V * const __restrict__ tbuf = tiles.tile_buffer( tile_idx );

    kernel::tiled3d::ext_for( tiles, tile_idx, periodic,
        [&]( unsigned int const off, int const gx, int const gy, int const gz ) {
            const size_t in_idx = gz * static_cast<size_t>( in_stride.z ) +
                                  gy * static_cast<size_t>( in_stride.y ) +
                                  gx * static_cast<size_t>( in_stride.x );
            V val;
            val.x = in_x[ in_idx ] * scale;
            val.y = in_y[ in_idx ] * scale;
            val.z = in_z[ in_idx ] * scale;
            tbuf[ off ] = val;
        }
    );
}

} // namespace tiled3d_vec3
} // namespace kernel

template < typename S >
class tiled3d_vec3 : public grid::tiled3d< vec3<S> >
{
    private:

    using V = vec3<S>;

    using grid::tiled3d< V > :: local_ntiles;
    using grid::tiled3d< V > :: local_tile_start;
    using grid::tiled3d< V > :: local_periodic;
    using grid::tiled3d< V > :: d_buffer;
    using grid::tiled3d< V > :: initialize;
    using grid::tiled3d< V > :: local_dims;
    using grid::tiled3d< V > :: copy_to_gc_split;

    /**
     * @brief Default (contiguous) stride, if stride.x == 0
     */
    uint3 default_stride( uint3 const stride ) const {
        return ( stride.x == 0 ) ?
            make_uint3( 1, local_dims.x, local_dims.x * local_dims.y ) : stride;
    }

    public:

    using grid::tiled3d< V > :: part;
    using grid::tiled3d< V > :: name;
    using grid::tiled3d< V > :: global_ntiles;
    using grid::tiled3d< V > :: tile_dims;
    using grid::tiled3d< V > :: tile_ext_dims;
    using grid::tiled3d< V > :: gc;
    using grid::tiled3d< V > :: tile_vol;

    using grid::tiled3d< V > :: tiled3d;

    using grid::tiled3d< V > :: set;
    using grid::tiled3d< V > :: gather;
    using grid::tiled3d< V > :: scatter;
    using grid::tiled3d< V > :: copy_to_gc_x;
    using grid::tiled3d< V > :: copy_to_gc_y;
    using grid::tiled3d< V > :: copy_to_gc_z;
    using grid::tiled3d< V > :: copy_to_gc;
    using grid::tiled3d< V > :: add_from_gc;
    using grid::tiled3d< V > :: x_shift_left;
    using grid::tiled3d< V > :: kernel3_x;
    using grid::tiled3d< V > :: kernel3_y;
    using grid::tiled3d< V > :: kernel3_z;
    using grid::tiled3d< V > :: kernel3_xy;
    using grid::tiled3d< V > :: kernel3_xz;
    using grid::tiled3d< V > :: kernel3_yz;
    using grid::tiled3d< V > :: kernel3_xyz;
    using grid::tiled3d< V > :: buffer;
    using grid::tiled3d< V > :: tile_data;
    using grid::tiled3d< V > :: tile_buffer;
    using grid::tiled3d< V > :: view;
    using grid::tiled3d< V > :: cview;
    using grid::tiled3d< V > :: get_local_dims;

    /**
     * @brief Gather specific field component values from all tiles
     *
     * @note
     * The default behavior is to output data into a contiguous array of
     * dimensions local_dims.z * local_dims.y * local_dims.x. The stride
     * parameter can be used to specify different memory layouts.
     *
     * @param fc            Field component to output
     * @param out           Scalar output buffer
     * @param stride        (optional) Output buffer stride
     * @return std::size_t  Total number of elements copied
     */
    template< typename S2 >
    std::size_t gather( const enum fcomp::cart fc, S2 * const __restrict__ out,
        uint3 stride = {0,0,0} ) const {

        stride = default_stride( stride );
        assert(( stride.y > 0 && stride.z > 0 ));

        dim3 block( 64 );
        dim3 grid( local_ntiles.x, local_ntiles.y, local_ntiles.z );

        switch( fc ) {
            case( fcomp::x ):
            kernel::tiled3d_vec3::gather_fcomp<fcomp::x> <<< grid, block >>> (out, stride, cview());
            break;
            case( fcomp::y ):
            kernel::tiled3d_vec3::gather_fcomp<fcomp::y> <<< grid, block >>> (out, stride, cview());
            break;
            case( fcomp::z ):
            kernel::tiled3d_vec3::gather_fcomp<fcomp::z> <<< grid, block >>> (out, stride, cview());
            break;
            default:
            util::fatal( "invalid fc value");
        }

        return static_cast<std::size_t>( local_dims.x ) * local_dims.y * local_dims.z;
    }

    /**
     * @brief Gather data from tiled grid
     *
     * @note By default, the output buffers are assumed to use a contiguous
     *       memory layout. Other layouts may be specified using the stride
     *       parameter
     *
     * @tparam S2               Output grids datatype
     * @param out_x             x component buffer
     * @param out_y             y component buffer
     * @param out_z             z component buffer
     * @param stride            Output buffers stride, defaults to a contiguous
     *                          memory layout
     * @return std::size_t      Number of cells written
     */
    template< typename S2 >
    std::size_t gather(
        S2 * const __restrict__ out_x,
        S2 * const __restrict__ out_y,
        S2 * const __restrict__ out_z,
        uint3 stride = {0,0,0} ) const {

        stride = default_stride( stride );
        assert(( stride.y > 0 && stride.z > 0 ));

        dim3 block( 64 );
        dim3 grid( local_ntiles.x, local_ntiles.y, local_ntiles.z );

        kernel::tiled3d_vec3::gather <<< grid, block >>>
            ( out_x, out_y, out_z, stride, cview() );

        return static_cast<std::size_t>( local_dims.x ) * local_dims.y * local_dims.z;
    }

    /**
     * @brief Scatter data into the tile grid and update guard cell values
     *
     * @note Guard cells inside the local grid, or along directions where the
     *       local grid is periodic, are set directly from the input buffers;
     *       the remaining ones are set with copy_to_gc_x/y/z() along the
     *       directions split across parallel nodes. The result is the same as
     *       setting the local values and calling copy_to_gc().
     *
     * @warning Collective operation (updates guard cells), must be called by
     *          all parallel nodes.
     *
     * @tparam S2               Input buffer datatype
     * @tparam S3               Scale factor datatype
     * @param in_x              x component buffer
     * @param in_y              y component buffer
     * @param in_z              z component buffer
     * @param scale             Scale factor
     * @param stride            Input buffer stride, defaults to a
     *                          contiguous memory layout
     * @return std::size_t      Total number of cells
     */
    template< typename S2, typename S3 >
    std::size_t scatter(
        const S2 * const __restrict__ in_x,
        const S2 * const __restrict__ in_y,
        const S2 * const __restrict__ in_z,
        const S3 scale,
        uint3 stride = {0,0,0} ) {

        stride = default_stride( stride );
        assert(( stride.y > 0 && stride.z > 0 ));

        dim3 block( 64 );
        dim3 grid( local_ntiles.x, local_ntiles.y, local_ntiles.z );

        // Set all values, including guard cells inside the local grid or
        // along local periodic directions
        kernel::tiled3d_vec3::scatter <<< grid, block >>>
            ( in_x, in_y, in_z, scale, stride, local_periodic, view() );

        // Update guard cells along directions split across parallel nodes
        copy_to_gc_split();

        return static_cast<std::size_t>( local_dims.x ) * local_dims.y * local_dims.z;
    }

    /**
     * @brief Save specific field component to disk
     *
     * The field type <T> must be supported by ZDF file format
     *
     * @warning Collective operation, must be called by all parallel nodes.
     *
     * @param fc    Field component to save
     * @param info  Grid metadata (label, units, axis, etc.). Information is used to set file name
     * @param iter  Iteration metadata
     * @param path  Path where to save the file
     */
    template< typename S2 = S >
    void save( const enum fcomp::cart fc, zdf::grid_info &metadata, const zdf::iteration &iter, const std::string & path ) {

        // Fill in grid dimensions
        metadata.ndims = 3;
        metadata.count[0] = global_ntiles.x * tile_dims.x;
        metadata.count[1] = global_ntiles.y * tile_dims.y;
        metadata.count[2] = global_ntiles.z * tile_dims.z;

        // Allocate buffers on host and device to gather data
        const std::size_t bsize = static_cast<std::size_t>(local_dims.x) * local_dims.y * local_dims.z;
        S2 * d_data = gpu::device::malloc<S2>( bsize );
        S2 * h_data = gpu::host::malloc<S2>( bsize );

        gather( fc, d_data );

        // Copy to host and free device memory
        gpu::device::memcpy_tohost( h_data, d_data, bsize );
        gpu::device::free( d_data );

        // Information on local chunk of grid data
        zdf::chunk chunk;
        chunk.count[0] = local_dims.x;
        chunk.count[1] = local_dims.y;
        chunk.count[2] = local_dims.z;
        chunk.start[0] = local_tile_start.x * tile_dims.x;
        chunk.start[1] = local_tile_start.y * tile_dims.y;
        chunk.start[2] = local_tile_start.z * tile_dims.z;
        chunk.stride[0] = chunk.stride[1] = chunk.stride[2] = 1;
        chunk.data = (void *) h_data;

        // Save data
        zdf::save_grid<S2>( chunk, metadata, iter, path, part.get_comm() );

        gpu::host::free( h_data );
    }

    /**
     * @brief Save specific field component to disk (no metadata)
     *
     * @warning Collective operation, must be called by all parallel nodes.
     *
     * @param fc        Field component to save
     * @param filename  Output file name
     */
    template< typename S2 = S >
    void save( const enum fcomp::cart fc, const std::string & filename ) {

        // Allocate buffers on host and device to gather data
        const std::size_t bsize = static_cast<std::size_t>(local_dims.x) * local_dims.y * local_dims.z;
        S2 * h_data = gpu::host::malloc<S2>( bsize );
        S2 * d_data = gpu::device::malloc<S2>( bsize );

        // Gather data on contiguous grid
        gather( fc, d_data );

        // Copy to host and free device memory
        gpu::device::memcpy_tohost( h_data, d_data, bsize );
        gpu::device::free( d_data );

        uint64_t global[3] = { global_ntiles.x * tile_dims.x, global_ntiles.y * tile_dims.y, global_ntiles.z * tile_dims.z };
        uint64_t start[3]  = { local_tile_start.x * tile_dims.x, local_tile_start.y * tile_dims.y, local_tile_start.z * tile_dims.z };
        uint64_t local[3]  = { local_dims.x, local_dims.y, local_dims.z };

        // Save data
        zdf::save_grid( h_data, 3, global, start, local, name + "-" + fcomp::name(fc), filename, part.get_comm() );

        // Free remaining temporary buffer
        gpu::host::free( h_data );
    }
};

} // namespace grid
