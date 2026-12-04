/**
 * @file particles.cu
 * @brief Tiled 3D particle buffer (development version)
 *
 * @note See particles.hpp
 */

#include "particles.hpp"

#include <iostream>
#include <sstream>
#include <string>
#include <cmath>
#include <vector>
#include <limits>

#include <cub/device/device_scan.cuh>

namespace part3d {

/**
 * Optimized parameters for NVIDIA A100 (taken from the 2D version)
 */
constexpr int opt_bnd_check_block        = 512;
constexpr int opt_bnd_check_min_blocks   = 2048;

// -----------------------------------------------------------------------------
// particles class
// -----------------------------------------------------------------------------

particles::particles( const uint3 global_ntiles, const uint3 tile_dims, const uint32_t max_part,
    const mpi::cart3d & parallel, const int3 periodic ) :
    global_ntiles( global_ntiles ), tile_dims( tile_dims ), max_part( max_part ),
    periodic( periodic ), parallel( parallel )
{
    // Grid parameters
    if ( global_ntiles.x == 0 || global_ntiles.y == 0 || global_ntiles.z == 0 ) {
        util::fatal( "Invalid number of tiles: " + to_string(global_ntiles) );
    }

    if ( tile_dims.x == 0 || tile_dims.y == 0 || tile_dims.z == 0 ) {
        util::fatal( "Invalid tile dimensions: " + to_string(tile_dims) );
    }

    // Parallel partition and periodic boundaries
    char const axis[] = { 'x', 'y', 'z' };
    unsigned int const pdims[]  = { parallel.dims.x, parallel.dims.y, parallel.dims.z };
    unsigned int const ntiles[] = { global_ntiles.x, global_ntiles.y, global_ntiles.z };
    int const pper[] = { parallel.periodic.x, parallel.periodic.y, parallel.periodic.z };
    int const per[]  = { periodic.x, periodic.y, periodic.z };

    for( int i = 0; i < 3; i++ ) {
        if ( pdims[i] > ntiles[i] ) {
            util::fatal ( std::string( "Number of parallel nodes along " ) + axis[i] + " (" +
                         std::to_string( pdims[i] ) +
                         ") is larger than number of tiles along " + axis[i] + " (" +
                         std::to_string( ntiles[i] ) + ')');
        }
        if ( per[i] && ( ! pper[i] ) && ( pdims[i] > 1 ) ) {
            util::fatal( std::string( "Periodic boundaries (" ) + axis[i] +
                         ") on non-periodic parallel direction." );
        }
    }

    // Get local number of tiles and position on tile grid
    parallel.grid_local( global_ntiles, local_ntiles, local_tile_start );

    // Tile information: local tiles, edge tiles and 1 extra element (total)
    const size_t bsize = part3d::all_tiles( local_ntiles ) + 1;
    tile_np     = gpu::device::malloc<int>( bsize );
    tile_offset = gpu::device::malloc<int>( bsize );

    // Initially empty
    gpu::device::zero( tile_np, bsize );
    gpu::device::zero( tile_offset, bsize );

    // Particle data
    ix = gpu::device::malloc<int3>( max_part );
    x  = gpu::device::malloc<float3>( max_part );
    u  = gpu::device::malloc<float3>( max_part );

    // Set local bnd values
    update_local_bnd();
}

particles::~particles() {
    gpu::device::free( u );
    gpu::device::free( x );
    gpu::device::free( ix );
    gpu::device::free( tile_offset );
    gpu::device::free( tile_np );
}

void particles::update_local_bnd() {
    // Default to none
    local_bnd = part3d::bnd_t::none;

    // Get communication boundaries
    if ( part3d::shift_neighbor(-1, 0, 0, parallel, periodic) >= 0 ) local_bnd.x.lower = part3d::bnd_t::comm;
    if ( part3d::shift_neighbor(+1, 0, 0, parallel, periodic) >= 0 ) local_bnd.x.upper = part3d::bnd_t::comm;
    if ( part3d::shift_neighbor( 0,-1, 0, parallel, periodic) >= 0 ) local_bnd.y.lower = part3d::bnd_t::comm;
    if ( part3d::shift_neighbor( 0,+1, 0, parallel, periodic) >= 0 ) local_bnd.y.upper = part3d::bnd_t::comm;
    if ( part3d::shift_neighbor( 0, 0,-1, parallel, periodic) >= 0 ) local_bnd.z.lower = part3d::bnd_t::comm;
    if ( part3d::shift_neighbor( 0, 0,+1, parallel, periodic) >= 0 ) local_bnd.z.upper = part3d::bnd_t::comm;

    // Correct for local node periodic
    if ( periodic.x && parallel.dims.x == 1 )
        local_bnd.x.lower = local_bnd.x.upper = part3d::bnd_t::periodic;
    if ( periodic.y && parallel.dims.y == 1 )
        local_bnd.y.lower = local_bnd.y.upper = part3d::bnd_t::periodic;
    if ( periodic.z && parallel.dims.z == 1 )
        local_bnd.z.lower = local_bnd.z.upper = part3d::bnd_t::periodic;
}

void particles::set_periodic( int3 new_periodic ) {
    char const axis[] = { 'x', 'y', 'z' };
    unsigned int const pdims[] = { parallel.dims.x, parallel.dims.y, parallel.dims.z };
    int const pper[] = { parallel.periodic.x, parallel.periodic.y, parallel.periodic.z };
    int const per[]  = { new_periodic.x, new_periodic.y, new_periodic.z };

    for( int i = 0; i < 3; i++ ) {
        if ( per[i] && ( ! pper[i] ) && ( pdims[i] > 1 ) ) {
            util::fatal( std::string( "particles::set_periodic() - Attempting to set periodic " ) + axis[i] +
                         " boundaries on non-periodic parallel direction." );
        }
    }

    periodic = new_periodic;
    update_local_bnd();
}

void particles::grow_buffer( uint32_t new_max ) {
    if ( new_max > max_part ) {
        gpu::device::free( u );
        gpu::device::free( x );
        gpu::device::free( ix );

        // Grow in multiples 64k blocks
        max_part = roundup<65536>(new_max);

        ix = gpu::device::malloc<int3>( max_part );
        x  = gpu::device::malloc<float3>( max_part );
        u  = gpu::device::malloc<float3>( max_part );
    }
}

void swap_buffers( particles & a, particles & b ) {
    std::swap( a.ix, b.ix );
    std::swap( a.x,  b.x );
    std::swap( a.u,  b.u );
    std::swap( a.max_part, b.max_part );
    std::swap( a.tile_np,     b.tile_np );
    std::swap( a.tile_offset, b.tile_offset );
}

namespace kernel {

/**
 * @brief Adds the number of particles in a set of tiles
 *
 * @note The block size must be a multiple of the warp size
 */
__global__
void total_np( int const * const __restrict__ tile_np, uint32_t const ntiles,
    uint32_t * const __restrict__ total ) {

    uint32_t thread_np = 0;
    for( uint32_t i = blockIdx.x * blockDim.x + threadIdx.x; i < ntiles; i += gridDim.x * blockDim.x )
        thread_np += tile_np[ i ];

    thread_np = gpu::warp::reduce_add( thread_np );
    if ( gpu::warp::thread_rank() == 0 )
        gpu::device::atomic_fetch_add( total, thread_np );
}

/**
 * @brief Maximum number of particles in a set of tiles
 *
 * @note The block size must be a multiple of the warp size
 */
__global__
void max_np( int const * const __restrict__ tile_np, uint32_t const ntiles,
    uint32_t * const __restrict__ max ) {

    uint32_t thread_np = 0;
    for( uint32_t i = blockIdx.x * blockDim.x + threadIdx.x; i < ntiles; i += gridDim.x * blockDim.x ) {
        uint32_t const np = tile_np[i];
        if ( np > thread_np ) thread_np = np;
    }

    thread_np = gpu::warp::reduce_max( thread_np );
    if ( gpu::warp::thread_rank() == 0 )
        gpu::device::atomic_fetch_max( max, thread_np );
}

} // namespace kernel

uint32_t particles::local_np() {
    dev_tmp_uint32.set( 0 );

    uint32_t const size = part3d::local_tiles( local_ntiles );
    uint32_t const block = ( size < 1024 ) ? roundup< gpu::warp_size > ( size ) : 1024 ;
    uint32_t const grid = std::min( ( size + block - 1 ) / block, 1024u );
    kernel::total_np <<< grid, block >>> ( tile_np, size, dev_tmp_uint32.ptr() );

    return dev_tmp_uint32.get();
}

uint32_t particles::tile_np_max() {
    dev_tmp_uint32.set( 0 );

    uint32_t const size = part3d::local_tiles( local_ntiles );
    uint32_t const block = ( size < 1024 ) ? roundup< gpu::warp_size > ( size ) : 1024 ;
    uint32_t const grid = std::min( ( size + block - 1 ) / block, 1024u );
    kernel::max_np <<< grid, block >>> ( tile_np, size, dev_tmp_uint32.ptr() );

    return dev_tmp_uint32.get();
}

namespace kernel {

/**
 * @brief Checks particle data in each tile
 *
 * @note Launch with grid( local tiles )
 *
 * @param data      Particle data
 * @param over      Amount of extra cells indices beyond limit allowed
 * @param rank      MPI rank (for error messages)
 * @param out       (out) Set to 1 if any errors are found
 */
__global__
void validate( particles_view data, const int over, const int rank, uint32_t * out ) {

    const int3 ntiles = make_int3( data.local_ntiles.x, data.local_ntiles.y, data.local_ntiles.z );
    const int tile_id = blockIdx.x;
    const int3 tile_idx = part3d::tile_coords( tile_id, ntiles );

    int const offset = data.tile_offset[ tile_id ];
    int const np     = data.tile_np[ tile_id ];

    int3 const lb = make_int3( -over, -over, -over );
    int3 const ub = make_int3( data.tile_dims.x + over, data.tile_dims.y + over, data.tile_dims.z + over );

    for( int i = gpu::block::thread_rank(); i < np; i += gpu::block::num_threads() ) {
        int err = 0;

        particle_t const p = data.load( offset + i );

        if ( p.ix.x < lb.x || p.ix.x >= ub.x || p.ix.y < lb.y || p.ix.y >= ub.y ||
             p.ix.z < lb.z || p.ix.z >= ub.z ) {
            printf("[%d] [%d,%d,%d] Invalid ix[%d] (%d,%d,%d)\n", rank, tile_idx.x, tile_idx.y, tile_idx.z,
                i, p.ix.x, p.ix.y, p.ix.z );
            err = 1;
        }

        if ( p.x.x < -0.5f || p.x.x >= 0.5f || p.x.y < -0.5f || p.x.y >= 0.5f ||
             p.x.z < -0.5f || p.x.z >= 0.5f ) {
            printf("[%d] [%d,%d,%d] Invalid x[%d] (%f,%f,%f), range = [-0.5,0.5[\n", rank,
                tile_idx.x, tile_idx.y, tile_idx.z, i, double(p.x.x), double(p.x.y), double(p.x.z) );
            err = 1;
        }

        if ( ! ( isfinite( p.u.x ) && isfinite( p.u.y ) && isfinite( p.u.z ) ) ) {
            printf("[%d] [%d,%d,%d] Invalid u[%d] (not finite)\n", rank,
                tile_idx.x, tile_idx.y, tile_idx.z, i );
            err = 1;
        }

        if ( err ) {
            *out = 1;
            break;
        }
    }
}

} // namespace kernel

void particles::validate( std::string msg, int const over ) {

    if ( msg.empty() ) {
        mpi::cout << "validating particle set...";
    } else {
        mpi::cout << "validating particle set (" << msg << ")...";
    }

    uint32_t err = 0;

    // Check offset / np buffer (on the host), the buffer should be packed
    const int ntiles = part3d::local_tiles( local_ntiles );
    std::vector<int> h_np( ntiles ), h_offset( ntiles );
    gpu::device::memcpy_tohost( h_np.data(), tile_np, ntiles );
    gpu::device::memcpy_tohost( h_offset.data(), tile_offset, ntiles );

    for( int tile_id = 0; tile_id < ntiles; ++tile_id ) {
        if ( h_np[tile_id] < 0 ) {
            mpi::cout << "tile[" << tile_id << "] - bad np (" << h_np[ tile_id ] << "), should be >= 0\n";
            err = 1;
        }

        int const expected = ( tile_id > 0 ) ? h_offset[ tile_id-1 ] + h_np[ tile_id-1 ] : 0;
        if ( h_offset[ tile_id ] != expected ) {
            mpi::cout << "tile[" << tile_id << "] - bad offset (" << h_offset[ tile_id ] << ")"
                      << ", should be " << expected << '\n';
            err = 1;
        }
    }

    if ( err ) {
        util::fatal("\nInvalid tile information");
    }

    // Check particle data directly on device
    dev_tmp_uint32.set( 0 );

    dim3 grid( ntiles );
    dim3 block( 32 );
    kernel::validate <<< grid, block >>> ( view(), over, parallel.get_rank(), dev_tmp_uint32.ptr() );
    err = dev_tmp_uint32.get();

    if ( err ) {
        util::fatal("Invalid particle(s) found" );
    } else {
        mpi::cout << " particle set ok.\n";
    }
}

// -----------------------------------------------------------------------------
// Tile sort
// -----------------------------------------------------------------------------

namespace kernel {

/**
 * @brief   Check which particles have left the tile and determine new number
 *          of particles per tile.
 *
 * @details Launch with grid( local tiles, blocks per tile ): blockIdx.x is the
 *          tile id, and each of the `gridDim.y` blocks of a tile processes a
 *          (warp aligned) subset of its particles. All per-tile results
 *          (`sort.npt`, `sort.nidx`, `sort.new_np`) are accumulated using
 *          global atomics, so they must be zeroed before calling this kernel
 *          (see `particle_sort::reset()`).
 *
 *          Space in the `sort.idx[]` list is reserved using a warp-aggregated
 *          reservation (ballot + popc), i.e., 1 global atomic per warp with
 *          leaving particles.
 *
 * @param part      (in) Particle data
 * @param sort      (out) Sort data
 * @param local_bnd (in) Information on local node boundaries
 */
__global__ __launch_bounds__(opt_bnd_check_block)
void bnd_check(
    particles_view part,
    particle_sort_view sort,
    const part3d::bnd_type local_bnd )
{
    static_assert( opt_bnd_check_block % gpu::warp_size == 0,
        "bnd_check block size must be a multiple of the warp size" );

    // ntiles needs to be set to signed because of the comparisons below
    const int3 ntiles = make_int3( part.local_ntiles.x, part.local_ntiles.y, part.local_ntiles.z );
    const int3 lim    = make_int3( part.tile_dims.x, part.tile_dims.y, part.tile_dims.z );

    const int  tile_id  = blockIdx.x;
    const int3 tile_idx = part3d::tile_coords( tile_id, ntiles );

    const int offset  = part.tile_offset[ tile_id ];
    const int np      = part.tile_np[ tile_id ];

    // Select subset of particles to check (if gridDim.y > 1)
    const int nblocks  = gridDim.y;
    const int set_size = roundup<gpu::warp_size>( ( np + nblocks - 1 ) / nblocks );
    const int begin    = blockIdx.y * set_size;

    // If the block does not have any particles to process return
    // (uniform across the block, so no issues with the syncs below)
    if ( begin >= np ) return;

    const int end      = ( begin + set_size < np ) ? begin + set_size : np;

    int3 const * __restrict__ ix = &part.ix[ offset ];

    /// @brief Indices of particles leaving tile
    int  * __restrict__ idx   = &sort.idx[ offset ];

    /// @brief [shared] Number of particles moving in each direction (this block)
    __shared__ int _npt[ ndir ];
    for( int i = gpu::block::thread_rank(); i < ndir; i+= gpu::block::num_threads() ) _npt[i] = 0;

    gpu::block::sync();

    const int      lane        = gpu::warp::thread_rank();
    const unsigned lanemask_lt = ( 1u << lane ) - 1;

    // Count particles according to their motion and store indices of particles leaving tile
    //
    // Note: the loop bound is uniform across the block so that all warp lanes
    // are always active for the gpu::warp::ballot / __shfl_sync calls
    for( int i0 = begin; i0 < end; i0 += gpu::block::num_threads() ) {
        const int i = i0 + gpu::block::thread_rank();

        int xcross = 0, ycross = 0, zcross = 0;
        if ( i < end ) {
            const int3 ipos = ix[i];
            xcross = ( ipos.x >= lim.x ) - ( ipos.x < 0 );
            ycross = ( ipos.y >= lim.y ) - ( ipos.y < 0 );
            zcross = ( ipos.z >= lim.z ) - ( ipos.z < 0 );
        }
        const bool out = xcross || ycross || zcross;

        const unsigned mask = gpu::warp::ballot( out );
        if ( mask ) {   // warp uniform
            int base = 0;
            if ( lane == 0 )
                base = gpu::device::atomic_fetch_add( &sort.nidx[ tile_id ], __popc( mask ) );
            const int l = __shfl_sync( gpu::full_mask, base, 0 ) + __popc( mask & lanemask_lt );

            if ( out ) {
                gpu::block::atomic_fetch_add( &_npt[ part3d::edge_dir_shift( xcross, ycross, zcross ) ], 1 );
                idx[ l ] = i;
            }
        }
    }
    gpu::block::sync();

    // Number of particles staying in the tile (this block)
    if ( gpu::block::thread_rank() == 0 ) {
        int nout = 0;
        for( int i = 0; i < ndir; i++ ) nout += _npt[i];   // _npt[local_dir] is still 0 here
        _npt[ local_dir ] = ( end - begin ) - nout;
    }
    gpu::block::sync();

    for( int i = gpu::block::thread_rank(); i < ndir; i += gpu::block::num_threads() ) {
        const int n = _npt[i];
        if ( n > 0 ) {
            // Add number of particles leaving tile in each direction
            gpu::device::atomic_fetch_add( & sort.npt[ ndir * tile_id + i ], n );

            // Add number of particles to target tile
            int dx, dy, dz;
            part3d::edge_shift_dir( i, dx, dy, dz );
            const int3 target = make_int3( tile_idx.x + dx, tile_idx.y + dy, tile_idx.z + dz );
            const int target_tid = part3d::tid_coords( target, ntiles, local_bnd );

            if ( target_tid >= 0 ) {
                gpu::device::atomic_fetch_add( & sort.new_np[ target_tid ], n );
            }
        }
    }
}

/**
 * @brief Initializes the tile counts for update_tile_info()
 *
 * @param count     (out) Tile counts [nall + 1]
 * @param new_np    New number of particles per tile (local and edge tiles)
 * @param extra     Extra space per local tile (or nullptr)
 * @param nlocal    Number of local tiles
 * @param nall      Number of local and edge tiles
 */
__global__
void tile_counts( int * const __restrict__ count, int const * const __restrict__ new_np,
    int const * const __restrict__ extra, int const nlocal, int const nall ) {

    for( int i = blockIdx.x * blockDim.x + threadIdx.x; i <= nall; i += gridDim.x * blockDim.x ) {
        int n = 0;
        if ( i < nall ) {
            n = new_np[i];
            if ( extra != nullptr && i < nlocal ) n += extra[i];
        }
        count[i] = n;
    }
}

/**
 * @brief Adds the number of particles coming from other nodes to the tile
 *        counts
 *
 * @note Launch with one block per direction (27)
 *
 * @param count         (in/out) Tile counts
 * @param recv_buffer   Number of incoming particles per edge tile
 * @param ntiles        Local number of tiles
 */
__global__
void incoming_counts( int * const __restrict__ count, int const * const __restrict__ recv_buffer,
    int3 const ntiles ) {

    const int dir   = blockIdx.x;
    const int start = part3d::edge_tile_start( dir, ntiles );
    const int size  = part3d::edge_ntiles( dir, ntiles );

    for( int k = gpu::block::thread_rank(); k < size; k += gpu::block::num_threads() ) {
        const int n = recv_buffer[ start + k ];
        // Corner / edge tiles may receive particles from several directions
        if ( n > 0 ) gpu::device::atomic_fetch_add( & count[ part3d::local_edge_tid( dir, k, ntiles ) ], n );
    }
}

} // namespace kernel

void bnd_check( particles_view data, particle_sort_view sort, part3d::bnd_type const local_bnd ) {
    const int ntiles = part3d::local_tiles( data.local_ntiles );
    int tile_blocks = opt_bnd_check_min_blocks / ntiles;
    if ( tile_blocks < 1 ) tile_blocks = 1;

    dim3 grid( ntiles, tile_blocks );
    auto block = opt_bnd_check_block;
    kernel::bnd_check <<< grid, block >>> ( data, sort, local_bnd );
}

uint32_t update_tile_info( particles_view tmp, particle_sort & sort, const int * extra ) {

    const int nlocal = part3d::local_tiles( tmp.local_ntiles );
    const int nall   = part3d::all_tiles( tmp.local_ntiles );
    const int3 nt    = make_int3( tmp.local_ntiles.x, tmp.local_ntiles.y, tmp.local_ntiles.z );

    // Use tmp.tile_np to hold the tile counts
    int * const count = tmp.tile_np;

    // Counts from bnd_check() and extra space
    {
        const int block = 256;
        const int grid  = std::min( ( nall + 1 + block - 1 ) / block, 4096 );
        kernel::tile_counts <<< grid, block >>> ( count, sort.view().new_np, extra, nlocal, nall );
    }

    // Particles coming from other nodes
    kernel::incoming_counts <<< ndir, 64 >>> ( count, sort.recv.buffer, nt );

    // Exclusive scan; the last element (count = 0) gives the total
    size_t scan_bytes;
    void * scan_tmp = sort.get_scan_tmp( scan_bytes );
    gpu::check_err(
        cub::DeviceScan::ExclusiveSum( scan_tmp, scan_bytes, count, tmp.tile_offset, nall + 1 ),
        "Tile count scan failed" );

    // Get total number of particles
    int total;
    gpu::device::memcpy_tohost( &total, &tmp.tile_offset[ nall ], 1 );

    // Set the number of particles to 0
    gpu::device::zero( tmp.tile_np, nall + 1 );

    return total;
}

}
