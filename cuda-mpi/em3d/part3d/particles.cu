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
#include <algorithm>
#include <vector>
#include <limits>

#include <cub/device/device_scan.cuh>

namespace part3d {

/**
 * Optimized parameters for NVIDIA A100 (taken from the 2D version)
 */
constexpr int opt_bnd_check_block        = 512;
constexpr int opt_bnd_check_min_blocks   = 2048;

constexpr int opt_copy_out_block         = 1024;
constexpr int opt_copy_in_block          = 1024;
constexpr int opt_copy_sorted_block      = 512;

// -----------------------------------------------------------------------------
// particles class
// -----------------------------------------------------------------------------

particles::particles( const uint3 global_ntiles, const uint3 tile_dims, const uint32_t max_part,
    const mpi::cart3d & parallel, const int3 periodic ) :
    global_ntiles( global_ntiles ), tile_dims( tile_dims ), max_part( max_part ),
    periodic( periodic ), 
    send( parallel, periodic ), recv( parallel, periodic ),
    parallel( parallel )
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

    // Tile information: local and edge tiles
    const size_t bsize = part3d::all_tiles( local_ntiles );
    tile_np     = gpu::device::malloc<int>( bsize );
    tile_offset = gpu::device::malloc<int>( bsize );

    // Initially empty
    gpu::device::zero( tile_np, bsize );
    gpu::device::zero( tile_offset, bsize );

    // Temporary storage for the device-wide scans of the tile counts (local
    // and edge tiles, see update_tile_info()) and of the incoming edge tile
    // counts (edge tiles only, see irecv_msg())
    {
        size_t bytes_all = 0, bytes_msg = 0;
        gpu::check_err(
            cub::DeviceScan::ExclusiveSum( nullptr, bytes_all, (int *) nullptr, (int *) nullptr, (int) bsize ),
            "Unable to get temporary storage size for tile offset scan" );
        gpu::check_err(
            cub::DeviceScan::ExclusiveSum( nullptr, bytes_msg, (int *) nullptr, (int *) nullptr, 
                part3d::msg_tiles( local_ntiles ) ),
            "Unable to get temporary storage size for message offset scan" );
        scan_tmp_bytes = std::max( bytes_all, bytes_msg );
    }
    scan_tmp = gpu::device::malloc<char>( scan_tmp_bytes > 0 ? scan_tmp_bytes : 1 );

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
    gpu::device::free( (char *) scan_tmp );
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

    // Neighbors for particle data messages
    send.update_neighbors( parallel, periodic );
    recv.update_neighbors( parallel, periodic );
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
 * @details For each local tile the count is the new number of particles
 *          (from this node), plus the extra space (optional), plus the
 *          particles coming from other nodes. Edge tiles get the number of
 *          outgoing particles.
 *
 *          Incoming particles are gathered: each local tile on the edge of
 *          the local tile grid reads the counts of the incoming edge tiles
 *          that map onto it (up to 7: 3 faces, 3 edges and 1 corner), so no
 *          atomics are needed and this can be done in a single pass.
 *
 * @note    Requires the counts for directions with no neighbor to be 0 in
 *          recv_buffer (see particle_sort::exchange_np())
 *
 * @param count         (out) Tile counts [nall]
 * @param new_np        New number of particles per tile (local and edge tiles)
 * @param recv_buffer   Number of incoming particles per edge tile
 * @param extra         Extra space per local tile (or nullptr)
 * @param ntiles        Local number of tiles
 * @param nall          Number of local and edge tiles
 */
__global__
void tile_counts( int * const __restrict__ count, int const * const __restrict__ new_np,
    int const * const __restrict__ recv_buffer, int const * const __restrict__ extra, 
    int3 const ntiles, int const nall ) {

    const int nlocal = ntiles.x * ntiles.y * ntiles.z;

    for( int i = blockIdx.x * blockDim.x + threadIdx.x; i < nall; i += gridDim.x * blockDim.x ) {
        int n = new_np[i];

        if ( i < nlocal ) {
            if ( extra != nullptr ) n += extra[i];

            // Particles coming from other nodes (edge of local tile grid only)
            const int3 c = part3d::tile_coords( i, ntiles );
            const bool xl = ( c.x == 0 ), xu = ( c.x == ntiles.x - 1 );
            const bool yl = ( c.y == 0 ), yu = ( c.y == ntiles.y - 1 );
            const bool zl = ( c.z == 0 ), zu = ( c.z == ntiles.z - 1 );

            if ( xl || xu || yl || yu || zl || zu ) {
                for( int dz = -1; dz <= 1; dz++ ) {
                    if ( ( dz < 0 && ! zl ) || ( dz > 0 && ! zu ) ) continue;
                    for( int dy = -1; dy <= 1; dy++ ) {
                        if ( ( dy < 0 && ! yl ) || ( dy > 0 && ! yu ) ) continue;
                        for( int dx = -1; dx <= 1; dx++ ) {
                            if ( ( dx < 0 && ! xl ) || ( dx > 0 && ! xu ) ) continue;
                            if ( dx == 0 && dy == 0 && dz == 0 ) continue;
                            const int dir = part3d::edge_dir_shift( dx, dy, dz );
                            n += recv_buffer[ part3d::edge_tile_start( dir, ntiles ) +
                                              part3d::edge_index( c, dir, ntiles ) ];
                        }
                    }
                }
            }
        }
        count[i] = n;
    }
}

/**
 * @brief Gets the total number of particles after the scan and sets the
 *        number of particles in each tile to 0
 *
 * @param np        (in/out) Tile counts (before the scan), set to 0
 * @param offset    (in) Tile offsets (exclusive scan of np)
 * @param size      Number of tiles
 * @param dev_np    (out) Total number of particles
 */
__global__
void tile_info_total( int * const __restrict__ np, int const * const __restrict__ offset,
    int const size, uint32_t * const __restrict__ dev_np ) {

    for( int i = blockIdx.x * blockDim.x + threadIdx.x; i < size; i += gridDim.x * blockDim.x ) {
        if ( i == size - 1 ) dev_np[0] = offset[i] + np[i];
        np[i] = 0;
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

uint32_t update_tile_info( particles_view tmp, particle_sort & sort, 
    gpu::device::var<uint32_t> & dev_np, void * scan_tmp, size_t scan_bytes, const int * extra ) {

    const int nall   = part3d::all_tiles( tmp.local_ntiles );
    const int3 nt    = make_int3( tmp.local_ntiles.x, tmp.local_ntiles.y, tmp.local_ntiles.z );

    // Tile counts are stored in tmp.tile_np, these are set to 0 below
    int * const count = tmp.tile_np;

    const int block = 256;
    const int grid  = std::min( ( nall + block - 1 ) / block, 4096 );

    // Counts from bnd_check(), extra space and particles coming from other nodes
    kernel::tile_counts <<< grid, block >>> ( count, sort.view().new_np, sort.recv.buffer, extra, nt, nall );

    // Device-wide exclusive scan
    gpu::check_err(
        cub::DeviceScan::ExclusiveSum( scan_tmp, scan_bytes, count, tmp.tile_offset, nall ),
        "Tile offset scan failed" );

    // Get total and set the number of particles to 0
    kernel::tile_info_total <<< grid, block >>> ( count, tmp.tile_offset, nall, dev_np.ptr() );

    return dev_np.get();
}

namespace kernel {

/**
 * @brief Copies outgoing particles to the temporary buffer
 * 
 * @details One block per local tile (blockIdx.x is the tile id).
 * 
 *          Particles leaving the tile are copied to the temporary buffer,
 *          into the (currently empty) tile that will hold them after the
 *          sort. Particles leaving the local node go to the edge tiles of
 *          `tmp`, particles crossing a non-communicating, non-periodic
 *          boundary are dropped.
 * 
 *          Holes left by outgoing particles in the first `n0` positions
 *          (`n0` being the number of particles staying in the tile) are
 *          filled with particles staying in the tile, taken from the end of
 *          the tile.
 * 
 *          If the position / limits of the tile data in the main buffer
 *          change, particles staying in the tile that would end up in
 *          invalid positions are also copied to the temporary buffer
 *          ("shifted").
 * 
 * @param part      (in/out) Particle data
 * @param tmp       (out) Temporary particle buffer (has new offsets)
 * @param sort      (in) Sort data (new number of particles per tile,
 *                  indices of particles leaving the tile, etc.)
 * @param local_bnd (in) Information on local node boundaries
 */
__global__ __launch_bounds__(opt_copy_out_block)
void copy_out( 
    particles_view part, 
    particles_view tmp,
    const particle_sort_view sort,
    const part3d::bnd_type local_bnd )
{
    const int3 ntiles = make_int3( part.local_ntiles.x, part.local_ntiles.y, part.local_ntiles.z );
    const int3 lim    = make_int3( part.tile_dims.x, part.tile_dims.y, part.tile_dims.z );

    /// @brief [shared] offsets in target buffer, for each of the 27 target tiles
    __shared__ int _dir_offset[ ndir ];

    /// @brief [shared] index of particle used to fill hole
    __shared__ int _c;

    const int  tile_id  = blockIdx.x;
    const int3 tile_idx = part3d::tile_coords( tile_id, ntiles );

    int const old_offset         = part.tile_offset[ tile_id ];
    int const * __restrict__ npt = &sort.npt[ ndir * tile_id ];

    int3 const * __restrict__ ix = &part.ix[ old_offset ];

    int const * __restrict__ idx = &sort.idx[ old_offset ];
    int const nidx               = sort.nidx[ tile_id ];

    int const new_offset = tmp.tile_offset[ tile_id ];
    int const new_np     = sort.new_np[ tile_id ];

    // Number of particles staying in tile
    const int n0 = npt[ local_dir ];

    // Number of particles staying in the tile that need to be copied to temp
    // memory because the tile position in memory has shifted
    int nshift;
    if ( new_offset >= old_offset ) {
        // Buffer has shifted right, copy particles left behind to end of buffer
        nshift = new_offset - old_offset;
    } else {
        // Buffer has shifted left, attempt to fill initial space with particles
        // coming from other tiles, use additional particles from end of buffer
        // if needed
        nshift = ( old_offset + n0 ) - ( new_offset + new_np );
        if ( nshift < 0 ) nshift = 0;
    }
    
    // At most n0 particles will be shifted
    if ( nshift > n0 ) nshift = n0;

    // Reserve space in the tmp array for shifted particles
    if ( gpu::block::thread_rank() == 0 ) {
        _dir_offset[ local_dir ] = new_offset + 
            gpu::device::atomic_fetch_add( & tmp.tile_np[ tile_id ], nshift );
        
        // First candidate to fill holes
        _c = n0;
    }

    // Reserve space in the tmp array for outgoing particles
    for( int i = gpu::block::thread_rank(); i < ndir; i += gpu::block::num_threads() ) {
        if ( i != local_dir ) {
            int off = -1;
            const int n = npt[ i ];
            if ( n > 0 ) {
                int dx, dy, dz;
                part3d::edge_shift_dir( i, dx, dy, dz );
                const int3 target = make_int3( tile_idx.x + dx, tile_idx.y + dy, tile_idx.z + dz );
                const int target_tid = part3d::tid_coords( target, ntiles, local_bnd );

                // If valid target tile reserve space on tmp. array, otherwise
                // offset is left as invalid (-1) and particles will be dropped
                if ( target_tid >= 0 ) {
                    off = tmp.tile_offset[ target_tid ] + 
                          gpu::device::atomic_fetch_add( & tmp.tile_np[ target_tid ], n );
                }
            }
            _dir_offset[i] = off;
        } 
    }

    gpu::block::sync();

    // Copy particles moving away from tile and fill holes
    for( int i = gpu::block::thread_rank(); i < nidx; i += gpu::block::num_threads() ) {
        
        const int k = idx[i];

        particle_t p = part.load( old_offset + k );
        
        const int xcross = ( p.ix.x >= lim.x ) - ( p.ix.x < 0 );
        const int ycross = ( p.ix.y >= lim.y ) - ( p.ix.y < 0 );
        const int zcross = ( p.ix.z >= lim.z ) - ( p.ix.z < 0 );

        const int dir = part3d::edge_dir_shift( xcross, ycross, zcross );

        // Check if particle crossed into a valid neighbor
        if ( _dir_offset[dir] >= 0 ) {        

            // _dir_offset[] includes the offset in the global tmp particle buffer
            const int l = gpu::block::atomic_fetch_add( & _dir_offset[dir], 1 );

            // Correct positions - ix is ok for new tile
            p.ix.x -= xcross * lim.x;
            p.ix.y -= ycross * lim.y;
            p.ix.z -= zcross * lim.z;

            tmp.store( l, p );
        }

        // Fill hole if needed
        if ( k < n0 ) {
            int c, invalid;

            do {
                c = gpu::block::atomic_fetch_add( &_c, 1 );
                const int3 ic = ix[c];
                invalid = ( ic.x < 0 ) || ( ic.x >= lim.x ) || 
                          ( ic.y < 0 ) || ( ic.y >= lim.y ) ||
                          ( ic.z < 0 ) || ( ic.z >= lim.z );
            } while (invalid);

            part.store( old_offset + k, part.load( old_offset + c ) );
        }
    }

    gpu::block::sync();

    // At this point all particles up to n0 are correct

    // Copy particles that need to be shifted
    // We've reserved space for nshift particles earlier
    const int new_idx = _dir_offset[ local_dir ];

    if ( new_offset >= old_offset ) {
        // Copy from beginning of buffer
        for( int i = gpu::block::thread_rank(); i < nshift; i += gpu::block::num_threads() ) {
            tmp.store( new_idx + i, part.load( old_offset + i ) );
        }

    } else {
        // Copy from end of buffer
        const int old_idx = n0 - nshift;
        for( int i = gpu::block::thread_rank(); i < nshift; i += gpu::block::num_threads() ) {
            tmp.store( new_idx + i, part.load( old_offset + old_idx + i ) );
        }
    }

    // Store current number of local particles
    // These are already in the correct position in global buffer
    if ( gpu::block::thread_rank() == 0 ) {
        part.tile_np[ tile_id ] = n0 - nshift;
    }
}

/**
 * @brief Copies incoming particles from the temporary buffer to the main
 *        buffer
 * 
 * @note One block per local tile. After this kernel the local tiles of the
 *       main buffer are fully sorted (particles from other nodes are added
 *       later).
 * 
 * @param data      (in/out) Main particle data
 * @param tmp       (in) Temporary particle data
 */
__global__ __launch_bounds__(opt_copy_in_block)
void copy_in(
    particles_view data,
    particles_view tmp )
{
    const int tile_id = blockIdx.x;

    const int old_offset = data.tile_offset[ tile_id ];
    const int old_np     = data.tile_np[ tile_id ];

    const int new_offset = tmp.tile_offset[ tile_id ];
    const int tmp_np     = tmp.tile_np[ tile_id ];

    // Notice that we are already working with the new offset

    if ( new_offset >= old_offset ) {

        // Add particles to the end of the buffer
        for( int i = gpu::block::thread_rank(); i < tmp_np; i += gpu::block::num_threads() ) {
            data.store( new_offset + old_np + i, tmp.load( new_offset + i ) );
        }

    } else {

        // Add particles to the beginning of buffer
        int np0 = old_offset - new_offset;
        if ( np0 > tmp_np ) np0 = tmp_np;
        
        for( int i = gpu::block::thread_rank(); i < np0; i += gpu::block::num_threads() ) {
            data.store( new_offset + i, tmp.load( new_offset + i ) );
        }

        // If any particles left, add particles to the end of the buffer
        for( int i = np0 + gpu::block::thread_rank(); i < tmp_np; i += gpu::block::num_threads() ) {
            data.store( new_offset + old_np + i, tmp.load( new_offset + i ) );
        }
    }

    gpu::block::sync();

    // Store the new offset and number of particles
    if ( gpu::block::thread_rank() == 0 ) {
        data.tile_np[ tile_id ]     = old_np + tmp_np;
        data.tile_offset[ tile_id ] = new_offset;
    }
}

/**
 * @brief Copies all particles to their correct tiles in another buffer, in
 *        a single pass
 *
 * @details One block per local tile (blockIdx.x is the tile id). Every
 *          particle in the tile is read once and written once to its final
 *          position in `tmp`:
 *
 *          - Space for each of the 27 possible destinations (including the
 *            tile itself) is reserved up front in `tmp` with a single global
 *            atomic per destination, using the counts from `bnd_check()`
 *            (`sort.npt`).
 *          - Particles staying in the tile get their position using a
 *            warp-aggregated reservation (ballot + popc), so there is only
 *            1 shared memory atomic per warp, and particles from the same
 *            warp are stored contiguously and in their original order.
 *          - Particles leaving the tile use a shared memory atomic per
 *            particle. Their cell index is corrected for the new tile.
 *            Particles leaving the node are stored in the edge tiles of
 *            `tmp`, exactly as in `copy_out()`. Particles crossing a
 *            non-communicating, non-periodic boundary are dropped.
 *
 *          The source buffer is not modified, and `sort.idx` / `sort.nidx`
 *          are not used.
 *
 * @note    Requires a 1D block whose size is a multiple of the warp size.
 *
 * @param data      (in)  Particle data
 * @param tmp       (out) Temporary particle buffer (has new offsets, and
 *                  tile_np set to 0)
 * @param sort      (in)  Sort data (number of particles moving in each
 *                  direction)
 * @param local_bnd (in)  Information on local node boundaries
 */
__global__ __launch_bounds__(opt_copy_sorted_block)
void copy_sorted( 
    particles_view data,
    particles_view tmp,
    const particle_sort_view sort,
    const part3d::bnd_type local_bnd )
{
    static_assert( opt_copy_sorted_block % gpu::warp_size == 0, 
        "copy_sorted block size must be a multiple of the warp size" );
    
    const int3 ntiles    = make_int3( data.local_ntiles.x, data.local_ntiles.y, data.local_ntiles.z );
    const int3 tile_dims = make_int3( data.tile_dims.x, data.tile_dims.y, data.tile_dims.z );

    /// @brief [shared] offsets in target buffer, for each of the 27 target tiles
    __shared__ int _dir_offset[ ndir ];

    const int  tile_id  = blockIdx.x;
    const int3 tile_idx = part3d::tile_coords( tile_id, ntiles );

    const int offset = data.tile_offset[ tile_id ];
    const int np     = data.tile_np[ tile_id ];

    /// @brief Number of particles moving in each direction (npt[local_dir] is staying)
    const int * __restrict__ npt = &sort.npt[ ndir * tile_id ];

    // Reserve space on new buffer for all 27 directions (including local_dir)
    for( int i = gpu::block::thread_rank(); i < ndir; i += gpu::block::num_threads() ) {
        const int n = npt[i];
        int off = -1;
        if ( n > 0 ) {
            int dx, dy, dz;
            part3d::edge_shift_dir( i, dx, dy, dz );
            const int3 target = make_int3( tile_idx.x + dx, tile_idx.y + dy, tile_idx.z + dz );
            const int target_tid = part3d::tid_coords( target, ntiles, local_bnd );

            // If valid target tile reserve space on tmp. array, otherwise
            // offset is left as invalid (-1) and particles will be dropped
            if ( target_tid >= 0 ) {
                off = tmp.tile_offset[ target_tid ] + 
                      gpu::device::atomic_fetch_add( & tmp.tile_np[ target_tid ], n );
            }
        }
        _dir_offset[i] = off;
    }

    gpu::block::sync();

    const int      lane        = gpu::warp::thread_rank();
    // mask with all lanes < current lane set to 1
    const unsigned lanemask_lt = ( 1u << lane ) - 1;

    // Note: the loop bound is uniform across the block so that all warp
    // lanes are always active for the gpu::warp::ballot / __shfl_sync calls
    for( int i0 = 0; i0 < np; i0 += gpu::block::num_threads() ) {
        const int i = i0 + gpu::block::thread_rank();
        const bool valid = ( i < np );

        particle_t p;
        int xcross = 0, ycross = 0, zcross = 0;
        
        if ( valid ) {
            p = data.load( offset + i );
            xcross = ( p.ix.x >= tile_dims.x ) - ( p.ix.x < 0 );
            ycross = ( p.ix.y >= tile_dims.y ) - ( p.ix.y < 0 );
            zcross = ( p.ix.z >= tile_dims.z ) - ( p.ix.z < 0 );
        }

        const bool stay = valid && ( xcross == 0 ) && ( ycross == 0 ) && ( zcross == 0 );

        // Particles staying in tile - warp aggregated reservation
        const unsigned mask = gpu::warp::ballot( stay );
        if ( mask ) {   // warp uniform - all lanes will be active
            int base = 0;
            if ( lane == 0 ) 
                base = gpu::block::atomic_fetch_add( &_dir_offset[ local_dir ], __popc( mask ) );

            const int l = __shfl_sync( gpu::full_mask, base, 0 ) + __popc( mask & lanemask_lt );

            if ( stay ) tmp.store( l, p );
        }

        // Particles leaving the tile
        if ( valid && ! stay ) {
            const int dir = part3d::edge_dir_shift( xcross, ycross, zcross );

            // Check if particle crossed into a valid neighbor
            if ( _dir_offset[dir] >= 0 ) {

                // _dir_offset[] includes the offset in the global tmp particle buffer
                const int l = gpu::block::atomic_fetch_add( & _dir_offset[dir], 1 );

                // Correct positions - ix is ok for new tile
                p.ix.x -= xcross * tile_dims.x;
                p.ix.y -= ycross * tile_dims.y;
                p.ix.z -= zcross * tile_dims.z;

                tmp.store( l, p );
            }
        }
    }
}

} // namespace kernel

void copy_out( particles_view data, particles_view tmp, const particle_sort_view sort,
    const part3d::bnd_type local_bnd )
{
    dim3 grid( part3d::local_tiles( data.local_ntiles ) );
    auto block = opt_copy_out_block;
    kernel::copy_out <<< grid, block >>> ( data, tmp, sort, local_bnd );
}

void copy_in( particles_view data, particles_view tmp )
{
    dim3 grid( part3d::local_tiles( data.local_ntiles ) );
    auto block = opt_copy_in_block;
    kernel::copy_in <<< grid, block >>> ( data, tmp );
}

void copy_sorted( particles_view data, particles_view tmp, const particle_sort_view sort,
    const part3d::bnd_type local_bnd )
{
    dim3 grid( part3d::local_tiles( data.local_ntiles ) );
    auto block = opt_copy_sorted_block;
    kernel::copy_sorted <<< grid, block >>> ( data, tmp, sort, local_bnd );
}

// -----------------------------------------------------------------------------
// Particle exchange between nodes
// -----------------------------------------------------------------------------

void particles::irecv_msg( particle_sort & sort, part3d::particle_message & recv ) {

    /// @brief Total size (bytes) of data to be received
    uint32_t total_size = 0;

    // Copy msg_np from device memory
    gpu::device::memcpy_tohost( sort.recv.h_msg_np, sort.recv.d_msg_np, ndir );

    // Set individual message sizes
    for( int i = 0; i < ndir; i++ ) {
        if ( i != local_dir ) {
            recv.size[i] = sort.recv.h_msg_np[i] * particle_size();
            total_size += recv.size[i];
        } else {
            recv.size[i] = 0;
        }
    }

    // Grow message buffer if need be
    recv.check_buffer( total_size );

    // Start receive
    recv.irecv();

    // Position of each incoming edge tile in the messages (in particles,
    // relative to the start of the receive buffer). Edge tiles are grouped
    // by direction, in the same order as the messages, so this is a single
    // scan over all edge tiles. Overlaps with the incoming messages.
    if ( total_size > 0 ) {
        gpu::check_err(
            cub::DeviceScan::ExclusiveSum( scan_tmp, scan_tmp_bytes, sort.recv.buffer, sort.recv.offset,
                part3d::msg_tiles( local_ntiles ) ),
            "Message offset scan failed" );
    }
}

namespace kernel {

/**
 * @brief Packs the particles in the edge tiles of `tmp` into the send
 *        message buffer
 * 
 * @note    Launch with grid( msg_tiles ), one block per edge tile
 * 
 * @details The position of each edge tile in the messages is taken from the
 *          tile offsets of `tmp` (set by update_tile_info()): edge tiles are
 *          grouped by direction in the same order as the messages, and hold
 *          exactly the particles being sent.
 *
 * @param tmp           Temporary particle buffer (particles leaving the node
 *                      are in the edge tiles)
 * @param send_buffer   Message send buffer (all messages)
 * @param send_msg_np   Number of particles per message
 */
__global__
void pack_msg( particles_view tmp, uint8_t * __restrict__ send_buffer, int const * __restrict__ send_msg_np ) {

    const int3 ntiles = make_int3( tmp.local_ntiles.x, tmp.local_ntiles.y, tmp.local_ntiles.z );
    const int nlocal  = ntiles.x * ntiles.y * ntiles.z;

    /// @brief Tile index in message buffer
    const int msg_idx = blockIdx.x;

    /// @brief Tile position in particle buffer
    const int source_tid = nlocal + msg_idx;

    /// @brief Number of particles to be sent from this tile
    const int send_np = tmp.tile_np[ source_tid ];

    // If any particles are sent from this tile (uniform across the block)
    if ( send_np > 0 ) {
        /// @brief message direction
        const int dir = part3d::edge_tile_dir( msg_idx, ntiles );

        /// @brief Position of the first edge tile of this direction in tmp
        const int dir_tid = nlocal + part3d::edge_tile_start( dir, ntiles );

        /// @brief Offset of this direction's message (in particles)
        const int dir_offset = tmp.tile_offset[ dir_tid ] - tmp.tile_offset[ nlocal ];

        /// @brief Offset of this tile inside the message (in particles)
        const int msg_buffer_off = tmp.tile_offset[ source_tid ] - tmp.tile_offset[ dir_tid ];

        uint8_t * msg_buffer = &send_buffer[ dir_offset * particles::particle_size() ];
        const packed_offsets dst( msg_buffer_off, send_msg_np[ dir ] );

        tmp.pack( msg_buffer, dst, tmp.tile_offset[ source_tid ], send_np );
    }
}

/**
 * @brief Unpacks the received particle data into the local tiles
 * 
 * @note Launch with grid( msg_tiles ), one block per incoming edge tile.
 *       Several edge tiles may write to the same local tile (edges and
 *       corners of the local tile grid)
 * 
 * @param data              Particle data
 * @param recv_buffer       Message receive buffer (all messages)
 * @param recv_msg_np       Number of particles per message
 * @param recv_tile_np      Number of particles per incoming edge tile
 * @param recv_tile_off     Position of each incoming edge tile in the
 *                          messages (exclusive scan of recv_tile_np)
 */
__global__
void unpack_msg( particles_view data, 
    uint8_t const * __restrict__ recv_buffer, 
    int const * __restrict__ recv_msg_np,
    int const * __restrict__ recv_tile_np,
    int const * __restrict__ recv_tile_off ) {

    const int3 ntiles = make_int3( data.local_ntiles.x, data.local_ntiles.y, data.local_ntiles.z );

    /// @brief tile index in message array
    const int msg_idx = blockIdx.x;

    /// @brief number of particles received on this tile
    const int recv_np = recv_tile_np[ msg_idx ];

    // If any particles received in this tile (uniform across the block)
    if ( recv_np > 0 ) {

        /// @brief message direction
        const int dir = part3d::edge_tile_dir( msg_idx, ntiles );

        /// @brief First edge tile of this direction
        const int dir_start = part3d::edge_tile_start( dir, ntiles );

        /// @brief target tile on particle buffer
        const int target_tid = part3d::local_edge_tid( dir, msg_idx - dir_start, ntiles );

        // Reserve space in the target tile
        __shared__ int tgt_offset;
        if ( gpu::block::thread_rank() == 0 ) {
            tgt_offset = data.tile_offset[ target_tid ] + 
                gpu::device::atomic_fetch_add( &data.tile_np[ target_tid ], recv_np );
        }
        gpu::block::sync();

        /// @brief Offset of this direction's message (in particles)
        const int dir_offset = recv_tile_off[ dir_start ];

        /// @brief Offset of this tile inside the message (in particles)
        const int msg_buffer_off = recv_tile_off[ msg_idx ] - dir_offset;

        uint8_t const * msg_buffer = &recv_buffer[ dir_offset * particles::particle_size() ];
        const packed_offsets src( msg_buffer_off, recv_msg_np[ dir ] );

        data.unpack( msg_buffer, src, tgt_offset, recv_np );
    }
}

} // namespace kernel

void particles::isend_msg( particles & tmp, particle_sort & sort, part3d::particle_message & send ) {

    /// @brief Total number of particles being sent
    uint32_t send_np = 0;

    // Copy msg_np from device memory
    gpu::device::memcpy_tohost( sort.send.h_msg_np, sort.send.d_msg_np, ndir );

    // Get message sizes
    for( int i = 0; i < ndir; i++ ) {
        if ( i != local_dir ) {
            send.size[i] = sort.send.h_msg_np[i] * particle_size();
            send_np += sort.send.h_msg_np[i];
        } else {
            send.size[i] = 0;
        }
    }

    if ( send_np > 0 ) {
        // Check if msg buffer is large enough
        send.check_buffer( send_np * particle_size() );

        // Pack data
        dim3 grid( part3d::msg_tiles( tmp.local_ntiles ) );
        dim3 block( 256 );
        kernel::pack_msg <<< grid, block >>> ( tmp.view(), send.buffer, sort.send.d_msg_np );
        gpu::device::sync();
    }

    // Start sending messages
    send.isend();
}

void particles::unpack_msg( particle_sort & sort, part3d::particle_message & recv ) {
    if ( recv.buffer != nullptr ) {
        dim3 grid( part3d::msg_tiles( local_ntiles ) );
        dim3 block( 256 );
        kernel::unpack_msg <<< grid, block >>> ( 
            view(),                 // Particle data
            recv.buffer,            // Message receive buffer (all messages)
            sort.recv.d_msg_np,     // Number of received particles per message
            sort.recv.buffer,       // Number of received particles per edge tile
            sort.recv.offset        // Position of each edge tile in the messages
        );
    }
}

void particles::tile_sort( particles & tmp, particle_sort & sort, const int * extra ) {

    // Reset sort data
    sort.reset();

    // Get new number of particles per tile
    bnd_check( view(), sort.view(), local_bnd );

    // Exchange number of particles in edge tiles
    sort.exchange_np();

    // Post particle data receives
    irecv_msg( sort, recv );

    // Get new offsets, including:
    // - Incoming particles from other nodes
    // - New particles that will be injected (if any)
    const uint32_t total_np = update_tile_info( tmp.view(), sort, dev_tmp_uint32, scan_tmp, scan_tmp_bytes, extra );

    if ( total_np > max_part || total_np > tmp.max_part ) { 

        // Grow tmp particle buffer (tile_offset / tile_np are preserved)
        tmp.grow_buffer( total_np );

        // Copy all particles to correct tiles in tmp buffer. Particles
        // leaving the node are placed in the edge tiles of tmp
        copy_sorted( view(), tmp.view(), sort.view(), local_bnd );

        // Pack particle data and start sending (from tmp edge tiles)
        isend_msg( tmp, sort, send );

        // Swap buffers, *this now holds the sorted data and new tile info
        swap_buffers( *this, tmp );

        // Grow tmp particle buffer for future use (old data is discarded)
        tmp.grow_buffer( max_part );

        // sort.idx is indexed by particle buffer position, so it must also
        // be able to hold max_part values for the next bnd_check()
        sort.check_buffer( max_part );

    } else {
        // Copy outgoing particles (and particles needing shifting) to staging area
        copy_out( view(), tmp.view(), sort.view(), local_bnd );

        // Pack particle data and start sending
        isend_msg( tmp, sort, send );

        // Copy local particles from staging area into final positions in particle buffer
        copy_in( view(), tmp.view() );
    }

    // Wait for receive messages to complete
    recv.wait();

    // Unpack received data
    unpack_msg( sort, recv );

    // Wait for sends to complete
    send.wait();

    // For debug only, remove from production code
    // validate( "after tile_sort" );
}

void particles::tile_sort( const int * extra ) {
    // Create temporary buffers
    particles tmp( global_ntiles, tile_dims, max_part, parallel, periodic );
    particle_sort sort( local_ntiles, max_part, parallel, periodic );

    tile_sort( tmp, sort, extra );
}

}
