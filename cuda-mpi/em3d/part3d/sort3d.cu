/**
 * @file sort3d.cu
 * @brief Temporary data for sorting 3D tiled particle buffers
 * 
 * @note Development version, local to em3d (step 2).
 */

#include "sort3d.hpp"

#include <cub/device/device_scan.cuh>

namespace kernel {

/**
 * @brief Kernel for getting the total number of particles in each message
 *        from the number of particles per edge tile
 * 
 * @note Must be called with a grid size of (3,3,3), one block per direction
 * 
 * @param recv_buffer   Number of particles per incoming edge tile
 * @param recv_msg_np   (out) Number of particles per incoming message
 * @param send_buffer   Number of particles per outgoing edge tile
 * @param send_msg_np   (out) Number of particles per outgoing message
 * @param ntiles        Local number of tiles
 */
__global__
void update_msg_np( 
    int const * const __restrict__ recv_buffer, int * const __restrict__ recv_msg_np, 
    int const * const __restrict__ send_buffer, int * const __restrict__ send_msg_np, 
    const int3 ntiles ) {

    __shared__ int recv_np_dir;
    __shared__ int send_np_dir;
    if ( gpu::block::thread_rank() == 0 ) { recv_np_dir = 0; send_np_dir = 0; }

    // Direction is taken from block ID
    const int dir = ( blockIdx.z * 3 + blockIdx.y ) * 3 + blockIdx.x;

    // id of first edge tile for this direction
    const int start = part3d::edge_tile_start( dir, ntiles );

    // Number of edge tiles in this direction
    const int size  = part3d::edge_ntiles( dir, ntiles );

    gpu::block::sync();

    // Add contribution from all tiles in message
    int recv_np_tmp = 0;
    int send_np_tmp = 0;

    for( int i = gpu::block::thread_rank(); i < size; i+= gpu::block::num_threads() ) {
        send_np_tmp += send_buffer[ start + i ];
        recv_np_tmp += recv_buffer[ start + i ];
    }

    recv_np_tmp = gpu::warp::reduce_add( recv_np_tmp );
    send_np_tmp = gpu::warp::reduce_add( send_np_tmp );

    if ( gpu::warp::thread_rank() == 0 ) {
        gpu::block::atomic_fetch_add( &recv_np_dir, recv_np_tmp );
        gpu::block::atomic_fetch_add( &send_np_dir, send_np_tmp );
    }

    gpu::block::sync();

    // Store result in device memory
    if ( gpu::block::thread_rank() == 0 ) {
        recv_msg_np[ dir ] = recv_np_dir;
        send_msg_np[ dir ] = send_np_dir;
    }
}

} // namespace kernel

part3d::particle_sort::particle_sort( uint3 const ntiles, uint32_t const max_part, 
    const mpi::cart3d & par, const int3 periodic ) :
    max_part( max_part ), ntiles( ntiles )
{
    idx = gpu::device::malloc<int>( max_part );

    // Number of local tiles
    const int local_tiles = part3d::local_tiles( ntiles );

    // Number of edge tiles for messaging
    const int msg_tiles = part3d::msg_tiles( ntiles );

    // Single buffer for all per-tile counters, so they can be zeroed
    // together in reset():
    //   [ new_np (local + msg tiles) | nidx (local tiles) | npt (27 * local tiles) ]
    // new_np must come first, its msg tiles section is used as the
    // send buffer (number of particles leaving node)
    new_np = gpu::device::malloc<int>( counters_size() );
    nidx   = &new_np[ local_tiles + msg_tiles ];
    npt    = &nidx[ local_tiles ];

    // Send buffer
    send.buffer = &new_np[ local_tiles ];
    send.d_msg_np = gpu::device::malloc<int>( ndir );
    send.h_msg_np = gpu::host::malloc<int>( ndir );
    gpu::host::zero( send.h_msg_np, ndir );
    gpu::device::zero( send.d_msg_np, ndir );
    send.total_np = 0;

    // Receive buffer
    recv.buffer = gpu::device::malloc<int>( msg_tiles );
    gpu::device::zero( recv.buffer, msg_tiles );
    recv.d_msg_np = gpu::device::malloc<int>( ndir );
    recv.h_msg_np = gpu::host::malloc<int>( ndir );
    gpu::host::zero( recv.h_msg_np, ndir );
    gpu::device::zero( recv.d_msg_np, ndir );
    recv.total_np = 0;

    // MPI Communicator
    comm = par.get_comm();

    // Neighbor MPI ranks and messages
    for( int dir = 0; dir < ndir; dir++ ) {
        // This will disable messages to self
        neighbor[ dir ] = part3d::dir_neighbor( dir, par, periodic );
        // Initialize messages
        recv.requests[dir] = send.requests[dir] = MPI_REQUEST_NULL;
    }

    // Temporary storage for the device-wide scan of the tile counts
    // (local and edge tiles, plus one element for the total), see
    // update_tile_info()
    scan_tmp_bytes = 0;
    gpu::check_err( 
        cub::DeviceScan::ExclusiveSum( nullptr, scan_tmp_bytes, (int *) nullptr, (int *) nullptr, 
                                       part3d::all_tiles( ntiles ) + 1 ),
        "Unable to get temporary storage size for tile count scan" );
    scan_tmp = gpu::device::malloc<char>( scan_tmp_bytes > 0 ? scan_tmp_bytes : 1 );
}

part3d::particle_sort::~particle_sort() {
    gpu::device::free( (char *) scan_tmp );

    gpu::device::free( send.d_msg_np );
    gpu::device::free( recv.d_msg_np );

    gpu::host::free( send.h_msg_np );
    gpu::host::free( recv.h_msg_np );

    gpu::device::free( recv.buffer );

    // new_np, nidx and npt share the same buffer
    gpu::device::free( new_np );
    gpu::device::free( idx );
}

/**
 * @brief Exchange number of particles in edge tiles
 * 
 */
void part3d::particle_sort::exchange_np() {

    const int3 nt = make_int3( ntiles.x, ntiles.y, ntiles.z );

    // Post receives
    for( int dir = 0; dir < ndir; dir++ ) {
        const int start = part3d::edge_tile_start( dir, nt );
        const int size  = part3d::edge_ntiles( dir, nt );
        if ( neighbor[dir] >= 0 ) {
            MPI_Irecv( &recv.buffer[start], size, MPI_INT, neighbor[dir],
                    source_tag(dir), comm, &recv.requests[dir] );
        } else {
            // No incoming particles from this direction. Clear stale values
            // in case neighbors have changed (see update_neighbors())
            if ( size > 0 ) gpu::device::zero( &recv.buffer[start], size );
            recv.requests[dir] = MPI_REQUEST_NULL;
        }
    }

    // Ensure send data is up to date
    gpu::device::sync();

    // Post sends
    for( int dir = 0; dir < ndir; dir++ ) {
        const int start = part3d::edge_tile_start( dir, nt );
        const int size  = part3d::edge_ntiles( dir, nt );
        if ( neighbor[dir] >= 0 ) {
            MPI_Isend( &send.buffer[start], size, MPI_INT, neighbor[dir],
                    dest_tag(dir), comm, &send.requests[dir] );
        } else {
            send.requests[dir] = MPI_REQUEST_NULL;
        }
    }

    // Wait for receives to complete
    MPI_Waitall( ndir, recv.requests, MPI_STATUSES_IGNORE );

    // update send.msg_np[] and recv.msg_np[]
    dim3 grid( 3, 3, 3 );
    auto block = 32;
    kernel::update_msg_np <<< grid, block >>> ( 
        recv.buffer, recv.d_msg_np,
        send.buffer, send.d_msg_np, 
        nt
    );

    // Wait for sends to complete
    MPI_Waitall( ndir, send.requests, MPI_STATUSES_IGNORE );
}
