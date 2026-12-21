#include "core/gpu.cuh"
#include "density.hpp"
#include "util/math.hpp"
#include <cmath>
#include <iostream>

namespace em3ds {

namespace {

/**
 * @brief Thread block size for the injection / counting kernels
 *
 * Enough threads to cover one tile (1 thread per cell), rounded up to a full
 * warp, at most 1024.
 *
 * @param part      Particle data object
 * @return dim3     Block size
 */
dim3 inject_block( part3d::particles & part ) {
    auto const tile_dims = part.get_tile_dims();
    unsigned int nt = roundup<gpu::warp_size>( tile_dims.x * tile_dims.y * tile_dims.z );
    if ( nt > 1024 ) nt = 1024;
    return dim3( nt );
}

/**
 * @brief Grid size for the injection / counting kernels (1 block per local tile)
 *
 * @param part      Particle data object
 * @return dim3     Grid size
 */
dim3 inject_grid( part3d::particles & part ) {
    auto const ntiles = part.get_local_ntiles();
    return dim3( ntiles.x, ntiles.y, ntiles.z );
}

}

namespace kernel {

/**
 * @brief Injection range clipped to a single tile (tile cell coordinates)
 *
 */
struct tile_range {
    /// @brief Lower / upper (inclusive) x cell
    int ri0, ri1;
    /// @brief Lower / upper (inclusive) y cell
    int rj0, rj1;
    /// @brief Lower / upper (inclusive) z cell
    int rk0, rk1;
    /// @brief Number of cells along x
    int row;
    /// @brief Number of cells in an xy plane
    int plane;
    /// @brief Total number of cells
    int vol;
};

/**
 * @brief Clips the (local) injection range to the current tile
 *
 * @param range         Cell range (local, inclusive)
 * @param tile_idx      Tile index (x,y,z)
 * @param tile_dims     Tile dimensions
 * @param r             (out) Clipped range in tile coordinates
 * @return true         Range overlaps the tile
 * @return false        Range does not overlap the tile
 */
__device__
inline bool clip_range(
    bounds_3d<unsigned int> const range, int3 const tile_idx, int3 const tile_dims,
    tile_range & r )
{
    r.ri0 = static_cast<int>( range.x.lower ) - tile_idx.x * tile_dims.x;
    r.ri1 = static_cast<int>( range.x.upper ) - tile_idx.x * tile_dims.x;
    r.rj0 = static_cast<int>( range.y.lower ) - tile_idx.y * tile_dims.y;
    r.rj1 = static_cast<int>( range.y.upper ) - tile_idx.y * tile_dims.y;
    r.rk0 = static_cast<int>( range.z.lower ) - tile_idx.z * tile_dims.z;
    r.rk1 = static_cast<int>( range.z.upper ) - tile_idx.z * tile_dims.z;

    if (( r.ri0 >= tile_dims.x ) || ( r.ri1 < 0 ) ||
        ( r.rj0 >= tile_dims.y ) || ( r.rj1 < 0 ) ||
        ( r.rk0 >= tile_dims.z ) || ( r.rk1 < 0 )) return false;

    if ( r.ri0 < 0 ) r.ri0 = 0;
    if ( r.rj0 < 0 ) r.rj0 = 0;
    if ( r.rk0 < 0 ) r.rk0 = 0;
    if ( r.ri1 >= tile_dims.x ) r.ri1 = tile_dims.x - 1;
    if ( r.rj1 >= tile_dims.y ) r.rj1 = tile_dims.y - 1;
    if ( r.rk1 >= tile_dims.z ) r.rk1 = tile_dims.z - 1;

    r.row = r.ri1 - r.ri0 + 1;
    int const col = r.rj1 - r.rj0 + 1;
    int const lay = r.rk1 - r.rk0 + 1;

    // Empty (inverted) range
    if (( r.row <= 0 ) || ( col <= 0 ) || ( lay <= 0 )) return false;

    r.plane = r.row * col;
    r.vol   = r.plane * lay;
    return true;
}

/**
 * @brief Cell (tile coordinates) corresponding to linear index inside the clipped range
 *
 */
__device__
inline int3 range_cell( tile_range const & r, int const idx ) {
    int const k   = idx / r.plane;
    int const rem = idx - k * r.plane;
    int const j   = rem / r.row;
    int const i   = rem - j * r.row;
    return make_int3( i + r.ri0, j + r.rj0, k + r.rk0 );
}

/**
 * @brief Position of particle (i0,i1,i2) inside the cell, in [-0.5, 0.5)
 *
 */
__device__
inline float3 cell_pos( unsigned const i0, unsigned const i1, unsigned const i2,
    double const dpcx, double const dpcy, double const dpcz ) {

    return make_float3(
        fma( dpcx, i0 + 0.5, -0.5 ),
        fma( dpcy, i1 + 0.5, -0.5 ),
        fma( dpcz, i2 + 0.5, -0.5 )
    );
}

/**
 * @brief Particle-in-cell indices (i0,i1,i2) from the flat index
 *
 */
__device__
inline uint3 ppc_cell( uint3 const ppc, unsigned const ppc_idx ) {
    unsigned const i2  = ppc_idx / ( ppc.x * ppc.y );
    unsigned const rem = ppc_idx - i2 * ( ppc.x * ppc.y );
    unsigned const i1  = rem / ppc.x;
    unsigned const i0  = rem - i1 * ppc.x;
    return make_uint3( i0, i1, i2 );
}

/**
 * @brief Global cell offset of the current tile
 *
 */
__device__
inline int3 tile_shift( part3d::particles_view const & part, int3 const tile_idx ) {
    return make_int3(
        ( static_cast<int>( part.local_tile_start.x ) + tile_idx.x ) * static_cast<int>( part.tile_dims.x ),
        ( static_cast<int>( part.local_tile_start.y ) + tile_idx.y ) * static_cast<int>( part.tile_dims.y ),
        ( static_cast<int>( part.local_tile_start.z ) + tile_idx.z ) * static_cast<int>( part.tile_dims.z )
    );
}

/**
 * @brief Tile index and flat tile id of the current block
 *
 * @note Launch with grid( ntiles.x, ntiles.y, ntiles.z )
 */
__device__
inline int3 block_tile( part3d::particles_view const & part, int & tile_id ) {
    int3 const tile_idx = make_int3( blockIdx.x, blockIdx.y, blockIdx.z );
    tile_id = ( tile_idx.z * static_cast<int>( part.local_ntiles.y ) + tile_idx.y ) *
              static_cast<int>( part.local_ntiles.x ) + tile_idx.x;
    return tile_idx;
}

/**
 * @brief kernel for injecting a uniform plasma density
 *
 * @note Places contiguous particles in different cells. This minimizes memory
 *       collisions when depositing current, especially for very low
 *       temperatures.
 *
 * @param range     Cell range (local) to inject particles in
 * @param ppc       Number of particles per cell
 * @param part      Particle data
 */
__global__
void inject_uniform(
    bounds_3d<unsigned int> range,
    uint3 const ppc,
    part3d::particles_view const part )
{
    int tile_id;
    int3 const tile_idx  = block_tile( part, tile_id );
    int3 const tile_dims = make_int3( part.tile_dims.x, part.tile_dims.y, part.tile_dims.z );

    tile_range r;
    if ( ! clip_range( range, tile_idx, tile_dims, r ) ) return;

    // Number of particles before injection
    int const np = part.tile_np[ tile_id ];

    int const offset = part.tile_offset[ tile_id ];
    int3   * __restrict__ const ix = &part.ix[ offset ];
    float3 * __restrict__ const x  = &part.x[ offset ];
    float3 * __restrict__ const u  = &part.u[ offset ];

    int const np_cell = ppc.x * ppc.y * ppc.z;

    double const dpcx = 1.0 / ppc.x;
    double const dpcy = 1.0 / ppc.y;
    double const dpcz = 1.0 / ppc.z;

    // Total number of particles to inject in tile
    int const total = r.vol * np_cell;

    // All particles are processed in a single flat loop, so that all threads
    // are kept busy even when the injection range is small (e.g. a single
    // cell layer when a moving window advances).
    //
    // The flat index is n = ppc_idx * r.vol + cell_idx, i.e. the
    // particle-in-cell index is the slowest, so that contiguous particles are
    // in different cells
    for( int n = gpu::block::thread_rank(); n < total; n += gpu::block::num_threads() ) {
        int const ppc_idx  = n / r.vol;
        int const cell_idx = n - ppc_idx * r.vol;

        uint3 const pc = ppc_cell( ppc, ppc_idx );

        int const part_idx = np + n;
        ix[ part_idx ] = range_cell( r, cell_idx );
        x[ part_idx ]  = cell_pos( pc.x, pc.y, pc.z, dpcx, dpcy, dpcz );
        u[ part_idx ]  = make_float3( 0, 0, 0 );
    }

    // All threads have read tile_np[ tile_id ] before it is updated
    gpu::block::sync();

    if ( gpu::block::thread_rank() == 0 ) {
        part.tile_np[ tile_id ] = np + total;
    }
}

/**
 * @brief Kernel for counting how many particles will be injected
 *
 * @note Launch with grid(ntiles.x, ntiles.y, ntiles.z) and block(1)
 *
 * @param range     Cell range (local) to inject particles in
 * @param ppc       Number of particles per cell
 * @param part      Particle data
 * @param tile_np   (out) Number of particles to inject per tile
 */
__global__
void np_uniform(
    bounds_3d<unsigned int> range,
    uint3 const ppc,
    part3d::particles_view const part,
    int * tile_np )
{
    int tile_id;
    int3 const tile_idx  = block_tile( part, tile_id );
    int3 const tile_dims = make_int3( part.tile_dims.x, part.tile_dims.y, part.tile_dims.z );

    tile_range r;
    tile_np[ tile_id ] = clip_range( range, tile_idx, tile_dims, r ) ?
                    r.vol * static_cast<int>( ppc.x * ppc.y * ppc.z ) : 0;
}

} // namespace kernel

/**
 * @brief Injects a uniform density profile
 *
 * @param part      Particle data object
 * @param ppc       Number of particles per cell
 * @param dx        Cell size
 * @param ref       Position of the lower corner of the global grid in
 *                  simulation units
 * @param range     Cell range in which to inject
 */
void density::uniform::inject( part3d::particles & part,
    uint3 const ppc, float3 const dx, float3 const ref, bounds_3d<unsigned int> range ) const
{
    kernel::inject_uniform <<< inject_grid( part ), inject_block( part ) >>> (
        range, ppc, part.view()
    );
}

/**
 * @brief Returns number of particles per tile that a uniform profile would inject
 *
 * @param part      Particle data object
 * @param ppc       Number of particles per cell
 * @param dx        Cell size
 * @param ref       Position of the lower corner of the global grid in
 *                  simulation units
 * @param range     Cell range in which to inject
 * @param np        (out) Number of particles to inject per tile
 */
void density::uniform::np_inject( part3d::particles & part,
    uint3 const ppc, float3 const dx, float3 const ref, bounds_3d<unsigned int> range,
    int * np ) const
{
    dim3 block( 1 ); // Use only 1 thread per tile
    kernel::np_uniform<<< inject_grid( part ), block >>> ( range, ppc, part.view(), np );
}

namespace kernel {

/**
 * @brief Selects the coordinate along `dir`
 */
template < coord::cart3d dir >
__device__ inline float dir_pos( int3 const shift, int3 const cell, float3 const pos ) {
    if constexpr ( dir == coord::cart3d::x ) return (shift.x + cell.x) + (pos.x + 0.5);
    if constexpr ( dir == coord::cart3d::y ) return (shift.y + cell.y) + (pos.y + 0.5);
    if constexpr ( dir == coord::cart3d::z ) return (shift.z + cell.z) + (pos.z + 0.5);
}

template < coord::cart3d dir >
struct step_mask {
    /// @brief Step position (normalized to node grid coordinates)
    float step;

    __device__
    int operator()( const int3 shift, const int3 cell, const float3 pos ) const {
        float const t = dir_pos<dir>( shift, cell, pos );
        return (t >= step);
    }
};

template < coord::cart3d dir >
struct slab_mask {
    /// @brief Slab start position (normalized to node grid coordinates)
    float start;
    /// @brief Slab end position (normalized to node grid coordinates)
    float finish;

    __device__
    int operator()( const int3 shift, const int3 cell, const float3 pos ) const {
        float const s = dir_pos<dir>( shift, cell, pos );
        return ( s >= start ) && ( s < finish );
    }
};

struct sphere_mask {
    /// @brief Sphere center in simulation units (relative to ref)
    float3 center;
    /// @brief Square of sphere radius in simulation units
    double r2;
    /// @brief Cell size
    float3 dx;

    __device__
    int operator()( const int3 shift, const int3 cell, const float3 pos ) const {
        double gx = fma((shift.x + cell.x) + (pos.x+0.5),
            static_cast<double>(dx.x),
            -static_cast<double>(center.x));
        double gy = fma((shift.y + cell.y) + (pos.y+0.5),
            static_cast<double>(dx.y),
            -static_cast<double>(center.y));
        double gz = fma((shift.z + cell.z) + (pos.z+0.5),
            static_cast<double>(dx.z),
            -static_cast<double>(center.z));
        return fma( gx, gx, fma( gy, gy, gz*gz ) ) < r2;
    }
};

/**
 * @brief Kernel for injecting particles using a mask profile
 *
 * @details All candidate particles in the tile (cells in range x particles per
 *          cell) are processed in a single flat loop, so that all threads are
 *          kept busy even when the injection range is small (e.g. a single
 *          cell layer when a moving window advances).
 *
 *          The flat candidate index is `n = ppc_idx * r.vol + cell_idx`, i.e.
 *          the particle-in-cell index is the slowest, which matches the
 *          particle ordering of the uniform kernel.
 *
 *          Particle positions in the buffer are deterministic: each injected
 *          particle is stored at the position given by the number of injected
 *          candidates with a lower flat index. This is computed using a
 *          ballot-based block scan: each warp counts its injected particles
 *          with a ballot, warp totals are exchanged through shared memory,
 *          and each warp combines them with 2 warp reductions. Warp totals
 *          are double-buffered, so only 1 block sync per iteration is required.
 *
 * @note    Requires a 1D block with a whole number of warps.
 *
 * @tparam mask_t       Mask type
 * @param mask          Injection mask
 * @param range         Cell range (local) to inject particles in
 * @param ppc           Number of particles per cell
 * @param part          Particle data
 */
template < class mask_t >
__global__
void inject_mask(
    mask_t mask,
    bounds_3d<unsigned int> range,
    const uint3 ppc,
    part3d::particles_view const part )
{
    int tile_id;
    int3 const tile_idx  = block_tile( part, tile_id );
    int3 const tile_dims = make_int3( part.tile_dims.x, part.tile_dims.y, part.tile_dims.z );

    // Block-uniform early exit
    tile_range r;
    if ( ! clip_range( range, tile_idx, tile_dims, r ) ) return;

    // Total number of candidate particles in tile
    int const np_cell = ppc.x * ppc.y * ppc.z;
    int const total   = r.vol * np_cell;

    // Block-uniform early exit (e.g. ppc = 0)
    if ( total == 0 ) return;

    // Number of particles before injection (kept in a register by every thread,
    // all threads update it identically)
    int np = part.tile_np[ tile_id ];

    int const offset =  part.tile_offset[ tile_id ];
    int3   * __restrict__ ix = &part.ix[ offset ];
    float3 * __restrict__ x  = &part.x[ offset ];
    float3 * __restrict__ u  = &part.u[ offset ];

    double const dpcx = 1.0 / ppc.x;
    double const dpcy = 1.0 / ppc.y;
    double const dpcz = 1.0 / ppc.z;

    // Position in global tile array
    int3 const shift = tile_shift( part, tile_idx );

    int const thread_rank = gpu::block::thread_rank();
    int const num_threads = gpu::block::num_threads();

    int const      lane        = gpu::warp::thread_rank();
    int const      warp_id     = gpu::warp::group_rank();
    int const      nwarps      = gpu::block::num_warps();
    unsigned const lanemask_lt = ( 1u << lane ) - 1;

    /// @brief [shared] Number of injected particles per warp (double buffered)
    __shared__ int _warp_np[ 2 ][ gpu::max_warps ];

    // Ensure uniform trip count for all threads
    int const niter = ( total + num_threads - 1 ) / num_threads;

    for( int it = 0; it < niter; it++ ) {
        int const n = it * num_threads + thread_rank;

        int3   cell = make_int3( 0, 0, 0 );
        float3 pos  = make_float3( 0, 0, 0 );
        int    inj  = 0;

        if ( n < total ) {
            // Particle-in-cell index (slowest) and cell index (fastest)
            int const ppc_idx  = n / r.vol;
            int const cell_idx = n - ppc_idx * r.vol;

            uint3 const pc = ppc_cell( ppc, ppc_idx );

            pos  = cell_pos( pc.x, pc.y, pc.z, dpcx, dpcy, dpcz );
            cell = range_cell( r, cell_idx );
            inj  = mask( shift, cell, pos );
        }

        // Number of injected particles in this warp
        unsigned const ballot = gpu::warp::ballot( inj );

        // Exchange warp totals. Double buffering makes this safe with a single
        // sync: a warp can only write this buffer again 2 iterations later,
        // after the next iteration's sync, i.e., after all warps are done
        // reading it
        int * const warp_np = _warp_np[ it & 1 ];
        if ( lane == 0 ) warp_np[ warp_id ] = __popc( ballot );
        gpu::block::sync();

        // Lane l holds the total of warp l
        int const v = ( lane < nwarps ) ? warp_np[ lane ] : 0;

        // Injected particles in previous warps, and in the whole block
        int const prev = gpu::warp::reduce_add( ( lane < warp_id ) ? v : 0 );
        int const sum  = gpu::warp::reduce_add( v );

        if ( inj ) {
            int const k = np + prev + __popc( ballot & lanemask_lt );
            ix[ k ] = cell;
            x[ k ]  = pos;
            u[ k ]  = make_float3(0,0,0);
        }

        np += sum;
    }

    // All threads read tile_np[ tile_id ] before the first sync in the loop
    // (niter >= 1), so it is safe to update it here without an additional sync
    if ( thread_rank == 0 )
        part.tile_np[ tile_id ] = np;
}

/**
 * @brief Kernel for counting how many particles will be injected by a mask profile
 *
 * @tparam mask_t       Mask type
 * @param mask          Injection mask
 * @param range         Cell range (local) to inject particles in
 * @param ppc           Number of particles per cell
 * @param part          Particle data
 * @param tile_np       (out) Number of particles to inject per tile
 */
template < class mask_t >
__global__
void np_mask(
    mask_t mask,
    bounds_3d<unsigned int> range,
    const uint3 ppc,
    part3d::particles_view const part, int * tile_np )
{
    int tile_id;
    int3 const tile_idx  = block_tile( part, tile_id );
    int3 const tile_dims = make_int3( part.tile_dims.x, part.tile_dims.y, part.tile_dims.z );

    int const thread_rank = gpu::block::thread_rank();
    int const num_threads = gpu::block::num_threads();

    __shared__ int np_tile;
    if ( thread_rank == 0 ) np_tile = 0;
    gpu::block::sync();

    int inj_np = 0;

    tile_range r;
    if ( clip_range( range, tile_idx, tile_dims, r ) ) {

        double const dpcx = 1.0 / ppc.x;
        double const dpcy = 1.0 / ppc.y;
        double const dpcz = 1.0 / ppc.z;

        int3 const shift = tile_shift( part, tile_idx );

        // No collectives inside this loop, so a non-uniform trip count is fine
        for( int idx = thread_rank; idx < r.vol; idx += num_threads ) {
            int3 const cell = range_cell( r, idx );
            for( unsigned i2 = 0; i2 < ppc.z; i2++ ) {
                for( unsigned i1 = 0; i1 < ppc.y; i1++ ) {
                    for( unsigned i0 = 0; i0 < ppc.x; i0++ ) {
                        float3 const pos = cell_pos( i0, i1, i2, dpcx, dpcy, dpcz );
                        inj_np += mask( shift, cell, pos );
                    }
                }
            }
        }
    }

    // Called by every thread in the block
    inj_np = gpu::warp::reduce_add( inj_np );
    if ( gpu::warp::thread_rank() == 0 ) {
        gpu::block::atomic_fetch_add( &np_tile, inj_np );
    }
    gpu::block::sync();

    if ( thread_rank == 0 )
        tile_np[ tile_id ] = np_tile;
}

}

namespace {

/**
 * @brief Launches inject_mask() (np == nullptr) or np_mask() (np != nullptr)
 *
 */
template< class mask_t >
void launch_mask( mask_t const & mask, part3d::particles & part, uint3 const ppc,
    bounds_3d<unsigned int> const range, int * np )
{
    dim3 const grid  = inject_grid( part );
    dim3 const block = inject_block( part );
    if ( np ) {
        kernel::np_mask <<< grid, block >>> ( mask, range, ppc, part.view(), np );
    } else {
        kernel::inject_mask <<< grid, block >>> ( mask, range, ppc, part.view() );
    }
}

/**
 * @brief Step profile injection / counting
 *
 */
void step_launch( coord::cart3d const dir, float const pos, part3d::particles & part,
    uint3 const ppc, float3 const dx, float3 const ref, bounds_3d<unsigned int> const range, int * np )
{
    switch( dir ) {
    case( coord::cart3d::x ):
        launch_mask( kernel::step_mask<coord::cart3d::x>{ (pos - ref.x) / dx.x }, part, ppc, range, np );
        break;
    case( coord::cart3d::y ):
        launch_mask( kernel::step_mask<coord::cart3d::y>{ (pos - ref.y) / dx.y }, part, ppc, range, np );
        break;
    case( coord::cart3d::z ):
        launch_mask( kernel::step_mask<coord::cart3d::z>{ (pos - ref.z) / dx.z }, part, ppc, range, np );
        break;
    default:
        util::fatal( "Invalid direction for step density profile");
    }
}

/**
 * @brief Slab profile injection / counting
 *
 */
void slab_launch( coord::cart3d const dir, float const begin, float const end, part3d::particles & part,
    uint3 const ppc, float3 const dx, float3 const ref, bounds_3d<unsigned int> const range, int * np )
{
    switch( dir ) {
    case( coord::cart3d::x ):
        launch_mask( kernel::slab_mask<coord::cart3d::x>{ (begin - ref.x) / dx.x, (end - ref.x) / dx.x },
            part, ppc, range, np );
        break;
    case( coord::cart3d::y ):
        launch_mask( kernel::slab_mask<coord::cart3d::y>{ (begin - ref.y) / dx.y, (end - ref.y) / dx.y },
            part, ppc, range, np );
        break;
    case( coord::cart3d::z ):
        launch_mask( kernel::slab_mask<coord::cart3d::z>{ (begin - ref.z) / dx.z, (end - ref.z) / dx.z },
            part, ppc, range, np );
        break;
    default:
        util::fatal( "Invalid direction for slab density profile");
    }
}

}

/**
 * @brief Injects a step density profile
 *
 * @param part      Particle data object
 * @param ppc       Number of particles per cell
 * @param dx        Cell size
 * @param ref       Position of the lower corner of the global grid in
 *                  simulation units
 * @param range     Cell range in which to inject
 */
void density::step::inject( part3d::particles & part,
    uint3 const ppc, float3 const dx, float3 const ref, bounds_3d<unsigned int> range ) const
{
    step_launch( dir, pos, part, ppc, dx, ref, range, nullptr );
}

/**
 * @brief Returns number of particles per tile that a step profile would inject
 *
 * @param np        (out) Number of particles to inject per tile
 */
void density::step::np_inject( part3d::particles & part,
    uint3 const ppc, float3 const dx, float3 const ref, bounds_3d<unsigned int> range,
    int * np ) const
{
    step_launch( dir, pos, part, ppc, dx, ref, range, np );
}

/**
 * @brief Injects a slab density profile
 *
 * @param part      Particle data object
 * @param ppc       Number of particles per cell
 * @param dx        Cell size
 * @param ref       Position of the lower corner of the global grid in
 *                  simulation units
 * @param range     Cell range in which to inject
 */
void density::slab::inject( part3d::particles & part,
    uint3 const ppc, float3 const dx, float3 const ref, bounds_3d<unsigned int> range ) const
{
    slab_launch( dir, begin, end, part, ppc, dx, ref, range, nullptr );
}

/**
 * @brief Returns number of particles per tile that a slab profile would inject
 *
 * @param np        (out) Number of particles to inject per tile
 */
void density::slab::np_inject( part3d::particles & part,
    uint3 const ppc, float3 const dx, float3 const ref, bounds_3d<unsigned int> range,
    int * np ) const
{
    slab_launch( dir, begin, end, part, ppc, dx, ref, range, np );
}

/**
 * @brief Injects a sphere density profile
 *
 * @param part      Particle data object
 * @param ppc       Number of particles per cell
 * @param dx        Cell size
 * @param ref       Position of the lower corner of the global grid in
 *                  simulation units
 * @param range     Cell range in which to inject
 */
void density::sphere::inject( part3d::particles & part,
    uint3 const ppc, float3 const dx, float3 const ref, bounds_3d<unsigned int> range ) const
{
    kernel::sphere_mask const mask { center - ref, radius * radius, dx };
    launch_mask( mask, part, ppc, range, nullptr );
}

/**
 * @brief Returns number of particles per tile that a sphere profile would inject
 *
 * @param np        (out) Number of particles to inject per tile
 */
void density::sphere::np_inject( part3d::particles & part,
    uint3 const ppc, float3 const dx, float3 const ref, bounds_3d<unsigned int> range,
    int * np ) const
{
    kernel::sphere_mask const mask { center - ref, radius * radius, dx };
    launch_mask( mask, part, ppc, range, np );
}

} // namespace em3ds
