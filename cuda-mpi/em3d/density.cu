#include "core/gpu.cuh"
#include "density.hpp"
#include "density_inject.cuh"
#include "util/math.hpp"
#include <cmath>
#include <iostream>

namespace em3d {

namespace kernel {

using density::detail::tile_range;
using density::detail::clip_range;
using density::detail::range_cell;
using density::detail::cell_pos;
using density::detail::ppc_cell;
using density::detail::block_tile;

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
 * @param q_ref     Reference particle charge (individual charge only)
 */
template< class V >
__global__
void inject_uniform(
    bounds_3d<unsigned int> range,
    uint3 const ppc,
    V const part,
    float const q_ref )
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
        if constexpr ( has_charge< V > ) part.q[ offset + part_idx ] = q_ref;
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
template< class V >
__global__
void np_uniform(
    bounds_3d<unsigned int> range,
    uint3 const ppc,
    V const part,
    int * tile_np )
{
    int tile_id;
    int3 const tile_idx  = block_tile( part, tile_id );
    int3 const tile_dims = make_int3( part.tile_dims.x, part.tile_dims.y, part.tile_dims.z );

    tile_range r;
    tile_np[ tile_id ] = clip_range( range, tile_idx, tile_dims, r ) ?
                    r.vol * static_cast<int>( ppc.x * ppc.y * ppc.z ) : 0;
}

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

} // namespace kernel

namespace {

using density::detail::inject_grid;
using density::detail::inject_block;
using density::detail::launch_mask;

/**
 * @brief Uniform profile injection
 *
 */
template< class P >
void uniform_inject( P & part, uint3 const ppc, bounds_3d<unsigned int> const range, float const q_ref ) {
    kernel::inject_uniform <<< inject_grid( part ), inject_block( part ) >>> (
        range, ppc, part.view(), q_ref
    );
}

/**
 * @brief Uniform profile counting
 *
 */
template< class P >
void uniform_np_inject( P & part, uint3 const ppc, bounds_3d<unsigned int> const range, int * np ) {
    dim3 block( 1 ); // Use only 1 thread per tile
    kernel::np_uniform<<< inject_grid( part ), block >>> ( range, ppc, part.view(), np );
}

/**
 * @brief Step profile injection / counting
 *
 */
template< class P >
void step_launch( coord::cart3d const dir, float const pos, P & part,
    uint3 const ppc, float3 const dx, float3 const ref, bounds_3d<unsigned int> const range, int * np,
    float const q_ref )
{
    switch( dir ) {
    case( coord::cart3d::x ):
        launch_mask( kernel::step_mask<coord::cart3d::x>{ (pos - ref.x) / dx.x }, part, ppc, range, np, q_ref );
        break;
    case( coord::cart3d::y ):
        launch_mask( kernel::step_mask<coord::cart3d::y>{ (pos - ref.y) / dx.y }, part, ppc, range, np, q_ref );
        break;
    case( coord::cart3d::z ):
        launch_mask( kernel::step_mask<coord::cart3d::z>{ (pos - ref.z) / dx.z }, part, ppc, range, np, q_ref );
        break;
    default:
        util::fatal( "Invalid direction for step density profile");
    }
}

/**
 * @brief Slab profile injection / counting
 *
 */
template< class P >
void slab_launch( coord::cart3d const dir, float const begin, float const end, P & part,
    uint3 const ppc, float3 const dx, float3 const ref, bounds_3d<unsigned int> const range, int * np,
    float const q_ref )
{
    switch( dir ) {
    case( coord::cart3d::x ):
        launch_mask( kernel::slab_mask<coord::cart3d::x>{ (begin - ref.x) / dx.x, (end - ref.x) / dx.x },
            part, ppc, range, np, q_ref );
        break;
    case( coord::cart3d::y ):
        launch_mask( kernel::slab_mask<coord::cart3d::y>{ (begin - ref.y) / dx.y, (end - ref.y) / dx.y },
            part, ppc, range, np, q_ref );
        break;
    case( coord::cart3d::z ):
        launch_mask( kernel::slab_mask<coord::cart3d::z>{ (begin - ref.z) / dx.z, (end - ref.z) / dx.z },
            part, ppc, range, np, q_ref );
        break;
    default:
        util::fatal( "Invalid direction for slab density profile");
    }
}

}

/*
 * All profiles share the same arguments:
 *
 * @param part      Particle data object
 * @param ppc       Number of particles per cell
 * @param dx        Cell size
 * @param ref       Position of the lower corner of the global grid in
 *                  simulation units
 * @param range     Cell range in which to inject
 * @param q_ref     (part3d_q inject() only) Reference particle charge
 * @param np        (np_inject() only, out) Number of particles to inject per
 *                  tile
 */

// Uniform

void density::uniform::inject( part3d::particles & part,
    uint3 const ppc, float3 const dx, float3 const ref, bounds_3d<unsigned int> range ) const
{
    uniform_inject( part, ppc, range, 0 );
}

void density::uniform::np_inject( part3d::particles & part,
    uint3 const ppc, float3 const dx, float3 const ref, bounds_3d<unsigned int> range,
    int * np ) const
{
    uniform_np_inject( part, ppc, range, np );
}

void density::uniform::inject( part3d_q::particles & part,
    uint3 const ppc, float3 const dx, float3 const ref, bounds_3d<unsigned int> range,
    float const q_ref ) const
{
    uniform_inject( part, ppc, range, q_ref );
}

void density::uniform::np_inject( part3d_q::particles & part,
    uint3 const ppc, float3 const dx, float3 const ref, bounds_3d<unsigned int> range,
    int * np ) const
{
    uniform_np_inject( part, ppc, range, np );
}

// Step

void density::step::inject( part3d::particles & part,
    uint3 const ppc, float3 const dx, float3 const ref, bounds_3d<unsigned int> range ) const
{
    step_launch( dir, pos, part, ppc, dx, ref, range, nullptr, 0 );
}

void density::step::np_inject( part3d::particles & part,
    uint3 const ppc, float3 const dx, float3 const ref, bounds_3d<unsigned int> range,
    int * np ) const
{
    step_launch( dir, pos, part, ppc, dx, ref, range, np, 0 );
}

void density::step::inject( part3d_q::particles & part,
    uint3 const ppc, float3 const dx, float3 const ref, bounds_3d<unsigned int> range,
    float const q_ref ) const
{
    step_launch( dir, pos, part, ppc, dx, ref, range, nullptr, q_ref );
}

void density::step::np_inject( part3d_q::particles & part,
    uint3 const ppc, float3 const dx, float3 const ref, bounds_3d<unsigned int> range,
    int * np ) const
{
    step_launch( dir, pos, part, ppc, dx, ref, range, np, 0 );
}

// Slab

void density::slab::inject( part3d::particles & part,
    uint3 const ppc, float3 const dx, float3 const ref, bounds_3d<unsigned int> range ) const
{
    slab_launch( dir, begin, end, part, ppc, dx, ref, range, nullptr, 0 );
}

void density::slab::np_inject( part3d::particles & part,
    uint3 const ppc, float3 const dx, float3 const ref, bounds_3d<unsigned int> range,
    int * np ) const
{
    slab_launch( dir, begin, end, part, ppc, dx, ref, range, np, 0 );
}

void density::slab::inject( part3d_q::particles & part,
    uint3 const ppc, float3 const dx, float3 const ref, bounds_3d<unsigned int> range,
    float const q_ref ) const
{
    slab_launch( dir, begin, end, part, ppc, dx, ref, range, nullptr, q_ref );
}

void density::slab::np_inject( part3d_q::particles & part,
    uint3 const ppc, float3 const dx, float3 const ref, bounds_3d<unsigned int> range,
    int * np ) const
{
    slab_launch( dir, begin, end, part, ppc, dx, ref, range, np, 0 );
}

// Sphere

void density::sphere::inject( part3d::particles & part,
    uint3 const ppc, float3 const dx, float3 const ref, bounds_3d<unsigned int> range ) const
{
    kernel::sphere_mask const mask { center - ref, radius * radius, dx };
    launch_mask( mask, part, ppc, range, nullptr );
}

void density::sphere::np_inject( part3d::particles & part,
    uint3 const ppc, float3 const dx, float3 const ref, bounds_3d<unsigned int> range,
    int * np ) const
{
    kernel::sphere_mask const mask { center - ref, radius * radius, dx };
    launch_mask( mask, part, ppc, range, np );
}

void density::sphere::inject( part3d_q::particles & part,
    uint3 const ppc, float3 const dx, float3 const ref, bounds_3d<unsigned int> range,
    float const q_ref ) const
{
    kernel::sphere_mask const mask { center - ref, radius * radius, dx };
    launch_mask( mask, part, ppc, range, nullptr, q_ref );
}

void density::sphere::np_inject( part3d_q::particles & part,
    uint3 const ppc, float3 const dx, float3 const ref, bounds_3d<unsigned int> range,
    int * np ) const
{
    kernel::sphere_mask const mask { center - ref, radius * radius, dx };
    launch_mask( mask, part, ppc, range, np );
}

} // namespace em3d
