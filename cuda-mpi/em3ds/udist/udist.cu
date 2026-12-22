#include "part3d/particles.hpp"
#include "part3d/particles_q.hpp"
#include "udist.hpp"
#include "util/random.cuh"

#include "util/hash.hpp"

namespace em3ds {

namespace kernel {

constexpr uint32_t udist_rnd_tag = "udist rnd tag"_hash;

template< class V >
__global__
void none( V const part ) {

    const uint3 tile_idx = { blockIdx.x, blockIdx.y, blockIdx.z };
    const int   tile_id  = ( tile_idx.z * part.local_ntiles.y + tile_idx.y ) * part.local_ntiles.x + tile_idx.x;

    const auto  tile_off = part.tile_offset[ tile_id ];
    const auto  tile_np  = part.tile_np[ tile_id ];

    float3 * __restrict__ const u  = &part.u[ tile_off ];

    for( auto i = gpu::block::thread_rank(); i < tile_np; i += gpu::block::num_threads() )
        u[i] = make_float3( 0, 0, 0 );
}

} // namespace kernel

/**
 * @brief Sets none(0 temperature, 0 fluid) u distribution
 * 
 * @param part  Particle data
 */
template< class P >
void udist_none_set( udist::none const & d, P & part, unsigned int seed ) {

    auto ntiles = part.get_local_ntiles();
    dim3 grid( ntiles.x, ntiles.y, ntiles.z );
    dim3 block( 64 );

    kernel::none <<< grid, block >>> ( part.view() );
}

namespace kernel {

template< class V >
__global__
void cold( V const part, const float3 ufl ) {

    const uint3 tile_idx = { blockIdx.x, blockIdx.y, blockIdx.z };
    const int   tile_id  = ( tile_idx.z * part.local_ntiles.y + tile_idx.y ) * part.local_ntiles.x + tile_idx.x;
    
    const auto  tile_off = part.tile_offset[ tile_id ];
    const auto  tile_np  = part.tile_np[ tile_id ];

    float3 * __restrict__ const u  = &part.u[ tile_off ];

    for( auto i = gpu::block::thread_rank(); i < tile_np; i += gpu::block::num_threads() )
        u[i] = ufl;
}

} // namespace kernel

/**
 * @brief Sets cold(0 temperatures) u distribution
 * 
 * @param part  Particle data
 */
template< class P >
void udist_cold_set( udist::cold const & d, P & part, unsigned int seed ) {

    auto ntiles = part.get_local_ntiles();
    dim3 grid( ntiles.x, ntiles.y, ntiles.z );
    dim3 block( 64 );

    kernel::cold <<< grid, block >>> ( part.view(), d.ufl );
}

namespace kernel {

template< class V >
__global__
void thermal( V const part, uint2 rnd_key, const float3 uth, const float3 ufl ) {

    const uint3 tile_idx = { blockIdx.x, blockIdx.y, blockIdx.z };
    const int   tile_id  = ( tile_idx.z * part.local_ntiles.y + tile_idx.y ) * part.local_ntiles.x + tile_idx.x;
    
    const auto  tile_off = part.tile_offset[ tile_id ];
    const auto  tile_np  = part.tile_np[ tile_id ];

    float3 * __restrict__ const u  = &part.u[ tile_off ];

    // Initialize random state variables
    uint3 global_tile = make_uint3( 
        part.local_tile_start.x + tile_idx.x,
        part.local_tile_start.y + tile_idx.y,
        part.local_tile_start.z + tile_idx.z
    );
    int global_tile_id = ( global_tile.z * part.global_ntiles.y + global_tile.y ) * part.global_ntiles.x + global_tile.x;

    for( auto i = gpu::block::thread_rank(); i < tile_np; i += gpu::block::num_threads() ) {
        // Use particle index in the random counter, next particle will use a different counter
        const uint4 rnd_ctr = make_uint4( i, global_tile_id, 0, udist_rnd_tag );
        // Generate 4 random deviates from 1 prng call
        const float4 norm = zrandom::rand_norm4_f(rnd_ctr, rnd_key );
        u[i] = make_float3(
            ufl.x + uth.x * norm.x,
            ufl.y + uth.y * norm.y,
            ufl.z + uth.z * norm.z
        );
    }
}

}

/**
 * @brief Sets momentum of all particles in object using uth / ufl
 * 
 */
template< class P >
void udist_thermal_set( udist::thermal const & d, P & part, unsigned int seed ) {

    uint2 rnd_key = make_uint2( 12345 + seed, 67890 );

    auto ntiles = part.get_local_ntiles();
    dim3 grid( ntiles.x, ntiles.y, ntiles.z );
    dim3 block( 64 );
    kernel::thermal <<< grid, block >>> ( part.view(), rnd_key, d.uth, d.ufl );
}

namespace kernel {

template< class V >
__global__
void thermal_corr( V const part, uint2 rnd_key, const float3 uth, const float3 ufl, int const npmin )
{
    const uint3 tile_idx = { blockIdx.x, blockIdx.y, blockIdx.z };
    const int   tile_id  = ( tile_idx.z * part.local_ntiles.y + tile_idx.y ) * part.local_ntiles.x + tile_idx.x;
    
    const auto  tile_off = part.tile_offset[ tile_id ];
    const auto  tile_np  = part.tile_np[ tile_id ];

    const auto ystride = part.tile_dims.x;
    const auto zstride = part.tile_dims.x * part.tile_dims.y;

    float3 * __restrict__ const u  = &part.u [ tile_off ];
    int3   * __restrict__ const ix = &part.ix[ tile_off ];

    // Initialize random state variables
    uint3 global_tile = make_uint3( 
        part.local_tile_start.x + tile_idx.x,
        part.local_tile_start.y + tile_idx.y,
        part.local_tile_start.z + tile_idx.z
    );
    int global_tile_id = ( global_tile.z * part.global_ntiles.y + global_tile.y ) * part.global_ntiles.x + global_tile.x;

    // Get shared memory addresses
    char * const block_shm = gpu::block::shared_mem<char>();

    ///@brief Buffer size (number of cells)
    auto const bsize = part.tile_dims.x * part.tile_dims.y * part.tile_dims.z;
    int * const __restrict__ npcell   = reinterpret_cast<int*>    ( & block_shm[0] );
    float3 * const __restrict__ fluid = reinterpret_cast<float3*> ( & npcell[ bsize ] );

    for( auto idx = gpu::block::thread_rank(); idx < bsize; idx += gpu::block::num_threads() ) {
        fluid[idx] = make_float3( 0, 0, 0 );
        npcell[idx] = 0;
    }

    gpu::block::sync();

    for( auto i = gpu::block::thread_rank(); i < tile_np; i += gpu::block::num_threads() ) {
        // Use particle index in the random counter, next particle will use a different counter
        const uint4 rnd_ctr = make_uint4( i, global_tile_id, 0, udist_rnd_tag );
        // Generate 4 random deviates from 1 prng call
        const float4 norm = zrandom::rand_norm4_f(rnd_ctr, rnd_key );

        // Thermal part only; ufl is added after the correction
        float3 upart = make_float3(
            uth.x * norm.x,
            uth.y * norm.y,
            uth.z * norm.z
        );

        u[i] = upart;

        int const idx = ix[i].x + ystride * ix[i].y + zstride * ix[i].z;

        gpu::block::atomic_fetch_add( & npcell[idx], 1 );
        gpu::block::atomic_fetch_add( & fluid[idx].x, upart.x );
        gpu::block::atomic_fetch_add( & fluid[idx].y, upart.y );
        gpu::block::atomic_fetch_add( & fluid[idx].z, upart.z );
    }

    gpu::block::sync();

    for( auto idx = gpu::block::thread_rank(); idx < bsize; idx += gpu::block::num_threads() ) {
        if ( npcell[idx] > npmin ) {
            fluid[idx].x /= npcell[idx];
            fluid[idx].y /= npcell[idx];
            fluid[idx].z /= npcell[idx];
        } else {
            fluid[idx] = make_float3( 0, 0, 0 );
        }
    }

    gpu::block::sync();

    // Remove the local fluid fluctuation and restore the temperature:
    // u_i - <u> ~ N( 0, uth^2 (n-1)/n ), so scaling by sqrt( n / (n-1) )
    // gives an exactly N( 0, uth^2 ) marginal again. Cells with npcell <= npmin
    // are left uncorrected (fluid = 0, scale = 1).
    for( auto i = gpu::block::thread_rank(); i < tile_np; i += gpu::block::num_threads() ) {
        int const idx = ix[i].x + ystride * ix[i].y + zstride * ix[i].z;
        int const n   = npcell[idx];
        float const scale = ( n > npmin ) ? sqrtf( float(n) / float(n - 1) ) : 1.0f;
        u[i] = ufl + scale * ( u[i] - fluid[idx] );
    }
}

} // namespace kernel

/**
 * @brief Sets particle momentum correcting local ufl fluctuations
 *
 * @note In each cell with more than npmin particles the sample mean of the
 *       thermal momenta is removed and the remainder rescaled by
 *       sqrt( n / (n-1) ), so that the cell has fluid momentum exactly ufl and
 *       the particle momenta keep the requested uth.
 */
template< class P >
void udist_thermal_corr_set( udist::thermal_corr const & d, P & part, unsigned int seed ) {

    uint2 rnd_key = make_uint2( 12345 + seed, 67890 );

    auto ntiles = part.get_local_ntiles();
    dim3 grid( ntiles.x, ntiles.y, ntiles.z );
    dim3 block( 64 );

    const auto bsize = part.get_tile_dims().x * part.get_tile_dims().y * part.get_tile_dims().z;
    const size_t shm_size = bsize * ( sizeof( float3 ) + sizeof( int ) );
    gpu::block::set_shmem_size( kernel::thermal_corr< decltype( part.view() ) >, shm_size );
    kernel::thermal_corr <<< grid, block, shm_size >>> ( part.view(), rnd_key, d.uth, d.ufl, d.npmin );
}

/*
 * Particle type specific entry points (part3d / part3d_q)
 */
void udist::none::set( part3d::particles & part, float3 const, float3 const, unsigned int seed ) const { udist_none_set( *this, part, seed ); }
void udist::none::set( part3d_q::particles & part, float3 const, float3 const, unsigned int seed ) const { udist_none_set( *this, part, seed ); }

void udist::cold::set( part3d::particles & part, float3 const, float3 const, unsigned int seed ) const { udist_cold_set( *this, part, seed ); }
void udist::cold::set( part3d_q::particles & part, float3 const, float3 const, unsigned int seed ) const { udist_cold_set( *this, part, seed ); }

void udist::thermal::set( part3d::particles & part, float3 const, float3 const, unsigned int seed ) const { udist_thermal_set( *this, part, seed ); }
void udist::thermal::set( part3d_q::particles & part, float3 const, float3 const, unsigned int seed ) const { udist_thermal_set( *this, part, seed ); }

void udist::thermal_corr::set( part3d::particles & part, float3 const, float3 const, unsigned int seed ) const { udist_thermal_corr_set( *this, part, seed ); }
void udist::thermal_corr::set( part3d_q::particles & part, float3 const, float3 const, unsigned int seed ) const { udist_thermal_corr_set( *this, part, seed ); }

} // namespace em3ds
