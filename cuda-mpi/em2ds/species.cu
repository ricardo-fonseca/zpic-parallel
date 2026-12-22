#include "species.hpp"

#include <vector>
#include <cstddef>
#include <iostream>
#include <string>

#include "core/gpu.cuh"
#include "grid/tiled2d.cuh"
#include "parallel/partition.hpp"
#include "util/memory.cuh"

namespace em2ds {

/**
 * The following values were determined experimentally using a single
 * NVIDIA A100 80GB PCIe board
 * 
 */

/// @brief Minimum number of blocks for the fused push / move / deposit
///        kernel (multiple blocks per tile if the number of tiles is small)
int constexpr opt_fused_min_blocks = 2048;

/**
 * @brief Minimum number of resident blocks per SM for the fused push / move /
 *        deposit kernel (__launch_bounds__), per accumulator type
 *
 * @note The kernel keeps the E and B tiles (2 x 12 bytes per node) and the
 *       current / charge accumulators (4 x 4 x A::planes bytes per node) in
 *       shared memory: 68.6 kB (fixed64) or 49.0 kB (fp32) for 32 x 32 tiles
 *       with guard cells {1,2}, so at most 2 (fixed64) or 3 (fp32) blocks
 *       fit in an A100 SM (164 kB). The block size is set by
 *       species::push_block.
 */
template< class A > constexpr int opt_fused_sm_blocks = 2;
template<> constexpr int opt_fused_sm_blocks<acc::fp32> = 3;

/// @brief Minimum number of blocks for the move / deposit kernel (multiple
///        blocks per tile if the number of tiles is small)
int constexpr opt_move_min_blocks = 2048;

/**
 * @brief Block size for the move / deposit kernel, per accumulator type
 *
 * @note The kernel keeps the current (3 values per node) and charge
 *       accumulators in shared memory, 4 x 4 x A::planes bytes per node:
 *       39.2 kB (fixed64) or 19.6 kB (fp32) for 32 x 32 tiles with guard
 *       cells {1,2}, so up to 4 (fixed64) or 8 (fp32) blocks fit in an A100
 *       SM (164 kB). fp32 keeps the previous block size (512).
 */
template< class A > constexpr int opt_move_block = 512;
template<> constexpr int opt_move_block< acc::fixed64 > = 256;

/**
 * @brief Minimum number of resident blocks per SM for the move / deposit
 *        kernel (__launch_bounds__), per accumulator type
 *
 * @note 4 x 256 threads (fixed64): at most 64 registers. 0 leaves the minimum
 *       unspecified.
 */
template< class A > constexpr int opt_move_sm_blocks = 0;
template<> constexpr int opt_move_sm_blocks< acc::fixed64 > = 4;


namespace kernel {

    /**
 * @brief Returns reciprocal Lorentz gamma factor
 * 
 * $ \frac{1}{\sqrt{u_x^2 + u_y^2 + u_z^2 + 1 }} $
 * 
 * @param u         Generalized momentum in units of c
 * @return float    Reciprocal Lorentz gamma factor
 */
__device__
inline float rgamma( const float3 u ) {
    return rsqrt( fma( u.z, u.z, 
                fma( u.y, u.y, 
                fma( u.x, u.x, 1.0f ) ) ) );
}

/**
 * @brief Interpolate EM field values at particle position using linear 
 * (1st order) interpolation.
 * 
 * @note All field components are defined at the grid nodes (lower left
 *       corner of the cell, co-located, as produced by the spectral solver),
 *       the same position as the charge; there is no Yee staggering
 * 
 * @param E         Pointer to position (0,0) of E field grid
 * @param B         Pointer to position (0,0) of B field grid
 * @param ystride   E and B grids y stride (must be signed)
 * @param ix        Particle cell index
 * @param x         Particle postion inside cell
 * @param e[out]    E field at particle position
 * @param b[out]    B field at particle position
 */
__device__
void interpolate_fld( 
    float3 const * const __restrict__ E, 
    float3 const * const __restrict__ B, 
    const int ystride,
    const int2 ix, const float2 x, float3 & e, float3 & b)
{
    const int i = ix.x;
    const int j = ix.y;

    const float s0x = 0.5f - x.x;
    const float s1x = 0.5f + x.x;

    const float s0y = 0.5f - x.y;
    const float s1y = 0.5f + x.y;

    // Interpolate E field
    e.x = ( E[i +    j *ystride].x * s0x + E[i+1 +    j *ystride].x * s1x ) * s0y +
          ( E[i + (j+1)*ystride].x * s0x + E[i+1 + (j+1)*ystride].x * s1x ) * s1y;

    e.y = ( E[i +    j *ystride].y * s0x + E[i+1 +    j *ystride].y * s1x ) * s0y +
          ( E[i + (j+1)*ystride].y * s0x + E[i+1 + (j+1)*ystride].y * s1x ) * s1y;

    e.z = ( E[i +    j *ystride].z * s0x + E[i+1 +    j *ystride].z * s1x ) * s0y +
          ( E[i + (j+1)*ystride].z * s0x + E[i+1 + (j+1)*ystride].z * s1x ) * s1y;

    // Interpolate B field
    b.x = ( B[i +    j *ystride].x * s0x + B[i+1 +    j *ystride].x * s1x ) * s0y +
          ( B[i + (j+1)*ystride].x * s0x + B[i+1 + (j+1)*ystride].x * s1x ) * s1y;

    b.y = ( B[i +    j *ystride].y * s0x + B[i+1 +    j *ystride].y * s1x ) * s0y +
          ( B[i + (j+1)*ystride].y * s0x + B[i+1 + (j+1)*ystride].y * s1x ) * s1y;

    b.z = ( B[i +    j *ystride].z * s0x + B[i+1 +    j *ystride].z * s1x ) * s0y +
          ( B[i + (j+1)*ystride].z * s0x + B[i+1 + (j+1)*ystride].z * s1x ) * s1y;

}

/**
 * @brief Advance momentum using a relativistic Boris pusher.
 * 
 * The momentum advance in this method is split into 3 parts:
 * 1. Perform half of E-field acceleration
 * 2. Perform full B-field rotation
 * 3. Perform half of E-field acceleration
 * 
 * Note that this implementation (as it is usual in textbooks) uses a
 * linearization of a tangent calculation in the rotation, which may lead
 * to issues for high magnetic fields.
 * 
 * For the future, other, more accurate, rotation algorithms should be used
 * instead, such as employing the full Euler-Rodrigues formula.
 * 
 * @param alpha     Normalization 
 * @param e         E-field interpolated at particle position
 * @param b         B-field interpolated at particle position
 * @param u         Initial particle momentum
 * @param energy    Particle energy (time centered)
 * @return float3   Final particle momentum
 */
__device__
inline float3 dudt_boris( const float alpha, float3 e, float3 b, float3 u, double & energy )
{

    // First half of acceleration
    e.x *= alpha;
    e.y *= alpha;
    e.z *= alpha;

    float3 ut = make_float3( 
        u.x + e.x,
        u.y + e.y,
        u.z + e.z
    );

    {
        const float utsq = fma( ut.z, ut.z, fma( ut.y, ut.y, ut.x * ut.x ) );
        const float gamma = sqrt( 1.0f + utsq );
        
        // Get time centered energy
        energy += utsq / (gamma + 1.0f);

        // Time centered \alpha / \gamma
        const float alpha_gamma = alpha / gamma;

        // Rotation
        b.x *= alpha_gamma;
        b.y *= alpha_gamma;
        b.z *= alpha_gamma;
    }

    u.x = fma( b.z, ut.y, ut.x );
    u.y = fma( b.x, ut.z, ut.y );
    u.z = fma( b.y, ut.x, ut.z );

    u.x = fma( -b.y, ut.z, u.x );
    u.y = fma( -b.z, ut.x, u.y );
    u.z = fma( -b.x, ut.y, u.z );

    {
        const float otsq = 2.0f / 
            fma( b.z, b.z, fma( b.y, b.y, fma( b.x, b.x, 1.0f ) ) );
        
        b.x *= otsq;
        b.y *= otsq;
        b.z *= otsq;
    }

    ut.x = fma( b.z, u.y, ut.x );
    ut.y = fma( b.x, u.z, ut.y );
    ut.z = fma( b.y, u.x, ut.z );

    ut.x = fma( -b.y, u.z, ut.x );
    ut.y = fma( -b.z, u.x, ut.y );
    ut.z = fma( -b.x, u.y, ut.z );

    // Second half of acceleration
    ut.x += e.x;
    ut.y += e.y;
    ut.z += e.z;

    return ut;
}

/**
 * @brief Advance momentum using a relativistic Boris pusher for high magnetic fields
 * 
 * This is similar to the dudt_boris method above, but the rotation is done using
 * using an exact Euler-Rodriguez method.2
 * 
 * @param tem 
 * @param e 
 * @param b 
 * @param u 
 * @return float3 
 */
__device__
inline float3 dudt_boris_euler( const float alpha, float3 e, float3 b, float3 u, double & energy )
{

    // First half of acceleration
    e.x *= alpha;
    e.y *= alpha;
    e.z *= alpha;

    float3 ut = make_float3( 
        u.x + e.x,
        u.y + e.y,
        u.z + e.z
    );

    {
        const float utsq = fma( ut.z, ut.z, fma( ut.y, ut.y, ut.x * ut.x ) );
        const float gamma = sqrt( 1.0f + utsq );
        
        // Get time centered energy
        energy += utsq / (gamma + 1.0f);
        
        // Time centered 2 * \alpha / \gamma
        float const alpha2_gamma = ( alpha * 2 ) / gamma ;

        b.x *= alpha2_gamma;
        b.y *= alpha2_gamma;
        b.z *= alpha2_gamma;
    }

    {
        float const bnorm = sqrt(fma( b.x, b.x, fma( b.y, b.y, b.z * b.z ) ));
        float const s = -(( bnorm > 0 ) ? sin( bnorm / 2 ) / bnorm : 0.5 );

        float const ra = cos( bnorm / 2 );
        float const rb = b.x * s;
        float const rc = b.y * s;
        float const rd = b.z * s;

        float const r11 =   fma(ra,ra,rb*rb)-fma(rc,rc,rd*rd);
        float const r12 = 2*fma(rb,rc,ra*rd);
        float const r13 = 2*fma(rb,rd,-ra*rc);

        float const r21 = 2*fma(rb,rc,-ra*rd);
        float const r22 =   fma(ra,ra,rc*rc)-fma(rb,rb,rd*rd);
        float const r23 = 2*fma(rc,rd,ra*rb);

        float const r31 = 2*fma(rb,rd,ra*rc);
        float const r32 = 2*fma(rc,rd,-ra*rb);
        float const r33 =   fma(ra,ra,rd*rd)-fma(rb,rb,rc*rc);

        u.x = fma( r11, ut.x, fma( r21, ut.y , r31 * ut.z ));
        u.y = fma( r12, ut.x, fma( r22, ut.y , r32 * ut.z ));
        u.z = fma( r13, ut.x, fma( r23, ut.y , r33 * ut.z ));
    }

    // Second half of acceleration
    u.x += e.x;
    u.y += e.y;
    u.z += e.z;

    return u;
}

/**
 * @brief Deposit a scalar quantity at the 4 nodes around a particle position
 *
 * @tparam A        Accumulator type (see acc::)
 * @param buf       Pointer to position (0,0) of the (shared memory)
 *                  accumulator grid, `nc` interleaved values per node
 * @param plane     Accumulator plane stride (words, see acc::)
 * @param ystride   Grid y stride (nodes)
 * @param ix        Particle cell index
 * @param x         Particle position inside cell
 * @param val       Values to deposit (in accumulator units)
 */
template< class A, int nc >
__device__
inline void dep_nodes( typename A::word * const __restrict__ buf, const int plane,
    const int ystride, const int2 ix, const float2 x, const float (&val)[nc] )
{
    const float S0x = 0.5f - x.x;
    const float S1x = 0.5f + x.x;

    const float S0y = 0.5f - x.y;
    const float S1y = 0.5f + x.y;

    const int idx = ix.y * ystride + ix.x;

    #pragma unroll
    for( int j = 0; j < 2; j++ ) {
        const float wy = j ? S1y : S0y;
        #pragma unroll
        for( int i = 0; i < 2; i++ ) {
            const float w = wy * ( i ? S1x : S0x );
            typename A::word * const tgt = & buf[ nc * ( idx + j * ystride + i ) ];
            #pragma unroll
            for( int c = 0; c < nc; c++ ) A::add( & tgt[c], plane, w * val[c] );
        }
    }
}

/**
 * @brief Moves a single particle, depositing current (time centered) and
 *        charge (new position) into the shared memory accumulators
 *
 * @note The current is deposited at the cell nodes, using the particle
 *       position at the middle of the time step (time centered with the
 *       particle velocity)
 *
 * @tparam A        Accumulator type (see acc::)
 * @param J         Current accumulator, position (0,0), 3 interleaved values
 *                  per node
 * @param rho       Charge accumulator, position (0,0)
 * @param plane     Accumulator plane stride (words, see acc::)
 * @param ystride   Accumulator y stride (nodes)
 * @param dt_dx     Ratio between time step and cell size (x/y)
 * @param qs        Particle charge (in accumulator units)
 * @param pu        Particle momentum (generalized velocity)
 * @param ix        [in/out] Particle cell
 * @param x         [in/out] Particle position inside the cell
 */
template< class A >
__device__ inline void move_dep_part(
    typename A::word * const __restrict__ J, typename A::word * const __restrict__ rho,
    int const plane, int const ystride,
    float2 const dt_dx, float const qs, float3 const pu, int2 & ix, float2 & x )
{
    float2 const x0  = x;
    int2   const ix0 = ix;

    // Get 1 / Lorentz gamma
    float const rg = rgamma( pu );

    // Get particle motion
    float2 const delta = make_float2(
        dt_dx.x * rg * pu.x,
        dt_dx.y * rg * pu.y
    );

    // Deposit current at the time centered position
    {
        float2 const xh = make_float2( x0.x + 0.5f * delta.x, x0.y + 0.5f * delta.y );
        int2 const dh = make_int2(
            ((xh.x >= 0.5f) - (xh.x < -0.5f)),
            ((xh.y >= 0.5f) - (xh.y < -0.5f))
        );
        float const j[3] = { qs * pu.x * rg, qs * pu.y * rg, qs * pu.z * rg };
        dep_nodes<A>( J, plane, ystride,
            make_int2( ix0.x + dh.x, ix0.y + dh.y ),
            make_float2( xh.x - dh.x, xh.y - dh.y ), j );
    }

    // Advance position
    float2 x1 = make_float2(
        x0.x + delta.x,
        x0.y + delta.y
    );

    // Check for cell crossings
    int2 const deltai = make_int2(
        ((x1.x >= 0.5f) - (x1.x < -0.5f)),
        ((x1.y >= 0.5f) - (x1.y < -0.5f))
    );

    // Correct position
    x1.x -= deltai.x;
    x1.y -= deltai.y;

    // Modify cell
    int2 const ix1 = make_int2(
        ix0.x + deltai.x,
        ix0.y + deltai.y
    );

    // Deposit charge at the new position
    {
        float const r[1] = { qs };
        dep_nodes<A>( rho, plane, ystride, ix1, x1, r );
    }

    x  = x1;
    ix = ix1;
}

/**
 * @brief Adds the shared memory current / charge accumulators to the global
 *        tile buffers (all threads of the block)
 *
 * @note Uses atomic operations when several blocks process the same tile
 *       (gridDim.y > 1)
 *
 * @tparam A                Accumulator type (see acc::)
 * @param current_buffer    Current accumulator (full tile), followed by the
 *                          charge accumulator
 * @param current_vol       Current tile volume (nodes)
 * @param charge_vol        Charge tile volume (nodes)
 * @param dev_J             Global current tile buffer
 * @param dev_rho           Global charge tile buffer
 * @param unit              Accumulator unit
 */
template< class A >
__device__ inline void add_acc( typename A::word const * const __restrict__ current_buffer,
    int const current_vol, int const charge_vol,
    float * const __restrict__ dev_J, float * const __restrict__ dev_rho, float const unit )
{
    int const plane = 3 * current_vol + charge_vol;
    acc::store<A>( current_buffer, 3 * current_vol, plane, dev_J, unit );
    acc::store<A>( & current_buffer[ 3 * current_vol ], charge_vol, plane, dev_rho, unit );
}

/**
 * @brief Kernel for moving particles and depositing current and charge
 *
 * @note Launch with grid( local tiles, blocks_per_tile ): blockIdx.x is the
 *       tile id and each of the `gridDim.y` blocks of a tile processes a
 *       contiguous subset of the tile particles. Requires
 *       ( 3 * current.tile_vol + charge.tile_vol ) * A::planes * 4 bytes of
 *       dynamic shared memory. Current and charge must use the same tiling.
 * @note Current and charge are accumulated in shared memory using the
 *       accumulator type A (see acc:: and species::deposit). For accumulators
 *       that may overflow (A::sets), particles are processed in sets of at
 *       most `max_np` particles (see species::deposit_max_np), adding the
 *       shared memory values to the global grids after each set.
 *
 * @tparam A                Shared memory accumulator type (see acc::)
 * @param part              Particle data
 * @param current           Electric current density
 * @param charge            Electric charge density
 * @param dt_dx             Ratio between time step and cell size (x/y)
 * @param q                 Particle charge
 * @param max_np            Maximum number of particles accumulated in shared
 *                          memory before adding the values to the global
 *                          grids (A::sets only)
 * @param d_nmove           (out) Number of particles pushed (for performance metrics)
 */
template< class A >
__global__ __launch_bounds__(opt_move_block<A>, opt_move_sm_blocks<A>)
void move_deposit(
    part2d::particles_view const part,
    grid::tiled2d_view<float3> current,
    grid::tiled2d_view<float> charge,
    float2 const dt_dx, float const q, int const max_np,
    unsigned long long * const __restrict__ d_nmove )
{
    const int tile_id   = blockIdx.x;
    const int tile_np   = part.tile_np[ tile_id ];

    // Select subset of particles to move (if gridDim.y > 1)
    // We are using multiple blocks per tile (blockIdx.y)
    const int set_size = roundup<gpu::warp_size>(( tile_np + gridDim.y - 1 ) / gridDim.y);
    const int begin = blockIdx.y * set_size;

    // If the block does not have any particles to process return
    if ( begin >= tile_np ) return;

    const int end   = ( begin + set_size < tile_np ) ? begin + set_size : tile_np;

    using word = typename A::word;

    /// @brief [shared] Local copy of current (3 values per node) and charge
    /// density, A::planes planes of `plane` words
    int const plane = 3 * current.tile_vol + charge.tile_vol;
    word * __restrict__ const _current_buffer = gpu::block::shared_mem<word>();
    word * __restrict__ const _charge_buffer  = & _current_buffer[ 3 * current.tile_vol ];

    // Accumulator units: values are stored in units of `unit`, and particles
    // add qs * (weights, velocity)
    float unit, qs;
    A::units( q, unit, qs );
    const int set_np = A::sets ? max_np : end - begin;

    word * __restrict__ J   = & _current_buffer[ 3 * current.inner_offset ];
    word * __restrict__ rho = & _charge_buffer[ charge.inner_offset ];
    int const ystride = current.tile_ystride();

    const int part_offset    = part.tile_offset[ tile_id ];
    int2   * __restrict__ ix = &part.ix[ part_offset ];
    float2 * __restrict__ x  = &part.x[ part_offset ];
    float3 * __restrict__ u  = &part.u[ part_offset ];

    float * dev_J   = reinterpret_cast< float * > ( current.tile_buffer(tile_id));
    float * dev_rho = charge.tile_buffer(tile_id);

    // Process particles in sets of at most set_np particles
    for( int set_begin = begin; set_begin < end; set_begin += set_np ) {
        const int set_end = ( set_begin + set_np < end ) ? set_begin + set_np : end;

        // Zero local buffers (all planes)
        gpu::block::zero( _current_buffer, plane * A::planes );
        gpu::block::sync();

        for( int i = set_begin + gpu::block::thread_rank(); i < set_end; i += gpu::block::num_threads() ) {
            int2   pix = ix[i];
            float2 px  = x[i];

            move_dep_part<A>( J, rho, plane, ystride, dt_dx, qs, u[i], pix, px );

            // Store result
            x[i]  = px;
            ix[i] = pix;
        }

        gpu::block::sync();

        // Add current and charge to global buffers using coalesced access
        add_acc<A>( _current_buffer, current.tile_vol, charge.tile_vol, dev_J, dev_rho, unit );

        // Make sure all threads are done with the shared memory buffers
        // before they are zeroed for the next set
        gpu::block::sync();
    }

    if ( gpu::block::thread_rank() == 0 && blockIdx.y == 0 ) {
        // Update total particle pushes counter (for performance metrics)
        unsigned long long np64 = tile_np;
        gpu::device::atomic_fetch_add( d_nmove, np64 );
    }
}

/**
 * @brief No-op replacement for part2d::tile_exit, used by the fused push /
 *        move / deposit kernel when the particles leaving their tiles are not
 *        tracked
 */
struct no_tile_exit {
    __device__ no_tile_exit( part2d::tile_exit_view const &, int const ) {}
    __device__ void check( int const, int2 const ) {}
    __device__ void finish( int const ) {}
};

/**
 * @brief Fused kernel for advancing particle momenta, moving particles and
 *        depositing current and charge
 *
 * @note Combines the momentum advance (field interpolation and pusher) with
 *       move_deposit(), reading / writing the particle data only once. Launch
 *       with grid( local tiles, blocks_per_tile ) (see move_deposit()) and
 *       `Block` threads. Requires 2 * E_grid.tile_vol * sizeof(float3) +
 *       ( 3 * current.tile_vol + charge.tile_vol ) * A::planes * 4 bytes of
 *       dynamic shared memory. E, B, current and charge must use the same
 *       tiling.
 * @note If `track` is set, the particles leaving their tiles are tracked
 *       (see part2d::tile_exit), so that the following tile_sort() can skip
 *       bnd_check()
 *
 * @tparam type         Pusher type
 * @tparam A            Shared memory accumulator type (see acc::)
 * @tparam Block        Block size (__launch_bounds__)
 * @tparam track        Track particles leaving their tiles
 * @param part          Particle data
 * @param E_grid        E field tiled grid view
 * @param B_grid        B field tiled grid view
 * @param alpha         Pusher normalization parameter (0.5 dt / m_q)
 * @param current       Electric current density
 * @param charge        Electric charge density
 * @param dt_dx         Ratio between time step and cell size (x/y)
 * @param q             Particle charge
 * @param max_np        Maximum number of particles per set (A::sets only)
 * @param d_energy      (out) Total particle energy (added)
 * @param d_nmove       (out) Number of particles pushed (for performance metrics)
 * @param exit          (in/out) Tracking data for the particles leaving their
 *                      tiles (see part2d::tile_exit), ignored if `track` is
 *                      not set
 */
template< species::pusher type, class A, int Block, bool track >
__global__ __launch_bounds__(Block, opt_fused_sm_blocks<A>)
void push_move_deposit(
    part2d::particles_view const part,
    grid::tiled2d_view<const float3> const E_grid, grid::tiled2d_view<const float3> const B_grid,
    float const alpha,
    grid::tiled2d_view<float3> current,
    grid::tiled2d_view<float> charge,
    float2 const dt_dx, float const q, int const max_np,
    double * __restrict__ d_energy,
    unsigned long long * const __restrict__ d_nmove,
    part2d::tile_exit_view const exit )
{
    const int tile_id   = blockIdx.x;
    const int tile_np   = part.tile_np[ tile_id ];

    // Select subset of particles to process (if gridDim.y > 1)
    const int set_size = roundup<gpu::warp_size>(( tile_np + gridDim.y - 1 ) / gridDim.y);
    const int begin = blockIdx.y * set_size;

    // If the block does not have any particles to process return
    if ( begin >= tile_np ) return;

    const int end   = ( begin + set_size < tile_np ) ? begin + set_size : tile_np;

    using word = typename A::word;

    /// @brief [shared] Local copy of E and B
    float3 * __restrict__ const _E_buffer = gpu::block::shared_mem<float3>();
    float3 * __restrict__ const _B_buffer = & _E_buffer[ E_grid.tile_vol ];

    /// @brief [shared] Local copy of current (3 values per node) and charge
    /// density, A::planes planes of `plane` words
    int const plane = 3 * current.tile_vol + charge.tile_vol;
    word * __restrict__ const _current_buffer = reinterpret_cast<word *>( & _B_buffer[ B_grid.tile_vol ] );
    word * __restrict__ const _charge_buffer  = & _current_buffer[ 3 * current.tile_vol ];

    gpu::block::memcpy( _E_buffer, E_grid.tile_buffer(tile_id), E_grid.tile_vol );
    gpu::block::memcpy( _B_buffer, B_grid.tile_buffer(tile_id), B_grid.tile_vol );

    float3 const * const __restrict__ E = & _E_buffer[ E_grid.inner_offset ];
    float3 const * const __restrict__ B = & _B_buffer[ B_grid.inner_offset ];
    int const f_ystride = E_grid.tile_ystride();

    // Accumulator units
    float unit, qs;
    A::units( q, unit, qs );
    const int set_np = A::sets ? max_np : end - begin;

    word * __restrict__ J   = & _current_buffer[ 3 * current.inner_offset ];
    word * __restrict__ rho = & _charge_buffer[ charge.inner_offset ];
    int const ystride = current.tile_ystride();

    const int part_offset    = part.tile_offset[ tile_id ];
    int2   * __restrict__ ix = &part.ix[ part_offset ];
    float2 * __restrict__ x  = &part.x[ part_offset ];
    float3 * __restrict__ u  = &part.u[ part_offset ];

    float * dev_J   = reinterpret_cast< float * > ( current.tile_buffer(tile_id));
    float * dev_rho = charge.tile_buffer(tile_id);

    double energy = 0;

    // Particles leaving the tile (if tracked)
    std::conditional_t< track, part2d::tile_exit, no_tile_exit > tracker( exit, tile_id );

    // Process particles in sets of at most set_np particles
    for( int set_begin = begin; set_begin < end; set_begin += set_np ) {
        const int set_end = ( set_begin + set_np < end ) ? set_begin + set_np : end;

        // Zero local buffers, all planes (the sync also makes the E / B copy
        // visible)
        gpu::block::zero( _current_buffer, plane * A::planes );
        gpu::block::sync();

        for( int i = set_begin + gpu::block::thread_rank(); i < set_end; i += gpu::block::num_threads() ) {
            int2   pix = ix[i];
            float2 px  = x[i];

            // Interpolate field
            float3 e, b;
            interpolate_fld( E, B, f_ystride, pix, px, e, b );

            // Advance momentum
            float3 pu = u[i];
            if constexpr ( type == species::pusher::boris ) pu = dudt_boris( alpha, e, b, pu, energy );
            if constexpr ( type == species::pusher::euler ) pu = dudt_boris_euler( alpha, e, b, pu, energy );

            // Move particle, deposit current and charge
            move_dep_part<A>( J, rho, plane, ystride, dt_dx, qs, pu, pix, px );

            // Store result
            u[i]  = pu;
            x[i]  = px;
            ix[i] = pix;

            // Check if particle left the tile (if tracked)
            tracker.check( i, pix );
        }

        gpu::block::sync();

        // Add current and charge to global buffers using coalesced access
        add_acc<A>( _current_buffer, current.tile_vol, charge.tile_vol, dev_J, dev_rho, unit );

        // Make sure all threads are done with the shared memory buffers
        // before they are zeroed for the next set
        gpu::block::sync();
    }

    // Add up energy from all particles
    energy = gpu::warp::reduce_add( energy );
    if ( gpu::warp::thread_rank() == 0 ) {
        gpu::device::atomic_fetch_add( d_energy, energy );
    }

    // Add the number of particles leaving the tile to the sort data
    tracker.finish( end - begin );

    if ( gpu::block::thread_rank() == 0 && blockIdx.y == 0 ) {
        // Update total particle pushes counter (for performance metrics)
        unsigned long long np64 = tile_np;
        gpu::device::atomic_fetch_add( d_nmove, np64 );
    }
}

} // namespace kernel


/**
 * @brief Initialize data structures and inject initial particle distribution
 * 
 * @param box_              Global simulation box size
 * @param global_ntiles     Global number of tiles
 * @param tile_dims         Individutal tile grid size
 * @param dt_               Time step
 * @param id_               Species unique identifier
 * @param parallel          Parallel configuration
 */
void species::initialize( float2 const box_, uint2 const global_ntiles, uint2 const tile_dims,
    float const dt_, int const id_, mpi::cart2d & parallel ) {
    
    // Store simulation box size
    box = box_;

    // Store simulation time step
    dt = dt_;

    // Store species id (used by RNG)
    id = id_;

    // Set charge normalization factor
    q = copysign( density->n0 , m_q ) / (ppc.x * ppc.y);
       
    // Get global grid size
    auto  global_dims = tile_dims * global_ntiles;

    // Set cell size
    dx.x = box.x / (global_dims.x);
    dx.y = box.y / (global_dims.y);

    /// @brief Number of tiles in local parallel node
    uint2 local_ntiles = parallel.grid_size( global_ntiles );

    /// @brief Local parallel node grid size
    uint2  local_dims = tile_dims * local_ntiles;

    // Reference number maximum number of particles
    unsigned int max_part = 1.2 * local_dims.x * local_dims.y * ppc.x * ppc.y;

    // Validate boundary conditions against the parallel partition
    validate_bc( global_bc, parallel );

    // Compute local_bc
    // (part, tmp and sort are still null here, they get the periodic flags on construction)
    update_bc( parallel );

    // Create particle data structures 
    int2 const periodic = global_periodic();
    particles = new part2d::particles( global_ntiles, tile_dims, max_part, parallel, periodic );
    tmp = new part2d::particles( global_ntiles, tile_dims, max_part, parallel, periodic );
    sort = new part2d::particle_sort( local_ntiles, max_part, parallel, periodic );
    np_inj = gpu::device::malloc<int>( local_ntiles.x * local_ntiles.y );

    // Initialize energy diagnostic
    d_energy = gpu::device::malloc<double>(1);
    gpu::device::zero( d_energy, 1 );

    // Initialize particle move counter
    d_nmove = gpu::device::malloc< unsigned long long >( 1 );
    gpu::device::zero( d_nmove, 1 );

    // Reset iteration numbers
    iter = 0;

    // Inject initial distribution

    // Count particles to inject and store in np_inj
    np_inject( particles -> local_range(), np_inj );

    // Do an exclusive scan to get the required offsets
    auto num_part = gpu::device::exscan_reduce_add( particles -> get_tile_offset(), np_inj, local_ntiles.x * local_ntiles.y );

    // In case the reference maximum number of particles was too small, grow
    // the buffers. Note: this is just a safeguard, it should never happen
    if ( static_cast<unsigned int>(num_part) > max_part ) {
        mpi::cout << "(*warning*) Particle buffer too small for initial injection,"
                     " growing buffer\n";
        particles -> grow_buffer(num_part);
        tmp -> grow_buffer(num_part );
        sort -> check_buffer(num_part);
    }

    // Inject the particles
    inject( particles -> local_range() );

    // Set inital velocity distribution
    udist -> set( *particles, id );
}

namespace kernel {
/**
 * @brief Physical boundary conditions for the x direction 
 * 
 * @note Launch with grid( 2, local_ntiles.y ): blockIdx.x selects the
 *       boundary (0 - lower, 1 - upper), blockIdx.y the tile row
 * 
 * @param part          Particle
 * @param local_bc      Local rank boundary condition
 */
__global__
void species_bcx(
    part2d::particles_view const part,
    species::bc_type const local_bc ) 
{
    int bnd_x = blockIdx.x;
    int tile_idx_y = blockIdx.y;

    const uint2 ntiles  = part.local_ntiles;
    const int nx = part.tile_dims.x;
        
    const int tile_idx_x = (bnd_x==0)?0 : ntiles.x - 1;
    const int tid = tile_idx_y * ntiles.x + tile_idx_x;

    const int part_offset    = part.tile_offset[ tid ];
    const int np             = part.tile_np[ tid ];
    int2   * __restrict__ ix = &part.ix[ part_offset ];
    float2 * __restrict__ x  = &part.x[ part_offset ];
    float3 * __restrict__ u  = &part.u[ part_offset ];

    if ( bnd_x == 0 ) {
        // Lower boundary
        switch( local_bc.x.lower ) {
        case( species::bc::reflecting ) :
            for( int i = gpu::block::thread_rank(); i < np; i+= gpu::block::num_threads() ) {
                if( ix[i].x < 0 ) {
                    ix[i].x += 1;
                    x[i].x = -x[i].x;
                    u[i].x = -u[i].x;
                }
            }
            break;
        default:
            break;
        }
    } else {
        // Upper boundary
        switch( local_bc.x.upper ) {
        case( species::bc::reflecting ) :
            for( int i = gpu::block::thread_rank(); i < np; i+= gpu::block::num_threads() ) {
                if( ix[i].x >=  nx ) {
                    ix[i].x -= 1;
                    // Protects against x[i].x exactly == -0.5
                    x[i].x = fminf( -x[i].x, nextafterf( 0.5f, 0.f ) );
                    u[i].x = -u[i].x;
                }
            }
            break;
        default:
            break;
        }
    }

}

/**
 * @brief Physical boundary conditions for the y direction 
 * 
 * @note Launch with grid( local_ntiles.x, 2 ): blockIdx.x selects the tile
 *       column, blockIdx.y the boundary (0 - lower, 1 - upper)
 *
 * @param part          Particle
 * @param local_bc      Local rank boundary conditions
 */
__global__
void species_bcy(
    part2d::particles_view const part,
    species::bc_type const local_bc ) {

    int tile_idx_x = blockIdx.x;
    int bnd_y = blockIdx.y;

    const uint2 ntiles  = part.local_ntiles;
    const int ny = part.tile_dims.y;

    const int tile_idx_y = (bnd_y==0)? 0 : ntiles.y - 1;
    const int tid = tile_idx_y * ntiles.x + tile_idx_x;

    const int part_offset    = part.tile_offset[ tid ];
    const int np             = part.tile_np[ tid ];
    int2   * __restrict__ ix = &part.ix[ part_offset ];
    float2 * __restrict__ x  = &part.x[ part_offset ];
    float3 * __restrict__ u  = &part.u[ part_offset ];

    if ( bnd_y == 0 ) {
        // Lower boundary
        switch( local_bc.y.lower ) {
        case( species::bc::reflecting ) :
            for( int i = gpu::block::thread_rank(); i < np; i+= gpu::block::num_threads() ) {
                if( ix[i].y < 0 ) {
                    ix[i].y += 1;
                    x[i].y = -x[i].y;
                    u[i].y = -u[i].y;
                }
            }
            break;
        default:
            break;
        }
    } else {
        // Upper boundary
        switch( local_bc.y.upper ) {
        case( species::bc::reflecting ) :
            for( int i = gpu::block::thread_rank(); i < np; i+= gpu::block::num_threads() ) {
                if( ix[i].y >=  ny ) {
                    ix[i].y -= 1;
                    // Protects against x[i].y exactly == -0.5
                    x[i].y = fminf( -x[i].y, nextafterf( 0.5f, 0.f ) );
                    u[i].y = -u[i].y;
                }
            }
            break;
        default:
            break;
        }
    }
}

} // namespace kernel

/**
 * @brief Processes "physical" boundary conditions
 * 
 * @note open and periodic boundaries are processed elsehwere
 */
void species::process_bc() {

    // x boundaries
    if ( local_bc.x.lower > species::bc::periodic || local_bc.x.upper > species::bc::periodic ) {
        dim3 block( 1024 );
        dim3 grid( 2, particles->get_local_ntiles().y );
        kernel::species_bcx <<< grid, block >>> ( particles -> view(), local_bc );
    }

    // y boundaries
    if ( local_bc.y.lower > species::bc::periodic || local_bc.y.upper > species::bc::periodic ) {
        dim3 block( 1024 );
        dim3 grid( particles->get_local_ntiles().x, 2 );
        kernel::species_bcy <<< grid, block >>> ( particles -> view(), local_bc );

    }
}


/**
 * @brief Moves particles and deposit current/charge
 * 
 * current/charge will be accumulated on existing data
 * 
 * @param current   current grid
 * @param charge    charge grid
 */
void species::move( grid::tiled2d_vec3<float> & J, grid::tiled2d<float> & rho )
{
    // The shared memory buffers assume the same tiling for J and rho
    if ( J.tile_vol != rho.tile_vol || J.inner_offset != rho.inner_offset ||
         J.get_local_ntiles() != rho.get_local_ntiles() ) {
        util::fatal( "species::move(): current and charge grids must have the same tiling" );
    }

    if ( deposit_type == species::deposit::fixed64 &&
         ( deposit_max_np < 1 || deposit_max_np > acc::fixed64::max_np ) ) {
        util::fatal( "species::move(): deposit_max_np must be in the range [1, " +
            std::to_string( acc::fixed64::max_np ) + "]" );
    }

    const float2 dt_dx = make_float2(
        dt / dx.x,
        dt / dx.y
    );

    auto ntiles = particles -> get_local_ntiles();
    int const nlt = ntiles.x * ntiles.y;

    // If number of tiles is small use multiple blocks per tile
    int tile_blocks = opt_move_min_blocks / nlt;
    if ( tile_blocks < 1 ) tile_blocks = 1;
    dim3 grid( nlt, tile_blocks );

    // Launch the move / deposit kernel for the accumulator type
    acc::dispatch( deposit_type, [&] ( auto ac ) {
        using A = typename decltype(ac)::type;
        size_t const shm_size = ( 3 * J.tile_vol + rho.tile_vol ) * A::planes * sizeof( typename A::word );
        int const block = opt_move_block<A>;
        gpu::block::set_shmem_size( kernel::move_deposit<A>, shm_size );
        kernel::move_deposit<A> <<< grid, block, shm_size >>> (
            particles -> view(), J.view(), rho.view(), dt_dx, q, deposit_max_np, d_nmove
        );
        gpu::device::check_launch_if_enabled();
    });
}

namespace kernel{

/**
 * @brief kernel for moving particles (no current/charge deposition)
 * 
 * @param part      particle data
 * @param dt_dx     Time step over cell size
 * @param d_nmove   Number of particles moved
 */
__global__
void move(
    part2d::particles_view const part,
    float2 const dt_dx,
    unsigned long long * const __restrict__ d_nmove ) 
{
    const int2 tile_idx = make_int2( blockIdx.x, blockIdx.y );
    const uint2 ntiles  = part.local_ntiles;

    // Move particles and deposit current
    const int tid = tile_idx.y * ntiles.x + tile_idx.x;

    const int part_offset    = part.tile_offset[ tid ];
    const int np             = part.tile_np[ tid ];
    int2   * __restrict__ ix = &part.ix[ part_offset ];
    float2 * __restrict__ x  = &part.x[ part_offset ];
    float3 * __restrict__ u  = &part.u[ part_offset ];

    for( int i = gpu::block::thread_rank(); i < np; i+= gpu::block::num_threads() ) {
        float3 pu = u[i];
        float2 x0 = x[i];
        int2 ix0 =ix[i];

        // Get 1 / Lorentz gamma
        float rg = rgamma( pu );

        // Get particle motion
        float2 delta = make_float2(
            dt_dx.x * rg * pu.x,
            dt_dx.y * rg * pu.y
        );

        // Advance position
        float2 x1 = make_float2(
            x0.x + delta.x,
            x0.y + delta.y
        );

        // Check for cell crossings
        int2 deltai = make_int2(
            ((x1.x >= 0.5f) - (x1.x < -0.5f)),
            ((x1.y >= 0.5f) - (x1.y < -0.5f))
        );

        // Correct position and store
        x1.x -= deltai.x;
        x1.y -= deltai.y;
                
        x[i] = x1;

        // Modify cell and store
        int2 ix1 = make_int2(
            ix0.x + deltai.x,
            ix0.y + deltai.y
        );
        ix[i] = ix1;
    }

    if ( gpu::block::thread_rank() == 0 ) { 
        // Update total particle pushes counter (for performance metrics)
        unsigned long long np64 = np;
        gpu::device::atomic_fetch_add( d_nmove, np64 );
    }
}

} // namespace kernel


/**
 * @brief Moves particles (no current/charge deposition)
 * 
 * This is usually used for test species: species that do not self-consistently
 * influence the simulation
 * 
 * @param current   current grid
 */
void species::move( )
{
    const float2 dt_dx = make_float2(
        dt / dx.x,
        dt / dx.y
    );

    dim3 grid( particles -> get_local_ntiles().x, particles -> get_local_ntiles().y );
    auto block = 1024;

    kernel::move <<< grid, block >>> ( 
        particles -> view(), dt_dx, d_nmove
    );
}

/**
 * @brief Calls f( std::integral_constant<species::pusher, P> ) for a runtime
 *        pusher type
 *
 * @tparam F    Generic lambda function type
 * @param p     Pusher type
 * @param f     Lambda function that launches the kernel
 */
template < typename F >
inline void dispatch_pusher( species::pusher p, F && f ) {
    switch( p ) {
    case species::pusher::boris: f( std::integral_constant< species::pusher, species::pusher::boris >{} ); break;
    case species::pusher::euler: f( std::integral_constant< species::pusher, species::pusher::euler >{} ); break;
    }
}

/**
 * @brief Calls f( std::integral_constant<int, Block> ) for a runtime block
 *        size (see species::push_block)
 *
 * @tparam F            Generic lambda function type
 * @param block         Block size: 256, 384 or 512
 * @param f             Lambda function that launches the kernel
 */
template < typename F >
inline void dispatch_push_block( int const block, F && f ) {
    switch( block ) {
    case 256: f( std::integral_constant< int, 256 >{} ); break;
    case 384: f( std::integral_constant< int, 384 >{} ); break;
    case 512: f( std::integral_constant< int, 512 >{} ); break;
    default:
        util::fatal( "species::push_move(), invalid push_block (" + std::to_string( block ) +
                     "), must be 256, 384 or 512" );
    }
}

/**
 * @brief Advance particle momenta, move particles and deposit current /
 *        charge in a single (fused) kernel
 *
 * @note Current and charge are accumulated on existing data. The particle
 *       energy (time centered) is computed in the push.
 * @note If track_exit() is true the kernel also tracks the particles leaving
 *       their tiles, and the following tile_sort() must be called with
 *       `bnd_checked = true` (the return value)
 *
 * @param E         Electric field
 * @param B         Magnetic field
 * @param J         Electric current density
 * @param rho       Electric charge density
 * @return          `true` if the particles leaving their tiles were tracked
 */
bool species::push_move( grid::tiled2d_vec3<float> const & E, grid::tiled2d_vec3<float> const & B,
    grid::tiled2d_vec3<float> & J, grid::tiled2d<float> & rho )
{
    // The shared memory buffers assume the same tiling for all grids
    if ( E.tile_vol != B.tile_vol || E.tile_vol != J.tile_vol || J.tile_vol != rho.tile_vol ||
         E.inner_offset != J.inner_offset || B.inner_offset != J.inner_offset ||
         rho.inner_offset != J.inner_offset ||
         E.get_local_ntiles() != J.get_local_ntiles() || B.get_local_ntiles() != J.get_local_ntiles() ||
         rho.get_local_ntiles() != J.get_local_ntiles() ) {
        util::fatal( "species::push_move(): field, current and charge grids must have the same tiling" );
    }

    if ( deposit_type == species::deposit::fixed64 &&
         ( deposit_max_np < 1 || deposit_max_np > acc::fixed64::max_np ) ) {
        util::fatal( "species::push_move(): deposit_max_np must be in the range [1, " +
            std::to_string( acc::fixed64::max_np ) + "]" );
    }

    const float alpha = 0.5 * dt / m_q;
    const float2 dt_dx = make_float2( dt / dx.x, dt / dx.y );

    // Zero particle energy
    gpu::device::zero( d_energy, 1 );

    auto ntiles = particles -> get_local_ntiles();
    int const nlt = ntiles.x * ntiles.y;

    // If number of tiles is small use multiple blocks per tile
    int tile_blocks = opt_fused_min_blocks / nlt;
    if ( tile_blocks < 1 ) tile_blocks = 1;
    dim3 grid( nlt, tile_blocks );

    // Track particles leaving their tiles (resets the sort data)
    bool const track = track_exit();
    auto const exit = particles -> tile_exit( *sort );

    // Launch the fused kernel for the pusher, accumulator and block size,
    // with or without tracking
    dispatch_pusher( push_type, [&] ( auto pc ) {
        constexpr auto type = decltype(pc)::value;
        acc::dispatch( deposit_type, [&] ( auto ac ) {
            using A = typename decltype(ac)::type;
            int const block = ( push_block > 0 ) ? push_block : opt_push_block( deposit_type );
            dispatch_push_block( block, [&] ( auto bc ) {
                constexpr int Block = decltype(bc)::value;
                size_t const shm_size = 2 * E.tile_vol * sizeof(float3) +
                    ( 3 * J.tile_vol + rho.tile_vol ) * A::planes * sizeof( typename A::word );
                auto launch = [&] ( auto tc ) {
                    constexpr bool T = decltype(tc)::value;
                    gpu::block::set_shmem_size( kernel::push_move_deposit<type, A, Block, T>, shm_size );
                    kernel::push_move_deposit<type, A, Block, T> <<< grid, Block, shm_size >>> (
                        particles -> view(), E.cview(), B.cview(), alpha, J.view(), rho.view(),
                        dt_dx, q, deposit_max_np, d_energy, d_nmove, exit
                    );
                    gpu::device::check_launch_if_enabled();
                };
                if ( track ) launch( std::true_type{} );
                else         launch( std::false_type{} );
            });
        });
    });

    return track;
}

namespace kernel {

/**
 * @brief kernel for depositing charge from all species particles
 * 
 * @param part      Particle data
 * @param q         Species charge per particle
 * @param charge    Charge density grid
 */
__global__
void dep_charge_all(
    part2d::particles_view const part, const float q, 
    grid::tiled2d_view<float> charge )
{
    const int2 tile_idx = make_int2( blockIdx.x, blockIdx.y );
    const uint2 ntiles  = part.local_ntiles;
 
    extern __shared__ float _charge_buffer[];

    // Zero shared memory and sync.
    for( unsigned i = gpu::block::thread_rank(); i < charge.tile_vol; i += gpu::block::num_threads() ) {
        _charge_buffer[i] = 0;
    }

    float * __restrict__ rho = & _charge_buffer[ charge.inner_offset ];

    gpu::block::sync();

    const int tid      = tile_idx.y * ntiles.x + tile_idx.x;
    const int part_off = part.tile_offset[ tid ];
    const int np       = part.tile_np[ tid ];
    int2   const * __restrict__ const ix = &part.ix[ part_off ];
    float2 const * __restrict__ const x  = &part.x[ part_off ];
    const int ystride = charge.tile_ystride();

    for( int i = gpu::block::thread_rank(); i < np; i += gpu::block::num_threads() ) {
        const int idx = ix[i].y * ystride + ix[i].x;
        const float s0x = 0.5f - x[i].x;
        const float s1x = 0.5f + x[i].x;
        const float s0y = 0.5f - x[i].y;
        const float s1y = 0.5f + x[i].y;

        // Multiple threads per tile, these need to be atomic inside tile
        gpu::block::atomic_fetch_add( &rho[ idx               ], s0y * s0x * q );
        gpu::block::atomic_fetch_add( &rho[ idx + 1           ], s0y * s1x * q );
        gpu::block::atomic_fetch_add( &rho[ idx     + ystride ], s1y * s0x * q );
        gpu::block::atomic_fetch_add( &rho[ idx + 1 + ystride ], s1y * s1x * q );
    }

   gpu::block::sync();

    // Copy data to global memory
    float * __restrict__ tgt = charge.tile_buffer(tid);
    for( unsigned i = gpu::block::thread_rank(); i < charge.tile_vol; i += gpu::block::num_threads() )
        tgt[i] += _charge_buffer[i];
}

}

/**
 * @brief Deposit charge density
 * 
 * @param charge    Charge density grid
 */
void species::deposit_charge( grid::tiled2d<float> &charge ) const {

    dim3 grid( particles -> get_local_ntiles().x, particles -> get_local_ntiles().y );
    auto block = 64;
    size_t shm_size = charge.tile_vol * sizeof(float);

    gpu::block::set_shmem_size( kernel::dep_charge_all, shm_size );
    kernel::dep_charge_all <<< grid, block, shm_size >>> (
        particles -> view(), q, charge.view()
    );
}

namespace kernel {

/**
 * @brief Gather particle data, scaling values
 * 
 * @note Data (val) will be returned as `scale.x * val + scale.y`
 *
 * @tparam quant    Quantiy to gather
 * @param src       Particle data
 * @param scale     Scale factor
 * @param d_data    Output data
 */
template < part2d::quantity quant >
__global__
void gather( 
    part2d::particles_view src,
    const float2 scale,
    float * const __restrict__ d_data
) {
    const uint2 tile_idx = { blockIdx.x, blockIdx.y };
    const int   tile_id  = tile_idx.y * src.local_ntiles.x + tile_idx.x;

    // Spatial offsets of local tile
    const int offx = (src.local_tile_start.x + tile_idx.x) * src.tile_dims.x;
    const int offy = (src.local_tile_start.y + tile_idx.y) * src.tile_dims.y;

    // Offset and number of particles on particle buffer
    const auto  offset = src.tile_offset[ tile_id ];
    const auto  np     = src.tile_np[ tile_id ];

    auto const * __restrict__ const ix = & src.ix[ offset ];
    auto const * __restrict__ const x  = & src.x [ offset ];
    auto const * __restrict__ const u  = & src.u [ offset ];

    for( int idx = gpu::block::thread_rank(); idx < np; idx += gpu::block::num_threads() ) {
        float val;
        if constexpr( quant == part2d::quantity::x  ) val = (offx + ix[idx].x) + (0.5f + x[idx].x);
        if constexpr( quant == part2d::quantity::y  ) val = (offy + ix[idx].y) + (0.5f + x[idx].y);
        if constexpr( quant == part2d::quantity::ux ) val = u[idx].x;
        if constexpr( quant == part2d::quantity::uy ) val = u[idx].y;
        if constexpr( quant == part2d::quantity::uz ) val = u[idx].z;
        d_data[ offset + idx ] = fma( scale.x, val, scale.y );
    }
}

} // namespace kernel


/**
 * @brief Gather data from a specific particle quantity in a device buffer, scaling values
 * 
 * @warning This expects the particle buffer to be compact, it will fail if 
 *          called with a non-compact buffer.
 *
 * @param quant     Quantity to gather
 * @param d_data    Output data buffer, assumed to have size >= np
 * @param scale     Scale factor for data
 */
void species::gather( part2d::quantity quant, float * const __restrict__ d_data, 
    const float2 scale ) const
{
    auto ntiles = particles -> get_local_ntiles();
    const dim3 grid( ntiles.x, ntiles.y );
    const dim3 block( 1024 );

    auto view = particles -> view();

    // Gather data on device
    switch (quant) {
    case part2d::quantity::x : 
        kernel::gather<part2d::quantity::x>  <<<grid,block>>> ( view, scale, d_data );
        break; 
    case part2d::quantity::y: 
        kernel::gather<part2d::quantity::y> <<<grid,block>>> ( view, scale, d_data );
        break; 
    case part2d::quantity::ux: 
        kernel::gather<part2d::quantity::ux> <<<grid,block>>> ( view, scale, d_data );
        break; 
    case part2d::quantity::uy: 
        kernel::gather<part2d::quantity::uy> <<<grid,block>>> ( view, scale, d_data );
        break; 
    case part2d::quantity::uz: 
        kernel::gather<part2d::quantity::uz> <<<grid,block>>> ( view, scale, d_data );
        break;
    }
}


/**
 * @brief Save particle data to file
 * 
 */
void species::save() const {

    const std::string path = "PARTICLES";

    const part2d::quantity quants[] = {
        part2d::quantity::x, part2d::quantity::y,
        part2d::quantity::ux, part2d::quantity::uy, part2d::quantity::uz
    };

    const char * qnames[] = {
        "x","y",
        "ux","uy","uz"
    };

    const char * qlabels[] = {
        "x","y",
        "u_x","u_y","u_z"
    };

    const char * qunits[] = {
        "c/\\omega_n", "c/\\omega_n",
        "c","c","c"
    };

    zdf::iteration iter_info = {
        .name = (char*) "ITERATION",
        .n = iter,
        .t = iter * dt,
        .time_units = (char *) "1/\\omega_n"
    };

    // Omit number of particles, this will be filled in later
    zdf::part_info info = {
        .name = name.c_str(),
        .label = (char *) name.c_str(),
        .nquants = 5,
        .quants = (char **) qnames,
        .qlabels = (char **) qlabels,
        .qunits = (char **) qunits,
    };

    // Get total number of particles to save
    uint64_t local = local_np();
    uint64_t global = 0;

    particles -> parallel.allreduce( &local, &global, 1, mpi::sum );

    // Update metadata entry
    info.np = global;

    if ( global > 0 ) {
        // Create a communicator including only the nodes with local particles
        int color = ( local > 0 ) ? 1 : MPI_UNDEFINED;
        MPI_Comm comm;
        MPI_Comm_split( particles -> parallel.get_comm(), color, 0, & comm );

        // Only nodes with particles are involved in this section
        if ( local > 0 ) {

            // Get rank in new communicator
            int rank;
            MPI_Comm_rank( comm, & rank );

            // Open file
            zdf::par_file part_file;
            zdf::open_part_file( part_file, info, iter_info, path+"/"+info.name, comm );

            // create the datasets
            std::vector<zdf::dataset> dsets( info.nquants );

            for( uint32_t i = 0; i < info.nquants; i++ ) {
                dsets[i].name      = info.quants[i];
                dsets[i].data_type = zdf::data_type<float>();
                dsets[i].ndims     = 1;
                dsets[i].data      = nullptr;
                dsets[i].count[0]  = global; 

                if ( !zdf::start_cdset( part_file, dsets[i] ) ) {
                    util::fatal( 
                        "part2d::particles::save() - Unable to create chunked dataset " + 
                        std::string(dsets[i].name) );
                }
            }

            // Allocate buffer for gathering particle data
            float *d_data = gpu::device::malloc<float>( local );
            float *h_data = gpu::host::malloc<float>( local );

            // Get offsets - this avoids recalculating offsets for each quantity
            uint64_t file_off;
            MPI_Exscan( &local, &file_off, 1, MPI_UINT64_T, MPI_SUM, comm );
            if ( rank == 0 ) file_off = 0;

            // Local data chunk
            zdf::chunk chunk;
            chunk.count[0] = local;
            chunk.start[0] = file_off;
            chunk.stride[0] = 1;
            chunk.data = h_data;

            float2 scale;
            
            // x and y quantities are scaled before saving to file
            scale = make_float2( dx.x, 0 );
            gather( part2d::quantity::x, d_data, scale );
            gpu::device::memcpy_tohost( h_data, d_data, local );
            zdf::write_cdset( part_file, dsets[0], chunk, file_off );

            scale = make_float2( dx.y, 0 );
            gather( part2d::quantity::y, d_data, scale );
            gpu::device::memcpy_tohost( h_data, d_data, local );
            zdf::write_cdset( part_file, dsets[1], chunk, file_off );

            // Remaining quantities are saved "as is"
            for( uint32_t i = 2; i < info.nquants; i++ ) {
                gather( quants[i], d_data );
                gpu::device::memcpy_tohost( h_data, d_data, local );
                zdf::write_cdset( part_file, dsets[i], chunk, file_off );
            }

            // Free temporary memory
            gpu::device::free( d_data );
            gpu::host::free( h_data );

            // close the datasets
            for( uint32_t i = 0; i < info.nquants; i++ ) 
                zdf::end_cdset( part_file, dsets[i] );

            // Close the file
            zdf::close_file( part_file );

            MPI_Comm_free(&comm);
        }

    } else {
        // No particles - root node creates an empty file
        if ( particles -> parallel.root() ) {
            zdf::file part_file;
            zdf::open_part_file( part_file, info, iter_info, path+"/"+info.name );

            for ( uint32_t i = 0; i < info.nquants; i ++) {
                zdf::add_quant_part_file( part_file, info.quants[i],  nullptr, 0 );
            }

            zdf::close_file( part_file );
        }
    }
}


/**
 * @brief Saves charge density to file
 * 
 * The routine will create a new charge grid, deposit the charge and save the grid
 * 
 */
void species::save_charge() const {

    // For linear interpolation we only require 1 guard cell at the upper boundary
    bounds_2d<unsigned int> gc;
    gc.x = {0,1};
    gc.y = {0,1};

    // Deposit charge on device
    grid::tiled2d<float> charge( particles -> get_global_ntiles(), particles -> get_tile_dims(), gc, particles -> parallel );

    charge.zero();

    deposit_charge( charge );

    charge.add_from_gc();

    // Prepare file info
    zdf::grid_axis axis[2];
    axis[0] = zdf::grid_axis {
        .name = (char *) "x",
        .min = 0.,
        .max = box.x,
        .label = (char *) "x",
        .units = (char *) "c/\\omega_n"
    };

    axis[1] = zdf::grid_axis {
        .name = (char *) "y",
        .min = 0.,
        .max = box.y,
        .label = (char *) "y",
        .units = (char *) "c/\\omega_n"
    };

    std::string grid_name = name + "-charge";
    std::string grid_label = name + " \\rho";

    zdf::grid_info info = {
        .name = (char *) grid_name.c_str(),
        .label = (char *) grid_label.c_str(),
        .units = (char *) "n_e",
        .axis  = axis
    };

    zdf::iteration iter_info = {
        .name = (char *) "ITERATION",
        .n = iter,
        .t = iter * dt,
        .time_units = (char *) "1/\\omega_n"
    };

    std::string path = "CHARGE/";
    path += name;
    
    charge.save( info, iter_info, path );
}

namespace phasespace {

template < phasespace::quantity quant >
__device__
float value ( int const i, int const shiftx, int const shifty,
    int2 const * const __restrict__ ix, float2 const * const __restrict__ x,
    float3 const * const __restrict__ u )
{
    if constexpr ( quant == quantity::x  ) return ( shiftx + ix[i].x ) + ( x[i].x + 0.5f );
    if constexpr ( quant == quantity::y  ) return ( shifty + ix[i].y ) + ( x[i].y + 0.5f );
    if constexpr ( quant == quantity::ux ) return u[i].x;
    if constexpr ( quant == quantity::uy ) return u[i].y;
    if constexpr ( quant == quantity::uz ) return u[i].z;
}

namespace kernel {

template < phasespace::quantity quant >
__global__
void dep_pha1(
    float * const __restrict__ d_data, float2 const range, int const size,
    float const norm, 
    part2d::particles_view const part )
{
    const int2 tile_idx = make_int2( blockIdx.x, blockIdx.y );
    const uint2 ntiles    = part.local_ntiles;
    const uint2 tile_dims = part.tile_dims;

    const int tid = tile_idx.y * ntiles.x + tile_idx.x;

    const int part_offset = part.tile_offset[ tid ];
    const int np          = part.tile_np[ tid ];
    int2   * __restrict__ ix = &part.ix[ part_offset ];
    float2 * __restrict__ x  = &part.x[ part_offset ];
    float3 * __restrict__ u  = &part.u[ part_offset ];

    float const pha_rdx = size / (range.y - range.x);

    const int shiftx = (part.local_tile_start.x + tile_idx.x) * tile_dims.x;
    const int shifty = (part.local_tile_start.y + tile_idx.y) * tile_dims.y;

    for( int i = gpu::block::thread_rank(); i < np; i += gpu::block::num_threads() ) {
        float d = phasespace::value<quant>( i, shiftx, shifty, ix, x, u );

        float n =  (d - range.x ) * pha_rdx - 0.5f;
        int   k = floorf( n );
        float w = n - k;

        // Atomic across threads and tiles
        if ((k   >= 0) && (k   < size)) gpu::device::atomic_fetch_add( &d_data[k  ], (1-w) * norm );
        if ((k+1 >= 0) && (k+1 < size)) gpu::device::atomic_fetch_add( &d_data[k+1],    w  * norm );
    }
}

template < phasespace::quantity quant0, phasespace::quantity quant1 >
__global__
void dep_pha2(
    float * const __restrict__ d_data, 
    float2 const range0, int const size0,
    float2 const range1, int const size1,
    float const norm, 
    part2d::particles_view const part )
{
    static_assert( quant1 > quant0, "quant1 must be > quant0" );

    const int2 tile_idx = make_int2( blockIdx.x, blockIdx.y );
    const uint2 ntiles  = part.local_ntiles;
    const auto tile_dims  = part.tile_dims;

    const int tid = tile_idx.y * ntiles.x + tile_idx.x;

    const int part_offset = part.tile_offset[ tid ];
    const int np          = part.tile_np[ tid ];
    int2   * __restrict__ ix  = &part.ix[ part_offset ];
    float2 * __restrict__ x   = &part.x[ part_offset ];
    float3 * __restrict__ u   = &part.u[ part_offset ];

    float const pha_rdx0 = size0 / (range0.y - range0.x);
    float const pha_rdx1 = size1 / (range1.y - range1.x);

    const int shiftx = (part.local_tile_start.x + tile_idx.x) * tile_dims.x;
    const int shifty = (part.local_tile_start.y + tile_idx.y) * tile_dims.y;

    for( int i = gpu::block::thread_rank(); i < np; i += gpu::block::num_threads() ) {
        float d0 = phasespace::value<quant0>( i, shiftx, shifty, ix, x, u );;

        float n0 =  (d0 - range0.x ) * pha_rdx0 - 0.5f;
        int   k0 = floorf( n0 );
        float w0 = n0 - k0;

        float d1 = phasespace::value<quant1>( i, shiftx, shifty, ix, x, u );;

        float n1 =  (d1 - range1.x ) * pha_rdx1 - 0.5f;
        int   k1 = floorf( n1 );
        float w1 = n1 - k1;

        // Most common case, particle inside grid for all deposits
        if ( k0 >= 0 && k0+1 < size0 && k1 >= 0 && k1+1 < size1 ) {
            gpu::device::atomic_fetch_add( &d_data[(k1  )*size0 + k0  ], (1-w0) * (1-w1) * norm );
            gpu::device::atomic_fetch_add( &d_data[(k1  )*size0 + k0+1],    w0  * (1-w1) * norm );
            gpu::device::atomic_fetch_add( &d_data[(k1+1)*size0 + k0  ], (1-w0) *    w1  * norm );
            gpu::device::atomic_fetch_add( &d_data[(k1+1)*size0 + k0+1],    w0  *    w1  * norm );
        } else {
            // corner cases
            if ((k1   >= 0) && (k1   < size1)) {
                if ((k0   >= 0) && (k0   < size0)) 
                    gpu::device::atomic_fetch_add( &d_data[(k1  )*size0 + k0  ], (1-w0) * (1-w1) * norm );
                if ((k0+1 >= 0) && (k0+1 < size0)) 
                    gpu::device::atomic_fetch_add( &d_data[(k1  )*size0 + k0+1],    w0  * (1-w1) * norm );
            }
            if ((k1+1 >= 0) && (k1+1 < size1)) {
                if ((k0   >= 0) && (k0   < size0)) 
                    gpu::device::atomic_fetch_add( &d_data[(k1+1)*size0 + k0  ], (1-w0) *    w1  * norm );
                if ((k0+1 >= 0) && (k0+1 < size0)) 
                    gpu::device::atomic_fetch_add( &d_data[(k1+1)*size0 + k0+1],    w0  *    w1  * norm );
            }
        }
    }
}

} // namespace kernel


/**
 * @brief Helper function to dispatch the appropriate template phasespace deposition
 * 
 * @note 
 * The lambda function should be declared as [&] ( auto qc ), and start with
 *     constexpr auto quant = decltype(qc)::value;
 * The dep_pha kernel can then be called using:
 *     dep_pha1<quant>(...)
 *
 * @tparam F    Generic lambda function type
 * @param q     Phasespace quantity to deposit
 * @param f     lambda function that calls the dep_pha* kernel
 */
template < typename F >
inline void dispatch( quantity q, F && f ) {
    switch( q ) {
    case quantity::x : f( std::integral_constant< quantity, quantity::x >{} ); break;
    case quantity::y : f( std::integral_constant< quantity, quantity::y >{} ); break;
    case quantity::ux: f( std::integral_constant< quantity, quantity::ux>{} ); break;
    case quantity::uy: f( std::integral_constant< quantity, quantity::uy>{} ); break;
    case quantity::uz: f( std::integral_constant< quantity, quantity::uz>{} ); break;
    }
}

} // namespace phasespace

/**
 * @brief Deposit 1D phasespace
 * 
 * Output data will be zeroed before deposition
 * 
 * @param d_data    Output (device) data
 * @param quant     Phasespace quantity
 * @param range     Phasespace value range
 * @param size      Phasespace grid size
 */
void species::dep_phasespace( float * const d_data, const phasespace::quantity quant, 
    float2 range, const int size ) const
{
    // Zero device memory
    gpu::device::zero( d_data, size );
    
    // In OSIRIS we don't take the absolute value of q
    float norm = fabs(q) * ( dx.x * dx.y ) *
                 size / (range.y - range.x) ;

    dim3 grid( particles -> get_local_ntiles().x, particles -> get_local_ntiles().y );
    auto block = 64;

    // Launch the appropriate phasespace deposition kernel
    phasespace::dispatch(quant, [&] ( auto quant_c ) {
        constexpr auto quant = decltype(quant_c)::value;
        
        // Normalize range to cell sizes, if required
        if constexpr ( quant == phasespace::quantity::x ) { range.x /= dx.x; range.y /= dx.x; }
        if constexpr ( quant == phasespace::quantity::y ) { range.x /= dx.y; range.y /= dx.y; }
        
        phasespace::kernel::dep_pha1<quant> <<< grid, block >>> (
            d_data, range, size, norm, 
            particles -> view()
        );
    });
}

/**
 * @brief Deposits a 2D phasespace in a device buffer
 * 
 * @param d_data    Pointer to device buffer
 * @param quant0    Quantity 0
 * @param range0    Range of values of quantity 0
 * @param size0     Phasespace grid size for quantity 0
 * @param quant0    Quantity 1
 * @param range1    Range of values of quantity 1
 * @param size1     Phasespace grid size for quantity 1
 */
void species::dep_phasespace( 
    float * const d_data,
    const phasespace::quantity quant0, float2 range0, const int size0,
    const phasespace::quantity quant1, float2 range1, const int size1 ) const
{
    // Zero device memory
    gpu::device::zero( d_data, size0 * size1 );

    // In OSIRIS we don't take the absolute value of q
    float norm = fabs(q) * ( dx.x * dx.y ) *
                          ( size0 / (range0.y - range0.x) ) *
                          ( size1 / (range1.y - range1.x) );

    dim3 grid( particles -> get_local_ntiles().x, particles -> get_local_ntiles().y );
    auto block = 64;

    // Launch the appropriate phasespace deposition kernel
    phasespace::dispatch(quant0, [&] ( auto qc0 ) {
    phasespace::dispatch(quant1, [&] ( auto qc1 ) {

        constexpr auto quant0 = decltype(qc0)::value;
        constexpr auto quant1 = decltype(qc1)::value;
        
        // Don't generate code for quant1 <= quant0
        if constexpr ( quant1 > quant0 ) {

            // Normalize range to cell sizes, if required
            if constexpr ( quant0 == phasespace::quantity::x ) { range0.x /= dx.x; range0.y /= dx.x; }
            if constexpr ( quant0 == phasespace::quantity::y ) { range0.x /= dx.y; range0.y /= dx.y; }
            if constexpr ( quant1 == phasespace::quantity::x ) { range1.x /= dx.x; range1.y /= dx.x; }
            if constexpr ( quant1 == phasespace::quantity::y ) { range1.x /= dx.y; range1.y /= dx.y; }
            
            phasespace::kernel::dep_pha2<quant0,quant1> <<< grid, block >>> (
                d_data, range0, size0, range1, size1, norm, 
                particles -> view()
            );
        }
    });
    });
}


/**
 * @brief Save 1D phasespace
 * 
 * @param q         Phasespace quantity
 * @param range     Phasespace range
 * @param size      Phasespace grid size
 */
void species::save_phasespace( phasespace::quantity quant, float2 const range, 
    int const size ) const
{
    // Get metadata for quantity
    std::string qname, qlabel, qunits;
    phasespace::qinfo( quant, qname, qlabel, qunits );
    
    // Prepare file info
    zdf::grid_axis axis = {
        .name = (char *) qname.c_str(),
        .min = range.x,
        .max = range.y,
        .label = (char *) qlabel.c_str(),
        .units = (char *) qunits.c_str()
    };

    std::string pha_name  = name + "-" + qname;
    std::string pha_label = name + "\\,(" + qlabel+")";

    zdf::grid_info info = {
        .name = (char *) pha_name.c_str(),
        .ndims = 1,
        .label = (char *) pha_label.c_str(),
        .units = (char *) "n_e",
        .axis  = &axis
    };

    info.count[0] = size;

    zdf::iteration iter_info = {
        .name = (char *) "ITERATION",
        .n = iter,
        .t = iter * dt,
        .time_units = (char *) "1/\\omega_n"
    };

    // Deposit local 1D phasespace
    float * d_data = gpu::device::malloc<float>( size );

    dep_phasespace( d_data, quant, range, size );

    // Add contributions from all parallel nodes to root node. The deposit must
    // be complete before MPI accesses the data
    gpu::device::sync();
    particles -> parallel.reduce( d_data, size, mpi::sum );

    // Save file (data is on root node)
    if ( particles -> parallel.root() ) {
        float * h_data = gpu::host::malloc<float>( size );
        gpu::device::memcpy_tohost(  h_data, d_data, size );
        zdf::save_grid( h_data, info, iter_info, "PHASESPACE/" + name );
        gpu::host::free( h_data );
    }

    gpu::device::free( d_data );
}

/**
 * @brief Save 2D phasespace
 * 
 * @param quant0    Quantity 0
 * @param range0    Range of values of quantity 0
 * @param size0     Phasespace grid size for quantity 0
 * @param quant1    Quantity 1
 * @param range1    Range of values of quantity 1
 * @param size1     Phasespace grid size for quantity 0
 */
void species::save_phasespace( 
    phasespace::quantity quant0, float2 const range0, int const size0,
    phasespace::quantity quant1, float2 const range1, int const size1 )
    const
{

    if ( quant0 >= quant1 ) {
        std::cerr << "(*error*) for 2D phasespaces, the 2nd quantity must be indexed higher than the first one\n";
        return;
    }

    std::string qname0, qlabel0, qunits0;
    std::string qname1, qlabel1, qunits1;

    phasespace::qinfo( quant0, qname0, qlabel0, qunits0 );
    phasespace::qinfo( quant1, qname1, qlabel1, qunits1 );
    
    // Prepare file info
    zdf::grid_axis axis[2] = {
        zdf::grid_axis {
            .name = (char *) qname0.c_str(),
            .min = range0.x,
            .max = range0.y,
            .label = (char *) qlabel0.c_str(),
            .units = (char *) qunits0.c_str()
        },
        zdf::grid_axis {
            .name = (char *) qname1.c_str(),
            .min = range1.x,
            .max = range1.y,
            .label = (char *) qlabel1.c_str(),
            .units = (char *) qunits1.c_str()
        }
    };

    std::string pha_name  = name + "-" + qname0 + qname1;
    std::string pha_label = name + " \\,(" + qlabel0 + "\\rm{-}" + qlabel1+")";

    zdf::grid_info info = {
        .name = (char *) pha_name.c_str(),
        .ndims = 2,
        .count = { static_cast<unsigned>(size0), static_cast<unsigned>(size1), 0 },
        .label = (char *) pha_label.c_str(),
        .units = (char *) "n_e",
        .axis  = axis
    };

    zdf::iteration iter_info = {
        .name = (char *) "ITERATION",
        .n = iter,
        .t = iter * dt,
        .time_units = (char *) "1/\\omega_n"
    };

    // Deposit local 2D phasespace
    float * d_data = gpu::device::malloc<float>( size0 * size1 );
    dep_phasespace( d_data, quant0, range0, size0, quant1, range1, size1 );

    // Add contributions from all parallel nodes to root node. The deposit must
    // be complete before MPI accesses the data
    gpu::device::sync();
    particles -> parallel.reduce( d_data, size0 * size1, mpi::sum );

    // Save file (data is on root node)
    if ( particles -> parallel.root() ) {
        float * h_data = gpu::host::malloc<float>( size0 * size1 );
        gpu::device::memcpy_tohost( h_data, d_data, size0 * size1 );
        zdf::save_grid( h_data, info, iter_info, "PHASESPACE/" + name );
        gpu::host::free( h_data );
    }

    gpu::device::free( d_data );
}

} // namespace em2ds
