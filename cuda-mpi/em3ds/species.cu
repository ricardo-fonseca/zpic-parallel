#include "species.hpp"

#include <vector>
#include <cstddef>
#include <iostream>
#include <string>
#include <type_traits>

#include "core/gpu.cuh"
#include "grid/tiled3d.cuh"
#include "parallel/partition.hpp"
#include "util/memory.cuh"


namespace em3ds {

/**
 * The following values were taken from the em3d code (themselves taken from
 * the 2D code, determined experimentally using a single NVIDIA A100 80GB
 * PCIe board), they have not been tuned for em3ds yet
 *
 */


/// @brief Optimal minimum number of blocks for move kernel
int constexpr opt_move_min_blocks = 2048;

/**
 * @brief Initialize data structures and inject initial particle distribution
 *
 * @param box_              Global simulation box size
 * @param global_ntiles     Global number of tiles
 * @param tile_dims         Individual tile grid size
 * @param dt_               Time step
 * @param id_               Species unique identifier
 * @param parallel          Parallel configuration
 */
template< class P >
void species_t<P>::initialize( float3 const box_, uint3 const global_ntiles, uint3 const tile_dims,
    double const dt_, int const id_, mpi::cart3d & parallel ) {

    // Only periodic boundaries are supported
    if ( ! ( parallel.periodic.x && parallel.periodic.y && parallel.periodic.z ) ) {
        util::fatal( "em3ds::species: only periodic boundaries are supported, the parallel"
                     " partition must be periodic along x, y and z" );
    }

    // Store simulation box size
    box = box_;

    // Store simulation time step
    dt = dt_;

    // Store species id (used by RNG)
    id = id_;

    // Set charge normalization factor
    q = copysign( density->n0 , m_q ) / (ppc.x * ppc.y * ppc.z);

    // Get global grid size
    auto  global_dims = tile_dims * global_ntiles;

    // Set cell size
    dx.x = box.x / (global_dims.x);
    dx.y = box.y / (global_dims.y);
    dx.z = box.z / (global_dims.z);

    /// @brief Number of tiles in local parallel node
    uint3 local_ntiles = parallel.grid_size( global_ntiles );

    /// @brief Local parallel node grid size
    uint3  local_dims = tile_dims * local_ntiles;

    // Reference number maximum number of particles
    unsigned int max_part = 1.2 * local_dims.x * local_dims.y * local_dims.z * ppc.x * ppc.y * ppc.z;

    // Create particle data structures
    int3 const periodic = make_int3( 1, 1, 1 );
    particles = new P( global_ntiles, tile_dims, max_part, parallel, periodic );
    tmp = new P( global_ntiles, tile_dims, max_part, parallel, periodic );
    sort = new part3d::particle_sort( local_ntiles, max_part, parallel, periodic );
    np_inj = gpu::device::malloc<int>( part3d::local_tiles( local_ntiles ) );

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
    auto num_part = gpu::device::exscan_reduce_add( particles -> get_tile_offset(), np_inj, part3d::local_tiles( local_ntiles ) );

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
    udist -> set( *particles, dx, make_float3( 0, 0, 0 ), id );
}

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
 * @brief Linear (1st order) weights of the 2 nodes (i, i+1) along each
 *        direction for a particle at position x inside cell i
 *
 * @note Particle positions are normalized to the cell size, in the range
 *       [-0.5, 0.5), with x = -0.5 at node i
 */
struct node_weights {
    float2 x, y, z;

    __device__ node_weights( const float3 pos ) :
        x( make_float2( 0.5f - pos.x, 0.5f + pos.x ) ),
        y( make_float2( 0.5f - pos.y, 0.5f + pos.y ) ),
        z( make_float2( 0.5f - pos.z, 0.5f + pos.z ) ) {}
};

/**
 * @brief Interpolate EM field values at particle position using linear
 *        (1st order) interpolation.
 *
 * @note All field components are defined at the cell nodes (spectral
 *       solver, no staggering). The node (i,j,k) is at the lower corner of
 *       the cell.
 *
 * @param E         Pointer to position (0,0,0) of E field grid
 * @param B         Pointer to position (0,0,0) of B field grid
 * @param ystride   E and B grids y stride
 * @param zstride   E and B grids z stride
 * @param ix        Particle cell index
 * @param x         Particle postion inside cell
 * @param e[out]    E field at particle position
 * @param b[out]    B field at particle position
 */
__device__
void interpolate_fld(
    float3 const * const __restrict__ E,
    float3 const * const __restrict__ B,
    const int ystride, const int zstride,
    const int3 ix, const float3 x, float3 & e, float3 & b)
{
    const node_weights w( x );

    const int idx = ix.z * zstride + ix.y * ystride + ix.x;

    e = make_float3( 0, 0, 0 );
    b = make_float3( 0, 0, 0 );

    #pragma unroll
    for( int k = 0; k < 2; k++ ) {
        const float wz = k ? w.z.y : w.z.x;
        #pragma unroll
        for( int j = 0; j < 2; j++ ) {
            const float wyz = wz * ( j ? w.y.y : w.y.x );
            #pragma unroll
            for( int i = 0; i < 2; i++ ) {
                const float s = wyz * ( i ? w.x.y : w.x.x );
                const int n = idx + k * zstride + j * ystride + i;

                const float3 en = E[ n ];
                const float3 bn = B[ n ];

                e.x = fma( s, en.x, e.x );
                e.y = fma( s, en.y, e.y );
                e.z = fma( s, en.z, e.z );

                b.x = fma( s, bn.x, b.x );
                b.y = fma( s, bn.y, b.y );
                b.z = fma( s, bn.z, b.z );
            }
        }
    }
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
 * @param alpha     Normalization
 * @param e         E-field interpolated at particle position
 * @param b         B-field interpolated at particle position
 * @param u         Initial particle momentum
 * @param energy    Particle energy (time centered)
 * @return float3   Final particle momentum
 */
__device__
float3 dudt_boris( const float alpha, float3 e, float3 b, float3 u, double & energy )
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
 * This is similar to the dudt_boris method above, but the rotation is done
 * using an exact Euler-Rodrigues method.
 *
 * @param alpha     Normalization
 * @param e         E-field interpolated at particle position
 * @param b         B-field interpolated at particle position
 * @param u         Initial particle momentum
 * @param energy    Particle energy (time centered)
 * @return float3   Final particle momentum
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
        float const s = -(( bnorm > 0 ) ? sin( bnorm / 2 ) / bnorm : 0.5f );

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
 * @brief Optimal block size for the move / deposit kernel, per accumulator
 *        type
 *
 * @note acc::fixed64 uses twice the shared memory of acc::fp32
 *       ( 4 * tile_vol * 8 bytes, 42.6 kB for 8^3 tiles with guard cells
 *       {1,2}), so only 3 blocks fit in an SM (164 kB): 3 x 256 = 768
 *       threads. With 512 thread blocks (48 registers) 2 blocks fit, i.e.
 *       1024 threads / SM (384 thread blocks would allow 3 x 384 = 1152).
 */
template< class A > constexpr int opt_move_block = 256;
template<> constexpr int opt_move_block< acc::fixed64 > = 512;

/**
 * @brief Minimum number of resident blocks per SM for the move / deposit
 *        kernel (__launch_bounds__), per accumulator type
 *
 * @note Limits the number of registers so that these blocks fit in an SM
 *       (65536 registers): with 2 x 512 threads at most 64 registers. For
 *       3 x 384 threads use 3 (at most 56 registers). 0 leaves the minimum
 *       unspecified (an explicit value of 1 changes the register allocation
 *       of acc::fp32 from 48 to 59 registers).
 */
template< class A > constexpr int opt_move_sm_blocks = 0;
template<> constexpr int opt_move_sm_blocks< acc::fixed64 > = 2;

/**
 * @brief Block size for the fused push / move / deposit kernel, per
 *        accumulator type
 *
 * @note The kernel keeps the E and B tiles (2 x 12 bytes per node) and the
 *       current / charge accumulators (4 x 4 x A::planes bytes per node) in
 *       shared memory: 74.5 kB (fixed64) or 53.2 kB (fp32) for 8^3 tiles with
 *       guard cells {1,2}, so only 2 (fixed64) or 3 (fp32) blocks fit in an
 *       SM; large blocks keep the occupancy up.
 */
template< class A > constexpr int opt_fused_block = 512;

/**
 * @brief Minimum number of resident blocks per SM for the fused push / move /
 *        deposit kernel (__launch_bounds__), per accumulator type
 *
 * @note 2 x 512 threads: at most 64 registers
 */
template< class A > constexpr int opt_fused_sm_blocks = 2;

/// @brief Optimal minimum number of blocks for the fused push / move / deposit kernel
int constexpr opt_fused_min_blocks = 2048;

/**
 * @brief Deposit a scalar quantity at the 8 nodes around a particle position
 *
 * @tparam A        Accumulator type (see acc::)
 * @param buf       Pointer to position (0,0,0) of the (shared memory) accumulator grid
 * @param plane     Accumulator plane stride (words, see acc::)
 * @param ystride   Grid y stride
 * @param zstride   Grid z stride
 * @param ix        Particle cell index
 * @param x         Particle position inside cell
 * @param val       Value to deposit (in accumulator units)
 */
template< class A >
__device__
inline void dep_nodes( typename A::word * const __restrict__ buf, const int plane,
    const int ystride, const int zstride,
    const int3 ix, const float3 x, const float val )
{
    const node_weights w( x );
    const int idx = ix.z * zstride + ix.y * ystride + ix.x;

    #pragma unroll
    for( int k = 0; k < 2; k++ ) {
        const float wz = val * ( k ? w.z.y : w.z.x );
        #pragma unroll
        for( int j = 0; j < 2; j++ ) {
            const float wyz = wz * ( j ? w.y.y : w.y.x );
            const int n = idx + k * zstride + j * ystride;
            A::add( & buf[ n     ], plane, wyz * w.x.x );
            A::add( & buf[ n + 1 ], plane, wyz * w.x.y );
        }
    }
}

/**
 * @brief Deposit current from single particle
 *
 * @note The current is deposited at the cell nodes, using the particle
 *       position at the middle of the time step (time centered with the
 *       particle velocity)
 *
 * @tparam A        Accumulator type (see acc::)
 * @param J         Electric current accumulator, 3 (x,y,z) interleaved values
 *                  per node
 * @param plane     Accumulator plane stride (words, see acc::)
 * @param ystride   y-stride for J (in nodes)
 * @param zstride   z-stride for J (in nodes)
 * @param ix0       Initial position of particle (cell)
 * @param x0        Initial position of particle (position inside cell)
 * @param u         Particle momenta
 * @param rg        1 / Lorentz γ
 * @param delta     Particle motion normalized to cell size
 * @param q         Particle charge (in accumulator units)
 */
template< class A >
__device__
inline void dep_current(
    typename A::word * const __restrict__ J, const int plane,
    const int ystride, const int zstride,
    int3 const ix0, float3 const x0, float3 const u,
    float const rg, float3 const delta, float const q ) {

    // Find position time centered with velocity
    const float3 x1 = make_float3(
        x0.x + 0.5f * delta.x,
        x0.y + 0.5f * delta.y,
        x0.z + 0.5f * delta.z
    );

    const int3 deltai = make_int3(
        ((x1.x >= 0.5f) - (x1.x < -0.5f)),
        ((x1.y >= 0.5f) - (x1.y < -0.5f)),
        ((x1.z >= 0.5f) - (x1.z < -0.5f))
    );

    const int3 ix  = make_int3( ix0.x + deltai.x, ix0.y + deltai.y, ix0.z + deltai.z );
    const float3 x = make_float3( x1.x - deltai.x, x1.y - deltai.y, x1.z - deltai.z );

    const node_weights w( x );
    const int idx = ix.z * zstride + ix.y * ystride + ix.x;

    const float3 j = make_float3( q * u.x * rg, q * u.y * rg, q * u.z * rg );

    #pragma unroll
    for( int k = 0; k < 2; k++ ) {
        const float wz = k ? w.z.y : w.z.x;
        #pragma unroll
        for( int jj = 0; jj < 2; jj++ ) {
            const float wyz = wz * ( jj ? w.y.y : w.y.x );
            #pragma unroll
            for( int i = 0; i < 2; i++ ) {
                const float s = wyz * ( i ? w.x.y : w.x.x );
                typename A::word * const tgt = & J[ 3 * ( idx + k * zstride + jj * ystride + i ) ];
                A::add( & tgt[0], plane, s * j.x );
                A::add( & tgt[1], plane, s * j.y );
                A::add( & tgt[2], plane, s * j.z );
            }
        }
    }
}

/**
 * @brief kernel for moving particles (no current/charge deposition)
 *
 * @note Launch with grid( local tiles )
 *
 * @param part      particle data
 * @param dt_dx     Time step over cell size
 * @param d_nmove   Number of particles moved
 */
template< class V >
__global__
void move(
    V const part,
    float3 const dt_dx,
    unsigned long long * const __restrict__ d_nmove )
{
    const int tid = blockIdx.x;

    const int part_offset    = part.tile_offset[ tid ];
    const int np             = part.tile_np[ tid ];
    int3   * __restrict__ ix = &part.ix[ part_offset ];
    float3 * __restrict__ x  = &part.x[ part_offset ];
    float3 * __restrict__ u  = &part.u[ part_offset ];

    for( int i = gpu::block::thread_rank(); i < np; i+= gpu::block::num_threads() ) {
        float3 pu = u[i];
        float3 x0 = x[i];
        int3 ix0 =ix[i];

        // Get 1 / Lorentz gamma
        float rg = rgamma( pu );

        // Get particle motion
        float3 delta = make_float3(
            dt_dx.x * rg * pu.x,
            dt_dx.y * rg * pu.y,
            dt_dx.z * rg * pu.z
        );

        // Advance position
        float3 x1 = make_float3(
            x0.x + delta.x,
            x0.y + delta.y,
            x0.z + delta.z
        );

        // Check for cell crossings
        int3 deltai = make_int3(
            ((x1.x >= 0.5f) - (x1.x < -0.5f)),
            ((x1.y >= 0.5f) - (x1.y < -0.5f)),
            ((x1.z >= 0.5f) - (x1.z < -0.5f))
        );

        // Correct position and store
        x1.x -= deltai.x;
        x1.y -= deltai.y;
        x1.z -= deltai.z;

        x[i] = x1;

        // Modify cell and store
        int3 ix1 = make_int3(
            ix0.x + deltai.x,
            ix0.y + deltai.y,
            ix0.z + deltai.z
        );
        ix[i] = ix1;
    }

    if ( gpu::block::thread_rank() == 0 ) {
        // Update total particle pushes counter (for performance metrics)
        unsigned long long np64 = np;
        gpu::device::atomic_fetch_add( d_nmove, np64 );
    }
}

/**
 * @brief Charge of particle i in accumulator units
 *
 * @note For particles with an individual charge (species_q) the reference
 *       value qs (charge q, see acc::units()) is weighted by q_i / q, which
 *       is in [0,1], so the accumulator units (and overflow bounds) are those
 *       of the reference charge. The weight is exactly 1 for q_i = q.
 *
 * @tparam V        Particle data view type
 * @param qs        Reference particle charge, in accumulator units
 * @param pq        Individual particle charges (tile), unused without them
 * @param q         Reference particle charge
 * @param i         Particle index (tile)
 */
template< class V >
__device__ inline float part_qs( float const qs, float const * __restrict__ pq, float const q, int const i ) {
    if constexpr ( has_charge< V > ) return qs * ( pq[i] / q );
    else return qs;
}

/**
 * @brief Moves a single particle, depositing current (time centered) and
 *        charge (new position) into the shared memory accumulators
 *
 * @tparam A        Accumulator type (see acc::)
 * @param J         Current accumulator, position (0,0,0), 3 interleaved values per node
 * @param rho       Charge accumulator, position (0,0,0)
 * @param plane     Accumulator plane stride (words, see acc::)
 * @param ystride   Accumulator y stride (nodes)
 * @param zstride   Accumulator z stride (nodes)
 * @param dt_dx     Ratio between time step and cell size (x/y/z)
 * @param qs        Particle charge (in accumulator units)
 * @param pu        Particle momentum (generalized velocity)
 * @param ix        [in/out] Particle cell
 * @param x         [in/out] Particle position inside the cell
 */
template< class A >
__device__ inline void move_dep_part(
    typename A::word * const __restrict__ J, typename A::word * const __restrict__ rho,
    int const plane, int const ystride, int const zstride,
    float3 const dt_dx, float const qs, float3 const pu, int3 & ix, float3 & x )
{
    float3 const x0  = x;
    int3   const ix0 = ix;

    // Get 1 / Lorentz gamma
    float const rg = rgamma( pu );

    // Get particle motion
    float3 const delta = make_float3(
        dt_dx.x * rg * pu.x,
        dt_dx.y * rg * pu.y,
        dt_dx.z * rg * pu.z
    );

    // Deposit current
    dep_current<A>( J, plane, ystride, zstride, ix0, x0, pu, rg, delta, qs );

    // Advance position
    float3 x1 = make_float3(
        x0.x + delta.x,
        x0.y + delta.y,
        x0.z + delta.z
    );

    // Check for cell crossings
    int3 const deltai = make_int3(
        ((x1.x >= 0.5f) - (x1.x < -0.5f)),
        ((x1.y >= 0.5f) - (x1.y < -0.5f)),
        ((x1.z >= 0.5f) - (x1.z < -0.5f))
    );

    // Correct position
    x1.x -= deltai.x;
    x1.y -= deltai.y;
    x1.z -= deltai.z;

    // Modify cell
    int3 const ix1 = make_int3(
        ix0.x + deltai.x,
        ix0.y + deltai.y,
        ix0.z + deltai.z
    );

    // Deposit charge
    dep_nodes<A>( rho, plane, ystride, zstride, ix1, x1, qs );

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
 *       dynamic shared memory.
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
 * @param dt_dx             Ratio between time step and cell size (x/y/z)
 * @param q                 Particle charge
 * @param max_np            Maximum number of particles accumulated in shared
 *                          memory before adding the values to the global
 *                          grids (A::sets only)
 * @param d_nmove           (out) Number of particles pushed (for performance metrics)
 */
template< class A, class V >
__global__ __launch_bounds__(opt_move_block<A>, opt_move_sm_blocks<A>)
void move_deposit(
    V const part,
    grid::tiled3d_view<float3> current,
    grid::tiled3d_view<float> charge,
    float3 const dt_dx, float const q, int const max_np,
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
    int const zstride = current.tile_zstride();

    const int part_offset    = part.tile_offset[ tile_id ];
    int3   * __restrict__ ix = &part.ix[ part_offset ];
    float3 * __restrict__ x  = &part.x[ part_offset ];
    float3 * __restrict__ u  = &part.u[ part_offset ];

    float * dev_J   = reinterpret_cast< float * > ( current.tile_buffer(tile_id));
    float * dev_rho = charge.tile_buffer(tile_id);

    // Individual particle charges (species_q)
    [[maybe_unused]] float const * __restrict__ pq = nullptr;
    if constexpr ( has_charge< V > ) pq = &part.q[ part_offset ];

    // Process particles in sets of at most set_np particles
    for( int set_begin = begin; set_begin < end; set_begin += set_np ) {
        const int set_end = ( set_begin + set_np < end ) ? set_begin + set_np : end;

        // Zero local buffers
        gpu::block::zero( _current_buffer, 3 * current.tile_vol );
        gpu::block::zero( _charge_buffer, charge.tile_vol );
        if constexpr ( A::planes > 1 ) gpu::block::zero( & _current_buffer[ plane ], plane );
        gpu::block::sync();

        for( int i = set_begin + gpu::block::thread_rank(); i < set_end; i += gpu::block::num_threads() ) {
            int3   pix = ix[i];
            float3 px  = x[i];

            move_dep_part<A>( J, rho, plane, ystride, zstride, dt_dx, part_qs<V>( qs, pq, q, i ), u[i], pix, px );

            // Store result
            x[i]  = px;
            ix[i] = pix;
        }

        gpu::block::sync();

        // Add current and charge to global buffers using coallesced access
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
 * @brief Fused kernel for advancing particle momenta, moving particles and
 *        depositing current and charge
 *
 * @note Combines the momentum advance (field interpolation and pusher) with
 *       move_deposit(), reading / writing the particle data only once. Launch with grid( local tiles,
 *       blocks_per_tile ) (see move_deposit()) and block( opt_fused_block<A> ).
 *       Requires 2 * E_grid.tile_vol * sizeof(float3) +
 *       ( 3 * current.tile_vol + charge.tile_vol ) * A::planes * 4 bytes of
 *       dynamic shared memory.
 *
 * @tparam type         Pusher type
 * @tparam A            Shared memory accumulator type (see acc::)
 * @param part          Particle data
 * @param E_grid        E field tiled grid view
 * @param B_grid        B field tiled grid view
 * @param alpha         Pusher normalization parameter
 * @param current       Electric current density
 * @param charge        Electric charge density
 * @param dt_dx         Ratio between time step and cell size (x/y/z)
 * @param q             Particle charge
 * @param max_np        Maximum number of particles per set (A::sets only)
 * @param d_energy      (out) Total particle energy (added)
 * @param d_nmove       (out) Number of particles pushed (for performance metrics)
 * @param exit          (in/out) Tracking of particles leaving their tiles (see
 *                      part3d::tile_exit)
 */
template< species_base::pusher type, class A, class V >
__global__ __launch_bounds__(opt_fused_block<A>, opt_fused_sm_blocks<A>)
void push_move_deposit(
    V const part,
    grid::tiled3d_view<const float3> const E_grid, grid::tiled3d_view<const float3> const B_grid,
    float const alpha,
    grid::tiled3d_view<float3> current,
    grid::tiled3d_view<float> charge,
    float3 const dt_dx, float const q, int const max_np,
    double * __restrict__ d_energy,
    unsigned long long * const __restrict__ d_nmove,
    part3d::tile_exit_view const exit )
{
    const int tile_id   = blockIdx.x;
    const int tile_np   = part.tile_np[ tile_id ];

    // Select subset of particles to process (if gridDim.y > 1)
    const int set_size = roundup<gpu::warp_size>(( tile_np + gridDim.y - 1 ) / gridDim.y);
    const int begin = blockIdx.y * set_size;

    // If the block does not have any particles to process return
    if ( begin >= tile_np ) return;

    const int end   = ( begin + set_size < tile_np ) ? begin + set_size : tile_np;

    // Particles leaving the tile
    part3d::tile_exit tracker( exit, tile_id );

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
    int const f_zstride = E_grid.tile_zstride();

    // Accumulator units
    float unit, qs;
    A::units( q, unit, qs );
    const int set_np = A::sets ? max_np : end - begin;

    word * __restrict__ J   = & _current_buffer[ 3 * current.inner_offset ];
    word * __restrict__ rho = & _charge_buffer[ charge.inner_offset ];
    int const ystride = current.tile_ystride();
    int const zstride = current.tile_zstride();

    const int part_offset    = part.tile_offset[ tile_id ];
    int3   * __restrict__ ix = &part.ix[ part_offset ];
    float3 * __restrict__ x  = &part.x[ part_offset ];
    float3 * __restrict__ u  = &part.u[ part_offset ];

    float * dev_J   = reinterpret_cast< float * > ( current.tile_buffer(tile_id));
    float * dev_rho = charge.tile_buffer(tile_id);

    // Individual particle charges (species_q)
    [[maybe_unused]] float const * __restrict__ pq = nullptr;
    if constexpr ( has_charge< V > ) pq = &part.q[ part_offset ];

    double energy = 0;

    // Process particles in sets of at most set_np particles
    for( int set_begin = begin; set_begin < end; set_begin += set_np ) {
        const int set_end = ( set_begin + set_np < end ) ? set_begin + set_np : end;

        // Zero local buffers (the sync also makes the E / B copy visible)
        gpu::block::zero( _current_buffer, 3 * current.tile_vol );
        gpu::block::zero( _charge_buffer, charge.tile_vol );
        if constexpr ( A::planes > 1 ) gpu::block::zero( & _current_buffer[ plane ], plane );
        gpu::block::sync();

        for( int i = set_begin + gpu::block::thread_rank(); i < set_end; i += gpu::block::num_threads() ) {
            int3   pix = ix[i];
            float3 px  = x[i];

            // Interpolate field
            float3 e, b;
            interpolate_fld( E, B, f_ystride, f_zstride, pix, px, e, b );

            // Advance momentum
            float3 pu = u[i];
            if constexpr ( has_charge< V > ) {
                // Particle energy weighted by q_i / q
                double part_energy = 0;
                if constexpr ( type == species_base::pusher::boris ) pu = dudt_boris( alpha, e, b, pu, part_energy );
                if constexpr ( type == species_base::pusher::euler ) pu = dudt_boris_euler( alpha, e, b, pu, part_energy );
                energy += ( pq[i] / q ) * part_energy;
            } else {
                if constexpr ( type == species_base::pusher::boris ) pu = dudt_boris( alpha, e, b, pu, energy );
                if constexpr ( type == species_base::pusher::euler ) pu = dudt_boris_euler( alpha, e, b, pu, energy );
            }

            // Move particle, deposit current and charge
            move_dep_part<A>( J, rho, plane, ystride, zstride, dt_dx, part_qs<V>( qs, pq, q, i ), pu, pix, px );
            tracker.check( i, pix );

            // Store result
            u[i]  = pu;
            x[i]  = px;
            ix[i] = pix;
        }

        gpu::block::sync();

        // Add current and charge to global buffers using coallesced access
        add_acc<A>( _current_buffer, current.tile_vol, charge.tile_vol, dev_J, dev_rho, unit );

        // Make sure all threads are done with the shared memory buffers
        // before they are zeroed for the next set
        gpu::block::sync();
    }

    tracker.finish( end - begin );

    // Add up energy from all particles
    energy = gpu::warp::reduce_add( energy );
    if ( gpu::warp::thread_rank() == 0 ) {
        gpu::device::atomic_fetch_add( d_energy, energy );
    }

    if ( gpu::block::thread_rank() == 0 && blockIdx.y == 0 ) {
        // Update total particle pushes counter (for performance metrics)
        unsigned long long np64 = tile_np;
        gpu::device::atomic_fetch_add( d_nmove, np64 );
    }
}

/**
 * @brief kernel for depositing charge from all species particles
 *
 * @note Launch with grid( local tiles )
 *
 * @param part      Particle data
 * @param q_ref     Species (reference) charge per particle; particles with an
 *                  individual charge (species_q) use their own charge
 * @param charge    Charge density grid
 */
template< class V >
__global__
void dep_charge_all(
    V const part, const float q_ref,
    grid::tiled3d_view<float> charge )
{
    const int tid      = blockIdx.x;
    const int np       = part.tile_np[ tid ];

    // If tile is empty, return
    if ( np <= 0 ) return;

    float * __restrict__ const _charge_buffer = gpu::block::shared_mem<float>();

    // Zero shared memory and sync.
    gpu::block::zero( _charge_buffer, charge.tile_vol );

    float * __restrict__ rho = & _charge_buffer[ charge.inner_offset ];

    gpu::block::sync();

    const int part_off = part.tile_offset[ tid ];

    int3   const * __restrict__ const ix = &part.ix[ part_off ];
    float3 const * __restrict__ const x  = &part.x[ part_off ];
    const int ystride = charge.tile_ystride();
    const int zstride = charge.tile_zstride();

    for( int i = gpu::block::thread_rank(); i < np; i += gpu::block::num_threads() ) {
        float q = q_ref;
        if constexpr ( has_charge< V > ) q = part.q[ part_off + i ];
        dep_nodes<acc::fp32>( rho, 0, ystride, zstride, ix[i], x[i], q );
    }

    gpu::block::sync();

    // Copy data to global memory
    float * __restrict__ tgt = charge.tile_buffer(tid);
    for( unsigned i = gpu::block::thread_rank(); i < charge.tile_vol; i += gpu::block::num_threads() )
        tgt[i] += _charge_buffer[i];
}

} // namespace kernel

/**
 * @brief Helper function to dispatch the pusher type as a compile time
 *        constant
 *
 * @note The lambda function should be declared as [&] ( auto pc ), and start
 *       with
 *           constexpr auto type = decltype(pc)::value;
 *       Templated kernels can then be called as kernel<type>(...)
 *
 * @tparam F    Generic lambda function type
 * @param p     Pusher type
 * @param f     Lambda function that launches the kernel
 */
template < typename F >
inline void dispatch_pusher( species_base::pusher p, F && f ) {
    switch( p ) {
    case species_base::pusher::boris: f( std::integral_constant< species_base::pusher, species_base::pusher::boris >{} ); break;
    case species_base::pusher::euler: f( std::integral_constant< species_base::pusher, species_base::pusher::euler >{} ); break;
    }
}

/**
 * @brief Sets the shared memory size of a particle kernel that deposits
 *        current and charge, stopping the code if the tiles are too large for
 *        the device
 *
 * @note emf checks the shared memory required for the E and B tiles, but the
 *       kernels using this function require more memory, because of the current
 *       and charge accumulators
 *
 * @param kernel        Kernel function
 * @param shm_size      Shared memory size in bytes
 * @param fp32_size     Shared memory size in bytes when using deposit::fp32,
 *                      suggested in the error message if smaller and if it fits
 * @param desc          Kernel description (for the error message)
 * @param name          Species name
 * @param tile_dims     Tile size
 */
template< class K >
void set_deposit_shmem_size( K * const kernel, size_t const shm_size, size_t const fp32_size,
    char const * const desc, std::string const & name, uint3 const tile_dims )
{
    cudaError_t const err = gpu::block::set_shmem_size( kernel, shm_size );
    if ( err == cudaSuccess ) return;

    size_t const max_size = gpu::block::shared_mem_size();

    // Not a size issue (the kernel may also use some static shared memory)
    if ( shm_size + 1024 < max_size ) gpu::check_err( err, "unable to set the shared memory size" );

    auto kb = []( size_t const bytes ) { return std::to_string( ( bytes + 1023 ) / 1024 ) + " kB"; };

    std::string msg = "species " + name + ": " + to_string( tile_dims ) + " tiles are too large, the " + desc +
        " kernel requires " + kb( shm_size ) + " of shared memory (the maximum is " + kb( max_size ) +
        "). Use smaller tiles";
    if ( fp32_size < shm_size && fp32_size < max_size ) {
        msg += ", or float current / charge deposition (species::deposit::fp32, " + kb( fp32_size ) + ")";
    }
    util::fatal( msg );
}

/**
 * @brief Launches the move / deposit kernel with accumulator type A
 *
 * @param name      Species name (for error messages)
 */
template< class A, class V >
void launch_move_deposit( std::string const & name, dim3 const grid_dim,
    V const part,
    grid::tiled3d_vec3<float> & J, grid::tiled3d<float> & rho,
    float3 const dt_dx, float const q, int const max_np,
    unsigned long long * d_nmove )
{
    // Current and charge shared memory accumulators
    size_t const shm_size = ( 3 * J.tile_vol + rho.tile_vol ) * A::planes * sizeof( typename A::word );

    int const block = kernel::opt_move_block<A>;

    // Size with float deposition, for the error message
    size_t const fp32_size = ( 3 * J.tile_vol + rho.tile_vol ) * sizeof( float );
    set_deposit_shmem_size( kernel::move_deposit<A,V>, shm_size, fp32_size, "move / deposit", name, J.tile_dims );
    kernel::move_deposit<A,V> <<< grid_dim, block, shm_size >>> (
        part, J.view(), rho.view(), dt_dx, q, max_np, d_nmove
    );
}

/**
 * @brief Moves particles and deposit current and charge
 *
 * Current and charge will be accumulated on existing data
 *
 * @param J         Electric current density
 * @param rho       Electric charge density
 */
template< class P >
void species_t<P>::move( grid::tiled3d_vec3<float> & J, grid::tiled3d<float> & rho )
{
    // The shared memory buffers assume the same tiling for J and rho
    if ( J.tile_vol != rho.tile_vol || J.get_local_ntiles() != rho.get_local_ntiles() ) {
        util::fatal( "species::move(): current and charge grids must have the same tiling" );
    }

    const float3 dt_dx = make_float3(
        dt / dx.x,
        dt / dx.y,
        dt / dx.z
    );

    int const ntiles = part3d::local_tiles( particles -> get_local_ntiles() );

    // If number of tiles is small use multiple blocks per tile
    int tile_blocks = opt_move_min_blocks / ntiles;
    if ( tile_blocks < 1 ) tile_blocks = 1;
    dim3 grid( ntiles, tile_blocks );

    if ( deposit_type == species_base::deposit::fixed64 &&
         ( deposit_max_np < 1 || deposit_max_np > deposit_fixed_max_np ) ) {
        util::fatal( "species::move(): deposit_max_np must be in the range [1, " +
            std::to_string( deposit_fixed_max_np ) + "]" );
    }

    // Launch the move / deposit kernel for the accumulator type
    acc::dispatch( deposit_type, [&] ( auto ac ) {
        using A = typename decltype(ac)::type;
        launch_move_deposit< A >( name, grid, particles -> view(), J, rho, dt_dx, q, deposit_max_np, d_nmove );
    });
}

/**
 * @brief Moves particles (no current/charge deposition)
 *
 * This is usually used for test species: species that do not self-consistently
 * influence the simulation
 */
template< class P >
void species_t<P>::move( )
{
    const float3 dt_dx = make_float3(
        dt / dx.x,
        dt / dx.y,
        dt / dx.z
    );

    dim3 grid( part3d::local_tiles( particles -> get_local_ntiles() ) );
    auto block = 1024;

    kernel::move <<< grid, block >>> (
        particles -> view(), dt_dx, d_nmove
    );
}

/**
 * @brief Launches the fused push / move / deposit kernel
 *
 * @tparam type     Pusher type
 * @tparam A        Shared memory accumulator type (see acc::)
 * @param name      Species name (for error messages)
 */
template< species_base::pusher type, class A, class V >
void launch_push_move( std::string const & name, dim3 const grid_dim,
    V const part,
    grid::tiled3d_vec3<float> const & E, grid::tiled3d_vec3<float> const & B, float const alpha,
    grid::tiled3d_vec3<float> & J, grid::tiled3d<float> & rho,
    float3 const dt_dx, float const q, int const max_np,
    double * d_energy, unsigned long long * d_nmove, part3d::tile_exit_view const & exit )
{
    // E and B (float3), current and charge accumulators
    size_t const shm_size = 2 * E.tile_vol * sizeof(float3) +
        ( 3 * J.tile_vol + rho.tile_vol ) * A::planes * sizeof( typename A::word );
    int const block = kernel::opt_fused_block<A>;

    // Size with float deposition, for the error message
    size_t const fp32_size = 2 * E.tile_vol * sizeof(float3) + ( 3 * J.tile_vol + rho.tile_vol ) * sizeof( float );
    set_deposit_shmem_size( kernel::push_move_deposit<type, A, V>, shm_size, fp32_size,
        "push / move / deposit", name, E.tile_dims );
    kernel::push_move_deposit<type, A, V> <<< grid_dim, block, shm_size >>> (
        part, E.cview(), B.cview(), alpha, J.view(), rho.view(), dt_dx, q, max_np, d_energy, d_nmove, exit
    );
}

/**
 * @brief Advance particle velocities, move particles and deposit current /
 *        charge in a single (fused) kernel
 *
 * @note Current and charge are accumulated on existing data
 *
 * @param E         Electric field
 * @param B         Magnetic field
 * @param J         Electric current density
 * @param rho       Electric charge density
 */
template< class P >
void species_t<P>::push_move( grid::tiled3d_vec3<float> const & E, grid::tiled3d_vec3<float> const & B,
    grid::tiled3d_vec3<float> & J, grid::tiled3d<float> & rho )
{
    // The shared memory buffers assume the same tiling for all grids
    if ( J.tile_vol != rho.tile_vol || J.get_local_ntiles() != rho.get_local_ntiles() ||
         E.tile_vol != B.tile_vol || E.get_local_ntiles() != J.get_local_ntiles() ||
         B.get_local_ntiles() != J.get_local_ntiles() ) {
        util::fatal( "species::push_move(): field, current and charge grids must have the same tiling" );
    }

    if ( deposit_type == species_base::deposit::fixed64 &&
         ( deposit_max_np < 1 || deposit_max_np > deposit_fixed_max_np ) ) {
        util::fatal( "species::push_move(): deposit_max_np must be in the range [1, " +
            std::to_string( deposit_fixed_max_np ) + "]" );
    }

    const float alpha = 0.5 * dt / m_q;
    const float3 dt_dx = make_float3( dt / dx.x, dt / dx.y, dt / dx.z );

    // Zero particle energy
    gpu::device::zero( d_energy, 1 );

    int const ntiles = part3d::local_tiles( particles -> get_local_ntiles() );

    // If number of tiles is small use multiple blocks per tile
    int tile_blocks = kernel::opt_fused_min_blocks / ntiles;
    if ( tile_blocks < 1 ) tile_blocks = 1;
    dim3 grid( ntiles, tile_blocks );

    // Reset sort data, the kernel tracks the particles leaving their tiles
    auto const exit = particles -> tile_exit( *sort );

    // Launch the fused kernel for the pusher and accumulator types
    dispatch_pusher( push_type, [&] ( auto pc ) {
        constexpr auto type = decltype(pc)::value;
        acc::dispatch( deposit_type, [&] ( auto ac ) {
            using A = typename decltype(ac)::type;
            launch_push_move< type, A >( name, grid, particles -> view(), E, B, alpha, J, rho,
                dt_dx, q, deposit_max_np, d_energy, d_nmove, exit );
        });
    });
}

/**
 * @brief Deposit charge density
 *
 * @note Charge is accumulated on existing data. The charge deposited on guard
 *       cells is not added to the neighbor tiles, call charge.add_from_gc()
 *       afterwards.
 *
 * @param charge    Charge density grid
 */
template< class P >
void species_t<P>::deposit_charge( grid::tiled3d<float> &charge ) const {

    check_init( "deposit_charge" );

    dim3 grid( part3d::local_tiles( particles -> get_local_ntiles() ) );
    auto block = 64;
    size_t shm_size = charge.tile_vol * sizeof(float);

    gpu::block::set_shmem_size( kernel::dep_charge_all<view_type>, shm_size );
    kernel::dep_charge_all<view_type> <<< grid, block, shm_size >>> (
        particles -> view(), q, charge.view()
    );
}

/**
 * @brief Saves charge density to file
 * 
 * The routine will create a new charge grid, deposit the charge and save the grid
 * 
 */
template< class P >
void species_t<P>::save_charge() const {

    check_init( "save_charge" );

    // For linear interpolation we only require 1 guard cell at the upper boundary
    bounds_3d<unsigned int> gc;
    gc.x = {0,1};
    gc.y = {0,1};
    gc.z = {0,1};

    // Deposit charge on device
    grid::tiled3d<float> charge( particles -> get_global_ntiles(), particles -> get_tile_dims(), gc, particles -> parallel );

    charge.zero();

    deposit_charge( charge );

    charge.add_from_gc();

    // Prepare file info
    zdf::grid_axis axis[3];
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

    axis[2] = zdf::grid_axis {
        .name = (char *) "z",
        .min = 0.,
        .max = box.z,
        .label = (char *) "z",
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

namespace kernel {

/**
 * @brief Gather particle data, scaling values
 * 
 * @note Data (val) will be returned as `scale.x * val + scale.y`
 *
 * @note Launch with one block per local tile
 *
 * @tparam quant    Quantity to gather
 * @param src       Particle data
 * @param scale     Scale factor
 * @param d_data    Output data
 * @param q_ref     Species reference charge (value of the q quantity for
 *                  particles without individual charges)
 */
template < part3d::quantity quant, class V >
__global__
void gather( 
    V src,
    const float2 scale,
    float * const __restrict__ d_data,
    float const q_ref
) {
    const int  tile_id  = blockIdx.x;
    const int3 tile_idx = part3d::tile_coords( tile_id, make_int3( src.local_ntiles.x, src.local_ntiles.y, src.local_ntiles.z ) );

    // Spatial offsets of local tile
    const int offx = (src.local_tile_start.x + tile_idx.x) * src.tile_dims.x;
    const int offy = (src.local_tile_start.y + tile_idx.y) * src.tile_dims.y;
    const int offz = (src.local_tile_start.z + tile_idx.z) * src.tile_dims.z;

    // Offset and number of particles on particle buffer
    const auto  offset = src.tile_offset[ tile_id ];
    const auto  np     = src.tile_np[ tile_id ];

    auto const * __restrict__ const ix = & src.ix[ offset ];
    auto const * __restrict__ const x  = & src.x [ offset ];
    auto const * __restrict__ const u  = & src.u [ offset ];

    for( int idx = gpu::block::thread_rank(); idx < np; idx += gpu::block::num_threads() ) {
        float val = q_ref;
        if constexpr( quant == part3d::quantity::x  ) val = (offx + ix[idx].x) + (0.5f + x[idx].x);
        if constexpr( quant == part3d::quantity::y  ) val = (offy + ix[idx].y) + (0.5f + x[idx].y);
        if constexpr( quant == part3d::quantity::z  ) val = (offz + ix[idx].z) + (0.5f + x[idx].z);
        if constexpr( quant == part3d::quantity::ux ) val = u[idx].x;
        if constexpr( quant == part3d::quantity::uy ) val = u[idx].y;
        if constexpr( quant == part3d::quantity::uz ) val = u[idx].z;
        if constexpr( quant == part3d::quantity::q && has_charge< V > ) val = src.q[ offset + idx ];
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
template< class P >
void species_t<P>::gather( part3d::quantity quant, float * const __restrict__ d_data, 
    const float2 scale ) const
{
    check_init( "gather" );

    const dim3 grid( part3d::local_tiles( particles -> get_local_ntiles() ) );
    const dim3 block( 1024 );

    auto view = particles -> view();

    // Gather data on device
    switch (quant) {
    case part3d::quantity::x : 
        kernel::gather<part3d::quantity::x>  <<<grid,block>>> ( view, scale, d_data, q );
        break; 
    case part3d::quantity::y: 
        kernel::gather<part3d::quantity::y> <<<grid,block>>> ( view, scale, d_data, q );
        break; 
    case part3d::quantity::z: 
        kernel::gather<part3d::quantity::z> <<<grid,block>>> ( view, scale, d_data, q );
        break; 
    case part3d::quantity::ux: 
        kernel::gather<part3d::quantity::ux> <<<grid,block>>> ( view, scale, d_data, q );
        break; 
    case part3d::quantity::uy: 
        kernel::gather<part3d::quantity::uy> <<<grid,block>>> ( view, scale, d_data, q );
        break; 
    case part3d::quantity::uz: 
        kernel::gather<part3d::quantity::uz> <<<grid,block>>> ( view, scale, d_data, q );
        break;
    case part3d::quantity::q: 
        kernel::gather<part3d::quantity::q> <<<grid,block>>> ( view, scale, d_data, q );
        break;
    }
}

/**
 * @brief Save particle data to file
 * 
 */
template< class P >
void species_t<P>::save() const {

    check_init( "save" );

    const std::string path = "PARTICLES";

    // The individual particle charge (last quantity) is only saved for
    // species_q
    const part3d::quantity quants[] = {
        part3d::quantity::x, part3d::quantity::y, part3d::quantity::z,
        part3d::quantity::ux, part3d::quantity::uy, part3d::quantity::uz,
        part3d::quantity::q
    };

    const char * qnames[] = {
        "x","y","z",
        "ux","uy","uz",
        "q"
    };

    const char * qlabels[] = {
        "x","y","z",
        "u_x","u_y","u_z",
        "q"
    };

    const char * qunits[] = {
        "c/\\omega_n", "c/\\omega_n", "c/\\omega_n",
        "c","c","c",
        "e"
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
        .nquants = has_charge< view_type > ? 7u : 6u,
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
                        "species::save() - Unable to create chunked dataset " + 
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
            
            // Positions are scaled before saving to file
            scale = make_float2( dx.x, 0 );
            gather( part3d::quantity::x, d_data, scale );
            gpu::device::memcpy_tohost( h_data, d_data, local );
            zdf::write_cdset( part_file, dsets[0], chunk, file_off );

            scale = make_float2( dx.y, 0 );
            gather( part3d::quantity::y, d_data, scale );
            gpu::device::memcpy_tohost( h_data, d_data, local );
            zdf::write_cdset( part_file, dsets[1], chunk, file_off );

            scale = make_float2( dx.z, 0 );
            gather( part3d::quantity::z, d_data, scale );
            gpu::device::memcpy_tohost( h_data, d_data, local );
            zdf::write_cdset( part_file, dsets[2], chunk, file_off );

            // Remaining quantities are saved "as is"
            for( uint32_t i = 3; i < info.nquants; i++ ) {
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

namespace phasespace {

/**
 * @brief Phasespace value of particle i
 *
 * @note Positions are in cell units, relative to the global grid origin
 */
template < phasespace::quantity quant >
__device__
float value ( int const i, int3 const shift,
    int3 const * const __restrict__ ix, float3 const * const __restrict__ x,
    float3 const * const __restrict__ u )
{
    if constexpr ( quant == quantity::x  ) return ( shift.x + ix[i].x ) + ( x[i].x + 0.5f );
    if constexpr ( quant == quantity::y  ) return ( shift.y + ix[i].y ) + ( x[i].y + 0.5f );
    if constexpr ( quant == quantity::z  ) return ( shift.z + ix[i].z ) + ( x[i].z + 0.5f );
    if constexpr ( quant == quantity::ux ) return u[i].x;
    if constexpr ( quant == quantity::uy ) return u[i].y;
    if constexpr ( quant == quantity::uz ) return u[i].z;
}

/**
 * @brief Converts a phasespace range to cell units for spatial quantities
 */
template < phasespace::quantity quant >
inline float2 cell_range( float2 range, float3 const dx ) {
    if constexpr ( quant == quantity::x ) { range.x /= dx.x; range.y /= dx.x; }
    if constexpr ( quant == quantity::y ) { range.x /= dx.y; range.y /= dx.y; }
    if constexpr ( quant == quantity::z ) { range.x /= dx.z; range.y /= dx.z; }
    return range;
}

/**
 * @brief Phasespace normalization of particle i: `norm` (computed for the
 *        reference charge q_ref), weighted by q_i / q_ref for particles
 *        with individual charges (species_q)
 */
template < class V >
__device__ inline float part_norm( float const norm, V const & part, int const idx, float const q_ref ) {
    if constexpr ( has_charge< V > ) return norm * ( part.q[ idx ] / q_ref );
    else return norm;
}

namespace kernel {

/**
 * @brief Deposits a 1D phasespace (linear interpolation)
 *
 * @note Launch with one block per local tile
 */
template < phasespace::quantity quant, class V >
__global__
void dep_pha1(
    float * const __restrict__ d_data, float2 const range, int const size,
    float const norm, float const q_ref,
    V const part )
{
    const int  tid      = blockIdx.x;
    const int3 tile_idx = part3d::tile_coords( tid, make_int3( part.local_ntiles.x, part.local_ntiles.y, part.local_ntiles.z ) );
    const uint3 tile_dims = part.tile_dims;

    const int part_offset = part.tile_offset[ tid ];
    const int np          = part.tile_np[ tid ];
    int3   const * __restrict__ ix = &part.ix[ part_offset ];
    float3 const * __restrict__ x  = &part.x[ part_offset ];
    float3 const * __restrict__ u  = &part.u[ part_offset ];

    float const pha_rdx = size / (range.y - range.x);

    const int3 shift = make_int3(
        (part.local_tile_start.x + tile_idx.x) * tile_dims.x,
        (part.local_tile_start.y + tile_idx.y) * tile_dims.y,
        (part.local_tile_start.z + tile_idx.z) * tile_dims.z
    );

    for( int i = gpu::block::thread_rank(); i < np; i += gpu::block::num_threads() ) {
        float d = phasespace::value<quant>( i, shift, ix, x, u );
        float const pnorm = part_norm( norm, part, part_offset + i, q_ref );

        float n =  (d - range.x ) * pha_rdx - 0.5f;
        int   k = floorf( n );
        float w = n - k;

        // Atomic across threads and tiles
        if ((k   >= 0) && (k   < size)) gpu::device::atomic_fetch_add( &d_data[k  ], (1-w) * pnorm );
        if ((k+1 >= 0) && (k+1 < size)) gpu::device::atomic_fetch_add( &d_data[k+1],    w  * pnorm );
    }
}

/**
 * @brief Deposits a 2D phasespace (bilinear interpolation)
 *
 * @note Launch with one block per local tile
 */
template < phasespace::quantity quant0, phasespace::quantity quant1, class V >
__global__
void dep_pha2(
    float * const __restrict__ d_data, 
    float2 const range0, int const size0,
    float2 const range1, int const size1,
    float const norm, float const q_ref,
    V const part )
{
    static_assert( quant1 > quant0, "quant1 must be > quant0" );

    const int  tid      = blockIdx.x;
    const int3 tile_idx = part3d::tile_coords( tid, make_int3( part.local_ntiles.x, part.local_ntiles.y, part.local_ntiles.z ) );
    const uint3 tile_dims = part.tile_dims;

    const int part_offset = part.tile_offset[ tid ];
    const int np          = part.tile_np[ tid ];
    int3   const * __restrict__ ix  = &part.ix[ part_offset ];
    float3 const * __restrict__ x   = &part.x[ part_offset ];
    float3 const * __restrict__ u   = &part.u[ part_offset ];

    float const pha_rdx0 = size0 / (range0.y - range0.x);
    float const pha_rdx1 = size1 / (range1.y - range1.x);

    const int3 shift = make_int3(
        (part.local_tile_start.x + tile_idx.x) * tile_dims.x,
        (part.local_tile_start.y + tile_idx.y) * tile_dims.y,
        (part.local_tile_start.z + tile_idx.z) * tile_dims.z
    );

    for( int i = gpu::block::thread_rank(); i < np; i += gpu::block::num_threads() ) {
        float d0 = phasespace::value<quant0>( i, shift, ix, x, u );
        float const pnorm = part_norm( norm, part, part_offset + i, q_ref );

        float n0 =  (d0 - range0.x ) * pha_rdx0 - 0.5f;
        int   k0 = floorf( n0 );
        float w0 = n0 - k0;

        float d1 = phasespace::value<quant1>( i, shift, ix, x, u );

        float n1 =  (d1 - range1.x ) * pha_rdx1 - 0.5f;
        int   k1 = floorf( n1 );
        float w1 = n1 - k1;

        // Most common case, particle inside grid for all deposits
        if ( k0 >= 0 && k0+1 < size0 && k1 >= 0 && k1+1 < size1 ) {
            gpu::device::atomic_fetch_add( &d_data[(k1  )*size0 + k0  ], (1-w0) * (1-w1) * pnorm );
            gpu::device::atomic_fetch_add( &d_data[(k1  )*size0 + k0+1],    w0  * (1-w1) * pnorm );
            gpu::device::atomic_fetch_add( &d_data[(k1+1)*size0 + k0  ], (1-w0) *    w1  * pnorm );
            gpu::device::atomic_fetch_add( &d_data[(k1+1)*size0 + k0+1],    w0  *    w1  * pnorm );
        } else {
            // corner cases
            if ((k1   >= 0) && (k1   < size1)) {
                if ((k0   >= 0) && (k0   < size0)) 
                    gpu::device::atomic_fetch_add( &d_data[(k1  )*size0 + k0  ], (1-w0) * (1-w1) * pnorm );
                if ((k0+1 >= 0) && (k0+1 < size0)) 
                    gpu::device::atomic_fetch_add( &d_data[(k1  )*size0 + k0+1],    w0  * (1-w1) * pnorm );
            }
            if ((k1+1 >= 0) && (k1+1 < size1)) {
                if ((k0   >= 0) && (k0   < size0)) 
                    gpu::device::atomic_fetch_add( &d_data[(k1+1)*size0 + k0  ], (1-w0) *    w1  * pnorm );
                if ((k0+1 >= 0) && (k0+1 < size0)) 
                    gpu::device::atomic_fetch_add( &d_data[(k1+1)*size0 + k0+1],    w0  *    w1  * pnorm );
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
    case quantity::z : f( std::integral_constant< quantity, quantity::z >{} ); break;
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
template< class P >
void species_t<P>::dep_phasespace( float * const d_data, const phasespace::quantity quant, 
    float2 range, const int size ) const
{
    check_init( "dep_phasespace" );

    // Zero device memory
    gpu::device::zero( d_data, size );
    
    // In OSIRIS we don't take the absolute value of q
    float norm = fabs(q) * ( dx.x * dx.y * dx.z ) *
                 size / (range.y - range.x) ;

    dim3 grid( part3d::local_tiles( particles -> get_local_ntiles() ) );
    auto block = 64;

    // Launch the appropriate phasespace deposition kernel
    phasespace::dispatch(quant, [&] ( auto quant_c ) {
        constexpr auto quant = decltype(quant_c)::value;
        
        // Normalize range to cell sizes, if required
        float2 const crange = phasespace::cell_range<quant>( range, dx );
        
        phasespace::kernel::dep_pha1<quant> <<< grid, block >>> (
            d_data, crange, size, norm, q,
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
template< class P >
void species_t<P>::dep_phasespace( 
    float * const d_data,
    const phasespace::quantity quant0, float2 range0, const int size0,
    const phasespace::quantity quant1, float2 range1, const int size1 ) const
{
    check_init( "dep_phasespace" );

    // Zero device memory
    gpu::device::zero( d_data, size0 * size1 );

    // In OSIRIS we don't take the absolute value of q
    float norm = fabs(q) * ( dx.x * dx.y * dx.z ) *
                          ( size0 / (range0.y - range0.x) ) *
                          ( size1 / (range1.y - range1.x) );

    dim3 grid( part3d::local_tiles( particles -> get_local_ntiles() ) );
    auto block = 64;

    // Launch the appropriate phasespace deposition kernel
    phasespace::dispatch(quant0, [&] ( auto qc0 ) {
    phasespace::dispatch(quant1, [&] ( auto qc1 ) {

        constexpr auto quant0 = decltype(qc0)::value;
        constexpr auto quant1 = decltype(qc1)::value;
        
        // Don't generate code for quant1 <= quant0
        if constexpr ( quant1 > quant0 ) {

            // Normalize range to cell sizes, if required
            float2 const crange0 = phasespace::cell_range<quant0>( range0, dx );
            float2 const crange1 = phasespace::cell_range<quant1>( range1, dx );
            
            phasespace::kernel::dep_pha2<quant0,quant1> <<< grid, block >>> (
                d_data, crange0, size0, crange1, size1, norm, q,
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
template< class P >
void species_t<P>::save_phasespace( phasespace::quantity quant, float2 const range, 
    int const size ) const
{
    check_init( "save_phasespace" );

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
template< class P >
void species_t<P>::save_phasespace( 
    phasespace::quantity quant0, float2 const range0, int const size0,
    phasespace::quantity quant1, float2 const range1, int const size1 )
    const
{
    check_init( "save_phasespace" );

    if ( quant0 >= quant1 ) {
        mpi::cout << "(*error*) for 2D phasespaces, the 2nd quantity must be indexed higher"
                     " than the first one, phasespace not saved\n";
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

/// @brief Explicit instantiations (species, species_q)
template class species_t< part3d::particles >;
template class species_t< part3d_q::particles >;

} // namespace em3ds
