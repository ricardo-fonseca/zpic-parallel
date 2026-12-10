#include "species.hpp"

#include <vector>
#include <cstddef>
#include <iostream>
#include <string>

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

/// @brief Optimal block size for push kernel
int constexpr opt_push_block = 1024;

/// @brief Optimal minimum number of blocks for push kernel
int constexpr opt_push_min_blocks = 2048;

/// @brief Optimal block size for move kernel
int constexpr opt_move_block = 256;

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
void species::initialize( float3 const box_, uint3 const global_ntiles, uint3 const tile_dims,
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
    particles = new part3d::particles( global_ntiles, tile_dims, max_part, parallel, periodic );
    tmp = new part3d::particles( global_ntiles, tile_dims, max_part, parallel, periodic );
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
    udist -> set( *particles, id );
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
 * @brief Deposit a scalar quantity at the 8 nodes around a particle position
 *
 * @param buf       Pointer to position (0,0,0) of the (shared memory) grid
 * @param ystride   Grid y stride
 * @param zstride   Grid z stride
 * @param ix        Particle cell index
 * @param x         Particle position inside cell
 * @param val       Value to deposit
 */
__device__
inline void dep_nodes( float * const __restrict__ buf, const int ystride, const int zstride,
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
            gpu::block::atomic_fetch_add( & buf[ n     ], wyz * w.x.x );
            gpu::block::atomic_fetch_add( & buf[ n + 1 ], wyz * w.x.y );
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
 * @param J         Electric current buffer
 * @param ystride   y-stride for J
 * @param zstride   z-stride for J
 * @param ix0       Initial position of particle (cell)
 * @param x0        Initial position of particle (position inside cell)
 * @param u         Particle momenta
 * @param rg        1 / Lorentz γ
 * @param delta     Particle motion normalized to cell size
 * @param q         Particle charge
 */
__device__
inline void dep_current(
    float3 * const __restrict__ J, const int ystride, const int zstride,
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
                float3 * const tgt = & J[ idx + k * zstride + jj * ystride + i ];
                gpu::block::atomic_fetch_add( & tgt -> x, s * j.x );
                gpu::block::atomic_fetch_add( & tgt -> y, s * j.y );
                gpu::block::atomic_fetch_add( & tgt -> z, s * j.z );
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
__global__
void move(
    part3d::particles_view const part,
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
 * @brief Kernel for moving particles and depositing current and charge
 *
 * @note Launch with grid( local tiles, blocks_per_tile ): blockIdx.x is the
 *       tile id and each of the `gridDim.y` blocks of a tile processes a
 *       contiguous subset of the tile particles. Requires
 *       current.tile_vol * ( sizeof(float3) + sizeof(float) ) bytes of
 *       dynamic shared memory.
 *
 * @param part              Particle data
 * @param current           Electric current density
 * @param charge            Electric charge density
 * @param dt_dx             Ratio between time step and cell size (x/y/z)
 * @param q                 Particle charge
 * @param d_nmove           (out) Number of particles pushed (for performance metrics)
 */
__global__ __launch_bounds__(opt_move_block)
void move_deposit(
    part3d::particles_view const part,
    grid::tiled3d_view<float3> current,
    grid::tiled3d_view<float> charge,
    float3 const dt_dx, float const q,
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

    /// @brief [shared] Local copy of current and charge density
    float3 * __restrict__ const _current_buffer = gpu::block::shared_mem<float3>();
    float  * __restrict__ const _charge_buffer  = reinterpret_cast<float *>( & _current_buffer[ current.tile_vol ] );

    // Zero local buffers
    gpu::block::zero( _current_buffer, current.tile_vol );
    gpu::block::zero( _charge_buffer, charge.tile_vol );
    gpu::block::sync();

    // Move particles and deposit current
    const int end   = ( begin + set_size < tile_np ) ? begin + set_size : tile_np;

    float3 * __restrict__ J   = & _current_buffer[ current.inner_offset ];
    float  * __restrict__ rho = & _charge_buffer[ charge.inner_offset ];
    int const ystride = current.tile_ystride();
    int const zstride = current.tile_zstride();

    const int part_offset    = part.tile_offset[ tile_id ];
    int3   * __restrict__ ix = &part.ix[ part_offset ];
    float3 * __restrict__ x  = &part.x[ part_offset ];
    float3 * __restrict__ u  = &part.u[ part_offset ];

    for( auto i = begin + gpu::block::thread_rank(); i < end; i+= gpu::block::num_threads() ) {
        float3 const pu  = u[i];
        float3 const x0  = x[i];
        int3   const ix0 = ix[i];

        // Get 1 / Lorentz gamma
        float const rg = rgamma( pu );

        // Get particle motion
        float3 const delta = make_float3(
            dt_dx.x * rg * pu.x,
            dt_dx.y * rg * pu.y,
            dt_dx.z * rg * pu.z
        );

        // Deposit current
        dep_current( J, ystride, zstride, ix0, x0, pu, rg, delta, q );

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
        dep_nodes( rho, ystride, zstride, ix1, x1, q );

        // Store result
        x[i]  = x1;
        ix[i] = ix1;
    }

    gpu::block::sync();

    // Add current and charge to global buffers using coallesced access
    float * dev_J   = reinterpret_cast< float * > ( current.tile_buffer(tile_id));
    float * shm_J   = reinterpret_cast< float * > ( _current_buffer );
    float * dev_rho = charge.tile_buffer(tile_id);

    if ( gridDim.y > 1 ) {
        // When using multiple blocks per tile we must add the values using atomic ops
        for( auto i =  gpu::block::thread_rank(); i < 3 * current.tile_vol; i+= gpu::block::num_threads() ) {
            gpu::device::atomic_fetch_add( & dev_J[ i ], shm_J[ i ] );
        }
        for( auto i =  gpu::block::thread_rank(); i < charge.tile_vol; i+= gpu::block::num_threads() ) {
            gpu::device::atomic_fetch_add( & dev_rho[ i ], _charge_buffer[ i ] );
        }
    } else {
        // only 1 block deposits to each buffer, no need for atomic ops
        for( auto i =  gpu::block::thread_rank(); i < 3 * current.tile_vol; i+= gpu::block::num_threads() ) {
            dev_J[ i ] += shm_J[ i ];
        }
        for( auto i =  gpu::block::thread_rank(); i < charge.tile_vol; i+= gpu::block::num_threads() ) {
            dev_rho[ i ] += _charge_buffer[ i ];
        }
    }

    if ( gpu::block::thread_rank() == 0 && blockIdx.y == 0 ) {
        // Update total particle pushes counter (for performance metrics)
        unsigned long long np64 = tile_np;
        gpu::device::atomic_fetch_add( d_nmove, np64 );
    }
}

/**
 * @brief Advance particle velocities
 *
 * @note Launch with grid( local tiles, blocks_per_tile ), see move_deposit()
 *
 * @tparam type         Pusher type
 * @param part          Particle data view
 * @param E_grid        E field tiled grid view
 * @param B_grid        B fiels tiled grid view
 * @param alpha         Normalization parameter
 * @param d_energy      Total particle energy
 */
template < species::pusher type >
__global__ __launch_bounds__(opt_push_block)
void push (
    part3d::particles_view const part,
    grid::tiled3d_view<const float3> const E_grid, grid::tiled3d_view<const float3> const B_grid,
    float const alpha, double * __restrict__ d_energy )
{
    const int tile_id   = blockIdx.x;
    const int tile_np   = part.tile_np[ tile_id ];

    // Select subset of particles to move
    // We are using multiple blocks per tile (blockIdx.y)
    const int set_size = roundup<gpu::warp_size>(( tile_np + gridDim.y - 1 ) / gridDim.y);
    const int begin = blockIdx.y * set_size;

    // If the block does not have any particles to process then return
    if ( begin >= tile_np ) return;

    // Copy E and B into shared memory
    float3 * __restrict__ const local = gpu::block::shared_mem<float3>();
    float3 * __restrict__ E_local = & local[0];
    float3 * __restrict__ B_local = & local[ E_grid.tile_vol ];

    gpu::block::memcpy(E_local, E_grid.tile_buffer(tile_id), E_grid.tile_vol);
    gpu::block::memcpy(B_local, B_grid.tile_buffer(tile_id), B_grid.tile_vol);

    gpu::block::sync();

    float3 const * const __restrict__ E = & E_local[ E_grid.inner_offset ];
    float3 const * const __restrict__ B = & B_local[ B_grid.inner_offset ];

    // Push particles
    const int end   = ( begin + set_size < tile_np ) ? begin + set_size : tile_np;
    const int part_offset = part.tile_offset[ tile_id ];
    int3   * __restrict__ ix = &part.ix[ part_offset ];
    float3 * __restrict__ x  = &part.x[ part_offset ];
    float3 * __restrict__ u  = &part.u[ part_offset ];

    double energy = 0;

    const int ystride = E_grid.tile_ystride();
    const int zstride = E_grid.tile_zstride();

    for( auto i = begin + gpu::block::thread_rank(); i < end; i+= gpu::block::num_threads() ) {

        // Interpolate field
        float3 e, b;
        interpolate_fld( E, B, ystride, zstride, ix[i], x[i], e, b );

        // Advance momentum
        float3 pu = u[i];

        if constexpr ( type == species::pusher::boris ) u[i] = dudt_boris( alpha, e, b, pu, energy );
        if constexpr ( type == species::pusher::euler ) u[i] = dudt_boris_euler( alpha, e, b, pu, energy );
    }

    // Add up energy from all particles
    energy = gpu::warp::reduce_add( energy );
    if ( gpu::warp::thread_rank() == 0 ) {
        gpu::device::atomic_fetch_add( d_energy, energy );
    }
}

/**
 * @brief kernel for depositing charge from all species particles
 *
 * @note Launch with grid( local tiles )
 *
 * @param part      Particle data
 * @param q         Species charge per particle
 * @param charge    Charge density grid
 */
__global__
void dep_charge_all(
    part3d::particles_view const part, const float q,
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
        dep_nodes( rho, ystride, zstride, ix[i], x[i], q );
    }

    gpu::block::sync();

    // Copy data to global memory
    float * __restrict__ tgt = charge.tile_buffer(tid);
    for( unsigned i = gpu::block::thread_rank(); i < charge.tile_vol; i += gpu::block::num_threads() )
        tgt[i] += _charge_buffer[i];
}

} // namespace kernel

/**
 * @brief Moves particles and deposit current and charge
 *
 * Current and charge will be accumulated on existing data
 *
 * @param J         Electric current density
 * @param rho       Electric charge density
 */
void species::move( grid::tiled3d_vec3<float> & J, grid::tiled3d<float> & rho )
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

    size_t shm_size = J.tile_vol * ( sizeof(float3) + sizeof(float) );

    auto block = opt_move_block;

    gpu::block::set_shmem_size( kernel::move_deposit, shm_size );
    kernel::move_deposit <<< grid, block, shm_size >>> (
        particles -> view(), J.view(), rho.view(), dt_dx, q, d_nmove
    );
}

/**
 * @brief Moves particles (no current/charge deposition)
 *
 * This is usually used for test species: species that do not self-consistently
 * influence the simulation
 */
void species::move( )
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
 * @brief       Accelerates particles using a Boris pusher
 *
 * @param E     Electric field
 * @param B     Magnetic field
 */
void species::push( grid::tiled3d_vec3<float> const & E, grid::tiled3d_vec3<float> const & B )
{
    const float alpha = 0.5 * dt / m_q;

    // Zero particle energy
    gpu::device::zero( d_energy, 1 );

    int const ntiles = part3d::local_tiles( particles -> get_local_ntiles() );

    int tile_blocks = opt_push_min_blocks / ntiles;
    if ( tile_blocks < 1 ) tile_blocks = 1;
    dim3 grid( ntiles, tile_blocks );

    auto block = opt_push_block;
    size_t shm_size = 2 * ( E.tile_vol * sizeof(float3) );

    switch( push_type ) {
    case( species::pusher::euler ):
        gpu::block::set_shmem_size( kernel::push <species::pusher::euler>, shm_size );
        kernel::push <species::pusher::euler> <<< grid, block, shm_size >>> (
            particles -> view(), E.cview(), B.cview(), alpha,
            d_energy
        );
        break;

    case( species::pusher::boris ):
        gpu::block::set_shmem_size( kernel::push <species::pusher::boris>, shm_size );
        kernel::push <species::pusher::boris> <<< grid, block, shm_size >>> (
            particles -> view(), E.cview(), B.cview(), alpha,
            d_energy
        );
        break;
    }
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
void species::deposit_charge( grid::tiled3d<float> &charge ) const {

    dim3 grid( part3d::local_tiles( particles -> get_local_ntiles() ) );
    auto block = 64;
    size_t shm_size = charge.tile_vol * sizeof(float);

    gpu::block::set_shmem_size( kernel::dep_charge_all, shm_size );
    kernel::dep_charge_all <<< grid, block, shm_size >>> (
        particles -> view(), q, charge.view()
    );
}

} // namespace em3ds
