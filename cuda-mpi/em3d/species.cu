#include "species.hpp"

#include <vector>
#include <cstddef>
#include <iostream>
#include <string>

#include "core/gpu.cuh"
#include "grid/tiled3d.cuh"
#include "parallel/partition.hpp"
#include "util/memory.cuh"

#include "dep_current.cuh"

namespace em3d {

/**
 * The following values were taken from the 2D code (determined
 * experimentally using a single NVIDIA A100 80GB PCIe board), they have not
 * been tuned for 3D yet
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

    // Periodic parallel domains override open (default) boundaries
    if ( parallel.periodic.x ) {
        if ( global_bc.x.lower == bc::open ) global_bc.x.lower = bc::periodic;
        if ( global_bc.x.upper == bc::open ) global_bc.x.upper = bc::periodic;
    }

    if ( parallel.periodic.y ) {
        if ( global_bc.y.lower == bc::open ) global_bc.y.lower = bc::periodic;
        if ( global_bc.y.upper == bc::open ) global_bc.y.upper = bc::periodic;
    }

    if ( parallel.periodic.z ) {
        if ( global_bc.z.lower == bc::open ) global_bc.z.lower = bc::periodic;
        if ( global_bc.z.upper == bc::open ) global_bc.z.upper = bc::periodic;
    }

    // Validate boundary conditions against the parallel partition
    validate_bc( global_bc, parallel );

    // Compute local_bc
    // (part, tmp and sort are still null here, they get the periodic flags on construction)
    update_bc( parallel );

    // Create particle data structures 
    int3 const periodic = global_periodic();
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
 * @brief Interpolates one field component at the particle position (linear,
 *        1st order interpolation)
 * 
 * @tparam c        Field component (0 - x, 1 - y, 2 - z)
 * @param F         Pointer to position (0,0,0) of field grid
 * @param ystride   Field grid y stride
 * @param zstride   Field grid z stride
 * @param i, j, k   Lower interpolation node along each direction
 * @param wx        x weights for nodes i, i+1 (.x, .y)
 * @param wy        y weights for nodes j, j+1 (.x, .y)
 * @param wz        z weights for nodes k, k+1 (.x, .y)
 * @return float    Interpolated value
 */
template< int c >
__device__ inline float interp_comp(
    float3 const * const __restrict__ F, int const ystride, int const zstride,
    int const i, int const j, int const k,
    float2 const wx, float2 const wy, float2 const wz )
{
    float const * const f = reinterpret_cast< float const * >( & F[ i + j * ystride + k * zstride ] ) + c;
    int const sy = 3 * ystride;
    int const sz = 3 * zstride;

    return ( ( f[ 0      ] * wx.x + f[ 3           ] * wx.y ) * wy.x +
             ( f[ sy     ] * wx.x + f[ sy + 3      ] * wx.y ) * wy.y ) * wz.x +
           ( ( f[ sz     ] * wx.x + f[ sz + 3      ] * wx.y ) * wy.x +
             ( f[ sz + sy] * wx.x + f[ sz + sy + 3 ] * wx.y ) * wy.y ) * wz.y;
}

/**
 * @brief Interpolate EM field values at particle position using linear 
 * (1st order) interpolation.
 * 
 * The EM fields are assumed to be organized according to the Yee scheme with
 * the charge defined at the lower corner of the cell:
 * 
 *      Ex (i+½, j, k),   Ey (i, j+½, k),   Ez (i, j, k+½)
 *      Bx (i, j+½, k+½), By (i+½, j, k+½), Bz (i+½, j+½, k)
 * 
 * Along each direction, node centered quantities use nodes (i, i+1) with
 * weights (0.5 - x, 0.5 + x); cell centered (half shifted) quantities use
 * nodes (ih, ih+1), ih = i - (x < 0), with weights ((1-h) - x, h + x).
 * 
 * @param E         Pointer to position (0,0,0) of E field grid
 * @param B         Pointer to position (0,0,0) of B field grid
 * @param ystride   E and B grids y stride (must be signed)
 * @param zstride   E and B grids z stride (must be signed)
 * @param ix        Particle cell index
 * @param x         Particle postion inside cell
 * @param e[out]    E field at particle position
 * @param b[out]    B field at particleposition
 */
__device__ 
void interpolate_fld( 
    float3 const * const __restrict__ E, 
    float3 const * const __restrict__ B, 
    const int ystride, const int zstride,
    const int3 ix, const float3 x, float3 & e, float3 & b)
{
    const int i = ix.x;
    const int j = ix.y;
    const int k = ix.z;

    // Node centered weights
    const float2 wx = make_float2( 0.5f - x.x, 0.5f + x.x );
    const float2 wy = make_float2( 0.5f - x.y, 0.5f + x.y );
    const float2 wz = make_float2( 0.5f - x.z, 0.5f + x.z );

    // Cell centered (half shifted) weights and indices
    const int hx = x.x < 0;
    const int hy = x.y < 0;
    const int hz = x.z < 0;

    const int ih = i - hx;
    const int jh = j - hy;
    const int kh = k - hz;

    const float2 wxh = make_float2( (1-hx) - x.x, hx + x.x );
    const float2 wyh = make_float2( (1-hy) - x.y, hy + x.y );
    const float2 wzh = make_float2( (1-hz) - x.z, hz + x.z );

    // Interpolate E field
    e.x = interp_comp<0>( E, ystride, zstride, ih, j , k , wxh, wy , wz  );
    e.y = interp_comp<1>( E, ystride, zstride, i , jh, k , wx , wyh, wz  );
    e.z = interp_comp<2>( E, ystride, zstride, i , j , kh, wx , wy , wzh );

    // Interpolate B field
    b.x = interp_comp<0>( B, ystride, zstride, i , jh, kh, wx , wyh, wzh );
    b.y = interp_comp<1>( B, ystride, zstride, ih, j , kh, wxh, wy , wzh );
    b.z = interp_comp<2>( B, ystride, zstride, ih, jh, k , wxh, wyh, wz  );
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
 * @brief kernel for moving particles (no current/charge deposition)
 * 
 * @note Launch with grid( local tiles )
 * 
 * @param part      particle data
 * @param dt_dx     Time step over cell size
 * @param shift     Additional cell shift for particles
 * @param d_nmove   Number of particles moved
 */
__global__
void move(
    part3d::particles_view const part,
    float3 const dt_dx, int3 const shift,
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
            ix0.x + deltai.x + shift.x,
            ix0.y + deltai.y + shift.y,
            ix0.z + deltai.z + shift.z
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
 * @brief Kernel for moving particles, depositing current and (optionally)
 *        shifting particle cell indices
 * 
 * @note This version allows the use of multiple blocks per tile. It must be
 *       launched with grid( local tiles, blocks_per_tile ): blockIdx.x is the
 *       tile id and each of the `gridDim.y` blocks of a tile processes a
 *       contiguous subset of the tile particles
 * 
 * @note Current is deposited using the unshifted cell indices; the shift is
 *       only applied to the stored cell index (used by the moving window).
 *       Use shift = (0,0,0) for a regular move.
 * 
 * @note The trajectory split / deposit is done by em3d::dep::dep_current()
 * 
 * @param part              Particle data
 * @param current           Electric current density
 * @param dt_dx             Ratio between time step and cell size (x/y/z)
 * @param qnx               Normalization values for current deposition, q dx_i / dt
 * @param shift             Cell index shift applied after the move
 * @param d_nmove           (out) Number of particles pushed (for performance metrics)
 */
__global__ __launch_bounds__(opt_move_block)
void move_deposit(
    part3d::particles_view const part,
    grid::tiled3d_view<float3> current,
    float3 const dt_dx, float3 const qnx, int3 const shift,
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

    /// @brief [shared] Local copy of current density
    float3 * __restrict__ const _current_buffer = gpu::block::shared_mem<float3>();

    // Zero local current buffer
    gpu::block::zero( _current_buffer, current.tile_vol );
    gpu::block::sync();

    // Move particles and deposit current
    const int end   = ( begin + set_size < tile_np ) ? begin + set_size : tile_np;

    float3 * __restrict__ J   = & _current_buffer[ current.inner_offset ];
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

        // Split trajectory and deposit current
        dep::dep_current( ix0, x0, x1, deltai, qnx, J, ystride, zstride );

        // Correct position and store
        x1.x -= deltai.x;
        x1.y -= deltai.y;
        x1.z -= deltai.z;
                
        x[i] = x1;

        // Modify cell and store
        int3 ix1 = make_int3(
            ix0.x + deltai.x + shift.x,
            ix0.y + deltai.y + shift.y,
            ix0.z + deltai.z + shift.z
        );
        ix[i] = ix1;
    }

    gpu::block::sync();

    // Add current to global buffers using coallesced access
    float * dev_J = reinterpret_cast< float * > ( current.tile_buffer(tile_id));
    float * shm_J = reinterpret_cast< float * > ( _current_buffer );

    if ( gridDim.y > 1 ) {
        // When using multiple blocks per tile we must add the current using atomic ops
        for( auto i =  gpu::block::thread_rank(); i < 3 * current.tile_vol; i+= gpu::block::num_threads() ) {
            gpu::device::atomic_fetch_add( & dev_J[ i ], shm_J[ i ] );
        }
    } else {
        // only 1 block deposits to each buffer, no need for atomic ops
        for( auto i =  gpu::block::thread_rank(); i < 3 * current.tile_vol; i+= gpu::block::num_threads() ) {
            dev_J[ i ] += shm_J[ i ]; 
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
 * @brief Boundary condition along a direction
 */
template< int axis >
__device__ inline bounds< species::bc::type > axis_bc( species::bc_type const & bc ) {
    if constexpr ( axis == 0 ) return bc.x;
    if constexpr ( axis == 1 ) return bc.y;
    return bc.z;
}

/**
 * @brief Physical (reflecting) boundary conditions along one direction
 * 
 * @note Launch with grid( 2, n1, n2 ): blockIdx.x selects the boundary
 *       (0 - lower, 1 - upper), blockIdx.y / blockIdx.z the tile along
 *       directions (axis+1)%3 / (axis+2)%3 (same as current_bc)
 * 
 * @note Particles are reflected using their position relative to the tile
 *       they are stored in, i.e., this must be called after the move and
 *       before the tile sort
 * 
 * @tparam axis         Direction (0 - x, 1 - y, 2 - z)
 * @param part          Particle data
 * @param local_bc      Local rank boundary conditions
 */
template< int axis >
__global__
void species_bc(
    part3d::particles_view const part,
    species::bc_type const local_bc ) 
{
    using grid::kernel::tiled3d::comp;
    constexpr int a1 = ( axis + 1 ) % 3;
    constexpr int a2 = ( axis + 2 ) % 3;

    const int bnd = blockIdx.x;

    uint3 const ntiles = part.local_ntiles;
    const int n = comp<axis>( part.tile_dims );

    int3 tile_idx;
    comp<axis>( tile_idx ) = ( bnd == 0 ) ? 0 : comp<axis>( ntiles ) - 1;
    comp<a1>  ( tile_idx ) = blockIdx.y;
    comp<a2>  ( tile_idx ) = blockIdx.z;

    const int tid = ( tile_idx.z * ntiles.y + tile_idx.y ) * ntiles.x + tile_idx.x;

    const int part_offset    = part.tile_offset[ tid ];
    const int np             = part.tile_np[ tid ];
    int3   * __restrict__ ix = &part.ix[ part_offset ];
    float3 * __restrict__ x  = &part.x[ part_offset ];
    float3 * __restrict__ u  = &part.u[ part_offset ];

    auto const bc = axis_bc<axis>( local_bc );

    if ( bnd == 0 ) {
        // Lower boundary
        switch( bc.lower ) {
        case( species::bc::reflecting ) :
            for( int i = gpu::block::thread_rank(); i < np; i+= gpu::block::num_threads() ) {
                if( comp<axis>( ix[i] ) < 0 ) {
                    comp<axis>( ix[i] ) += 1;
                    comp<axis>( x[i] ) = -comp<axis>( x[i] );
                    comp<axis>( u[i] ) = -comp<axis>( u[i] );
                }
            }
            break;
        default:
            break;
        }
    } else {
        // Upper boundary
        switch( bc.upper ) {
        case( species::bc::reflecting ) :
            for( int i = gpu::block::thread_rank(); i < np; i+= gpu::block::num_threads() ) {
                if( comp<axis>( ix[i] ) >= n ) {
                    comp<axis>( ix[i] ) -= 1;
                    // Protects against x exactly == -0.5
                    comp<axis>( x[i] ) = fminf( -comp<axis>( x[i] ), nextafterf( 0.5f, 0.f ) );
                    comp<axis>( u[i] ) = -comp<axis>( u[i] );
                }
            }
            break;
        default:
            break;
        }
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
    for( unsigned i = gpu::block::thread_rank(); i < charge.tile_vol; i += gpu::block::num_threads() ) {
        _charge_buffer[i] = 0;
    }

    float * __restrict__ rho = & _charge_buffer[ charge.inner_offset ];

    gpu::block::sync();

    const int part_off = part.tile_offset[ tid ];

    int3   const * __restrict__ const ix = &part.ix[ part_off ];
    float3 const * __restrict__ const x  = &part.x[ part_off ];
    const int ystride = charge.tile_ystride();
    const int zstride = charge.tile_zstride();

    for( int i = gpu::block::thread_rank(); i < np; i += gpu::block::num_threads() ) {
        const int idx = ix[i].z * zstride + ix[i].y * ystride + ix[i].x;
        const float s0x = 0.5f - x[i].x;
        const float s1x = 0.5f + x[i].x;
        const float s0y = 0.5f - x[i].y;
        const float s1y = 0.5f + x[i].y;
        const float s0z = 0.5f - x[i].z;
        const float s1z = 0.5f + x[i].z;

        // Multiple threads per tile, these need to be atomic inside tile
        gpu::block::atomic_fetch_add( &rho[ idx                               ], s0z * s0y * s0x * q );
        gpu::block::atomic_fetch_add( &rho[ idx + 1                           ], s0z * s0y * s1x * q );
        gpu::block::atomic_fetch_add( &rho[ idx     + ystride                 ], s0z * s1y * s0x * q );
        gpu::block::atomic_fetch_add( &rho[ idx + 1 + ystride                 ], s0z * s1y * s1x * q );
        gpu::block::atomic_fetch_add( &rho[ idx               + zstride       ], s1z * s0y * s0x * q );
        gpu::block::atomic_fetch_add( &rho[ idx + 1           + zstride       ], s1z * s0y * s1x * q );
        gpu::block::atomic_fetch_add( &rho[ idx     + ystride + zstride       ], s1z * s1y * s0x * q );
        gpu::block::atomic_fetch_add( &rho[ idx + 1 + ystride + zstride       ], s1z * s1y * s1x * q );
    }

    gpu::block::sync();

    // Copy data to global memory
    float * __restrict__ tgt = charge.tile_buffer(tid);
    for( unsigned i = gpu::block::thread_rank(); i < charge.tile_vol; i += gpu::block::num_threads() )
        tgt[i] += _charge_buffer[i];
}

} // namespace kernel

/**
 * @brief Processes "physical" boundary conditions
 * 
 * @note open and periodic boundaries are processed elsewhere (tile_sort)
 */
void species::process_bc() {

    dim3 block( 1024 );
    uint3 const ntiles = particles -> get_local_ntiles();

    // x boundaries
    if ( local_bc.x.lower == species::bc::reflecting || local_bc.x.upper == species::bc::reflecting ) {
        dim3 grid( 2, ntiles.y, ntiles.z );
        kernel::species_bc<0> <<< grid, block >>> ( particles -> view(), local_bc );
    }

    // y boundaries
    if ( local_bc.y.lower == species::bc::reflecting || local_bc.y.upper == species::bc::reflecting ) {
        dim3 grid( 2, ntiles.z, ntiles.x );
        kernel::species_bc<1> <<< grid, block >>> ( particles -> view(), local_bc );
    }

    // z boundaries
    if ( local_bc.z.lower == species::bc::reflecting || local_bc.z.upper == species::bc::reflecting ) {
        dim3 grid( 2, ntiles.x, ntiles.y );
        kernel::species_bc<2> <<< grid, block >>> ( particles -> view(), local_bc );
    }
}

/**
 * @brief Moves particles, deposit current and shift particle cell indices
 * 
 * current will be accumulated on existing data
 * 
 * @param J         Electric current density
 * @param shift     Cell index shift applied after the move
 */
void species::move( grid::tiled3d_vec3<float> & J, const int3 shift )
{
    const float3 dt_dx = make_float3(
        dt / dx.x,
        dt / dx.y,
        dt / dx.z
    );

    const float3 qnx = make_float3(
        q * dx.x / dt,
        q * dx.y / dt,
        q * dx.z / dt
    );

    int const ntiles = part3d::local_tiles( particles -> get_local_ntiles() );

    // If number of tiles is small use multiple blocks per tile
    int tile_blocks = opt_move_min_blocks / ntiles;
    if ( tile_blocks < 1 ) tile_blocks = 1;
    dim3 grid( ntiles, tile_blocks );

    size_t shm_size = J.tile_vol * sizeof(float3);

    auto block = opt_move_block;
    gpu::block::set_shmem_size( kernel::move_deposit, shm_size );
    kernel::move_deposit <<< grid, block, shm_size >>> ( 
        particles -> view(), J.view(), dt_dx, qnx, shift, d_nmove
    );
}

/**
 * @brief Moves particles (no current/charge deposition)
 * 
 * This is usually used for test species: species that do not self-consistently
 * influence the simulation
 * 
 * @param shift     Cell index shift applied after the move
 */
void species::move( int3 const shift )
{
    const float3 dt_dx = make_float3(
        dt / dx.x,
        dt / dx.y,
        dt / dx.z
    );

    dim3 grid( part3d::local_tiles( particles -> get_local_ntiles() ) );
    auto block = 1024;

    kernel::move <<< grid, block >>> ( 
        particles -> view(), dt_dx, shift, d_nmove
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
 * @note Charge is accumulated on existing data. As in the 2D code, the
 *       charge deposited on guard cells is not added to the neighbor tiles,
 *       call charge.add_from_gc() afterwards.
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

} // namespace em3d
