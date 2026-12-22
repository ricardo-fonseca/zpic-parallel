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


namespace em3d {

/**
 * The following values were taken from the 2D code (determined
 * experimentally using a single NVIDIA A100 80GB PCIe board), they have not
 * been tuned for 3D yet
 * 
 */

/**
 * @brief Optimal block size for the move / deposit kernel, per accumulator
 *        type (see acc::)
 *
 * @note The shared memory current accumulator uses 3 x 4 x A::planes bytes
 *       per node: 16 kB (fp32) or 32 kB (fixed64) for 8^3 tiles with guard
 *       cells {1,2}
 */
template< class A > constexpr int opt_move_block = 256;

/**
 * @brief Minimum number of resident blocks per SM for the move / deposit
 *        kernel (__launch_bounds__), per accumulator type
 *
 * @note 4 blocks of 256 threads per SM limits the kernel to 64 registers,
 *       with small register spills (12 / 20 bytes for fp32 / fixed64). This
 *       is faster than leaving the minimum unspecified (0: 74 / 80 registers,
 *       3 blocks per SM), Weibel benchmark on an A100 (24^3 tiles): fixed64
 *       5.66 vs 5.56 GPart/s, fp32 5.12 vs 4.73 GPart/s.
 */
template< class A > constexpr int opt_move_sm_blocks = 4;

/**
 * @brief Block size for the fused push / move / deposit kernel, per
 *        accumulator type (see acc::)
 *
 * @note The kernel keeps the E and B tiles (2 x 12 bytes per node) and the
 *       current accumulator (3 x 4 x A::planes bytes per node) in shared
 *       memory: 63.9 kB (fixed64) or 47.9 kB (fp32) for 8^3 tiles with guard
 *       cells {1,2}, so only 2 (fixed64) or 3 (fp32) blocks fit in an SM;
 *       large blocks keep the occupancy up.
 * @note 384 threads (2 blocks / SM, ~80 registers, no register spills) is
 *       faster than 512 threads (64 registers, with register spills): Weibel
 *       benchmark on an A100 (24^3 tiles, fixed64): 5.97 vs 5.89 GPart/s
 *       (push_move_deposit 6.02 vs 6.11 ms)
 */
template< class A > constexpr int opt_fused_block = 384;

/**
 * @brief Minimum number of resident blocks per SM for the fused push / move /
 *        deposit kernel (__launch_bounds__), per accumulator type
 *
 * @note 2 x 384 threads: at most 85 registers
 */
template< class A > constexpr int opt_fused_sm_blocks = 2;

/// @brief Optimal minimum number of blocks for the fused push / move / deposit kernel
int constexpr opt_fused_min_blocks = 2048;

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
 * @param moving_window     Use a moving window along x
 */
template< class P >
void species_t<P>::initialize( float3 const box_, uint3 const global_ntiles, uint3 const tile_dims,
    double const dt_, int const id_, mpi::cart3d & parallel, bool const moving_window ) {
    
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

    // Moving window along x (before validating the boundary conditions)
    if ( moving_window ) {
        if ( parallel.periodic.x ) util::fatal( "species: the moving window requires non periodic x boundaries" );

        // Particles injected by the moving window are always at rest. Setting
        // their momentum is not enough: plasma flowing in through the upper x
        // edge between window moves would be missing. Beams moving forward are
        // allowed, there should be no beam particles ahead of the window.
        if ( ! udist -> moving_window() ) {
            util::fatal( "species " + name + ": a temperature or a backward / transverse fluid velocity cannot be used"
                " with a moving window, particles must be initially at rest or a cold beam moving forward (udist::none, udist::cold)" );
        }
        mov_window.init( dx.x );
    }

    // Validate boundary conditions against the parallel partition
    validate_bc( global_bc, parallel );

    // Compute local_bc
    // (part, tmp and sort are still null here, they get the periodic flags on construction)
    update_bc( parallel );

    // Create particle data structures 
    int3 const periodic = global_periodic();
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

    // Initialize trajectory segment counter
    d_nseg = gpu::device::malloc< unsigned long long >( 1 );
    gpu::device::zero( d_nseg, 1 );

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
    udist -> set( *particles, dx, make_float3( mov_window.motion(), 0, 0 ), id );
}


namespace dep {

/*
 * Charge conserving current deposition (3D, linear interpolation)
 *
 * Grid layout (cell units, particle positions x ∈ [-0.5, 0.5) measured from
 * the cell center): node (i,j,k) is the lower corner of cell (i,j,k), and
 * the current components are stored at
 *
 *      Jx (i+½, j, k), Jy (i, j+½, k), Jz (i, j, k+½)
 *
 * i.e. at the same positions as the E field components.
 *
 * Particle trajectories are split into segments that start and end in the
 * same cell (at most 4 segments, for a particle crossing cell boundaries
 * along x, y and z in the same time step), and the current of each segment
 * is deposited with the Villasenor-Buneman scheme (equivalent to Esirkepov
 * for linear interpolation), which satisfies the discrete continuity
 * equation exactly (to round-off) for the linear (CIC) charge density.
 */

/**
 * @brief Deposit current for 1 trajectory segment inside a cell
 *
 * @note For a straight segment from x0 to x1 (Δ = x1 - x0, midpoint
 *       m = (x0+x1)/2), the time averaged transverse weights are
 *
 *          < S_y S_z > = W_y(m) W_z(m) + s_y s_z Δy Δz / 12
 *
 *       with W_0 = 0.5 - m, W_1 = 0.5 + m, s_0 = -1, s_1 = +1, and
 *       similarly for Jy and Jz. This uses 12 accumulator additions.
 *
 * @tparam A        Accumulator type (see acc::)
 * @param ix        Cell index
 * @param x0        Initial position (inside cell)
 * @param x1        Final position (inside cell)
 * @param qnx       Normalization values, q Δx_i / Δt (in accumulator units)
 * @param J         Current density accumulator, pointer to cell (0,0,0), 3
 *                  (x,y,z) interleaved values per node (typically in shared
 *                  memory)
 * @param plane     Accumulator plane stride (words, see acc::)
 * @param ystride   J grid y stride (nodes)
 * @param zstride   J grid z stride (nodes)
 */
template< class A >
__device__ inline void dep_current_seg(
    int3 const ix, float3 const x0, float3 const x1, float3 const qnx,
    typename A::word * __restrict__ J, int const plane, int const ystride, int const zstride )
{
    // Segment displacement and midpoint
    const float dx = x1.x - x0.x;
    const float dy = x1.y - x0.y;
    const float dz = x1.z - x0.z;

    const float mx = 0.5f * ( x0.x + x1.x );
    const float my = 0.5f * ( x0.y + x1.y );
    const float mz = 0.5f * ( x0.z + x1.z );

    // Weights at the midpoint
    const float wx0 = 0.5f - mx, wx1 = 0.5f + mx;
    const float wy0 = 0.5f - my, wy1 = 0.5f + my;
    const float wz0 = 0.5f - mz, wz1 = 0.5f + mz;

    // Second order (time average) corrections
    const float cyz = dy * dz * ( 1.0f / 12.0f );
    const float cxz = dx * dz * ( 1.0f / 12.0f );
    const float cxy = dx * dy * ( 1.0f / 12.0f );

    const float jx = qnx.x * dx;
    const float jy = qnx.y * dy;
    const float jz = qnx.z * dz;

    typename A::word * __restrict__ const Js = & J[ 3 * ( ix.x + ix.y * ystride + ix.z * zstride ) ];
    const int sy = 3 * ystride;
    const int sz = 3 * zstride;

    // Ordered for linear access:   z    y    x  fc

    A::add( & Js[  0 +  0 + 0 + 0 ], plane, jx * ( wy0 * wz0 + cyz ) );
    A::add( & Js[  0 +  0 + 0 + 1 ], plane, jy * ( wx0 * wz0 + cxz ) );
    A::add( & Js[  0 +  0 + 0 + 2 ], plane, jz * ( wx0 * wy0 + cxy ) );

    A::add( & Js[  0 +  0 + 3 + 1 ], plane, jy * ( wx1 * wz0 - cxz ) );
    A::add( & Js[  0 +  0 + 3 + 2 ], plane, jz * ( wx1 * wy0 - cxy ) );

    A::add( & Js[  0 + sy + 0 + 0 ], plane, jx * ( wy1 * wz0 - cyz ) );
    A::add( & Js[  0 + sy + 0 + 2 ], plane, jz * ( wx0 * wy1 - cxy ) );

    A::add( & Js[  0 + sy + 3 + 2 ], plane, jz * ( wx1 * wy1 + cxy ) );

    A::add( & Js[ sz +  0 + 0 + 0 ], plane, jx * ( wy0 * wz1 - cyz ) );
    A::add( & Js[ sz +  0 + 0 + 1 ], plane, jy * ( wx0 * wz1 - cxz ) );

    A::add( & Js[ sz +  0 + 3 + 1 ], plane, jy * ( wx1 * wz1 + cxz ) );

    A::add( & Js[ sz + sy + 0 + 0 ], plane, jx * ( wy1 * wz1 + cyz ) );
}

/**
 * @brief Deposit current for a particle trajectory, splitting it into
 *        segments that start and end in the same cell
 *
 * @note The crossing times along each direction (as fractions of the
 *       displacement) are t_i = ( ±0.5 - x0_i ) / Δ_i. The trajectory is
 *       split at these times, in increasing order, and each segment is
 *       deposited as soon as it is found, so there is no virtual particle
 *       buffer and only 1 segment is kept at a time. This gives the same
 *       segments as the usual case by case split (x, then y, then z, with
 *       additional splits of the resulting segments), using a single code
 *       path for all 8 crossing combinations.
 *
 * @note The coordinate along the crossing direction is set exactly to
 *       ±0.5 at the end of a segment and ∓0.5 at the start of the next one,
 *       and every other coordinate is copied from the end of the previous
 *       segment, so consecutive segments are exactly continuous; the last
 *       segment ends exactly at the final particle position, x1 - deltai.
 *       Crossings at the same time (e.g. through a cell edge) produce zero
 *       length segments, which deposit no current.
 *
 * @param ix0       Initial cell
 * @param x0        Initial position, x0 ∈ [-0.5, 0.5)
 * @param x1        Final position, x0 + Δ (not corrected for the cell
 *                  crossing), with |Δ| < 1
 * @param deltai    Cell crossing, -1, 0 or +1 along each direction, i.e.
 *                  (x1 >= 0.5) - (x1 < -0.5)
 * @param qnx       Normalization values, q Δx_i / Δt (in accumulator units)
 * @param J         Current density accumulator, pointer to cell (0,0,0), see
 *                  dep_current_seg()
 * @param plane     Accumulator plane stride (words, see acc::)
 * @param ystride   J grid y stride (nodes)
 * @param zstride   J grid z stride (nodes)
 */
template< class A >
__device__ inline void dep_current(
    int3 const ix0, float3 const x0, float3 const x1, int3 const deltai,
    float3 const qnx, typename A::word * __restrict__ J, int const plane,
    int const ystride, int const zstride )
{
    const float3 delta = make_float3( x1.x - x0.x, x1.y - x0.y, x1.z - x0.z );

    // Crossing times (fraction of the displacement), 2 means no crossing
    constexpr float none = 2.0f;
    float tx = ( deltai.x ) ? fminf( ( 0.5f * deltai.x - x0.x ) / delta.x, 1.0f ) : none;
    float ty = ( deltai.y ) ? fminf( ( 0.5f * deltai.y - x0.y ) / delta.y, 1.0f ) : none;
    float tz = ( deltai.z ) ? fminf( ( 0.5f * deltai.z - x0.z ) / delta.z, 1.0f ) : none;

    int3   cell  = ix0;                              // Cell of current segment
    float3 xs    = x0;                               // Start of current segment
    float3 shift = make_float3( 0.0f, 0.0f, 0.0f );  // Accumulated cell shift

    // At most 3 crossings, i.e. 4 segments
    //
    // Note: fully unrolling this loop is critical for performance (~20%
    // faster move_deposit on an A100, 3D Weibel benchmark). Without the
    // pragma the compiler keeps the loop, with a single copy of the segment
    // deposit inside it.
    #pragma unroll
    for( int k = 0; k < 4; k++ ) {
        const float tn = fminf( tx, fminf( ty, tz ) );

        // Crossing direction for this segment (-1 for the last segment)
        const int axis = ( tn == none ) ? -1 : ( ( tn == tx ) ? 0 : ( ( tn == ty ) ? 1 : 2 ) );

        // Segment end
        float3 xe;
        if ( axis < 0 ) {
            // Last segment, ends at the final particle position
            xe = make_float3( x1.x - shift.x, x1.y - shift.y, x1.z - shift.z );
        } else {
            // Segment ends at the next crossing
            xe = make_float3(
                fmaf( delta.x, tn, x0.x ) - shift.x,
                fmaf( delta.y, tn, x0.y ) - shift.y,
                fmaf( delta.z, tn, x0.z ) - shift.z
            );
            if ( axis == 0 ) xe.x = 0.5f * deltai.x;
            if ( axis == 1 ) xe.y = 0.5f * deltai.y;
            if ( axis == 2 ) xe.z = 0.5f * deltai.z;
        }

        dep_current_seg<A>( cell, xs, xe, qnx, J, plane, ystride, zstride );

        if ( axis < 0 ) break;

        // Next segment starts on the opposite face of the next cell
        xs = xe;
        if ( axis == 0 ) { xs.x = - xe.x; cell.x += deltai.x; shift.x += deltai.x; tx = none; }
        if ( axis == 1 ) { xs.y = - xe.y; cell.y += deltai.y; shift.y += deltai.y; ty = none; }
        if ( axis == 2 ) { xs.z = - xe.z; cell.z += deltai.z; shift.z += deltai.z; tz = none; }
    }
}

/**
 * @brief Kernel for test_deposit(), 1 block per grid
 *
 * @note Each grid is accumulated in shared memory (grid_stride nodes, 3
 *       values per node, A::planes planes), and then added to the global
 *       grid. Particle charges are given relative to `qref` (accumulator
 *       units for a charge of `qref`), with |q| <= qref.
 */
template< class A >
__global__
void test_deposit_kernel( int const ngrids, int const * __restrict__ off, int3 const * __restrict__ cell,
    float3 const * __restrict__ x0, float3 const * __restrict__ x1, float3 const * __restrict__ qnx,
    float const qref, float3 * __restrict__ J, int const grid_stride, int const offset,
    int const ystride, int const zstride )
{
    using word = typename A::word;
    word * __restrict__ const buf = gpu::block::shared_mem<word>();
    int const plane = 3 * grid_stride;

    float unit, qs;
    A::units( qref, unit, qs );
    float const scale = qs / qref;

    for( int g = blockIdx.x; g < ngrids; g += gridDim.x ) {
        gpu::block::zero( buf, plane * A::planes );
        gpu::block::sync();

        word * const Jg = & buf[ 3 * offset ];
        for( int p = off[g] + gpu::block::thread_rank(); p < off[g+1]; p += gpu::block::num_threads() ) {
            float3 const xn = x1[p];
            int3 const deltai = make_int3(
                ( xn.x >= 0.5f ) - ( xn.x < -0.5f ),
                ( xn.y >= 0.5f ) - ( xn.y < -0.5f ),
                ( xn.z >= 0.5f ) - ( xn.z < -0.5f )
            );
            float3 const q = make_float3( qnx[p].x * scale, qnx[p].y * scale, qnx[p].z * scale );
            dep_current<A>( cell[p], x0[p], xn, deltai, q, Jg, plane, ystride, zstride );
        }
        gpu::block::sync();

        acc::store<A>( buf, 3 * grid_stride, plane, reinterpret_cast<float *>( & J[ g * grid_stride ] ), unit );
        gpu::block::sync();
    }
}

/**
 * @brief Deposits the current of particle trajectories on a set of grids
 *        (used by the unit tests, see test_dep_current() and test_current()
 *        in test.cu)
 * 
 * @note Grid g holds particles [ off[g], off[g+1] ), and is deposited by a
 *       single thread block, accumulating the current in shared memory with
 *       accumulator type `type`, so the grids must not overlap. Tiled grids
 *       can be used directly, with grid_stride = tile_vol and offset =
 *       inner_offset. The current is added to the existing values.
 * @note With acc::type::fixed64 at most acc::fixed64::max_np particles may
 *       be deposited on each grid.
 * 
 * @param type          Accumulator type
 * @param ngrids        Number of grids
 * @param off           (device) Particle offsets per grid, ngrids + 1 values
 * @param cell          (device) Initial cell of each particle
 * @param x0            (device) Initial positions
 * @param x1            (device) Final positions (not corrected for the cell crossing)
 * @param qnx           (device) Normalization values, q Δx_i / Δt
 * @param qref          Reference charge (> 0), all particles must have |q| <= qref
 * @param J             (device) Current density grids
 * @param grid_stride   Distance between consecutive grids
 * @param offset        Position of cell (0,0,0) inside each grid
 * @param ystride       Grid y stride
 * @param zstride       Grid z stride
 */
void test_deposit( acc::type const type, int const ngrids, int const * const off, int3 const * const cell,
    float3 const * const x0, float3 const * const x1, float3 const * const qnx, float const qref,
    float3 * const J, int const grid_stride, int const offset, int const ystride, int const zstride )
{
    if ( ngrids <= 0 ) return;
    int const nblocks = ( ngrids < 65535 ) ? ngrids : 65535;
    acc::dispatch( type, [&] ( auto ac ) {
        using A = typename decltype(ac)::type;
        size_t const shm_size = 3 * grid_stride * A::planes * sizeof( typename A::word );
        gpu::block::set_shmem_size( test_deposit_kernel<A>, shm_size );
        test_deposit_kernel<A> <<< nblocks, 64, shm_size >>> ( ngrids, off, cell, x0, x1, qnx, qref,
            J, grid_stride, offset, ystride, zstride );
    });
}

} // namespace dep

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
template< class V >
__global__
void move(
    V const part,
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
 * @brief Moves a single particle, deposits its current and (optionally)
 *        shifts its cell index
 *
 * @note The current is deposited using the unshifted cell indices, see
 *       move_deposit()
 *
 * @tparam A        Shared memory accumulator type (see acc::)
 * @param J         Current density accumulator, pointer to cell (0,0,0), see
 *                  dep::dep_current_seg()
 * @param plane     Accumulator plane stride (words, see acc::)
 * @param ystride   J grid y stride (nodes)
 * @param zstride   J grid z stride (nodes)
 * @param dt_dx     Ratio between time step and cell size (x/y/z)
 * @param qnx       Normalization values, q Δx_i / Δt (in accumulator units)
 * @param shift     Cell index shift applied after the move
 * @param pu        Particle momentum
 * @param ix        (in/out) Particle cell
 * @param x         (in/out) Particle position inside cell
 * @param ncross    (in/out) Number of cell crossings
 */
template< class A >
__device__ inline void move_dep_part(
    typename A::word * __restrict__ J, int const plane, int const ystride, int const zstride,
    float3 const dt_dx, float3 const qnx, int3 const shift,
    float3 const pu, int3 & ix, float3 & x, int & ncross )
{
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
        x.x + delta.x,
        x.y + delta.y,
        x.z + delta.z
    );

    // Check for cell crossings
    int3 const deltai = make_int3(
        ((x1.x >= 0.5f) - (x1.x < -0.5f)),
        ((x1.y >= 0.5f) - (x1.y < -0.5f)),
        ((x1.z >= 0.5f) - (x1.z < -0.5f))
    );

    // Split trajectory and deposit current
    dep::dep_current<A>( ix, x, x1, deltai, qnx, J, plane, ystride, zstride );

    ncross += abs( deltai.x ) + abs( deltai.y ) + abs( deltai.z );

    // Correct position
    x1.x -= deltai.x;
    x1.y -= deltai.y;
    x1.z -= deltai.z;
    x = x1;

    // Modify cell
    ix = make_int3(
        ix.x + deltai.x + shift.x,
        ix.y + deltai.y + shift.y,
        ix.z + deltai.z + shift.z
    );
}

/**
 * @brief Current normalization values of a single particle
 *
 * @details For particles with an individual charge (see has_charge) the
 *          reference values `qnx` (computed for the reference charge q) are
 *          scaled by q_i / q, in [0,1] for valid profiles, so that the
 *          accumulator units (and overflow bounds) are those of the reference
 *          charge. q_i / q is exactly 1 for q_i = q. Otherwise returns `qnx`.
 *
 * @param qnx       Reference normalization values, q Δx_i / Δt (accumulator units)
 * @param pq        Individual particle charges (tile), unused if `V` has no charge
 * @param q         Reference particle charge
 * @param i         Particle index (tile)
 * @return float3   Normalization values for particle i
 */
template< class V >
__device__ inline float3 part_qnx( float3 const qnx, float const * __restrict__ pq,
    float const q, int const i )
{
    if constexpr ( has_charge< V > ) {
        float const w = pq[i] / q;
        return make_float3( qnx.x * w, qnx.y * w, qnx.z * w );
    } else {
        return qnx;
    }
}

/**
 * @brief Kernel for moving particles, depositing current and (optionally)
 *        shifting particle cell indices
 * 
 * @note This version allows the use of multiple blocks per tile. It must be
 *       launched with grid( local tiles, blocks_per_tile ): blockIdx.x is the
 *       tile id and each of the `gridDim.y` blocks of a tile processes a
 *       contiguous subset of the tile particles. Requires
 *       3 * current.tile_vol * A::planes * 4 bytes of dynamic shared memory.
 * 
 * @note The current is accumulated in shared memory using the accumulator
 *       type A (see acc:: and species_base::deposit). For accumulators that may
 *       overflow (A::sets), particles are processed in sets of at most
 *       `max_np` particles (see species::deposit_max_np), adding the shared
 *       memory values to the global grid after each set.
 * 
 * @note Current is deposited using the unshifted cell indices; the shift is
 *       only applied to the stored cell index (used by the moving window).
 *       Use shift = (0,0,0) for a regular move.
 * 
 * @note The trajectory split / deposit is done by em3d::dep::dep_current()
 * 
 * @tparam A                Shared memory accumulator type (see acc::)
 * @param part              Particle data
 * @param current           Electric current density
 * @param dt_dx             Ratio between time step and cell size (x/y/z)
 * @param dx_dt             Ratio between cell size and time step (x/y/z)
 * @param q                 Particle charge
 * @param max_np            Maximum number of particles per set (A::sets only)
 * @param shift             Cell index shift applied after the move
 * @param d_nmove           (out) Number of particles pushed (for performance metrics)
 * @param d_nseg            (out) Number of trajectory segments deposited, ignored
 *                          if nullptr (for performance metrics)
 */
template< class A, class V >
__global__ __launch_bounds__(opt_move_block<A>, opt_move_sm_blocks<A>)
void move_deposit(
    V const part,
    grid::tiled3d_view<float3> current,
    float3 const dt_dx, float3 const dx_dt, float const q, int const max_np, int3 const shift,
    unsigned long long * const __restrict__ d_nmove,
    unsigned long long * const __restrict__ d_nseg )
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

    /// @brief [shared] Local copy of current density (3 values per node),
    /// A::planes planes of `plane` words
    int const plane = 3 * current.tile_vol;
    word * __restrict__ const _current_buffer = gpu::block::shared_mem<word>();

    // Accumulator units: values are stored in units of `unit`, and particles
    // add qs * (displacement, weights)
    float unit, qs;
    A::units( q, unit, qs );
    float3 const qnx = make_float3( qs * dx_dt.x, qs * dx_dt.y, qs * dx_dt.z );
    const int set_np = A::sets ? max_np : end - begin;

    word * __restrict__ J = & _current_buffer[ 3 * current.inner_offset ];
    int const ystride = current.tile_ystride();
    int const zstride = current.tile_zstride();

    const int part_offset    = part.tile_offset[ tile_id ];
    int3   * __restrict__ ix = &part.ix[ part_offset ];
    float3 * __restrict__ x  = &part.x[ part_offset ];
    float3 * __restrict__ u  = &part.u[ part_offset ];

    // Individual particle charge (see has_charge)
    [[maybe_unused]] float const * __restrict__ pq = nullptr;
    if constexpr ( has_charge< V > ) pq = &part.q[ part_offset ];

    float * dev_J = reinterpret_cast< float * > ( current.tile_buffer(tile_id));

    // Number of cell crossings (segments - 1)
    int ncross = 0;

    // Process particles in sets of at most set_np particles
    for( int set_begin = begin; set_begin < end; set_begin += set_np ) {
        const int set_end = ( set_begin + set_np < end ) ? set_begin + set_np : end;

        // Zero local buffer
        gpu::block::zero( _current_buffer, plane * A::planes );
        gpu::block::sync();

        for( int i = set_begin + gpu::block::thread_rank(); i < set_end; i += gpu::block::num_threads() ) {
            int3   pix = ix[i];
            float3 px  = x[i];

            move_dep_part<A>( J, plane, ystride, zstride, dt_dx, part_qnx<V>( qnx, pq, q, i ), shift, u[i], pix, px, ncross );

            // Store result
            x[i]  = px;
            ix[i] = pix;
        }

        gpu::block::sync();

        // Add current to global buffer using coallesced access
        acc::store<A>( _current_buffer, 3 * current.tile_vol, plane, dev_J, unit );

        // Make sure all threads are done with the shared memory buffer
        // before it is zeroed for the next set
        gpu::block::sync();
    }

    if ( gpu::block::thread_rank() == 0 && blockIdx.y == 0 ) {
        // Update total particle pushes counter (for performance metrics)
        unsigned long long np64 = tile_np;
        gpu::device::atomic_fetch_add( d_nmove, np64 );
    }

    if ( d_nseg ) {
        // Update total number of segments (1 per particle + 1 per crossing)
        ncross = gpu::warp::reduce_add( ncross );
        if ( gpu::warp::thread_rank() == 0 ) {
            unsigned long long nseg = ncross;
            gpu::device::atomic_fetch_add( d_nseg, nseg );
        }
        if ( gpu::block::thread_rank() == 0 ) {
            unsigned long long np64 = end - begin;
            gpu::device::atomic_fetch_add( d_nseg, np64 );
        }
    }
}

/**
 * @brief No-op replacement for part3d::tile_exit, used by the fused push /
 *        move / deposit kernel when the particles leaving their tiles are not
 *        tracked
 */
struct no_tile_exit {
    __device__ no_tile_exit( part3d::tile_exit_view const &, int const ) {}
    __device__ void check( int const, int3 const ) {}
    __device__ void finish( int const ) {}
};

/**
 * @brief Kernel for advancing particle momenta, moving particles, depositing
 *        current and (optionally) shifting particle cell indices (fused push
 *        / move / deposit)
 *
 * @note Launch with grid( local tiles, blocks_per_tile ), see move_deposit().
 *       Requires 2 * E_grid.tile_vol * sizeof(float3) +
 *       3 * current.tile_vol * A::planes * 4 bytes of dynamic shared memory.
 *       E and B must use the same tiling (guard cells), the current may
 *       have different guard cells (same tiles).
 * @note The current is accumulated in shared memory using the accumulator
 *       type A, in sets of at most `max_np` particles (A::sets), see
 *       move_deposit(). The E and B tiles are copied to shared memory once.
 * @note Current is deposited using the unshifted cell indices; the shift is
 *       only applied to the stored cell index (used by the moving window).
 * @note If `track` is set, the particles leaving their tiles (after the
 *       shift) are tracked (see part3d::tile_exit), so that the following
 *       tile_sort() can skip bnd_check()
 *
 * @tparam type          Pusher type
 * @tparam A             Shared memory accumulator type (see acc::)
 * @tparam track         Track particles leaving their tiles
 * @param part           Particle data
 * @param E_grid         E field tiled grid view
 * @param B_grid         B field tiled grid view
 * @param alpha          Normalization parameter (0.5 dt / m_q)
 * @param current        Electric current density
 * @param dt_dx          Ratio between time step and cell size (x/y/z)
 * @param dx_dt          Ratio between cell size and time step (x/y/z)
 * @param q              Particle charge
 * @param max_np         Maximum number of particles per set (A::sets only)
 * @param shift          Cell index shift applied after the move
 * @param d_energy       (out) Total particle energy (added)
 * @param d_nmove        (out) Number of particles pushed (for performance metrics)
 * @param d_nseg         (out) Number of trajectory segments deposited, ignored
 *                       if nullptr (for performance metrics)
 * @param exit           (in/out) Tracking of particles leaving their tiles (see
 *                       part3d::tile_exit), ignored if `track` is not set
 */
template< species_base::pusher type, class A, bool track, class V >
__global__ __launch_bounds__(opt_fused_block<A>, opt_fused_sm_blocks<A>)
void push_move_deposit(
    V const part,
    grid::tiled3d_view<const float3> const E_grid, grid::tiled3d_view<const float3> const B_grid,
    float const alpha,
    grid::tiled3d_view<float3> current,
    float3 const dt_dx, float3 const dx_dt, float const q, int const max_np, int3 const shift,
    double * __restrict__ d_energy,
    unsigned long long * const __restrict__ d_nmove,
    unsigned long long * const __restrict__ d_nseg,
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

    // Particles leaving the tile (if tracked)
    std::conditional_t< track, part3d::tile_exit, no_tile_exit > tracker( exit, tile_id );

    using word = typename A::word;

    /// @brief [shared] Local copy of E and B
    float3 * __restrict__ const _E_buffer = gpu::block::shared_mem<float3>();
    float3 * __restrict__ const _B_buffer = & _E_buffer[ E_grid.tile_vol ];

    /// @brief [shared] Local copy of current density (3 values per node),
    /// A::planes planes of `plane` words
    int const plane = 3 * current.tile_vol;
    word * __restrict__ const _current_buffer = reinterpret_cast<word *>( & _B_buffer[ B_grid.tile_vol ] );

    gpu::block::memcpy( _E_buffer, E_grid.tile_buffer(tile_id), E_grid.tile_vol );
    gpu::block::memcpy( _B_buffer, B_grid.tile_buffer(tile_id), B_grid.tile_vol );

    float3 const * const __restrict__ E = & _E_buffer[ E_grid.inner_offset ];
    float3 const * const __restrict__ B = & _B_buffer[ B_grid.inner_offset ];
    int const f_ystride = E_grid.tile_ystride();
    int const f_zstride = E_grid.tile_zstride();

    // Accumulator units: values are stored in units of `unit`, and particles
    // add qs * (displacement, weights)
    float unit, qs;
    A::units( q, unit, qs );
    float3 const qnx = make_float3( qs * dx_dt.x, qs * dx_dt.y, qs * dx_dt.z );
    const int set_np = A::sets ? max_np : end - begin;

    word * __restrict__ J = & _current_buffer[ 3 * current.inner_offset ];
    int const ystride = current.tile_ystride();
    int const zstride = current.tile_zstride();

    const int part_offset    = part.tile_offset[ tile_id ];
    int3   * __restrict__ ix = &part.ix[ part_offset ];
    float3 * __restrict__ x  = &part.x[ part_offset ];
    float3 * __restrict__ u  = &part.u[ part_offset ];

    // Individual particle charge (see has_charge)
    [[maybe_unused]] float const * __restrict__ pq = nullptr;
    if constexpr ( has_charge< V > ) pq = &part.q[ part_offset ];

    float * dev_J = reinterpret_cast< float * > ( current.tile_buffer(tile_id));

    double energy = 0;

    // Number of cell crossings (segments - 1)
    int ncross = 0;

    // Process particles in sets of at most set_np particles
    for( int set_begin = begin; set_begin < end; set_begin += set_np ) {
        const int set_end = ( set_begin + set_np < end ) ? set_begin + set_np : end;

        // Zero local buffer (the sync also makes the E / B copy visible)
        gpu::block::zero( _current_buffer, plane * A::planes );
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
                // Particle energy is weighted by q_i / q (the energy is
                // normalized to the reference charge q, see get_energy())
                double part_energy = 0;
                if constexpr ( type == species_base::pusher::boris ) pu = dudt_boris( alpha, e, b, pu, part_energy );
                if constexpr ( type == species_base::pusher::euler ) pu = dudt_boris_euler( alpha, e, b, pu, part_energy );
                energy += ( pq[i] / q ) * part_energy;
            } else {
                if constexpr ( type == species_base::pusher::boris ) pu = dudt_boris( alpha, e, b, pu, energy );
                if constexpr ( type == species_base::pusher::euler ) pu = dudt_boris_euler( alpha, e, b, pu, energy );
            }

            // Move particle and deposit current
            move_dep_part<A>( J, plane, ystride, zstride, dt_dx, part_qnx<V>( qnx, pq, q, i ), shift, pu, pix, px, ncross );
            tracker.check( i, pix );

            // Store result
            u[i]  = pu;
            x[i]  = px;
            ix[i] = pix;
        }

        gpu::block::sync();

        // Add current to global buffer using coallesced access
        acc::store<A>( _current_buffer, 3 * current.tile_vol, plane, dev_J, unit );

        // Make sure all threads are done with the shared memory buffer
        // before it is zeroed for the next set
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

    if ( d_nseg ) {
        // Update total number of segments (1 per particle + 1 per crossing)
        ncross = gpu::warp::reduce_add( ncross );
        if ( gpu::warp::thread_rank() == 0 ) {
            unsigned long long nseg = ncross;
            gpu::device::atomic_fetch_add( d_nseg, nseg );
        }
        if ( gpu::block::thread_rank() == 0 ) {
            unsigned long long np64 = end - begin;
            gpu::device::atomic_fetch_add( d_nseg, np64 );
        }
    }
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
template< int axis, class V >
__global__
void species_bc(
    V const part,
    species_base::bc_type const local_bc ) 
{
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

    auto const bc = comp<axis>( local_bc );

    if ( bnd == 0 ) {
        // Lower boundary
        switch( bc.lower ) {
        case( species_base::bc::reflecting ) :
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
        case( species_base::bc::reflecting ) :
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
 * @param q_ref     Species (reference) charge per particle, the individual
 *                  particle charge is used instead if available (has_charge)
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
        // Individual particle charge (see has_charge)
        float q = q_ref;
        if constexpr ( has_charge< V > ) q = part.q[ part_off + i ];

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
template< class P >
void species_t<P>::process_bc() {

    dim3 block( 1024 );
    uint3 const ntiles = particles -> get_local_ntiles();

    // x boundaries
    if ( local_bc.x.lower == species_base::bc::reflecting || local_bc.x.upper == species_base::bc::reflecting ) {
        dim3 grid( 2, ntiles.y, ntiles.z );
        kernel::species_bc<0> <<< grid, block >>> ( particles -> view(), local_bc );
    }

    // y boundaries
    if ( local_bc.y.lower == species_base::bc::reflecting || local_bc.y.upper == species_base::bc::reflecting ) {
        dim3 grid( 2, ntiles.z, ntiles.x );
        kernel::species_bc<1> <<< grid, block >>> ( particles -> view(), local_bc );
    }

    // z boundaries
    if ( local_bc.z.lower == species_base::bc::reflecting || local_bc.z.upper == species_base::bc::reflecting ) {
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
template< class P >
void species_t<P>::move( grid::tiled3d_vec3<float> & J, const int3 shift )
{
    if ( deposit_type == species_base::deposit::fixed64 &&
         ( deposit_max_np < 1 || deposit_max_np > deposit_fixed_max_np ) ) {
        util::fatal( "species::move(): deposit_max_np must be in the range [1, " +
            std::to_string( deposit_fixed_max_np ) + "]" );
    }

    const float3 dt_dx = make_float3(
        dt / dx.x,
        dt / dx.y,
        dt / dx.z
    );

    const float3 dx_dt = make_float3(
        dx.x / dt,
        dx.y / dt,
        dx.z / dt
    );

    int const ntiles = part3d::local_tiles( particles -> get_local_ntiles() );

    // If number of tiles is small use multiple blocks per tile
    int tile_blocks = opt_move_min_blocks / ntiles;
    if ( tile_blocks < 1 ) tile_blocks = 1;
    dim3 grid( ntiles, tile_blocks );

    unsigned long long * const nseg = ( count_seg ) ? d_nseg : nullptr;

    // Launch the move / deposit kernel for the accumulator type
    acc::dispatch( deposit_type, [&] ( auto ac ) {
        using A = typename decltype(ac)::type;
        int const block = opt_move_block<A>;
        size_t const shm_size = 3 * J.tile_vol * A::planes * sizeof( typename A::word );
        gpu::block::set_shmem_size( kernel::move_deposit<A, view_type>, shm_size );
        kernel::move_deposit<A> <<< grid, block, shm_size >>> ( 
            particles -> view(), J.view(), dt_dx, dx_dt, q, deposit_max_np, shift, d_nmove, nseg
        );
    });
}

/**
 * @brief Moves particles (no current/charge deposition)
 * 
 * This is usually used for test species: species that do not self-consistently
 * influence the simulation
 * 
 * @param shift     Cell index shift applied after the move
 */
template< class P >
void species_t<P>::move( int3 const shift )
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
 * @brief Sets the shared memory size of the fused push / move / deposit
 *        kernel, stopping the code if the tiles are too large for the device
 *
 * @note emf checks the shared memory required for the E and B tiles, but this
 *       kernel also requires the current accumulator. The other particle
 *       kernels do not require more memory than the E and B tiles.
 *
 * @param kernel        Kernel function
 * @param shm_size      Shared memory size in bytes
 * @param fp32_size     Shared memory size in bytes when using deposit::fp32,
 *                      suggested in the error message if smaller and if it fits
 * @param name          Species name
 * @param tile_dims     Tile size
 */
template< class K >
void set_fused_shmem_size( K * const kernel, size_t const shm_size, size_t const fp32_size,
    std::string const & name, uint3 const tile_dims )
{
    cudaError_t const err = gpu::block::set_shmem_size( kernel, shm_size );
    if ( err == cudaSuccess ) return;

    size_t const max_size = gpu::block::shared_mem_size();

    // Not a size issue (the kernel may also use some static shared memory)
    if ( shm_size + 1024 < max_size ) gpu::check_err( err, "unable to set the shared memory size" );

    auto kb = []( size_t const bytes ) { return std::to_string( ( bytes + 1023 ) / 1024 ) + " kB"; };

    std::string msg = "species " + name + ": " + to_string( tile_dims ) + " tiles are too large, the push / move /"
        " deposit kernel requires " + kb( shm_size ) + " of shared memory (the maximum is " + kb( max_size ) +
        "). Use smaller tiles";
    if ( fp32_size < shm_size && fp32_size < max_size ) {
        msg += ", or float current deposition (species::deposit::fp32, " + kb( fp32_size ) + ")";
    }
    util::fatal( msg );
}

/**
 * @brief Advance particle momenta, move particles, deposit current and
 *        (optionally) shift particle cell indices in a single (fused) kernel
 *
 * @note Current is accumulated on existing data, and deposited using the
 *       unshifted cell indices
 * @note If track_exit() is true the kernel also tracks the particles leaving
 *       their tiles, and the following tile_sort() must be called with
 *       `bnd_checked = true` (the return value)
 *
 * @param E         Electric field
 * @param B         Magnetic field
 * @param J         Electric current density
 * @param shift     Cell index shift applied after the move
 * @return          `true` if the particles leaving their tiles were tracked
 */
template< class P >
bool species_t<P>::push_move( grid::tiled3d_vec3<float> const & E, grid::tiled3d_vec3<float> const & B,
    grid::tiled3d_vec3<float> & J, int3 const shift )
{
    // E and B share the field strides / offsets in the kernel; the current
    // may have different guard cells (e.g. the 3 upper x guard cells of E / B
    // with a moving window), but must have the same tiles
    if ( E.tile_vol != B.tile_vol || E.inner_offset != B.inner_offset ||
         E.tile_ext_dims != B.tile_ext_dims ||
         E.tile_dims != J.tile_dims ||
         E.get_local_ntiles() != J.get_local_ntiles() || B.get_local_ntiles() != J.get_local_ntiles() ) {
        util::fatal( "species::push_move(): field and current grids must have the same tiles" );
    }

    if ( deposit_type == species_base::deposit::fixed64 &&
         ( deposit_max_np < 1 || deposit_max_np > deposit_fixed_max_np ) ) {
        util::fatal( "species::push_move(): deposit_max_np must be in the range [1, " +
            std::to_string( deposit_fixed_max_np ) + "]" );
    }

    const float alpha = 0.5 * dt / m_q;
    const float3 dt_dx = make_float3( dt / dx.x, dt / dx.y, dt / dx.z );
    const float3 dx_dt = make_float3( dx.x / dt, dx.y / dt, dx.z / dt );

    // Zero particle energy
    gpu::device::zero( d_energy, 1 );

    int const ntiles = part3d::local_tiles( particles -> get_local_ntiles() );

    // If number of tiles is small use multiple blocks per tile
    int tile_blocks = opt_fused_min_blocks / ntiles;
    if ( tile_blocks < 1 ) tile_blocks = 1;
    dim3 grid( ntiles, tile_blocks );

    unsigned long long * const nseg = ( count_seg ) ? d_nseg : nullptr;

    // Track particles leaving their tiles (resets the sort data)
    bool const track = track_exit();
    auto const exit = particles -> tile_exit( *sort );

    // Launch the fused kernel for the pusher and accumulator types
    dispatch_pusher( push_type, [&] ( auto pc ) {
        constexpr auto type = decltype(pc)::value;
        acc::dispatch( deposit_type, [&] ( auto ac ) {
            using A = typename decltype(ac)::type;
            size_t const shm_size = 2 * E.tile_vol * sizeof(float3) +
                3 * J.tile_vol * A::planes * sizeof( typename A::word );
            // Size with float current deposition, for the error message
            size_t const fp32_size = 2 * E.tile_vol * sizeof(float3) + 3 * J.tile_vol * sizeof(float);
            int const block = opt_fused_block<A>;
            if ( track ) {
                set_fused_shmem_size( kernel::push_move_deposit<type, A, true, view_type>, shm_size,
                    fp32_size, name, E.tile_dims );
                kernel::push_move_deposit<type, A, true> <<< grid, block, shm_size >>> (
                    particles -> view(), E.cview(), B.cview(), alpha, J.view(),
                    dt_dx, dx_dt, q, deposit_max_np, shift, d_energy, d_nmove, nseg, exit
                );
            } else {
                set_fused_shmem_size( kernel::push_move_deposit<type, A, false, view_type>, shm_size,
                    fp32_size, name, E.tile_dims );
                kernel::push_move_deposit<type, A, false> <<< grid, block, shm_size >>> (
                    particles -> view(), E.cview(), B.cview(), alpha, J.view(),
                    dt_dx, dx_dt, q, deposit_max_np, shift, d_energy, d_nmove, nseg, exit
                );
            }
        });
    });

    return track;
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
template< class P >
void species_t<P>::deposit_charge( grid::tiled3d<float> &charge ) const {

    check_init( "deposit_charge" );

    dim3 grid( part3d::local_tiles( particles -> get_local_ntiles() ) );
    auto block = 64;
    size_t shm_size = charge.tile_vol * sizeof(float);

    gpu::block::set_shmem_size( kernel::dep_charge_all<view_type>, shm_size );
    kernel::dep_charge_all <<< grid, block, shm_size >>> (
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
        .min = mov_window.motion(),
        .max = box.x + mov_window.motion(),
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
            
            // Positions are scaled before saving to file. x positions include
            // the moving window motion (lab frame, as the grid diagnostics)
            scale = make_float2( dx.x, static_cast<float>( mov_window.motion() ) );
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
 * @note Positions are in cell units, relative to the global grid (moving
 *       window) origin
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
        
        // Normalize range to cell sizes, if required. Spatial ranges are
        // relative to the moving window, i.e. in [0, box]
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

            // Normalize range to cell sizes, if required. Spatial ranges are
            // relative to the moving window, i.e. in [0, box]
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
    
    // x ranges are relative to the moving window ([0, box.x]); the file
    // axis is written in the lab frame (includes the window motion)
    const double off = ( quant == phasespace::quantity::x ) ? mov_window.motion() : 0;

    // Prepare file info
    zdf::grid_axis axis = {
        .name = (char *) qname.c_str(),
        .min = range.x + off,
        .max = range.y + off,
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
    
    // x ranges are relative to the moving window ([0, box.x]); the file
    // axis is written in the lab frame (includes the window motion)
    const double off0 = ( quant0 == phasespace::quantity::x ) ? mov_window.motion() : 0;
    const double off1 = ( quant1 == phasespace::quantity::x ) ? mov_window.motion() : 0;

    // Prepare file info
    zdf::grid_axis axis[2] = {
        zdf::grid_axis {
            .name = (char *) qname0.c_str(),
            .min = range0.x + off0,
            .max = range0.y + off0,
            .label = (char *) qlabel0.c_str(),
            .units = (char *) qunits0.c_str()
        },
        zdf::grid_axis {
            .name = (char *) qname1.c_str(),
            .min = range1.x + off1,
            .max = range1.y + off1,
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

/// @brief Species with a uniform (reference) particle charge
template class species_t< part3d::particles >;

/// @brief Species with an individual particle charge
template class species_t< part3d_q::particles >;

} // namespace em3d
