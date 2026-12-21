#include "species.hpp"

#include <vector>
#include <cstddef>
#include <iostream>
#include <string>
#include <type_traits>

#include "core/gpu.cuh"
#include "grid/tiled2d.cuh"
#include "parallel/partition.hpp"
#include "util/memory.cuh"

namespace em2d {

/**
 * The following values were determined experimentally using a single
 * NVIDIA A100 80GB PCIe board
 * 
 */

/// @brief Minimum number of blocks for the fused push / move / deposit kernel
/// (multiple blocks per tile if the number of tiles is small)
int constexpr opt_fused_min_blocks = 2048;

/**
 * @brief Minimum number of resident blocks per SM for the fused push / move /
 *        deposit kernel (__launch_bounds__), per accumulator type
 *
 * @note The kernel keeps the E and B tiles (2 x 12 bytes per node) and the
 *       current accumulator (3 x 4 x A::planes bytes per node) in shared
 *       memory: 58.8 kB (fixed64) or 44.1 kB (fp32) for 32 x 32 tiles with
 *       guard cells {1,2}, so at most 2 (fixed64) or 3 (fp32) blocks fit in
 *       an A100 SM (164 kB). The block size is set by species::push_block.
 */
template< class A > constexpr int opt_fused_sm_blocks = 2;
template<> constexpr int opt_fused_sm_blocks<acc::fp32> = 3;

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
 * @param moving_window     Use a moving window along x
 */
void species::initialize( float2 const box_, uint2 const global_ntiles, uint2 const tile_dims,
    double const dt_, int const id_, mpi::cart2d & parallel, bool const moving_window ) {
    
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

    // Periodic parallel domains override open (default) boundaries
    if ( parallel.periodic.x ) {
        if ( global_bc.x.lower == bc::open ) global_bc.x.lower = bc::periodic;
        if ( global_bc.x.upper == bc::open ) global_bc.x.upper = bc::periodic;
    }

    if ( parallel.periodic.y ) {
        if ( global_bc.y.lower == bc::open ) global_bc.y.lower = bc::periodic;
        if ( global_bc.y.upper == bc::open ) global_bc.y.upper = bc::periodic;
    }

    // Moving window along x (before validating the boundary conditions)
    if ( moving_window ) {
        if ( parallel.periodic.x ) util::fatal( "species: the moving window requires non periodic x boundaries" );
        mov_window.init( dx.x );
    }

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

    // Initialize trajectory segment counter
    d_nseg = gpu::device::malloc< unsigned long long >( 1 );
    gpu::device::zero( d_nseg, 1 );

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


namespace dep {

/*
 * Charge conserving current deposition (2D, linear interpolation)
 *
 * Grid layout (cell units, particle positions x ∈ [-0.5, 0.5) measured from
 * the cell center): node (i,j) is the lower corner of cell (i,j), and the
 * current components are stored at
 *
 *      Jx (i+½, j), Jy (i, j+½), Jz (i, j)
 *
 * i.e. at the same positions as the E field components.
 *
 * Particle trajectories are split into segments that start and end in the
 * same cell (at most 3 segments, for a particle crossing cell boundaries
 * along x and y in the same time step), and the in plane current of each
 * segment is deposited with the Villasenor-Buneman scheme, which satisfies
 * the discrete continuity equation exactly (to round-off) for the linear
 * (CIC) charge density. The out of plane current (Jz) of each segment is
 * q vz times the fraction of the time step spent on the segment, times the
 * time average of the (bilinear) particle shape along the segment.
 *
 * Two trajectory splitters are available (see species::splitter):
 * dep_current_cases() (case by case split, x first then y) and
 * dep_current_ordered() (crossings in time order, single unrolled loop).
 * Both give the same segments, up to round-off.
 */

/**
 * @brief Deposit (charge conserving) current for 1 segment inside a cell
 * 
 * @param ix        Particle cell
 * @param x0        Initial particle position
 * @param x1        Final particle position
 * @param qnx       Normalization values for in plane current deposition
 * @param qvz       Out of plane current, q vz / 3 (times the fraction of
 *                  the time step spent on this segment)
 * @param J         Current density accumulator, pointer to cell (0,0), 3
 *                  (x,y,z) interleaved values per node (should be in shared
 *                  memory)
 * @param plane     Accumulator plane stride (words, see acc::)
 * @param stride    current(J) grid stride (nodes)
 *
 * @tparam A        Accumulator type (see acc::)
 *
 * @note qnx and qvz are in accumulator units (see acc::units()). A single
 *       particle adds at most |q| to any value (Jx, Jy: q Δx_i / Δt times
 *       the segment displacement times weights <= 1, and the segment
 *       displacements add up to the particle displacement, |v| < 1; Jz:
 *       q vz times the fraction of the time step times weights <= 1), as
 *       required by acc::fixed64.
 */
template< class A >
__device__ 
inline void dep_current_seg(
    const int2 ix, const float2 x0, const float2 x1,
    const float2 qnx, const float qvz,
    typename A::word * __restrict__ J, int const plane, const int stride )
{
    const float S0x0 = 0.5f - x0.x;
    const float S0x1 = 0.5f + x0.x;

    const float S1x0 = 0.5f - x1.x;
    const float S1x1 = 0.5f + x1.x;

    const float S0y0 = 0.5f - x0.y;
    const float S0y1 = 0.5f + x0.y;

    const float S1y0 = 0.5f - x1.y;
    const float S1y1 = 0.5f + x1.y;

    const float wl1 = qnx.x * (x1.x - x0.x);
    const float wl2 = qnx.y * (x1.y - x0.y);
    
    const float wp10 = 0.5f*(S0y0 + S1y0);
    const float wp11 = 0.5f*(S0y1 + S1y1);
    
    const float wp20 = 0.5f*(S0x0 + S1x0);
    const float wp21 = 0.5f*(S0x1 + S1x1);

    typename A::word * __restrict__ const Js = & J[ 3 * ( ix.x + stride * ix.y ) ];
    int const stride3 = 3 * stride;

    // Jz weights are the time average of Sx(t) Sy(t) along the segment:
    //   (S0x S0y + S1x S1y)/3 + (S0x S1y + S1x S0y)/6
    // The factor 1/3 is included in qvz

    // Reorder for linear access
    //                   y    x  fc

    A::add( &Js[       0 + 0 + 0 ], plane, wl1 * wp10 );
    A::add( &Js[       0 + 0 + 1 ], plane, wl2 * wp20 );
    A::add( &Js[       0 + 0 + 2 ], plane, qvz * ( S0x0 * S0y0 + S1x0 * S1y0 + (S0x0 * S1y0 + S1x0 * S0y0)/2.0f ));

    A::add( &Js[       0 + 3 + 1 ], plane, wl2 * wp21 );
    A::add( &Js[       0 + 3 + 2 ], plane, qvz * ( S0x1 * S0y0 + S1x1 * S1y0 + (S0x1 * S1y0 + S1x1 * S0y0)/2.0f ));

    A::add( &Js[ stride3 + 0 + 0 ], plane, wl1 * wp11 );
    A::add( &Js[ stride3 + 0 + 2 ], plane, qvz * ( S0x0 * S0y1 + S1x0 * S1y1 + (S0x0 * S1y1 + S1x0 * S0y1)/2.0f ));
    A::add( &Js[ stride3 + 3 + 2 ], plane, qvz * ( S0x1 * S0y1 + S1x1 * S1y1 + (S0x1 * S1y1 + S1x1 * S0y1)/2.0f ));
}

/**
 * @brief Deposit current for a particle trajectory, splitting it into
 *        segments that start and end in the same cell (case by case split)
 *
 * @note The trajectory is split along x first, and the resulting segments
 *       are then split along y (switch on the cell crossings, x / y / both).
 *       Each segment gets the fraction of the out of plane current (qvz)
 *       corresponding to the fraction of the displacement along the split
 *       direction.
 *
 * @param ix0       Initial cell
 * @param x0        Initial position, x0 ∈ [-0.5, 0.5)
 * @param delta     Particle displacement
 * @param x1        Final position, x0 + delta (not corrected for the cell
 *                  crossing)
 * @param deltai    Cell crossing, -1, 0 or +1 along each direction, i.e.
 *                  (x1 >= 0.5) - (x1 < -0.5)
 * @param qnx       Normalization values for in plane current deposition,
 *                  q Δx_i / Δt
 * @param qvz       Out of plane current, q vz / 3 (the 1/3 factor of the Jz
 *                  weights is included here, see dep_current_seg())
 * @param J         Current density accumulator, pointer to cell (0,0)
 *                  (typically in shared memory), see dep_current_seg()
 * @param plane     Accumulator plane stride (words, see acc::)
 * @param ystride   J grid y stride
 *
 * @tparam A        Accumulator type (see acc::)
 */
template< class A >
__device__
inline void dep_current_cases(
    int2 const ix0, float2 const x0, float2 const delta, float2 const x1, int2 const deltai,
    float2 const qnx, float const qvz, typename A::word * __restrict__ J, int const plane, int const ystride )
{
    // Split trajectories:
    int nvp = 1;
    int2 v0_ix; float2 v0_x0, v0_x1; float v0_qvz;
    int2 v1_ix; float2 v1_x0, v1_x1; float v1_qvz;
    int2 v2_ix; float2 v2_x0, v2_x1; float v2_qvz;

    float eps, xint, yint;

    // Initial position is the same on all cases
    v0_ix = ix0; v0_x0 = x0;

    switch( 2*(deltai.x != 0) + (deltai.y != 0) )
    {
    case(0): // no splits
        v0_x1 = x1; v0_qvz = qvz;
        break;

    case(1): // only y crossing
        nvp++;

        yint = 0.5f * deltai.y;
        eps  = ( yint - x0.y ) / delta.y;
        xint = x0.x + delta.x * eps;

        v0_x1  = make_float2(xint,yint);
        v0_qvz = qvz * eps;

        v1_ix = make_int2( ix0.x, ix0.y  + deltai.y );
        v1_x0 = make_float2(xint,-yint);
        v1_x1 = make_float2( x1.x, x1.y  - deltai.y );
        v1_qvz = qvz * (1-eps);

        break;

    case(2): // only x crossing
    case(3): // x-y crossing
        
        // handle x cross
        nvp++;
        xint = 0.5f * deltai.x;
        eps  = ( xint - x0.x ) / delta.x;
        yint = x0.y + delta.y * eps;

        v0_x1 = make_float2(xint,yint);
        v0_qvz = qvz * eps;

        v1_ix = make_int2( ix0.x + deltai.x, ix0.y);
        v1_x0 = make_float2(-xint,yint);
        v1_x1 = make_float2( x1.x - deltai.x, x1.y );
        v1_qvz = qvz * (1-eps);

        // handle additional y-cross, if need be
        if ( deltai.y ) {
            float yint2 = 0.5f * deltai.y;
            nvp++;

            if ( yint >= -0.5f && yint < 0.5f ) {
                // y crosssing on 2nd vp
                eps   = (yint2 - yint) / (x1.y - yint );
                float xint2 = -xint + (x1.x - xint ) * eps;
                
                v2_ix = make_int2( v1_ix.x, v1_ix.y + deltai.y );
                v2_x0 = make_float2(xint2,-yint2);
                v2_x1 = make_float2( v1_x1.x, v1_x1.y - deltai.y );
                v2_qvz = v1_qvz * (1-eps);

                // Correct other particle
                v1_x1 = make_float2(xint2,yint2);
                v1_qvz *= eps;
            } else {
                // y crossing on 1st vp
                eps   = (yint2 - x0.y) / ( yint - x0.y );
                float xint2 = x0.x + ( xint - x0.x ) * eps;

                v2_ix = make_int2( v0_ix.x, v0_ix.y + deltai.y );
                v2_x0 = make_float2( xint2,-yint2);
                v2_x1 = make_float2( v0_x1.x, v0_x1.y - deltai.y );
                v2_qvz = v0_qvz * (1-eps);

                // Correct other particles
                v0_x1 = make_float2(xint2,yint2);
                v0_qvz *= eps;

                v1_ix.y += deltai.y;
                v1_x0.y -= deltai.y;
                v1_x1.y -= deltai.y;
            }
        }
        break;
    }

    // Deposit vp current
                   dep_current_seg<A>( v0_ix, v0_x0, v0_x1, qnx, v0_qvz, J, plane, ystride );
    if ( nvp > 1 ) dep_current_seg<A>( v1_ix, v1_x0, v1_x1, qnx, v1_qvz, J, plane, ystride );
    if ( nvp > 2 ) dep_current_seg<A>( v2_ix, v2_x0, v2_x1, qnx, v2_qvz, J, plane, ystride );
}

/**
 * @brief Deposit current for a particle trajectory, splitting it into
 *        segments that start and end in the same cell (time ordered split)
 *
 * @note The crossing times along each direction (as fractions of the
 *       displacement) are t_i = ( ±0.5 - x0_i ) / Δ_i. The trajectory is
 *       split at these times, in increasing order, and each segment is
 *       deposited as soon as it is found, so only 1 segment is kept at a
 *       time. Each segment gets the fraction of the out of plane current
 *       (qvz) given by its time interval. This gives the same segments as
 *       the case by case split (dep_current_cases()), with a single code
 *       path for all crossing combinations (port of em3d::dep::dep_current()).
 *
 * @note The coordinate along the crossing direction is set exactly to
 *       ±0.5 at the end of a segment and ∓0.5 at the start of the next one,
 *       and the other coordinate is copied from the end of the previous
 *       segment, so consecutive segments are exactly continuous; the last
 *       segment ends exactly at the final particle position, x1 - deltai.
 *       Crossings at the same time (through a cell corner) produce zero
 *       length segments, which deposit no current.
 *
 * @param ix0       Initial cell
 * @param x0        Initial position, x0 ∈ [-0.5, 0.5)
 * @param x1        Final position, x0 + Δ (not corrected for the cell
 *                  crossing), with |Δ| < 1
 * @param deltai    Cell crossing, -1, 0 or +1 along each direction, i.e.
 *                  (x1 >= 0.5) - (x1 < -0.5)
 * @param qnx       Normalization values for in plane current deposition,
 *                  q Δx_i / Δt
 * @param qvz       Out of plane current, q vz / 3 (see dep_current_seg())
 * @param J         Current density accumulator, pointer to cell (0,0)
 *                  (typically in shared memory), see dep_current_seg()
 * @param plane     Accumulator plane stride (words, see acc::)
 * @param ystride   J grid y stride
 *
 * @tparam A        Accumulator type (see acc::)
 */
template< class A >
__device__
inline void dep_current_ordered(
    int2 const ix0, float2 const x0, float2 const x1, int2 const deltai,
    float2 const qnx, float const qvz, typename A::word * __restrict__ J, int const plane, int const ystride )
{
    const float2 delta = make_float2( x1.x - x0.x, x1.y - x0.y );

    // Crossing times (fraction of the displacement), 2 means no crossing
    constexpr float none = 2.0f;
    float tx = ( deltai.x ) ? fminf( ( 0.5f * deltai.x - x0.x ) / delta.x, 1.0f ) : none;
    float ty = ( deltai.y ) ? fminf( ( 0.5f * deltai.y - x0.y ) / delta.y, 1.0f ) : none;

    int2   cell  = ix0;                         // Cell of current segment
    float2 xs    = x0;                          // Start of current segment
    float2 shift = make_float2( 0.0f, 0.0f );   // Accumulated cell shift
    float  ts    = 0;                           // Start time of current segment

    // At most 2 crossings, i.e. 3 segments
    //
    // Note: the loop must be fully unrolled for performance (in em3d the
    // compiler otherwise keeps the loop, with a single copy of the segment
    // deposit inside it)
    #pragma unroll
    for( int k = 0; k < 3; k++ ) {
        const float tn = fminf( tx, ty );

        // Crossing direction for this segment (-1 for the last segment)
        const int axis = ( tn == none ) ? -1 : ( ( tn == tx ) ? 0 : 1 );

        // Segment end (position and time)
        float2 xe;
        float  te;
        if ( axis < 0 ) {
            // Last segment, ends at the final particle position
            xe = make_float2( x1.x - shift.x, x1.y - shift.y );
            te = 1.0f;
        } else {
            // Segment ends at the next crossing
            xe = make_float2(
                fmaf( delta.x, tn, x0.x ) - shift.x,
                fmaf( delta.y, tn, x0.y ) - shift.y
            );
            if ( axis == 0 ) xe.x = 0.5f * deltai.x;
            if ( axis == 1 ) xe.y = 0.5f * deltai.y;
            te = tn;
        }

        dep_current_seg<A>( cell, xs, xe, qnx, qvz * ( te - ts ), J, plane, ystride );

        if ( axis < 0 ) break;

        // Next segment starts on the opposite face of the next cell
        xs = xe;
        ts = te;
        if ( axis == 0 ) { xs.x = - xe.x; cell.x += deltai.x; shift.x += deltai.x; tx = none; }
        if ( axis == 1 ) { xs.y = - xe.y; cell.y += deltai.y; shift.y += deltai.y; ty = none; }
    }
}

/**
 * @brief Deposit current for a particle trajectory using the trajectory
 *        splitter `S` (see species::splitter)
 *
 * @tparam S        Trajectory splitter
 * @param ix0       Initial cell
 * @param x0        Initial position
 * @param delta     Particle displacement (only used by the case by case split,
 *                  which must give the same results as before the split
 *                  was moved here)
 * @param x1        Final position, x0 + delta (not corrected for the cell crossing)
 * @param deltai    Cell crossing
 * @param qnx       Normalization values for in plane current deposition
 * @param qvz       Out of plane current, q vz / 3
 * @param J         Current density accumulator, pointer to cell (0,0)
 * @param plane     Accumulator plane stride (words, see acc::)
 * @param ystride   J grid y stride
 *
 * @tparam A        Accumulator type (see acc::)
 */
template< species::splitter S, class A >
__device__ inline void dep_current(
    int2 const ix0, float2 const x0, float2 const delta, float2 const x1, int2 const deltai,
    float2 const qnx, float const qvz, typename A::word * __restrict__ J, int const plane, int const ystride )
{
    if constexpr ( S == species::splitter::cases )   dep_current_cases<A>( ix0, x0, delta, x1, deltai, qnx, qvz, J, plane, ystride );
    if constexpr ( S == species::splitter::ordered ) dep_current_ordered<A>( ix0, x0, x1, deltai, qnx, qvz, J, plane, ystride );
}

/**
 * @brief Kernel for test_deposit(), 1 block per grid
 *
 * @note Each grid is accumulated in shared memory (grid_stride nodes, 3
 *       values per node, A::planes planes), and then added to the global
 *       grid. Particle charges are given relative to `qref` (accumulator
 *       units for a charge of `qref`), with |q| <= qref.
 */
template< species::splitter S, class A >
__global__
void test_deposit_kernel( int const ngrids, int const * __restrict__ off, int2 const * __restrict__ cell,
    float2 const * __restrict__ x0, float2 const * __restrict__ x1, float2 const * __restrict__ qnx,
    float const * __restrict__ qvz, float const qref, float3 * __restrict__ J, int const grid_stride, int const offset,
    int const ystride )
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
            float2 const xn = x1[p];
            int2 const deltai = make_int2(
                ( xn.x >= 0.5f ) - ( xn.x < -0.5f ),
                ( xn.y >= 0.5f ) - ( xn.y < -0.5f )
            );
            float2 const delta = make_float2( xn.x - x0[p].x, xn.y - x0[p].y );
            float2 const q = make_float2( qnx[p].x * scale, qnx[p].y * scale );
            dep_current<S, A>( cell[p], x0[p], delta, xn, deltai, q, qvz[p] * scale, Jg, plane, ystride );
        }
        gpu::block::sync();

        acc::store<A>( buf, 3 * grid_stride, plane, reinterpret_cast<float *>( & J[ g * grid_stride ] ), unit );
        gpu::block::sync();
    }
}

/**
 * @brief Helper function to dispatch the trajectory splitter as a compile
 *        time constant
 *
 * @note The lambda function should be declared as [&] ( auto sc ), and start
 *       with
 *           constexpr auto S = decltype(sc)::value;
 *       Templated kernels can then be called as kernel<S>(...)
 *
 * @tparam F    Generic lambda function type
 * @param s     Trajectory splitter
 * @param f     Lambda function that launches the kernel
 */
template < typename F >
inline void dispatch_splitter( species::splitter s, F && f ) {
    switch( s ) {
    case species::splitter::cases:   f( std::integral_constant< species::splitter, species::splitter::cases >{} ); break;
    case species::splitter::ordered: f( std::integral_constant< species::splitter, species::splitter::ordered >{} ); break;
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
 * @param split         Trajectory splitter
 * @param type          Accumulator type
 * @param ngrids        Number of grids
 * @param off           (device) Particle offsets per grid, ngrids + 1 values
 * @param cell          (device) Initial cell of each particle
 * @param x0            (device) Initial positions
 * @param x1            (device) Final positions (not corrected for the cell crossing)
 * @param qnx           (device) Normalization values, q Δx_i / Δt
 * @param qvz           (device) Out of plane current, q vz / 3
 * @param qref          Reference charge (> 0), all particles must have |q| <= qref
 * @param J             (device) Current density grids
 * @param grid_stride   Distance between consecutive grids
 * @param offset        Position of cell (0,0) inside each grid
 * @param ystride       Grid y stride
 */
void test_deposit( species::splitter const split, acc::type const type, int const ngrids, int const * const off,
    int2 const * const cell, float2 const * const x0, float2 const * const x1, float2 const * const qnx,
    float const * const qvz, float const qref, float3 * const J, int const grid_stride, int const offset,
    int const ystride )
{
    if ( ngrids <= 0 ) return;
    int const nblocks = ( ngrids < 65535 ) ? ngrids : 65535;
    dispatch_splitter( split, [&] ( auto sc ) {
        constexpr auto S = decltype(sc)::value;
        acc::dispatch( type, [&] ( auto ac ) {
            using A = typename decltype(ac)::type;
            size_t const shm_size = 3 * grid_stride * A::planes * sizeof( typename A::word );
            gpu::block::set_shmem_size( test_deposit_kernel<S, A>, shm_size );
            test_deposit_kernel<S, A> <<< nblocks, 64, shm_size >>> ( ngrids, off, cell, x0, x1, qnx, qvz, qref,
                J, grid_stride, offset, ystride );
        });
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
 * @brief Interpolate EM field values at particle position using linear 
 * (1st order) interpolation.
 * 
 * The EM fields are assumed to be organized according to the Yee scheme with
 * the charge defined at lower left corner of the cell
 * 
 * @param E         Pointer to position (0,0) of E field grid
 * @param B         Pointer to position (0,0) of B field grid
 * @param ystride   E and B grids y stride (must be signed)
 * @param ix        Particle cell index
 * @param x         Particle postion inside cell
 * @param e[out]    E field at particle position
 * @param b[out]    B field at particleposition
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

    const int hx = x.x < 0;
    const int hy = x.y < 0;

    const int ih = i - hx;
    const int jh = j - hy;

    const float s0xh = (1-hx) - x.x;
    const float s1xh = (  hx) + x.x;

    const float s0yh = (1-hy) - x.y;
    const float s1yh = (  hy) + x.y;


    // Interpolate E field

    e.x = ( E[ih +     j *ystride].x * s0xh + E[ih+1 +     j*ystride].x * s1xh ) * s0y +
          ( E[ih + (j +1)*ystride].x * s0xh + E[ih+1 + (j+1)*ystride].x * s1xh ) * s1y;

    e.y = ( E[i  +     jh*ystride].y * s0x  + E[i+1  +     jh*ystride].y * s1x ) * s0yh +
          ( E[i  + (jh+1)*ystride].y * s0x  + E[i+1  + (jh+1)*ystride].y * s1x ) * s1yh;

    e.z = ( E[i  +     j *ystride].z * s0x  + E[i+1  +     j*ystride].z * s1x ) * s0y +
          ( E[i  + (j +1)*ystride].z * s0x  + E[i+1  + (j+1)*ystride].z * s1x ) * s1y;

    // Interpolate B field
    b.x = ( B[i  +     jh*ystride].x * s0x + B[i+1  +     jh*ystride].x * s1x ) * s0yh +
          ( B[i  + (jh+1)*ystride].x * s0x + B[i+1  + (jh+1)*ystride].x * s1x ) * s1yh;

    b.y = ( B[ih +      j*ystride].y * s0xh + B[ih+1 +      j*ystride].y * s1xh ) * s0y +
          ( B[ih + (j +1)*ystride].y * s0xh + B[ih+1 +  (j+1)*ystride].y * s1xh ) * s1y;

    b.z = ( B[ih +     jh*ystride].z * s0xh + B[ih+1 +     jh*ystride].z * s1xh ) * s0yh +
          ( B[ih + (jh+1)*ystride].z * s0xh + B[ih+1 + (jh+1)*ystride].z * s1xh ) * s1yh;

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
 * @param part      particle data
 * @param dt_dx     Time step over cell size
 * @param shift         Additional cell shift for particles
 * @param d_nmove   Number of particles moved
 */
__global__
void move(
    part2d::particles_view const part,
    float2 const dt_dx, int2 const shift,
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
            ix0.x + deltai.x + shift.x,
            ix0.y + deltai.y + shift.y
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
 * @tparam S        Trajectory splitter (see species::splitter)
 * @tparam A        Shared memory accumulator type (see acc::)
 * @param J         Current density accumulator, pointer to cell (0,0), see
 *                  dep::dep_current_seg()
 * @param plane     Accumulator plane stride (words, see acc::)
 * @param ystride   J grid y stride (nodes)
 * @param dt_dx     Ratio between time step and cell size (x/y)
 * @param qnx       Normalization values, q Δx_i / Δt (in accumulator units)
 * @param qs        Particle charge (in accumulator units)
 * @param shift     Cell index shift applied after the move
 * @param pu        Particle momentum
 * @param ix        (in/out) Particle cell
 * @param x         (in/out) Particle position inside cell
 * @param ncross    (in/out) Number of cell crossings
 */
template< species::splitter S, class A >
__device__ inline void move_dep_part(
    typename A::word * __restrict__ J, int const plane, int const ystride,
    float2 const dt_dx, float2 const qnx, float const qs, int2 const shift,
    float3 const pu, int2 & ix, float2 & x, int & ncross )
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

    // Out of plane current, includes the 1/3 factor of the Jz weights
    float const qvz = qs * pu.z * rg * (1.0f / 3.0f);

    // Split trajectory and deposit current
    dep::dep_current<S, A>( ix0, x0, delta, x1, deltai, qnx, qvz, J, plane, ystride );
    ncross += ( deltai.x != 0 ) + ( deltai.y != 0 );

    // Correct position
    x1.x -= deltai.x;
    x1.y -= deltai.y;
    x = x1;

    // Modify cell
    ix = make_int2(
        ix0.x + deltai.x + shift.x,
        ix0.y + deltai.y + shift.y
    );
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
 *       type A (see acc:: and species::deposit). For accumulators that may
 *       overflow (A::sets), particles are processed in sets of at most
 *       `max_np` particles (see species::deposit_max_np), adding the shared
 *       memory values to the global grid after each set.
 * 
 * @note Current is deposited using the unshifted cell indices; the shift is
 *       only applied to the stored cell index (used by the moving window).
 *       Use shift = (0,0) for a regular move.
 * 
 * @param part              Particle data
 * @param current           Electric current density
 * @param dt_dx             Ratio between time step and cell size (x/y)
 * @param dx_dt             Ratio between cell size and time step (x/y)
 * @param q                 Particle charge
 * @param max_np            Maximum number of particles per set (A::sets only)
 * @param shift             Cell index shift applied after the move
 * @param d_nmove           (out) Number of particles pushed (for performance metrics)
 * @param d_nseg            (out) Number of trajectory segments deposited, ignored
 *                          if nullptr
 *
 * @tparam S                Trajectory splitter (see species::splitter)
 * @tparam MinBlocks        Minimum number of blocks per SM (`__launch_bounds__`),
 *                          0 for the compiler default
 * @tparam A                Shared memory accumulator type (see acc::)
 */
template< species::splitter S, int MinBlocks, class A >
__global__ __launch_bounds__(opt_move_block, MinBlocks)
void move_deposit(
    part2d::particles_view const part,
    grid::tiled2d_view<float3> current,
    float2 const dt_dx, float2 const dx_dt, float const q, int const max_np, int2 const shift,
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
    float2 const qnx = make_float2( qs * dx_dt.x, qs * dx_dt.y );
    const int set_np = A::sets ? max_np : end - begin;

    word * __restrict__ J = & _current_buffer[ 3 * current.inner_offset ];
    int const ystride = current.tile_ystride();

    const int part_offset    = part.tile_offset[ tile_id ];
    int2   * __restrict__ ix = &part.ix[ part_offset ];
    float2 * __restrict__ x  = &part.x[ part_offset ];
    float3 * __restrict__ u  = &part.u[ part_offset ];

    float * __restrict__ const dev_J = reinterpret_cast< float * > ( current.tile_buffer( tile_id ) );

    // Number of cell crossings (segments - 1)
    int ncross = 0;

    // Process particles in sets of at most set_np particles
    for( int set_begin = begin; set_begin < end; set_begin += set_np ) {
        const int set_end = ( set_begin + set_np < end ) ? set_begin + set_np : end;

        // Zero local buffer
        gpu::block::zero( _current_buffer, plane * A::planes );
        gpu::block::sync();

        for( int i = set_begin + gpu::block::thread_rank(); i < set_end; i += gpu::block::num_threads() ) {
            int2   pix = ix[i];
            float2 px  = x[i];

            move_dep_part<S, A>( J, plane, ystride, dt_dx, qnx, qs, shift, u[i], pix, px, ncross );

            // Store result
            x[i]  = px;
            ix[i] = pix;
        }

        gpu::block::sync();

        // Add current to global buffer using coalesced access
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
 * @brief Kernel for advancing particle momenta, moving particles, depositing
 *        current and (optionally) shifting particle cell indices (fused push
 *        / move / deposit)
 *
 * @note Launch with grid( local tiles, blocks_per_tile ) and `Block`
 *       threads, see move_deposit(). Requires 2 * E_grid.tile_vol *
 *       sizeof(float3) + 3 * current.tile_vol * A::planes * 4 bytes of
 *       dynamic shared memory. E, B and current must use the same tiling
 *       (guard cells).
 * @note The current is accumulated in shared memory using the accumulator
 *       type A, in sets of at most `max_np` particles (A::sets), see
 *       move_deposit(). The E and B tiles are copied to shared memory once.
 * @note Current is deposited using the unshifted cell indices; the shift is
 *       only applied to the stored cell index (used by the moving window).
 * @note If `track` is set, the particles leaving their tiles (after the
 *       shift) are tracked (see part2d::tile_exit), so that the following
 *       tile_sort() can skip bnd_check()
 *
 * @tparam type          Pusher type
 * @tparam S             Trajectory splitter (see species::splitter)
 * @tparam A             Shared memory accumulator type (see acc::)
 * @tparam Block         Block size (__launch_bounds__)
 * @tparam track         Track particles leaving their tiles
 * @param part           Particle data
 * @param E_grid         E field tiled grid view
 * @param B_grid         B field tiled grid view
 * @param alpha          Normalization parameter (0.5 dt / m_q)
 * @param current        Electric current density
 * @param dt_dx          Ratio between time step and cell size (x/y)
 * @param dx_dt          Ratio between cell size and time step (x/y)
 * @param q              Particle charge
 * @param max_np         Maximum number of particles per set (A::sets only)
 * @param shift          Cell index shift applied after the move
 * @param d_energy       (out) Total particle energy (added)
 * @param d_nmove        (out) Number of particles pushed (for performance metrics)
 * @param d_nseg         (out) Number of trajectory segments deposited, ignored
 *                       if nullptr
 * @param exit           (in/out) Tracking data for the particles leaving their
 *                       tiles (see part2d::tile_exit), ignored if `track` is
 *                       not set
 */
template< species::pusher type, species::splitter S, class A, int Block, bool track >
__global__ __launch_bounds__(Block, opt_fused_sm_blocks<A>)
void push_move_deposit(
    part2d::particles_view const part,
    grid::tiled2d_view<const float3> const E_grid, grid::tiled2d_view<const float3> const B_grid,
    float const alpha,
    grid::tiled2d_view<float3> current,
    float2 const dt_dx, float2 const dx_dt, float const q, int const max_np, int2 const shift,
    double * __restrict__ d_energy,
    unsigned long long * const __restrict__ d_nmove,
    unsigned long long * const __restrict__ d_nseg,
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

    /// @brief [shared] Local copy of current density (3 values per node),
    /// A::planes planes of `plane` words
    int const plane = 3 * current.tile_vol;
    word * __restrict__ const _current_buffer = reinterpret_cast<word *>( & _B_buffer[ B_grid.tile_vol ] );

    gpu::block::memcpy( _E_buffer, E_grid.tile_buffer(tile_id), E_grid.tile_vol );
    gpu::block::memcpy( _B_buffer, B_grid.tile_buffer(tile_id), B_grid.tile_vol );

    float3 const * const __restrict__ E = & _E_buffer[ E_grid.inner_offset ];
    float3 const * const __restrict__ B = & _B_buffer[ B_grid.inner_offset ];
    int const f_ystride = E_grid.tile_ystride();

    // Accumulator units: values are stored in units of `unit`, and particles
    // add qs * (displacement, weights)
    float unit, qs;
    A::units( q, unit, qs );
    float2 const qnx = make_float2( qs * dx_dt.x, qs * dx_dt.y );
    const int set_np = A::sets ? max_np : end - begin;

    word * __restrict__ J = & _current_buffer[ 3 * current.inner_offset ];
    int const ystride = current.tile_ystride();

    const int part_offset    = part.tile_offset[ tile_id ];
    int2   * __restrict__ ix = &part.ix[ part_offset ];
    float2 * __restrict__ x  = &part.x[ part_offset ];
    float3 * __restrict__ u  = &part.u[ part_offset ];

    float * __restrict__ const dev_J = reinterpret_cast< float * > ( current.tile_buffer( tile_id ) );

    double energy = 0;

    // Number of cell crossings (segments - 1)
    int ncross = 0;

    // Particles leaving the tile (if tracked)
    std::conditional_t< track, part2d::tile_exit, no_tile_exit > tracker( exit, tile_id );

    // Process particles in sets of at most set_np particles
    for( int set_begin = begin; set_begin < end; set_begin += set_np ) {
        const int set_end = ( set_begin + set_np < end ) ? set_begin + set_np : end;

        // Zero local buffer (the sync also makes the E / B copy visible)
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

            // Move particle and deposit current
            move_dep_part<S, A>( J, plane, ystride, dt_dx, qnx, qs, shift, pu, pix, px, ncross );

            // Store result
            u[i]  = pu;
            x[i]  = px;
            ix[i] = pix;

            // Check if particle left the tile (if tracked)
            tracker.check( i, pix );
        }

        gpu::block::sync();

        // Add current to global buffer using coalesced access
        acc::store<A>( _current_buffer, 3 * current.tile_vol, plane, dev_J, unit );

        // Make sure all threads are done with the shared memory buffer
        // before it is zeroed for the next set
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
    const int tid      = tile_idx.y * ntiles.x + tile_idx.x;
    const int np       = part.tile_np[ tid ];

    // If tile is empty, return
    if ( np <= 0 ) return;

    extern __shared__ float _charge_buffer[];

    // Zero shared memory and sync.
    for( unsigned i = gpu::block::thread_rank(); i < charge.tile_vol; i += gpu::block::num_threads() ) {
        _charge_buffer[i] = 0;
    }

    float * __restrict__ rho = & _charge_buffer[ charge.inner_offset ];

    gpu::block::sync();


    const int part_off = part.tile_offset[ tid ];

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


} // namespace kernel

/**
 * @brief Processes "physical" boundary conditions
 * 
 * @note open and periodic boundaries are processed elsewhere (tile_sort)
 */
void species::process_bc() {

    // x boundaries
    if ( local_bc.x.lower == species::bc::reflecting || local_bc.x.upper == species::bc::reflecting ) {
        dim3 block( 1024 );
        dim3 grid( 2, particles->get_local_ntiles().y );
        kernel::species_bcx <<< grid, block >>> ( particles -> view(), local_bc );
    }

    // y boundaries
    if ( local_bc.y.lower == species::bc::reflecting || local_bc.y.upper == species::bc::reflecting ) {
        dim3 block( 1024 );
        dim3 grid( particles->get_local_ntiles().x, 2 );
        kernel::species_bcy <<< grid, block >>> ( particles -> view(), local_bc );
    }
}

/**
 * @brief Calls f( std::integral_constant<int, MinBlocks> ) for a runtime
 *        number of blocks per SM (see species::move_min_blocks)
 *
 * @tparam F            Generic lambda function type
 * @param min_blocks    Minimum number of blocks per SM: 0 (compiler default),
 *                      4, 5 or 6
 * @param f             Lambda function that launches the kernel
 */
template < typename F >
inline void dispatch_min_blocks( int const min_blocks, F && f ) {
    switch( min_blocks ) {
    case 0: f( std::integral_constant< int, 0 >{} ); break;
    case 4: f( std::integral_constant< int, 4 >{} ); break;
    case 5: f( std::integral_constant< int, 5 >{} ); break;
    case 6: f( std::integral_constant< int, 6 >{} ); break;
    default:
        util::fatal( "species::move(), invalid move_min_blocks (" + std::to_string( min_blocks ) +
                     "), must be 0, 4, 5 or 6" );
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
void species::move( grid::tiled2d_vec3<float> & J, const int2 shift )
{
    if ( deposit_type == species::deposit::fixed64 &&
         ( deposit_max_np < 1 || deposit_max_np > acc::fixed64::max_np ) ) {
        util::fatal( "species::move(): deposit_max_np must be in the range [1, " +
            std::to_string( acc::fixed64::max_np ) + "]" );
    }

    const float2 dt_dx = make_float2(
        dt / dx.x,
        dt / dx.y
    );

    const float2 dx_dt = make_float2(
        dx.x / dt,
        dx.y / dt
    );

    auto ntiles = particles -> get_local_ntiles();
    int const nlt = ntiles.x * ntiles.y;

    // If number of tiles is small use multiple blocks per tile
    int tile_blocks = opt_move_min_blocks / nlt;
    if ( tile_blocks < 1 ) tile_blocks = 1;
    dim3 grid( nlt, tile_blocks );

    auto block = opt_move_block;

    unsigned long long * const nseg = ( count_seg ) ? d_nseg : nullptr;

    // Launch the move / deposit kernel for the trajectory splitter, the
    // minimum number of blocks per SM and the accumulator type
    dep::dispatch_splitter( split_type, [&] ( auto sc ) {
        constexpr auto S = decltype(sc)::value;
        dispatch_min_blocks( move_min_blocks, [&] ( auto mb ) {
            constexpr int MinBlocks = decltype(mb)::value;
            acc::dispatch( deposit_type, [&] ( auto ac ) {
                using A = typename decltype(ac)::type;
                size_t const shm_size = 3 * J.tile_vol * A::planes * sizeof( typename A::word );
                gpu::block::set_shmem_size( kernel::move_deposit<S, MinBlocks, A>, shm_size );
                kernel::move_deposit<S, MinBlocks, A> <<< grid, block, shm_size >>> (
                    particles -> view(), J.view(), dt_dx, dx_dt, q, deposit_max_np, shift, d_nmove, nseg
                );
                gpu::device::check_launch_if_enabled();
            });
        });
    });
}

/**
 * @brief Moves particles (no current/charge deposition)
 * 
 * This is usually used for test species: species that do not self-consistently
 * influence the simulation
 * 
 * @param current   current grid
 */
void species::move( int2 const shift )
{
    const float2 dt_dx = make_float2(
        dt / dx.x,
        dt / dx.y
    );

    dim3 grid( particles -> get_local_ntiles().x, particles -> get_local_ntiles().y );
    auto block = 1024;

    kernel::move <<< grid, block >>> ( 
        particles -> view(), dt_dx, shift, d_nmove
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
 * @brief Advance particle momenta, move particles, deposit current and
 *        (optionally) shift particle cell indices in a single (fused) kernel
 *
 * @note Current is accumulated on existing data, and deposited using the
 *       unshifted cell indices. The particle energy (time centered) is
 *       computed in the push.
 * @note If track_exit() is true the kernel also tracks the particles leaving
 *       their tiles, and the following tile_sort() must be called with
 *       `bnd_checked = true` (the return value)
 *
 * @param E         Electric field
 * @param B         Magnetic field
 * @param J         Electric current density
 * @param shift     (optional) Cell index shift applied after the move
 * @return          `true` if the particles leaving their tiles were tracked
 */
bool species::push_move( grid::tiled2d_vec3<float> const & E, grid::tiled2d_vec3<float> const & B,
    grid::tiled2d_vec3<float> & J, int2 const shift )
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

    if ( deposit_type == species::deposit::fixed64 &&
         ( deposit_max_np < 1 || deposit_max_np > acc::fixed64::max_np ) ) {
        util::fatal( "species::push_move(): deposit_max_np must be in the range [1, " +
            std::to_string( acc::fixed64::max_np ) + "]" );
    }

    const float alpha = 0.5 * dt / m_q;
    const float2 dt_dx = make_float2( dt / dx.x, dt / dx.y );
    const float2 dx_dt = make_float2( dx.x / dt, dx.y / dt );

    // Zero particle energy
    gpu::device::zero( d_energy, 1 );

    auto ntiles = particles -> get_local_ntiles();
    int const nlt = ntiles.x * ntiles.y;

    // If number of tiles is small use multiple blocks per tile
    int tile_blocks = opt_fused_min_blocks / nlt;
    if ( tile_blocks < 1 ) tile_blocks = 1;
    dim3 grid( nlt, tile_blocks );

    unsigned long long * const nseg = ( count_seg ) ? d_nseg : nullptr;

    // Track particles leaving their tiles (resets the sort data)
    bool const track = track_exit();
    auto const exit = particles -> tile_exit( *sort );

    // Launch the fused kernel for the pusher, splitter, accumulator and
    // block size, with or without tracking
    dispatch_pusher( push_type, [&] ( auto pc ) {
        constexpr auto type = decltype(pc)::value;
        dep::dispatch_splitter( split_type, [&] ( auto sc ) {
            constexpr auto S = decltype(sc)::value;
            acc::dispatch( deposit_type, [&] ( auto ac ) {
                using A = typename decltype(ac)::type;
                int const block = ( push_block > 0 ) ? push_block : opt_push_block( deposit_type );
                dispatch_push_block( block, [&] ( auto bc ) {
                    constexpr int Block = decltype(bc)::value;
                    size_t const shm_size = 2 * E.tile_vol * sizeof(float3) +
                        3 * J.tile_vol * A::planes * sizeof( typename A::word );
                    auto launch = [&] ( auto tc ) {
                        constexpr bool T = decltype(tc)::value;
                        gpu::block::set_shmem_size( kernel::push_move_deposit<type, S, A, Block, T>, shm_size );
                        kernel::push_move_deposit<type, S, A, Block, T> <<< grid, Block, shm_size >>> (
                            particles -> view(), E.cview(), B.cview(), alpha, J.view(),
                            dt_dx, dx_dt, q, deposit_max_np, shift, d_energy, d_nmove, nseg, exit
                        );
                        gpu::device::check_launch_if_enabled();
                    };
                    if ( track ) launch( std::true_type{} );
                    else         launch( std::false_type{} );
                });
            });
        });
    });

    return track;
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
            // x positions include the moving window motion (lab frame, as
            // the grid diagnostics)
            scale = make_float2( dx.x, static_cast<float>( mov_window.motion() ) );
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
        
        // Normalize range to cell sizes, if required. x ranges are relative
        // to the moving window, i.e. in [0, box.x]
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

            // Normalize range to cell sizes, if required. x ranges are relative
            // to the moving window, i.e. in [0, box.x]
            if constexpr ( quant0 == phasespace::quantity::x ) { range0.x /= dx.x; range0.y /= dx.x; }
            if constexpr ( quant0 == phasespace::quantity::y ) { range0.x /= dx.y; range0.y /= dx.y; }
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

    // Add contributions from all parallel nodes to root node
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

    // Add contributions from all parallel nodes to root node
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

} // namespace em2d
