#pragma once

#include "core/gpu.cuh"
#include "core/vec_types.cuh"

namespace em3d {

/**
 * @brief Charge conserving current deposition (3D, linear interpolation)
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
namespace dep {

/**
 * @brief Deposit current for 1 trajectory segment inside a cell
 *
 * @note For a straight segment from x0 to x1 (Δ = x1 - x0, midpoint
 *       m = (x0+x1)/2), the time averaged transverse weights are
 *
 *          < S_y S_z > = W_y(m) W_z(m) + s_y s_z Δy Δz / 12
 *
 *       with W_0 = 0.5 - m, W_1 = 0.5 + m, s_0 = -1, s_1 = +1, and
 *       similarly for Jy and Jz. This uses 12 atomic operations.
 *
 * @param ix        Cell index
 * @param x0        Initial position (inside cell)
 * @param x1        Final position (inside cell)
 * @param qnx       Normalization values, q Δx_i / Δt
 * @param J         Current density grid, pointer to cell (0,0,0)
 *                  (typically in shared memory)
 * @param ystride   J grid y stride
 * @param zstride   J grid z stride
 */
__device__ inline void dep_current_seg(
    int3 const ix, float3 const x0, float3 const x1, float3 const qnx,
    float3 * __restrict__ J, int const ystride, int const zstride )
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

    float * __restrict__ const Js = reinterpret_cast< float * >( & J[ ix.x + ix.y * ystride + ix.z * zstride ] );
    const int sy = 3 * ystride;
    const int sz = 3 * zstride;

    // Ordered for linear access:   z    y    x  fc

    gpu::block::atomic_fetch_add( & Js[  0 +  0 + 0 + 0 ], jx * ( wy0 * wz0 + cyz ) );
    gpu::block::atomic_fetch_add( & Js[  0 +  0 + 0 + 1 ], jy * ( wx0 * wz0 + cxz ) );
    gpu::block::atomic_fetch_add( & Js[  0 +  0 + 0 + 2 ], jz * ( wx0 * wy0 + cxy ) );

    gpu::block::atomic_fetch_add( & Js[  0 +  0 + 3 + 1 ], jy * ( wx1 * wz0 - cxz ) );
    gpu::block::atomic_fetch_add( & Js[  0 +  0 + 3 + 2 ], jz * ( wx1 * wy0 - cxy ) );

    gpu::block::atomic_fetch_add( & Js[  0 + sy + 0 + 0 ], jx * ( wy1 * wz0 - cyz ) );
    gpu::block::atomic_fetch_add( & Js[  0 + sy + 0 + 2 ], jz * ( wx0 * wy1 - cxy ) );

    gpu::block::atomic_fetch_add( & Js[  0 + sy + 3 + 2 ], jz * ( wx1 * wy1 + cxy ) );

    gpu::block::atomic_fetch_add( & Js[ sz +  0 + 0 + 0 ], jx * ( wy0 * wz1 - cyz ) );
    gpu::block::atomic_fetch_add( & Js[ sz +  0 + 0 + 1 ], jy * ( wx0 * wz1 - cxz ) );

    gpu::block::atomic_fetch_add( & Js[ sz +  0 + 3 + 1 ], jy * ( wx1 * wz1 + cxz ) );

    gpu::block::atomic_fetch_add( & Js[ sz + sy + 0 + 0 ], jx * ( wy1 * wz1 + cyz ) );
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
 * @param qnx       Normalization values, q Δx_i / Δt
 * @param J         Current density grid, pointer to cell (0,0,0)
 * @param ystride   J grid y stride
 * @param zstride   J grid z stride
 */
__device__ inline void dep_current(
    int3 const ix0, float3 const x0, float3 const x1, int3 const deltai,
    float3 const qnx, float3 * __restrict__ J, int const ystride, int const zstride )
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

        dep_current_seg( cell, xs, xe, qnx, J, ystride, zstride );

        if ( axis < 0 ) break;

        // Next segment starts on the opposite face of the next cell
        xs = xe;
        if ( axis == 0 ) { xs.x = - xe.x; cell.x += deltai.x; shift.x += deltai.x; tx = none; }
        if ( axis == 1 ) { xs.y = - xe.y; cell.y += deltai.y; shift.y += deltai.y; ty = none; }
        if ( axis == 2 ) { xs.z = - xe.z; cell.z += deltai.z; shift.z += deltai.z; tz = none; }
    }
}

} // namespace dep

} // namespace em3d
