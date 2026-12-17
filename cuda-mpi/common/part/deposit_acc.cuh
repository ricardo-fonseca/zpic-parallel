#pragma once

/**
 * @file deposit_acc.cuh
 * @brief Shared memory accumulators for current / charge deposition kernels
 *
 * @details Deposition kernels accumulate the current / charge of the tile
 *          particles in shared memory, and then add the result to the global
 *          (tiled) grids. The accumulator type sets how the values are stored
 *          and added in shared memory. Each accumulator type defines:
 *          - `word`: shared memory word type (4 bytes)
 *          - `planes`: number of words per value. Values with 2 words are
 *            stored in 2 planes, `plane` words apart, so each plane has the
 *            same (bank) layout as a single word accumulator
 *          - `sets`: if true, particles must be processed in sets of at most
 *            `max_np` particles to avoid overflow
 *          - `units( q, unit, qs )`: the physical value of one accumulator
 *            unit (`unit`), and the particle charge in accumulator units
 *            (`qs`)
 *          - `add( addr, plane, val )`: adds `val` (in accumulator units) to
 *            the value at `addr` (first plane)
 *          - `get( buf, i, plane, unit )`: physical value of value `i` of
 *            buffer `buf`
 *
 *          The accumulator type is chosen at run time (acc::type), and
 *          converted to a compile time type with acc::dispatch().
 *
 * @note For particles with different charges (e.g. q3d) `units()` is called
 *       with the maximum particle charge q_max (> 0), and each particle adds
 *       ( q / q_max ) qs * (displacement, weights)
 */

#include "core/gpu.cuh"

namespace acc {

/**
 * @brief Accumulator types
 *
 * - fixed64: 64 bit fixed point accumulator (acc::fixed64_t, acc::fixed64 by
 *   default, see dispatch())
 * - fp32: float accumulator (acc::fp32)
 */
enum class type { fixed64 = 0, fp32 };

/**
 * @brief Float accumulator (acc::type::fp32)
 *
 * @note Float atomic additions are compare-and-swap loops on sm_80
 *       (ATOMS.CAST.SPIN)
 */
struct fp32 {
    using word = float;
    static constexpr int planes = 1;
    static constexpr bool sets = false;

    __device__ static void units( float const q, float & unit, float & qs ) {
        unit = 1; qs = q;
    }
    __device__ static void add( word * const addr, int const, float const val ) {
        gpu::block::atomic_fetch_add( addr, val );
    }
    __device__ static float get( word const * const buf, int const i, int const, float const ) {
        return buf[i];
    }
};

/**
 * @brief 64 bit fixed point accumulator, units of |q| 2^-bits, using two
 *        32 bit native atomics (acc::type::fixed64)
 *
 * @tparam bits_    Number of fractional bits, in [33, 62]
 *
 * @details Contributions are stored as llrint( value * 2^bits / |q| ). The
 *          low order word (unsigned) is added first; the carry is found from
 *          the value returned by the atomic operation, and added (with the
 *          high order part of the value) to the high order word (signed),
 *          only if the result is not 0. Since each wrap of the low order word
 *          is seen by exactly one thread, the final 64 bit value is exact
 *          (intermediate values may be inconsistent), and does not depend on
 *          the order of the atomic operations. Contributions
 *          >= 2^-(bits - 24) |q| (~ 1.5e-8 |q|) are summed exactly (the
 *          scaled float value is an integer), smaller ones are rounded to
 *          |q| 2^-bits.
 *
 * @note The deposition kernels must ensure that a single particle
 *       contributes at most |q| to any value, i.e. at most 2^bits units, so
 *       that adding at most max_np particles cannot overflow.
 */
template< int bits_ >
struct fixed64_t {
    using word = unsigned int;
    static constexpr int planes = 2;
    static constexpr bool sets = true;

    /// @brief Number of fractional bits
    static constexpr int bits = bits_;
    static_assert( bits >= 33 && bits <= 62, "acc::fixed64_t: bits must be in [33, 62]" );

    /**
     * @brief Maximum number of particles accumulated before adding the
     *        values to the global grids
     *
     * @note 2^(63 - bits) - 1 (no overflow), rounded down to a multiple of
     *       the warp size, e.g. 8160 for 50 bits
     */
    static constexpr int max_np = ( ( ( 1 << ( 63 - bits ) ) - 1 ) / 32 ) * 32;

    __device__ static void units( float const q, float & unit, float & qs ) {
        unit = ldexpf( fabsf( q ), -bits );
        qs   = copysignf( ldexpf( 1.0f, bits ), q );
    }
    __device__ static void add( word * const addr, int const plane, float const val ) {
        long long const v = __float2ll_rn( val );
        unsigned int const lo = static_cast<unsigned int>( v );
        int const hi = static_cast<int>( v >> 32 );
        unsigned int const old = gpu::block::atomic_fetch_add( addr, lo );
        int const h = hi + ( ( old + lo ) < old );
        if ( h != 0 ) gpu::block::atomic_fetch_add( reinterpret_cast<int *>( & addr[ plane ] ), h );
    }
    __device__ static float get( word const * const buf, int const i, int const plane, float const unit ) {
        long long const v = static_cast<long long>(
            ( static_cast<unsigned long long>( buf[ i + plane ] ) << 32 ) | buf[i] );
        return static_cast<float>( static_cast<double>( v ) * unit );
    }
};

/**
 * @brief Default 64 bit fixed point accumulator (50 fractional bits)
 */
using fixed64 = fixed64_t<50>;

/**
 * @brief Adds `n` accumulator values (shared memory) to a global float
 *        buffer
 *
 * @note Uses device atomics if several blocks process the same tile
 *       (gridDim.y > 1). Must be called by all threads in the block.
 *
 * @tparam A        Accumulator type
 * @param buf       Accumulator values (first plane)
 * @param n         Number of values
 * @param plane     Accumulator plane stride (words)
 * @param dev       Global buffer
 * @param unit      Physical value of one accumulator unit
 */
template< class A >
__device__ inline void store( typename A::word const * const __restrict__ buf,
    int const n, int const plane, float * const __restrict__ dev, float const unit )
{
    if ( gridDim.y > 1 ) {
        // When using multiple blocks per tile we must add the values using atomic ops
        for( int i = gpu::block::thread_rank(); i < n; i += gpu::block::num_threads() )
            gpu::device::atomic_fetch_add( & dev[ i ], A::get( buf, i, plane, unit ) );
    } else {
        // only 1 block deposits to each buffer, no need for atomic ops
        for( int i = gpu::block::thread_rank(); i < n; i += gpu::block::num_threads() )
            dev[ i ] += A::get( buf, i, plane, unit );
    }
}

/**
 * @brief Type tag, used to pass a type to a generic lambda (see dispatch())
 */
template< class T > struct type_tag { using type = T; };

/**
 * @brief Dispatches the accumulator type as a compile time type
 *
 * @note The lambda function should be declared as [&] ( auto ac ), and start
 *       with
 *           using A = typename decltype(ac)::type;
 *       Templated kernels can then be called as kernel<A>(...)
 *
 * @tparam Bits Number of fractional bits of the fixed point accumulator
 *              (type::fixed64), defaults to acc::fixed64::bits
 * @tparam F    Generic lambda function type
 * @param t     Accumulator type
 * @param f     Lambda function that launches the kernel
 */
template < int Bits = fixed64::bits, typename F >
inline void dispatch( type const t, F && f ) {
    switch( t ) {
    case type::fixed64: f( type_tag< fixed64_t< Bits > >{} ); break;
    case type::fp32:    f( type_tag< fp32 >{} ); break;
    }
}

} // namespace acc
