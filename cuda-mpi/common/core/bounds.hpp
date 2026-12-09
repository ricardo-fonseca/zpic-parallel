#pragma once

#include <ostream>

#include "dims.hpp"

/**
 * @brief Boundary information (lower upper)
 * 
 * @tparam T 
 */
template<typename T>
class bounds {
public:
    T lower;
    T upper;

    bounds() : lower(T{}), upper(T{}) {}
    bounds(T val) : lower(val), upper(val) {}
    bounds(T lower, T upper) : lower(lower), upper(upper) {}

    /// @brief Value on edge `pos` (runtime selection)
    T & operator[]( edge::pos const pos ) { return ( pos == edge::lower ) ? lower : upper; }
    /// @brief Value on edge `pos` (runtime selection)
    T const & operator[]( edge::pos const pos ) const { return ( pos == edge::lower ) ? lower : upper; }

    friend bool operator==(const bounds&, const bounds&) = default;

    friend std::ostream& operator<<(std::ostream& os, const bounds& obj) {
        return os << '(' << obj.lower << ", " << obj.upper << ')';
    }
};


/**
 * @brief 2D boundary information x (lower|upper) and y (lower|upper)
 * 
 * @tparam T 
 */
template<typename T>
class bounds_2d {
public:
    bounds<T> x;
    bounds<T> y;

    bounds_2d() = default;
    bounds_2d(T val) : x( val ), y( val ) {}
    bounds_2d(bounds<T> x, bounds<T> y) : x(x), y(y) {}

    /// @brief Bounds along direction `dir` (runtime selection)
    bounds<T> & operator[]( coord::cart2d const dir ) { return ( dir == coord::cart2d::x ) ? x : y; }
    /// @brief Bounds along direction `dir` (runtime selection)
    bounds<T> const & operator[]( coord::cart2d const dir ) const { return ( dir == coord::cart2d::x ) ? x : y; }

    friend bool operator==(const bounds_2d&, const bounds_2d&) = default;

    friend std::ostream& operator<<(std::ostream& os, const bounds_2d& obj) {
        return os
           << "{ x:" << obj.x
           << ", y:" << obj.y
           << " }";
    }
};


/**
 * @brief 3D boundary information x (lower|upper), y (lower|upper) and
 *        z (lower|upper)
 * 
 * @tparam T 
 */
template<typename T>
class bounds_3d {
public:
    bounds<T> x;
    bounds<T> y;
    bounds<T> z;

    bounds_3d() = default;
    bounds_3d(T val) : x( val ), y( val ), z( val ) {}
    bounds_3d(bounds<T> x, bounds<T> y, bounds<T> z) : x(x), y(y), z(z) {}

    /// @brief Bounds along direction `dir` (runtime selection)
    bounds<T> & operator[]( coord::cart3d const dir ) {
        return ( dir == coord::cart3d::x ) ? x : ( ( dir == coord::cart3d::y ) ? y : z );
    }
    /// @brief Bounds along direction `dir` (runtime selection)
    bounds<T> const & operator[]( coord::cart3d const dir ) const {
        return ( dir == coord::cart3d::x ) ? x : ( ( dir == coord::cart3d::y ) ? y : z );
    }

    friend bool operator==(const bounds_3d&, const bounds_3d&) = default;

    friend std::ostream& operator<<(std::ostream& os, const bounds_3d& obj) {
        return os
           << "{ x:" << obj.x
           << ", y:" << obj.y
           << ", z:" << obj.z
           << " }";
    }
};

#ifdef __CUDACC__
#define __BOUNDS_HD __host__ __device__
#else
#define __BOUNDS_HD
#endif

/**
 * @brief Bounds along a direction (compile time selection), same interface
 *        as comp<axis>() for the vector types (vec_types.cuh)
 *
 * @tparam axis     Direction (0 - x, 1 - y)
 */
template< int axis, typename T > __BOUNDS_HD inline constexpr
bounds<T> & comp( bounds_2d<T> & b ) {
    static_assert( axis >= 0 && axis < 2, "invalid axis" );
    if constexpr ( axis == 0 ) return b.x;
    if constexpr ( axis == 1 ) return b.y;
}

template< int axis, typename T > __BOUNDS_HD inline constexpr
const bounds<T> & comp( const bounds_2d<T> & b ) {
    static_assert( axis >= 0 && axis < 2, "invalid axis" );
    if constexpr ( axis == 0 ) return b.x;
    if constexpr ( axis == 1 ) return b.y;
}

/**
 * @brief Bounds along a direction (compile time selection), same interface
 *        as comp<axis>() for the vector types (vec_types.cuh)
 *
 * @tparam axis     Direction (0 - x, 1 - y, 2 - z)
 */
template< int axis, typename T > __BOUNDS_HD inline constexpr
bounds<T> & comp( bounds_3d<T> & b ) {
    static_assert( axis >= 0 && axis < 3, "invalid axis" );
    if constexpr ( axis == 0 ) return b.x;
    if constexpr ( axis == 1 ) return b.y;
    if constexpr ( axis == 2 ) return b.z;
}

template< int axis, typename T > __BOUNDS_HD inline constexpr
const bounds<T> & comp( const bounds_3d<T> & b ) {
    static_assert( axis >= 0 && axis < 3, "invalid axis" );
    if constexpr ( axis == 0 ) return b.x;
    if constexpr ( axis == 1 ) return b.y;
    if constexpr ( axis == 2 ) return b.z;
}

#undef __BOUNDS_HD
