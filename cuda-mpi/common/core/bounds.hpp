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
