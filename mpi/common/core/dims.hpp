#pragma once

#include <string>

/**
 * @brief Cartesian coordinates (directions)
 *
 * @note 2D and 3D directions are distinct types, so that a 3D direction
 *       cannot be passed to 2D code (and vice versa). Values are written
 *       in full, e.g. `coord::cart2d::x`, `coord::cart3d::z`.
 */
namespace coord {
    /// @brief 2D cartesian directions (x,y)
    enum class cart2d : int { x = 0, y };

    inline constexpr cart2d cart2d_all[] = { cart2d::x, cart2d::y };

    inline std::string name( const cart2d c ) {
        switch (c) {
            case cart2d::x : return "x";
            case cart2d::y : return "y";
        }
        return "-";
    }

    /// @brief 3D cartesian directions (x,y,z)
    enum class cart3d : int { x = 0, y, z };

    inline constexpr cart3d cart3d_all[] = { cart3d::x, cart3d::y, cart3d::z };

    inline std::string name( const cart3d c ) {
        switch (c) {
            case cart3d::x : return "x";
            case cart3d::y : return "y";
            case cart3d::z : return "z";
        }
        return "-";
    }
}

namespace edge {
    enum class pos : int { lower = 0, upper };

    inline constexpr pos lower = pos::lower;
    inline constexpr pos upper = pos::upper;

    inline constexpr pos all[] = { pos::lower, pos::upper };

    inline std::string name( const edge::pos p ) {
        switch (p) {
            case edge::pos::lower : return "lower";
            case edge::pos::upper : return "upper";
        }
        return "-";
    }

}

/**
 * @brief Field components (x,y,z)
 *
 */
namespace fcomp {
    enum class cart : int { x = 0, y, z };

    inline constexpr cart x = cart::x;
    inline constexpr cart y = cart::y;
    inline constexpr cart z = cart::z;

    inline constexpr cart all[] = { cart::x, cart::y, cart:: z };

    inline std::string name( const fcomp::cart fc ) {
        switch (fc) {
            case fcomp::cart::x : return "x";
            case fcomp::cart::y : return "y";
            case fcomp::cart::z : return "z";
        }
        return "-";
    }
}
