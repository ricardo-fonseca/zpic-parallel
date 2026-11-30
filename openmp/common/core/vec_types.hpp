#pragma once

#include <iostream>
#include <sstream>

/**
 * @brief Define basic vec2 types compatible with CUDA types and a set of
 *        utility functions
 * 
 * @note
 * 
 * It implements the following functions:
 * 
 * + make_vec2() - where vec2 is the vector type name
 * + operator+=
 * + operator-=
 * + operator*=
 * + operator+
 * + operator-
 * + operator* ( v2, v2 ) - multiplies each component
 * + operator* ( v2, scalar )
 * + operator* ( scalar, v2 )
 * + operator==
 * + operator!=
 * + operator<<
 * + dot ( v2, v2 ) - dot product
 * + vec2<T> - template for returning vector type from scalar type
 * 
 * @param V     Name of vector type
 * @param S     Corresponding scalar type
 * @param A     Alignment value
 */


template < class T > struct vec2_class{ 
    static_assert( sizeof(T) == 0,"Unsupported datatype");
    using type = void;
};

template < class T >
using vec2 = typename vec2_class<T>::type;

#define __GEN_VEC2( V, S, A ) \
struct alignas(A) V { S x, y; }; \
\
inline \
V make_##V ( S x, S y ) { V vec2{x,y}; return vec2; } \
\
inline \
V& operator+= ( V& lhs, const V& rhs ) { lhs.x += rhs.x; lhs.y += rhs.y; return lhs; } \
\
inline \
V& operator-= ( V& lhs, const V& rhs ) { lhs.x -= rhs.x; lhs.y -= rhs.y; return lhs; } \
\
inline \
V& operator*= ( V& lhs, const V& rhs ) { lhs.x *= rhs.x; lhs.y *= rhs.y; return lhs; } \
\
inline \
V& operator/= ( V& lhs, const V& rhs ) { lhs.x /= rhs.x; lhs.y /= rhs.y; return lhs; } \
\
inline \
V operator+ ( V lhs, const V& rhs ) { lhs += rhs; return lhs; } \
\
inline \
V operator- ( V lhs, const V& rhs ) { lhs -= rhs; return lhs; } \
\
inline \
V operator* ( V lhs, const V& rhs ) { lhs *= rhs; return lhs;  }\
\
inline \
V operator/ ( V lhs, const V& rhs ) { lhs /= rhs; return lhs;  }\
\
inline std::ostream& operator<<(std::ostream& os, const V& obj) { \
    return os << "(" << obj.x << ", " << obj.y << ")"; } \
\
inline std::string to_string( const V& obj ) { \
    std::ostringstream oss; oss << obj; return oss.str(); \
} \
inline \
bool operator==( const V &lhs, const V &rhs ) { \
    return lhs.x == rhs.x && lhs.y == rhs.y; } \
\
inline \
bool operator!=( const V &lhs, const V &rhs ) { \
    return lhs.x != rhs.x || lhs.y != rhs.y; } \
\
inline \
auto dot( const V lhs, const V rhs  ) { return lhs.x*rhs.x + lhs.y*rhs.y; } \
\
inline \
V operator*( V v2, const S& s ) { v2.x *= s; v2.y *= s; return v2; } \
\
inline \
V operator*( const S& s, V v2 ) { v2.x *= s; v2.y *= s; return v2; } \
\
template <> struct vec2_class<S> { using type = V; };

__GEN_VEC2( int2, int, 8 )
__GEN_VEC2( uint2, unsigned int, 8 )
__GEN_VEC2( float2, float, 8 )
__GEN_VEC2( double2, double, 16 )

#undef __GEN_VEC2


/**
 * @brief Define basic vec3 types compatible with CUDA types and a set of
 *        utility functions
 * 
 * @warning The vec3 types are not enforcing memory alignment
 * 
 * @note
 * 
 * It implements the following functions:
 * 
 * + operator+=
 * + operator-=
 * + operator*=
 * + operator+
 * + operator-
 * + operator* ( v3, v3 ) - multiplies each component
 * + operator* ( v3, scalar )
 * + operator* ( scalar, v3 )
 * + operator==
 * + operator!=
 * + operator<<
 * + dot ( v3, v3 ) - dot product 
 * + cross ( v3, v3 ) - dot product 
 * + vec2<T> - template for returning vector type from scalar type
 */


template < class T > struct vec3_class{ 
    static_assert( sizeof(T) == 0, "Unsupported datatype");
    using type = void;
};

template < class T >
using vec3 = typename vec3_class<T>::type;

#define __GEN_VEC3( V, S ) \
struct V { S x, y, z; }; \
\
inline \
V make_##V ( S x, S y, S z ) { V vec3{x,y,z}; return vec3; } \
\
inline \
V& operator+= ( V& lhs, const V& rhs ) { lhs.x += rhs.x; lhs.y += rhs.y; lhs.z += rhs.z; return lhs; }\
\
inline \
V& operator-= ( V& lhs, const V& rhs ) { lhs.x -= rhs.x; lhs.y -= rhs.y; lhs.z -= rhs.z; return lhs; }\
\
inline \
V& operator*= ( V& lhs, const V& rhs ) { lhs.x *= rhs.x; lhs.y *= rhs.y; lhs.z *= rhs.z; return lhs; }\
\
inline \
V& operator/= ( V& lhs, const V& rhs ) { lhs.x /= rhs.x; lhs.y /= rhs.y; lhs.z /= rhs.z; return lhs; }\
\
inline \
V operator+ ( V lhs, const V& rhs ) { lhs += rhs; return lhs; }\
\
inline \
V operator- ( V lhs, const V& rhs ) { lhs -= rhs; return lhs; }\
\
inline \
V operator* ( V lhs, const V& rhs ) { lhs *= rhs; return lhs; }\
\
inline \
V operator/ ( V lhs, const V& rhs ) { lhs /= rhs; return lhs; }\
\
inline std::ostream& operator<<(std::ostream& os, const V& obj) { \
    return os << "(" << obj.x << ", " << obj.y << ", " << obj.z << ")"; } \
\
inline std::string to_string( const V& obj ) { \
    std::ostringstream oss; oss << obj; return oss.str(); \
} \
inline \
bool operator==( const V &lhs, const V &rhs ) { \
    return lhs.x == rhs.x && lhs.y == rhs.y && lhs.z == rhs.z; } \
\
inline \
bool operator!=( const V &lhs, const V &rhs ) { \
    return lhs.x != rhs.x || lhs.y != rhs.y || lhs.z != rhs.z; } \
\
inline \
auto dot( const V lhs, const V rhs  ) { return lhs.x*rhs.x + lhs.y*rhs.y + lhs.z*rhs.z; } \
\
inline \
auto cross( const V u, const V v  ) { return V{ u.y*v.z - u.z*v.y, u.z*v.x - u.x*v.z, u.x*v.y - u.y*v.x }; } \
\
inline \
V operator*( V v3, const S& s ) { v3.x *= s; v3.y *= s; v3.z *= s; return v3; } \
\
inline \
V operator*( const S& s, V v3 ) { v3.x *= s; v3.y *= s; v3.z *= s; return v3; } \
\
template <> struct vec3_class<S> { using type = V; };
__GEN_VEC3( int3, int )
__GEN_VEC3( uint3, unsigned int )
__GEN_VEC3( float3, float )
__GEN_VEC3( double3, double )

#undef __GEN_VEC3


/**
 * @brief Define basic vec4 types compatible with CUDA types and a set of
 *        utility functions
 * 
 * @note The vec4 types use 16 byte alignment, same as the CUDA types
 *       (double4 is 32 bytes with 16 byte alignment, i.e., the same layout
 *       as CUDA double4 / double4_16a)
 * 
 * @note
 * 
 * It implements the following functions:
 * 
 * + make_vec4() - where vec4 is the vector type name
 * + operator+=
 * + operator-=
 * + operator*=
 * + operator/=
 * + operator+
 * + operator-
 * + operator* ( v4, v4 ) - multiplies each component
 * + operator/ ( v4, v4 ) - divides each component
 * + operator* ( v4, scalar )
 * + operator* ( scalar, v4 )
 * + operator==
 * + operator!=
 * + operator<<
 * + to_string()
 * + dot ( v4, v4 ) - dot product 
 * + vec4<T> - template for returning vector type from scalar type
 * 
 * @param V     Name of vector type
 * @param S     Corresponding scalar type
 * @param A     Alignment value
 */


template < class T > struct vec4_class{ 
    static_assert( sizeof(T) == 0, "Unsupported datatype");
    using type = void;
};

template < class T >
using vec4 = typename vec4_class<T>::type;

#define __GEN_VEC4( V, S, A ) \
struct alignas(A) V { S x, y, z, w; }; \
\
inline \
V make_##V ( S x, S y, S z, S w ) { V vec4{x,y,z,w}; return vec4; } \
\
inline \
V& operator+= ( V& lhs, const V& rhs ) { lhs.x += rhs.x; lhs.y += rhs.y; lhs.z += rhs.z; lhs.w += rhs.w; return lhs; }\
\
inline \
V& operator-= ( V& lhs, const V& rhs ) { lhs.x -= rhs.x; lhs.y -= rhs.y; lhs.z -= rhs.z; lhs.w -= rhs.w; return lhs; }\
\
inline \
V& operator*= ( V& lhs, const V& rhs ) { lhs.x *= rhs.x; lhs.y *= rhs.y; lhs.z *= rhs.z; lhs.w *= rhs.w; return lhs; }\
\
inline \
V& operator/= ( V& lhs, const V& rhs ) { lhs.x /= rhs.x; lhs.y /= rhs.y; lhs.z /= rhs.z; lhs.w /= rhs.w; return lhs; }\
\
inline \
V operator+ ( V lhs, const V& rhs ) { lhs += rhs; return lhs; }\
\
inline \
V operator- ( V lhs, const V& rhs ) { lhs -= rhs; return lhs; }\
\
inline \
V operator* ( V lhs, const V& rhs ) { lhs *= rhs; return lhs; }\
\
inline \
V operator/ ( V lhs, const V& rhs ) { lhs /= rhs; return lhs; }\
\
inline std::ostream& operator<<(std::ostream& os, const V& obj) { \
    return os << "(" << obj.x << ", " << obj.y << ", " << obj.z << ", " << obj.w << ")"; } \
\
inline std::string to_string( const V& obj ) { \
    std::ostringstream oss; oss << obj; return oss.str(); \
} \
inline \
bool operator==( const V &lhs, const V &rhs ) { \
    return lhs.x == rhs.x && lhs.y == rhs.y && lhs.z == rhs.z && lhs.w == rhs.w; } \
\
inline \
bool operator!=( const V &lhs, const V &rhs ) { \
    return lhs.x != rhs.x || lhs.y != rhs.y || lhs.z != rhs.z || lhs.w != rhs.w; } \
\
inline \
auto dot( const V lhs, const V rhs  ) { return lhs.x*rhs.x + lhs.y*rhs.y + lhs.z*rhs.z + lhs.w*rhs.w; } \
\
inline \
V operator*( V v4, const S& s ) { v4.x *= s; v4.y *= s; v4.z *= s; v4.w *= s; return v4; } \
\
inline \
V operator*( const S& s, V v4 ) { v4.x *= s; v4.y *= s; v4.z *= s; v4.w *= s; return v4; } \
\
template <> struct vec4_class<S> { using type = V; };
__GEN_VEC4( int4, int, 16 )
__GEN_VEC4( uint4, unsigned int, 16 )
__GEN_VEC4( float4, float, 16 )
__GEN_VEC4( double4, double, 16 )

#undef __GEN_VEC4
