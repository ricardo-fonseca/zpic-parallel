#pragma once

#include <iostream>
#include <sstream>

/**
 * CUDA already defines vector types, so we just need to define the utility functions
 * 
 */
#include <cuda_runtime.h>

/**
 * @brief Scalar components of a value type
 *
 * @note Used to access data component by component, e.g. so that
 *       consecutive threads access consecutive scalars (coalesced access).
 *       Specializations for the vector types are generated below (vec2,
 *       vec3 and vec4 types); other types are a single component (n = 1).
 *
 * @tparam T    Value type
 */
template< class T > struct scalar_comp { using type = T; static constexpr unsigned int n = 1; };

/**
 * @brief Generates the utility functions for the vec2 types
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
 * + operator* ( v2, v2 ) - multiplies each component
 * + operator* ( v2, scalar )
 * + operator* ( scalar, v2 )
 * + operator==
 * + operator!=
 * + operator<<
 * + dot ( v2, v2 ) - dot product
 * + vec2<T> - template for returning vector type from scalar type
 * + comp<axis>( v ) - component along a direction (x, y), axis = 0 .. 1
 * + scalar_comp<V> - scalar type and number of components (2)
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

#define __GEN_VEC2_UTIL( V, S ) \
__host__ __device__ inline constexpr \
V& operator+= ( V& lhs, const V& rhs ) { lhs.x += rhs.x; lhs.y += rhs.y; return lhs; } \
\
__host__ __device__ inline constexpr \
V& operator-= ( V& lhs, const V& rhs ) { lhs.x -= rhs.x; lhs.y -= rhs.y; return lhs; } \
\
__host__ __device__ inline constexpr \
V& operator*= ( V& lhs, const V& rhs ) { lhs.x *= rhs.x; lhs.y *= rhs.y; return lhs; } \
\
__host__ __device__ inline constexpr \
V& operator/= ( V& lhs, const V& rhs ) { lhs.x /= rhs.x; lhs.y /= rhs.y; return lhs; } \
\
__host__ __device__ inline constexpr \
V operator+ ( V lhs, const V& rhs ) { lhs += rhs; return lhs; } \
\
__host__ __device__ inline constexpr \
V operator- ( V lhs, const V& rhs ) { lhs -= rhs; return lhs; } \
\
__host__ __device__ inline constexpr \
V operator* ( V lhs, const V& rhs ) { lhs *= rhs; return lhs;  }\
\
__host__ __device__ inline constexpr \
V operator/ ( V lhs, const V& rhs ) { lhs /= rhs; return lhs;  }\
\
__host__ inline \
std::ostream& operator<<(std::ostream& os, const V& obj) { \
    return os << "(" << obj.x << ", " << obj.y << ")"; } \
\
__host__ inline \
std::string to_string( const V& obj ) { \
    std::ostringstream oss; oss << obj; return oss.str(); \
} \
__host__ __device__ inline constexpr \
bool operator==( const V &lhs, const V &rhs ) { \
    return lhs.x == rhs.x && lhs.y == rhs.y; } \
\
__host__ __device__ inline constexpr \
bool operator!=( const V &lhs, const V &rhs ) { \
    return lhs.x != rhs.x || lhs.y != rhs.y; } \
\
__host__ __device__ inline constexpr \
auto dot( const V lhs, const V rhs  ) { return lhs.x*rhs.x + lhs.y*rhs.y; } \
\
__host__ __device__ inline constexpr \
V operator*( V v2, const S& s ) { v2.x *= s; v2.y *= s; return v2; } \
\
__host__ __device__ inline constexpr \
V operator*( const S& s, V v2 ) { v2.x *= s; v2.y *= s; return v2; } \
\
template< int axis > __host__ __device__ inline constexpr \
S & comp( V & v ) { \
    static_assert( axis >= 0 && axis < 2, "invalid axis" ); \
    if constexpr ( axis == 0 ) return v.x; \
    if constexpr ( axis == 1 ) return v.y; \
} \
\
template< int axis > __host__ __device__ inline constexpr \
const S & comp( const V & v ) { \
    static_assert( axis >= 0 && axis < 2, "invalid axis" ); \
    if constexpr ( axis == 0 ) return v.x; \
    if constexpr ( axis == 1 ) return v.y; \
} \
\
template <> struct scalar_comp<V> { using type = S; static constexpr unsigned int n = 2; }; \
\
template <> struct vec2_class<S> { using type = V; };

__GEN_VEC2_UTIL( int2, int )
__GEN_VEC2_UTIL( uint2, unsigned int )
__GEN_VEC2_UTIL( float2, float )
__GEN_VEC2_UTIL( double2, double )

#undef __GEN_VEC2_UTIL


/**
 * @brief Generates the utility functions for the vec3 types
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
 * + cross ( v3, v3 ) - cross product 
 * + vec3<T> - template for returning vector type from scalar type
 * + comp<axis>( v ) - component along a direction (x, y, z), axis = 0 .. 2
 * + scalar_comp<V> - scalar type and number of components (3)
 */


template < class T > struct vec3_class{ 
    static_assert( sizeof(T) == 0, "Unsupported datatype");
    using type = void;
};

template < class T >
using vec3 = typename vec3_class<T>::type;

#define __GEN_VEC3_UTIL( V, S ) \
__host__ __device__ inline constexpr \
V& operator+= ( V& lhs, const V& rhs ) { lhs.x += rhs.x; lhs.y += rhs.y; lhs.z += rhs.z; return lhs; }\
\
__host__ __device__ inline constexpr \
V& operator-= ( V& lhs, const V& rhs ) { lhs.x -= rhs.x; lhs.y -= rhs.y; lhs.z -= rhs.z; return lhs; }\
\
__host__ __device__ inline constexpr \
V& operator*= ( V& lhs, const V& rhs ) { lhs.x *= rhs.x; lhs.y *= rhs.y; lhs.z *= rhs.z; return lhs; }\
\
__host__ __device__ inline constexpr \
V& operator/= ( V& lhs, const V& rhs ) { lhs.x /= rhs.x; lhs.y /= rhs.y; lhs.z /= rhs.z; return lhs; }\
\
__host__ __device__ inline constexpr \
V operator+ ( V lhs, const V& rhs ) { lhs += rhs; return lhs; }\
\
__host__ __device__ inline constexpr \
V operator- ( V lhs, const V& rhs ) { lhs -= rhs; return lhs; }\
\
__host__ __device__ inline constexpr \
V operator* ( V lhs, const V& rhs ) { lhs *= rhs; return lhs; }\
\
__host__ __device__ inline constexpr \
V operator/ ( V lhs, const V& rhs ) { lhs /= rhs; return lhs; }\
\
__host__ inline std::ostream& operator<<(std::ostream& os, const V& obj) { \
    return os << "(" << obj.x << ", " << obj.y << ", " << obj.z << ")"; } \
\
__host__ inline std::string to_string( const V& obj ) { \
    std::ostringstream oss; oss << obj; return oss.str(); \
} \
__host__ __device__ inline constexpr \
bool operator==( const V &lhs, const V &rhs ) { \
    return lhs.x == rhs.x && lhs.y == rhs.y && lhs.z == rhs.z; } \
\
__host__ __device__ inline constexpr \
bool operator!=( const V &lhs, const V &rhs ) { \
    return lhs.x != rhs.x || lhs.y != rhs.y || lhs.z != rhs.z; } \
\
__host__ __device__ inline constexpr \
auto dot( const V lhs, const V rhs  ) { return lhs.x*rhs.x + lhs.y*rhs.y + lhs.z*rhs.z; } \
\
__host__ __device__ inline constexpr \
auto cross( const V u, const V v  ) { return V{ u.y*v.z - u.z*v.y, u.z*v.x - u.x*v.z, u.x*v.y - u.y*v.x }; } \
\
__host__ __device__ inline constexpr \
V operator*( V v3, const S& s ) { v3.x *= s; v3.y *= s; v3.z *= s; return v3; } \
\
__host__ __device__ inline constexpr \
V operator*( const S& s, V v3 ) { v3.x *= s; v3.y *= s; v3.z *= s; return v3; } \
\
template< int axis > __host__ __device__ inline constexpr \
S & comp( V & v ) { \
    static_assert( axis >= 0 && axis < 3, "invalid axis" ); \
    if constexpr ( axis == 0 ) return v.x; \
    if constexpr ( axis == 1 ) return v.y; \
    if constexpr ( axis == 2 ) return v.z; \
} \
\
template< int axis > __host__ __device__ inline constexpr \
const S & comp( const V & v ) { \
    static_assert( axis >= 0 && axis < 3, "invalid axis" ); \
    if constexpr ( axis == 0 ) return v.x; \
    if constexpr ( axis == 1 ) return v.y; \
    if constexpr ( axis == 2 ) return v.z; \
} \
\
template <> struct scalar_comp<V> { using type = S; static constexpr unsigned int n = 3; }; \
\
template <> struct vec3_class<S> { using type = V; };

__GEN_VEC3_UTIL( int3, int )
__GEN_VEC3_UTIL( uint3, unsigned int )
__GEN_VEC3_UTIL( float3, float )
__GEN_VEC3_UTIL( double3, double )

#undef __GEN_VEC3_UTIL


/**
 * @brief Generates the utility functions for the vec4 types
 * 
 * @note
 * 
 * It implements the following functions:
 * 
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
 * + comp<axis>( v ) - component along a direction (x, y, z, w), axis = 0 .. 3
 * + scalar_comp<V> - scalar type and number of components (4)
 * 
 * @note With CUDA 13 or later vec4<double> is double4_16a (double4 is
 *       deprecated), with earlier versions it is double4
 */


template < class T > struct vec4_class{ 
    static_assert( sizeof(T) == 0, "Unsupported datatype");
    using type = void;
};

template < class T >
using vec4 = typename vec4_class<T>::type;

#define __GEN_VEC4_UTIL( V, S ) \
__host__ __device__ inline constexpr \
V& operator+= ( V& lhs, const V& rhs ) { lhs.x += rhs.x; lhs.y += rhs.y; lhs.z += rhs.z; lhs.w += rhs.w; return lhs; }\
\
__host__ __device__ inline constexpr \
V& operator-= ( V& lhs, const V& rhs ) { lhs.x -= rhs.x; lhs.y -= rhs.y; lhs.z -= rhs.z; lhs.w -= rhs.w; return lhs; }\
\
__host__ __device__ inline constexpr \
V& operator*= ( V& lhs, const V& rhs ) { lhs.x *= rhs.x; lhs.y *= rhs.y; lhs.z *= rhs.z; lhs.w *= rhs.w; return lhs; }\
\
__host__ __device__ inline constexpr \
V& operator/= ( V& lhs, const V& rhs ) { lhs.x /= rhs.x; lhs.y /= rhs.y; lhs.z /= rhs.z; lhs.w /= rhs.w; return lhs; }\
\
__host__ __device__ inline constexpr \
V operator+ ( V lhs, const V& rhs ) { lhs += rhs; return lhs; }\
\
__host__ __device__ inline constexpr \
V operator- ( V lhs, const V& rhs ) { lhs -= rhs; return lhs; }\
\
__host__ __device__ inline constexpr \
V operator* ( V lhs, const V& rhs ) { lhs *= rhs; return lhs; }\
\
__host__ __device__ inline constexpr \
V operator/ ( V lhs, const V& rhs ) { lhs /= rhs; return lhs; }\
\
__host__ inline std::ostream& operator<<(std::ostream& os, const V& obj) { \
    return os << "(" << obj.x << ", " << obj.y << ", " << obj.z << ", " << obj.w << ")"; } \
\
__host__ inline std::string to_string( const V& obj ) { \
    std::ostringstream oss; oss << obj; return oss.str(); \
} \
__host__ __device__ inline constexpr \
bool operator==( const V &lhs, const V &rhs ) { \
    return lhs.x == rhs.x && lhs.y == rhs.y && lhs.z == rhs.z && lhs.w == rhs.w; } \
\
__host__ __device__ inline constexpr \
bool operator!=( const V &lhs, const V &rhs ) { \
    return lhs.x != rhs.x || lhs.y != rhs.y || lhs.z != rhs.z || lhs.w != rhs.w; } \
\
__host__ __device__ inline constexpr \
auto dot( const V lhs, const V rhs  ) { return lhs.x*rhs.x + lhs.y*rhs.y + lhs.z*rhs.z + lhs.w*rhs.w; } \
\
__host__ __device__ inline constexpr \
V operator*( V v4, const S& s ) { v4.x *= s; v4.y *= s; v4.z *= s; v4.w *= s; return v4; } \
\
__host__ __device__ inline constexpr \
V operator*( const S& s, V v4 ) { v4.x *= s; v4.y *= s; v4.z *= s; v4.w *= s; return v4; } \
\
template< int axis > __host__ __device__ inline constexpr \
S & comp( V & v ) { \
    static_assert( axis >= 0 && axis < 4, "invalid axis" ); \
    if constexpr ( axis == 0 ) return v.x; \
    if constexpr ( axis == 1 ) return v.y; \
    if constexpr ( axis == 2 ) return v.z; \
    if constexpr ( axis == 3 ) return v.w; \
} \
\
template< int axis > __host__ __device__ inline constexpr \
const S & comp( const V & v ) { \
    static_assert( axis >= 0 && axis < 4, "invalid axis" ); \
    if constexpr ( axis == 0 ) return v.x; \
    if constexpr ( axis == 1 ) return v.y; \
    if constexpr ( axis == 2 ) return v.z; \
    if constexpr ( axis == 3 ) return v.w; \
} \
\
template <> struct scalar_comp<V> { using type = S; static constexpr unsigned int n = 4; }; \
\
template <> struct vec4_class<S> { using type = V; };

__GEN_VEC4_UTIL( int4, int )
__GEN_VEC4_UTIL( uint4, unsigned int )
__GEN_VEC4_UTIL( float4, float )

#if defined( CUDART_VERSION ) && ( CUDART_VERSION >= 13000 )
// CUDA 13 deprecates double4 in favor of double4_16a / double4_32a. We use
// double4_16a, which has the same layout as the previous double4 and as the
// CPU version (32 bytes, 16 byte alignment). Use vec4<double> to refer to it.
__GEN_VEC4_UTIL( double4_16a, double )
#else
__GEN_VEC4_UTIL( double4, double )
#endif

#undef __GEN_VEC4_UTIL
