#pragma once

/**
 * @file nb_common.hpp
 * @brief Helpers shared by the nanobind bindings of all ZPIC codes
 */

#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/pair.h>
#include <nanobind/stl/tuple.h>

#include <complex>
#include <iostream>
#include <memory>
#include <sstream>
#include <string>

#include "core/vec_types.hpp"
#include "core/bounds.hpp"
#include "util/complex.hpp"
#include "util/memory.hpp"

namespace zpic_nb {

namespace nb = nanobind;
using namespace nb::literals;

// ---------------------------------------------------------------------------
// Type conversion helpers
// ---------------------------------------------------------------------------

using pair_u   = std::pair<unsigned, unsigned>;
using pair_f   = std::pair<float, float>;
using pair_b   = std::pair<bool, bool>;
using tuple_u3 = std::tuple<unsigned, unsigned, unsigned>;
using tuple_f3 = std::tuple<float, float, float>;
using tuple_d3 = std::tuple<double, double, double>;

inline uint2  to_uint2 ( pair_u p )   { return uint2{ p.first, p.second }; }
inline uint3  to_uint3 ( tuple_u3 t ) { return uint3{ std::get<0>(t), std::get<1>(t), std::get<2>(t) }; }
inline float2 to_float2( pair_f p )   { return float2{ p.first, p.second }; }
inline float3 to_float3( tuple_f3 t ) { return float3{ std::get<0>(t), std::get<1>(t), std::get<2>(t) }; }
inline pair_u   from_uint2 ( uint2 v )  { return { v.x, v.y }; }
inline pair_f   from_float2( float2 v ) { return { v.x, v.y }; }
inline tuple_f3 from_float3( float3 v ) { return { v.x, v.y, v.z }; }

/// @brief Boundary conditions as ((x lower, x upper), (y lower, y upper))
template< class T >
using bc_tuple = std::pair< std::pair<T,T>, std::pair<T,T> >;

template< class T >
bc_tuple<T> from_bc( const bounds_2d<T> & bc ) {
    return { { bc.x.lower, bc.x.upper }, { bc.y.lower, bc.y.upper } };
}

template< class T >
bounds_2d<T> to_bc( const bc_tuple<T> & t ) {
    bounds_2d<T> bc;
    bc.x.lower = t.first.first;  bc.x.upper = t.first.second;
    bc.y.lower = t.second.first; bc.y.upper = t.second.second;
    return bc;
}

/// @brief Stream a value to a string
template< class T >
std::string str( const T & v ) { std::ostringstream s; s << v; return s.str(); }

// ---------------------------------------------------------------------------
// NumPy arrays (the arrays own their data)
// ---------------------------------------------------------------------------

using array1d  = nb::ndarray<nb::numpy, float, nb::ndim<1>, nb::c_contig>;
using array2d  = nb::ndarray<nb::numpy, float, nb::ndim<2>, nb::c_contig>;
using carray2d = nb::ndarray<nb::numpy, std::complex<float>, nb::ndim<2>, nb::c_contig>;

static_assert( sizeof( util::complex<float> ) == sizeof( std::complex<float> ),
    "util::complex<float> must be layout compatible with std::complex<float>" );

/// @brief Buffer that will be owned by a NumPy array
template< class T = float >
std::unique_ptr<T[]> new_buffer( std::size_t n ) {
    return std::unique_ptr<T[]>( new T[ n > 0 ? n : 1 ] );
}

template< class T >
nb::capsule owner_of( T * p ) {
    return nb::capsule( p, []( void * q ) noexcept { delete [] static_cast<T *>( q ); } );
}

inline array1d make_array1d( std::unique_ptr<float[]> buf, std::size_t n ) {
    float * p = buf.release();
    const std::size_t shape[1] = { n };
    return array1d( p, 1, shape, owner_of( p ) );
}

/// @brief 2D array, data[iy, ix] (shape (ny, nx))
inline array2d make_array2d( std::unique_ptr<float[]> buf, std::size_t ny, std::size_t nx ) {
    float * p = buf.release();
    const std::size_t shape[2] = { ny, nx };
    return array2d( p, 2, shape, owner_of( p ) );
}

/// @brief 2D complex array, data[iy, ix] (shape (ny, nx))
inline carray2d make_carray2d( std::unique_ptr< util::complex<float>[] > buf, std::size_t ny, std::size_t nx ) {
    util::complex<float> * p = buf.release();
    const std::size_t shape[2] = { ny, nx };
    return carray2d( reinterpret_cast< std::complex<float> * >( p ), 2, shape, owner_of( p ) );
}

/// @brief Wrap a buffer allocated with memory::malloc() as a 2D complex array
inline carray2d wrap_carray2d( util::complex<float> * p, std::size_t ny, std::size_t nx ) {
    const std::size_t shape[2] = { ny, nx };
    nb::capsule owner( p, []( void * q ) noexcept { memory::free( static_cast< util::complex<float> * >( q ) ); } );
    return carray2d( reinterpret_cast< std::complex<float> * >( p ), 2, shape, owner );
}

/**
 * @brief Gather a vector grid component (real) into a new (ny, nx) array
 * 
 * @tparam G    Grid type (e.g. grid::tiled_vec3<float>, grid::tiled_cyl3<float>)
 * @tparam FC   Field component type
 */
template< class G, class FC >
array2d gather_component( const G * grid, FC fc ) {
    if ( grid == nullptr ) throw std::runtime_error( "grid is not allocated" );
    const auto dims = grid -> get_grid_dims();
    auto buf = new_buffer( static_cast<std::size_t>( dims.x ) * dims.y );
    grid -> gather( fc, buf.get() );
    return make_array2d( std::move( buf ), dims.y, dims.x );
}

/**
 * @brief Gather a vector grid component (complex) into a new (ny, nx) array
 */
template< class G, class FC >
carray2d gather_component_c( const G * grid, FC fc ) {
    if ( grid == nullptr ) throw std::runtime_error( "grid is not allocated" );
    const auto dims = grid -> get_grid_dims();
    auto buf = new_buffer< util::complex<float> >( static_cast<std::size_t>( dims.x ) * dims.y );
    grid -> gather( fc, buf.get() );
    return make_carray2d( std::move( buf ), dims.y, dims.x );
}

/**
 * @brief Gather a scalar grid (real) into a new (ny, nx) array
 */
template< class G >
array2d gather_scalar( const G & grid ) {
    const auto dims = grid.get_grid_dims();
    auto buf = new_buffer( static_cast<std::size_t>( dims.x ) * dims.y );
    grid.gather( buf.get() );
    return make_array2d( std::move( buf ), dims.y, dims.x );
}

/**
 * @brief Gather a scalar grid (complex) into a new (ny, nx) array
 */
template< class G >
carray2d gather_scalar_c( const G & grid ) {
    const auto dims = grid.get_grid_dims();
    auto buf = new_buffer< util::complex<float> >( static_cast<std::size_t>( dims.x ) * dims.y );
    grid.gather( buf.get() );
    return make_carray2d( std::move( buf ), dims.y, dims.x );
}

// ---------------------------------------------------------------------------
// Output capture
// ---------------------------------------------------------------------------

/**
 * @brief Run a function capturing everything it writes to std::cout
 * 
 * @note Output from C++ std::cout does not reach Jupyter notebooks, so
 *       functions that print information return it as a string instead
 */
template< class F >
std::string capture( F && f ) {
    std::ostringstream buffer;
    auto * old = std::cout.rdbuf( buffer.rdbuf() );
    try {
        f();
    } catch( ... ) {
        std::cout.rdbuf( old );
        throw;
    }
    std::cout.rdbuf( old );
    return buffer.str();
}

/// @brief Throws if a species has not been added to a simulation yet
template< class Species >
void check_initialized( const Species & s ) {
    if ( s.get_iter() < 0 )
        throw nb::value_error( ( "species '" + s.name +
            "' has not been added to a simulation yet" ).c_str() );
}

// ---------------------------------------------------------------------------
// Bindings common to all codes
// ---------------------------------------------------------------------------

/**
 * @brief Bind the velocity distributions (identical in all codes)
 */
template< class Type, class None, class Cold, class Thermal, class ThermalCorr >
void bind_udist( nb::module_ & m ) {
    nb::module_ udist = m.def_submodule( "udist", "Velocity distributions." );

    nb::class_<Type>( udist, "Type", "Abstract base class for velocity distributions." );

    nb::class_<None, Type>( udist, "Zero" )
        .def( nb::init<>(), "All particles start at rest." )
        .def( "__repr__", []( const None & ) { return "<udist.Zero>"; } );

    nb::class_<Cold, Type>( udist, "Cold" )
        .def( "__init__", []( Cold * self, tuple_f3 ufl ) {
                new (self) Cold( to_float3( ufl ) );
            }, "ufl"_a, "Cold beam with fluid velocity ufl = (ux, uy, uz)." )
        .def_prop_ro( "ufl", []( const Cold & u ) { return from_float3( u.ufl ); } )
        .def( "__repr__", []( const Cold & u ) { return "<udist.Cold, ufl: " + str( u.ufl ) + ">"; } );

    nb::class_<Thermal, Type>( udist, "Thermal" )
        .def( "__init__", []( Thermal * self, tuple_f3 uth, tuple_f3 ufl ) {
                new (self) Thermal( to_float3( uth ), to_float3( ufl ) );
            }, "uth"_a, "ufl"_a = tuple_f3{ 0, 0, 0 },
            "Maxwellian distribution with thermal velocity uth and fluid velocity ufl." )
        .def_prop_ro( "uth", []( const Thermal & u ) { return from_float3( u.uth ); } )
        .def_prop_ro( "ufl", []( const Thermal & u ) { return from_float3( u.ufl ); } )
        .def( "__repr__", []( const Thermal & u ) {
            return "<udist.Thermal, uth: " + str( u.uth ) + ", ufl: " + str( u.ufl ) + ">";
        } );

    nb::class_<ThermalCorr, Type>( udist, "ThermalCorr" )
        .def( "__init__", []( ThermalCorr * self, tuple_f3 uth, tuple_f3 ufl, int npmin ) {
                new (self) ThermalCorr( to_float3( uth ), to_float3( ufl ), npmin );
            }, "uth"_a, "ufl"_a = tuple_f3{ 0, 0, 0 }, "npmin"_a = 2,
            "Maxwellian distribution, corrected so that the local fluid velocity\n"
            "is exactly ufl (in cells with at least npmin particles)." )
        .def_prop_ro( "uth", []( const ThermalCorr & u ) { return from_float3( u.uth ); } )
        .def_prop_ro( "ufl", []( const ThermalCorr & u ) { return from_float3( u.ufl ); } )
        .def_ro( "npmin", &ThermalCorr::npmin )
        .def( "__repr__", []( const ThermalCorr & u ) {
            return "<udist.ThermalCorr, uth: " + str( u.uth ) + ", ufl: " + str( u.ufl ) +
                ", npmin: " + std::to_string( u.npmin ) + ">";
        } );
}

/**
 * @brief Bind the density profiles
 * 
 * @tparam Dir      Direction enum (coord::cart or coord::cyl)
 */
template< class Dir, class Profile, class None, class Uniform, class Step, class Slab, class Sphere >
void bind_density( nb::module_ & m ) {
    nb::module_ density = m.def_submodule( "density", "Plasma density profiles." );

    nb::class_<Profile>( density, "Profile", "Abstract base class for density profiles." )
        .def_ro( "n0", &Profile::n0 );

    nb::class_<None, Profile>( density, "None_" )
        .def( nb::init<float>(), "n0"_a = 1.0f, "No particles (n0 only sets the charge normalization)." )
        .def( "__repr__", []( const None & ) { return "<density.None_>"; } );

    nb::class_<Uniform, Profile>( density, "Uniform" )
        .def( nb::init<float>(), "n0"_a, "Uniform density n0." )
        .def( "__repr__", []( const Uniform & d ) { return "<density.Uniform, n0: " + str( d.n0 ) + ">"; } );

    nb::class_<Step, Profile>( density, "Step" )
        .def( nb::init<Dir, float, float>(), "dir"_a, "n0"_a, "pos"_a,
            "Step profile: density n0 for positions >= pos along dir." )
        .def_ro( "dir", &Step::dir )
        .def_ro( "pos", &Step::pos )
        .def( "__repr__", []( const Step & d ) {
            return "<density.Step, n0: " + str( d.n0 ) + ", pos: " + str( d.pos ) + ">";
        } );

    nb::class_<Slab, Profile>( density, "Slab" )
        .def( nb::init<Dir, float, float, float>(), "dir"_a, "n0"_a, "begin"_a, "end"_a,
            "Slab profile: density n0 for begin <= position < end along dir." )
        .def_ro( "dir",   &Slab::dir )
        .def_ro( "begin", &Slab::begin )
        .def_ro( "end",   &Slab::end )
        .def( "__repr__", []( const Slab & d ) {
            return "<density.Slab, n0: " + str( d.n0 ) + ", begin: " + str( d.begin ) +
                ", end: " + str( d.end ) + ">";
        } );

    nb::class_<Sphere, Profile>( density, "Sphere" )
        .def( "__init__", []( Sphere * self, float n0, pair_f center, float radius ) {
                new (self) Sphere( n0, to_float2( center ), radius );
            }, "n0"_a, "center"_a, "radius"_a, "Sphere of density n0." )
        .def_prop_ro( "center", []( const Sphere & d ) { return from_float2( d.center ); } )
        .def_ro( "radius", &Sphere::radius )
        .def( "__repr__", []( const Sphere & d ) {
            return "<density.Sphere, n0: " + str( d.n0 ) + ", center: " + str( d.center ) +
                ", radius: " + str( d.radius ) + ">";
        } );
}

/**
 * @brief Bind the laser pulse parameters common to all codes
 * 
 * @note The `filter` parameter differs between codes and is bound separately
 */
template< class Pulse, class Emf >
nb::class_<Pulse> bind_pulse( nb::module_ & laser ) {
    return nb::class_<Pulse>( laser, "Pulse", "Abstract base class for laser pulses." )
        .def_rw( "start",  &Pulse::start,  "Position of the front edge of the pulse" )
        .def_rw( "fwhm",   &Pulse::fwhm,   "FWHM of the pulse duration (overrides rise/flat/fall)" )
        .def_rw( "rise",   &Pulse::rise,   "Rise time" )
        .def_rw( "flat",   &Pulse::flat,   "Flat time" )
        .def_rw( "fall",   &Pulse::fall,   "Fall time" )
        .def_rw( "a0",     &Pulse::a0,     "Normalized peak vector potential" )
        .def_rw( "omega0", &Pulse::omega0, "Laser frequency" )
        .def_rw( "polarization", &Pulse::polarization, "Polarization angle (rad)" )
        .def_rw( "cos_pol", &Pulse::cos_pol, "Cosine of the polarization angle" )
        .def_rw( "sin_pol", &Pulse::sin_pol, "Sine of the polarization angle" )
        .def( "add", &Pulse::add, "emf"_a, "Add the laser pulse to the EM field" );
}

/**
 * @brief Bind the module level information functions
 */
template< class SysInfo, class BuildInfo >
void bind_info( nb::module_ & m, SysInfo sys_info, BuildInfo build_info ) {
    m.def( "sys_info",   [sys_info]()   { return capture( sys_info ); },
        "System information (SIMD, OpenMP), as a string" );
    m.def( "build_info", [build_info]() { return capture( build_info ); },
        "Build information, as a string" );
}

} // namespace zpic_nb
