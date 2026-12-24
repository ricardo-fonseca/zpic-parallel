#pragma once

/**
 * @file zpic.hpp
 * @brief Startup code and run parameters for user simulations
 *
 * A simulation is defined in a single file, that has its own main():
 *
 *      #include "em3d.hpp"
 *      #include "zpic.hpp"
 *
 *      int main( int argc, char * argv[] ) {
 *          zpic::param.add( "a0",   2.0, "Laser amplitude" );
 *          zpic::param.add( "nmax", 100, "Number of iterations" );
 *          zpic::init( argc, argv );
 *
 *          float const a0 = zpic::param.get( "a0" );
 *          em3d::simulation sim( ntiles, tile_dims, box, dt, zpic::partition() );
 *          ...
 *      }
 *
 * Parameters are set on the command line as name=value, e.g. `./lwfa a0=4`.
 * All simulations also accept the options in zpic::detail::options.
 */

#include <mpi.h>

#include <algorithm>
#include <charconv>
#include <cmath>
#include <concepts>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <ostream>
#include <source_location>
#include <sstream>
#include <string>
#include <type_traits>
#include <utility>
#include <variant>
#include <vector>

#include "core/gpu.cuh"
#include "core/vec_types.cuh"
#include "parallel/mpi.hpp"
#include "util/error.hpp"
#include "zpic_startup.hpp"

namespace zpic {

namespace detail {

/**
 * @brief Fatal error, that can also be used before MPI is initialized
 *
 * @param msg       Error message
 * @param location  Location of the error (in the user code)
 */
[[noreturn]] inline void error( std::string const & msg, std::source_location const location ) {
    int initialized = 0;
    MPI_Initialized( & initialized );
    if ( initialized ) util::fatal( msg, location );

    std::cerr << "(* fatal *) " << msg << '\n'
              << "(* fatal *) " << location.file_name() << ':' << location.line() << '\n'
              << "(* fatal *) aborting..." << std::endl;
    std::exit( 1 );
}

/// @brief Integer types that can be used for parameters (no characters)
template< typename T >
concept integer = std::integral<T> && ! std::same_as<T,bool> && ! std::same_as<T,char> &&
    ! std::same_as<T,signed char> && ! std::same_as<T,unsigned char> &&
    ! std::same_as<T,wchar_t> && ! std::same_as<T,char8_t> &&
    ! std::same_as<T,char16_t> && ! std::same_as<T,char32_t>;

/// @brief Types that a parameter can be converted to
template< typename T >
concept param_type = integer<T> || std::floating_point<T> ||
    std::same_as<T,bool> || std::same_as<T,std::string>;

/// @brief Parameter value: logical, integer, real or text
using param_data = std::variant< bool, long long, double, std::string >;

/// @brief Name of the type of a parameter value
inline std::string type_name( param_data const & data ) {
    char const * const names[] = { "true/false", "integer", "real", "text" };
    return names[ data.index() ];
}

/// @brief Parameter value as text. Real values use the shortest text that
///        gives the same value
inline std::string to_string( param_data const & data ) {
    if ( auto const * b = std::get_if<bool>( & data ) ) return *b ? "true" : "false";
    if ( auto const * i = std::get_if<long long>( & data ) ) return std::to_string( *i );
    if ( auto const * s = std::get_if<std::string>( & data ) ) return *s;
    char buffer[ 64 ];
    auto const r = std::to_chars( buffer, buffer + sizeof( buffer ), std::get<double>( data ) );
    return std::string( buffer, r.ptr );
}

/**
 * @brief Converts text to a number, all the text must be used
 *
 * @return  `false` if the text is not a (finite) number of this type
 */
template< typename T >
bool to_number( std::string const & text, T & value ) {
    char const * const end = text.data() + text.size();
    T v;
    auto const r = std::from_chars( text.data(), end, v );
    if ( r.ec != std::errc() || r.ptr != end ) return false;
    if constexpr ( std::floating_point<T> ) if ( ! std::isfinite( v ) ) return false;
    value = v;
    return true;
}

} // namespace detail

/**
 * @brief Parameter value, returned by parameters::get()
 *
 * @details Converts to the type of the variable it is assigned to, e.g.
 *          `float const a0 = zpic::param.get( "a0" )`. To use it in an
 *          expression choose the type: `2 * zpic::param.get<float>( "a0" )`.
 *
 *          Calls util::fatal() if the conversion could change the value:
 *          real to integer, numbers out of range, or any conversion from / to
 *          true/false or text. Integers can be converted to real.
 */
class value {
    std::string name;
    detail::param_data data;
    std::source_location location;

    public:

    value( std::string const & name, detail::param_data const & data,
        std::source_location const location ) :
        name( name ), data( data ), location( location ) {}

    /// @brief Convert to type T
    template< detail::param_type T >
    operator T() const {
        if constexpr ( std::same_as<T,bool> || std::same_as<T,std::string> ) {
            if ( auto const * v = std::get_if<T>( & data ) ) return *v;
        } else {
            bool in_range = true;
            if ( auto const * i = std::get_if<long long>( & data ) ) {
                if constexpr ( std::integral<T> ) in_range = std::in_range<T>( *i );
                if ( in_range ) return static_cast<T>( *i );
            }
            if constexpr ( std::floating_point<T> ) {
                if ( auto const * r = std::get_if<double>( & data ) ) {
                    in_range = std::abs( *r ) <= std::numeric_limits<T>::max();
                    if ( in_range ) return static_cast<T>( *r );
                }
            }
            if ( ! in_range ) {
                detail::error( "parameter " + name + " = " + detail::to_string( data ) +
                    " is out of range for the type of the variable", location );
            }
        }
        char const * const type = std::same_as<T,bool> ? "true/false" :
            std::same_as<T,std::string> ? "text" : std::integral<T> ? "integer" : "real";
        detail::error( "parameter " + name + " is " + detail::type_name( data ) +
            ", it cannot be used as " + type, location );
    }

    friend std::ostream & operator<<( std::ostream & os, value const & v ) {
        return os << detail::to_string( v.data );
    }
};

/**
 * @brief Run parameters, see zpic::param
 */
class parameters {

    struct entry {
        std::string name;
        detail::param_data data;
        std::string default_text;
        std::string description;
        /// @brief Value was set on the command line
        bool set;
    };

    /// @brief Parameters, in the order they were added
    std::vector< entry > list;

    /// @brief Command line was processed, see parse()
    bool parsed = false;

    entry * find( std::string const & name ) {
        auto const it = std::find_if( list.begin(), list.end(),
            [ & name ]( entry const & e ) { return e.name == name; } );
        return it == list.end() ? nullptr : & *it;
    }

    void add_entry( std::string const & name, detail::param_data const & data,
        std::string const & description, std::source_location const location )
    {
        auto const letter = []( char const c ) {
            return ( c >= 'a' && c <= 'z' ) || ( c >= 'A' && c <= 'Z' ) || c == '_';
        };
        bool const valid = ! name.empty() && letter( name[0] ) &&
            std::all_of( name.begin(), name.end(),
                [ & ]( char const c ) { return letter( c ) || ( c >= '0' && c <= '9' ); } );

        if ( ! valid ) {
            detail::error( "invalid parameter name '" + name +
                "', use only letters, digits and _, not starting with a digit", location );
        }
        if ( find( name ) ) detail::error( "parameter " + name + " was already added", location );
        if ( parsed ) {
            detail::error( "parameter " + name + " must be added before calling zpic::init()", location );
        }
        list.push_back( { name, data, detail::to_string( data ), description, false } );
    }

    public:

    /**
     * @brief Adds a parameter. The type of the default value sets the type of
     *        the parameter
     *
     * @note Use a real value (e.g. `2.0`) as the default of real parameters:
     *       with `2` the parameter will only accept integers.
     *
     * @note Calls util::fatal() if the name is not valid or was already
     *       added, or if called after zpic::init()
     *
     * @param name          Name: letters, digits and _
     * @param value         Default value: true/false, integer, real or text
     * @param description   Description, printed by the -h option
     * @param location      (optional) Set automatically
     */
    template< detail::param_type T >
    void add( std::string const & name, T const & value, std::string const & description,
        std::source_location const location = std::source_location::current() )
    {
        if constexpr ( detail::integer<T> ) {
            add_entry( name, static_cast<long long>( value ), description, location );
        } else if constexpr ( std::same_as<T,float> ) {
            // Use the value as written (0.1f -> 0.1 instead of 0.10000000149)
            char buffer[ 64 ];
            auto const r = std::to_chars( buffer, buffer + sizeof( buffer ), value );
            double v = value;
            detail::to_number( std::string( buffer, r.ptr ), v );
            add_entry( name, v, description, location );
        } else if constexpr ( std::floating_point<T> ) {
            add_entry( name, static_cast<double>( value ), description, location );
        } else {
            add_entry( name, value, description, location );
        }
    }

    /// @brief Adds a text parameter
    void add( std::string const & name, char const * const value, std::string const & description,
        std::source_location const location = std::source_location::current() )
    {
        add_entry( name, std::string( value ), description, location );
    }

    /**
     * @brief Gets the value of a parameter
     *
     * @note Calls util::fatal() if the parameter does not exist, or if called
     *       before zpic::init()
     *
     * @param name      Parameter name
     * @param location  (optional) Set automatically
     * @return          Object that converts to the type of the variable it is
     *                  assigned to, see zpic::value
     */
    value get( std::string const & name,
        std::source_location const location = std::source_location::current() )
    {
        auto const * const e = find( name );
        if ( ! e ) {
            detail::error( "unknown parameter " + name + ", use zpic::param.add() to add it", location );
        }
        if ( ! parsed ) {
            detail::error( "parameter " + name + " can only be used after calling zpic::init()", location );
        }
        return value( name, e -> data, location );
    }

    /// @brief Gets the value of a parameter with type T, see get()
    template< detail::param_type T >
    T get( std::string const & name,
        std::source_location const location = std::source_location::current() )
    {
        return get( name, location );
    }

    /**
     * @brief Sets the parameters from command line arguments, called by
     *        zpic::init()
     *
     * @param args      Arguments (name=value)
     * @return          Error message, empty if there were no errors
     */
    std::string parse( std::vector< std::string > const & args ) {
        for ( auto const & arg : args ) {
            auto const eq = arg.find( '=' );
            if ( eq == std::string::npos ) {
                return "invalid argument '" + arg + "', parameters are set with name=value";
            }
            std::string const name = arg.substr( 0, eq );
            std::string const text = arg.substr( eq + 1 );

            entry * const e = find( name );
            if ( ! e ) return "unknown parameter '" + name + "'";
            if ( e -> set ) return "parameter " + name + " was set more than once";

            bool ok = true;
            if ( auto * b = std::get_if<bool>( & e -> data ) ) {
                if ( text == "true" || text == "1" ) *b = true;
                else if ( text == "false" || text == "0" ) *b = false;
                else ok = false;
            } else if ( auto * i = std::get_if<long long>( & e -> data ) ) {
                ok = detail::to_number( text, *i );
            } else if ( auto * r = std::get_if<double>( & e -> data ) ) {
                ok = detail::to_number( text, *r );
            } else {
                e -> data = text;
            }
            if ( ! ok ) {
                return "invalid value '" + text + "' for parameter " + name +
                    " (" + detail::type_name( e -> data ) + ")";
            }
            e -> set = true;
        }
        parsed = true;
        return "";
    }

    /// @brief Prints the parameters, with their default values and descriptions
    void help( std::ostream & os ) const {
        if ( list.empty() ) {
            os << "This simulation has no parameters\n";
            return;
        }
        os << "Parameters (name=value):\n";
        for ( auto const & e : list ) {
            os << "  " << pad( e.name ) << "  " << e.description
               << " (" << detail::type_name( e.data ) << ", default " << e.default_text << ")\n";
        }
    }

    /// @brief Prints the values of the parameters
    void print( std::ostream & os ) const {
        if ( list.empty() ) return;
        os << "Parameters:\n";
        for ( auto const & e : list ) {
            os << "  " << pad( e.name ) << " = " << detail::to_string( e.data );
            if ( e.set ) os << " (default " << e.default_text << ")";
            os << '\n';
        }
    }

    private:

    /// @brief Pads a name to the length of the longest one
    std::string pad( std::string name ) const {
        size_t len = 0;
        for ( auto const & e : list ) len = std::max( len, e.name.size() );
        name.resize( len, ' ' );
        return name;
    }
};

/// @brief Run parameters
inline parameters param;

/**
 * @brief Parallel partition, returned by zpic::partition()
 *
 * @details Converts to the type required by the simulation, uint2 or uint3.
 */
class partition_type {
    /// @brief Number of MPI processes
    int nproc;
    /// @brief Values set by the user, empty to choose them automatically
    std::vector< unsigned int > dims;
    std::source_location location;

    std::vector< int > get( int const ndims ) const {
        if ( ! dims.empty() ) {
            if ( static_cast<int>( dims.size() ) != ndims ) {
                detail::error( "the parallel partition (-p) must have " + std::to_string( ndims ) +
                    " values for this simulation, not " + std::to_string( dims.size() ), location );
            }
            return std::vector< int >( dims.begin(), dims.end() );
        }
        std::vector< int > d( ndims, 0 );
        MPI_Dims_create( nproc, ndims, d.data() );
        return d;
    }

    public:

    partition_type( int const nproc, std::vector< unsigned int > const & dims,
        std::source_location const location ) :
        nproc( nproc ), dims( dims ), location( location ) {}

    operator uint2() const {
        auto const d = get( 2 );
        return make_uint2( d[0], d[1] );
    }

    operator uint3() const {
        auto const d = get( 3 );
        return make_uint3( d[0], d[1], d[2] );
    }
};

namespace detail {

/**
 * @brief Command line options available in all simulations
 */
struct options {
    /// @brief -h, --help
    bool help = false;
    /// @brief -s
    bool silent = false;
    /// @brief -p, empty if not set
    std::vector< unsigned int > partition;
    /// @brief The code does not support -p (see startup_info)
    bool fixed_partition = false;

    /**
     * @brief Processes the options, leaving the other arguments in `args`
     *
     * @param args      Command line arguments, without the program name
     * @param nproc     Number of MPI processes
     * @return          Error message, empty if there were no errors
     */
    std::string parse( std::vector< std::string > & args, int const nproc ) {

        // -h ignores all other arguments
        for ( auto const & a : args ) if ( a == "-h" || a == "--help" ) help = true;
        if ( help ) return "";

        std::vector< std::string > other;
        for ( size_t i = 0; i < args.size(); i++ ) {
            if ( args[i] == "-s" ) {
                silent = true;
            } else if ( args[i] == "-p" && fixed_partition ) {
                return "option -p is not available, this code sets the parallel partition";
            } else if ( args[i] == "-p" ) {
                if ( i + 1 == args.size() ) return "option -p requires a value";
                if ( auto const msg = parse_partition( args[++i], nproc ); ! msg.empty() ) return msg;
            } else if ( args[i].starts_with( '-' ) ) {
                return "unknown option '" + args[i] + "'";
            } else {
                other.push_back( args[i] );
            }
        }
        args = other;
        return "";
    }

    void print_help( std::ostream & os ) const {
        os << "Options:\n"
              "  -h          Display this message and exit\n"
              "  -s          Silence information about MPI / CUDA device\n";
        if ( fixed_partition ) return;
        os << "  -p <x,y,z>  Parallel partition (x,y in 2D), must match the number of MPI\n"
              "              processes. Chosen automatically by default\n";
    }

    private:

    std::string parse_partition( std::string const & text, int const nproc ) {
        partition.clear();
        std::istringstream ss( text + ',' );
        std::string item;
        unsigned long long total = 1;
        while ( std::getline( ss, item, ',' ) ) {
            unsigned int n;
            if ( ! to_number( item, n ) || n == 0 || partition.size() == 3 ) {
                partition.clear();
                break;
            }
            partition.push_back( n );
            // (stop at nproc + 1, to avoid overflows)
            total = std::min( total * n, nproc + 1ull );
        }
        if ( partition.size() < 2 ) return "invalid parallel partition '" + text + "', use -p x,y or -p x,y,z";
        if ( total != static_cast<unsigned long long>( nproc ) ) {
            return "parallel partition " + text + " does not match the number of MPI processes (" +
                std::to_string( nproc ) + ")";
        }
        return "";
    }
};

/// @brief Options set by zpic::init()
inline options run_options;

/// @brief zpic::init() was called
inline bool initialized = false;

/// @brief Finalizes the code (see startup_info) and MPI, called when the
///        program ends
inline void finalize() {
    int finalized = 0;
    MPI_Finalized( & finalized );
    if ( finalized ) return;
    if ( startup.finalize ) startup.finalize();
    mpi::finalize();
}

} // namespace detail

/**
 * @brief Initializes MPI, the GPU and any libraries required by the code
 *        (e.g. NVSHMEM), and sets the parameters (zpic::param) and options
 *        from the command line
 *
 * @details Must be called once, after adding all parameters. With the -h
 *          option it lists the parameters and ends the program. Calls
 *          util::fatal() if any argument is not valid.
 *
 *          Everything is finalized automatically when the program ends, either
 *          when main() returns or by calling std::exit() on all processes. To
 *          stop because of an error use util::fatal(), that may be called by
 *          a single process.
 *
 * @warning Collective operation, must be called by all parallel nodes.
 *
 * @param argc      Command line argument count
 * @param argv      Command line arguments
 * @param location  (optional) Set automatically
 */
inline void init( int argc, char * argv[],
    std::source_location const location = std::source_location::current() )
{
    if ( detail::initialized ) detail::error( "zpic::init() can only be called once", location );

    if ( mpi::init( & argc, & argv ) != MPI_SUCCESS ) std::exit( 1 );

    std::vector< std::string > args( argv + 1, argv + argc );
    auto & options = detail::run_options;
    options.fixed_partition = detail::startup.fixed_partition;

    std::string msg = options.parse( args, mpi::size() );
    if ( options.help ) {
        if ( mpi::root() ) {
            std::cout << "Usage: " << argv[0] << " [-h] [-s] "
                      << ( options.fixed_partition ? "" : "[-p x,y,z] " ) << "[name=value ...]\n\n";
            options.print_help( std::cout );
            std::cout << '\n';
            param.help( std::cout );
        }
        mpi::finalize();
        std::exit( 0 );
    }
    if ( msg.empty() ) msg = param.parse( args );
    if ( ! msg.empty() ) {
        // All processes have the same arguments: only the root node prints
        // the message, the others wait until it aborts the parallel job
        if ( mpi::root() ) util::fatal( msg + ", use -h for help", location );
        mpi::barrier();
        std::abort();
    }

    gpu::parallel_init( MPI_COMM_WORLD );
    if ( detail::startup.init ) detail::startup.init();

    // Functions registered with atexit() and the destructors of static
    // objects run in reverse order. finalize() must run before the MPI types
    // are destroyed and the CUDA libraries shut down, so it is registered
    // after using both.
    mpi::detail::derived_types();
    std::atexit( detail::finalize );

    if ( mpi::root() ) {
        if ( ! options.silent ) {
            std::cout << "MPI running on " << mpi::size() << " processes\n";
            gpu::print_info();
        }
        param.print( std::cout );
        std::cout << std::flush;
    }

    detail::initialized = true;
}

/**
 * @brief Parallel partition, set with the -p option or chosen from the number
 *        of MPI processes (MPI_Dims_create())
 *
 * @note Calls util::fatal() if called before zpic::init(), if the number of
 *       values given with -p does not match the dimensions of the simulation,
 *       or if the code sets the partition itself (spectral codes)
 *
 * @param location  (optional) Set automatically
 * @return          Object that converts to uint2 (2D codes) or uint3 (3D)
 */
inline partition_type partition(
    std::source_location const location = std::source_location::current() )
{
    if ( ! detail::initialized ) {
        detail::error( "zpic::partition() can only be used after calling zpic::init()", location );
    }
    if ( detail::run_options.fixed_partition ) {
        detail::error( "zpic::partition() is not available, this code sets the parallel partition", location );
    }
    return partition_type( mpi::size(), detail::run_options.partition, location );
}

} // namespace zpic
