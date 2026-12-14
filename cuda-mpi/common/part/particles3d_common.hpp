/**
 * @file particles3d_common.hpp
 * @brief Generic tiled 3D particle buffer (common implementation)
 *
 * @details This file is not meant to be included directly. Each particle
 *          type creates a local wrapper header (e.g. `part3d/particles.hpp`)
 *          that defines the namespace and the particle quantities and then
 *          includes this file:
 *
 *              #pragma once
 *              #define PARTICLES_NAMESPACE part3d
 *              #define PARTICLES_QUANTITIES( X ) \
 *                  X( float3, x, "Position inside cell [-0.5,0.5)" ) \
 *                  X( float3, u, "Generalized velocity" )
 *              #include "part/particles3d_common.hpp"
 *
 *          and a local source file (e.g. `part3d/particles.cu`):
 *
 *              #include "particles.hpp"
 *              #define PARTICLES_NAMESPACE part3d
 *              #include "part/particles3d_impl.cuh"
 *
 *          The cell index `int3 ix` is always present and must not be listed.
 *          Each entry is `X( type, name, description )`; `description` is
 *          documentation only. Quantity types must be trivially copyable and
 *          have a size that is a multiple of 4 bytes (e.g. float, float2,
 *          float3, double, double2, int, uint64_t).
 *
 *          Quantity names must not collide with the names of the members of
 *          `particles_view` / `particles` (e.g. ix, tile_np, tile_offset,
 *          max_part, load, store, pack, unpack, ...).
 *
 *          If a quantity named `x` exists, it is assumed to be the position
 *          inside the cell, and `validate()` checks that its .x / .y / .z
 *          components (when present) are in [-0.5, 0.5).
 *
 * @note    This file intentionally has no include guard, so that several
 *          particle types may be used in the same translation unit. The
 *          wrapper headers should use `#pragma once`. Both macros are
 *          undefined at the end of this file.
 *
 * @note    The helper files (bnd_type.hpp, comms3d.hpp, part_tiles3d.cuh,
 *          message3d.hpp, sort3d.hpp, tile_exit3d.cuh) do not depend on the particle quantities
 *          and are shared by all particle types, in the `part3d` namespace.
 */

#ifndef PARTICLES_NAMESPACE
#error "PARTICLES_NAMESPACE must be defined before including common/part/particles3d_common.hpp"
#endif

#ifndef PARTICLES_QUANTITIES
#error "PARTICLES_QUANTITIES must be defined before including common/part/particles3d_common.hpp"
#endif

#include "../parallel/partition.hpp"
#include "../core/vec_types.cuh"
#include "../core/bounds.hpp"
#include "../util/memory.cuh"
#include "../util/math.hpp"
#include "../util/error.hpp"

#include <cub/device/device_scan.cuh>

#include "bnd_type.hpp"
#include "part_tiles3d.cuh"
#include "comms3d.hpp"
#include "message3d.hpp"
#include "sort3d.hpp"
#include "tile_exit3d.cuh"

#include <algorithm>
#include <cstdlib>
#include <cstdint>
#include <iostream>
#include <sstream>
#include <string>
#include <utility>
#include <type_traits>

/*
 * Helper X macros, applied to PARTICLES_QUANTITIES. All are undefined at the
 * end of the file.
 */

/// @brief Declare quantity value (e.g. `float3 x;`)
#define PARTICLES_DECL_VALUE_( T, n, d )    T n;
/// @brief Declare quantity pointer (e.g. `float3 * x;`)
#define PARTICLES_DECL_PTR_( T, n, d )      T * n;
/// @brief Declare quantity offset (e.g. `size_t x;`)
#define PARTICLES_DECL_OFFSET_( T, n, d )   size_t n;
/// @brief Comma separated list of quantity names
#define PARTICLES_NAME_LIST_( T, n, d )     n,
/// @brief Sum of quantity sizes
#define PARTICLES_SIZE_SUM_( T, n, d )      + sizeof( T )
/// @brief Allocate device buffer for quantity
#define PARTICLES_ALLOC_( T, n, d )         n = gpu::device::malloc< T >( max_part );
/// @brief Free device buffer for quantity
#define PARTICLES_FREE_( T, n, d )          gpu::device::free( n );
/// @brief Swap quantity buffers between objects a and b
#define PARTICLES_SWAP_( T, n, d )          std::swap( a.n, b.n );
/// @brief Compile time checks on quantity type
#define PARTICLES_CHECK_TYPE_( T, n, d ) \
    static_assert( std::is_trivially_copyable_v< T >, \
        "Particle quantity '" #n "' must be trivially copyable" ); \
    static_assert( sizeof( T ) % 4 == 0, \
        "Particle quantity '" #n "' size must be a multiple of 4 bytes" );

namespace PARTICLES_NAMESPACE {

/**
 * @brief Implementation details (helper functions)
 *
 */
namespace particle_detail {

/**
 * @brief Checks if all (floating point) components of a value are finite
 *
 * @note Non floating point types (e.g. int, uint64_t, int3) are always valid
 */
__device__ inline bool finite( float  const v ) { return ::isfinite( v ); }
__device__ inline bool finite( double const v ) { return ::isfinite( v ); }
__device__ inline bool finite( float2 const v ) { return ::isfinite( v.x ) && ::isfinite( v.y ); }
__device__ inline bool finite( float3 const v ) { return ::isfinite( v.x ) && ::isfinite( v.y ) && ::isfinite( v.z ); }
__device__ inline bool finite( float4 const v ) { return ::isfinite( v.x ) && ::isfinite( v.y ) && ::isfinite( v.z ) && ::isfinite( v.w ); }
__device__ inline bool finite( double2 const v ) { return ::isfinite( v.x ) && ::isfinite( v.y ); }
__device__ inline bool finite( double3 const v ) { return ::isfinite( v.x ) && ::isfinite( v.y ) && ::isfinite( v.z ); }
template< class T >
__device__ inline bool finite( T const & ) { return true; }

/**
 * @brief Copies particle quantity data into a (packed) message buffer
 *
 * @note Data is copied as 32 bit words, so that it works with the 4 byte
 *       alignment of the packed message buffer.
 *
 * @warning Must be called by all threads in the block
 */
template< class T >
__device__ inline void pack_words( uint8_t * __restrict__ dst, T const * __restrict__ src, int const np ) {
    gpu::block::memcpy( reinterpret_cast< uint32_t * >( dst ),
                        reinterpret_cast< uint32_t const * >( src ),
                        np * ( sizeof( T ) / 4 ) );
}

/**
 * @brief Copies particle quantity data from a (packed) message buffer
 *
 * @warning Must be called by all threads in the block
 */
template< class T >
__device__ inline void unpack_words( T * __restrict__ dst, uint8_t const * __restrict__ src, int const np ) {
    gpu::block::memcpy( reinterpret_cast< uint32_t * >( dst ),
                        reinterpret_cast< uint32_t const * >( src ),
                        np * ( sizeof( T ) / 4 ) );
}

/**
 * @brief Detects if a type has a member named x / y / z
 */
template< class T, class = void >
struct has_x : std::false_type {};

template< class T >
struct has_x< T, std::void_t< decltype( std::declval< T & >().x ) > > : std::true_type {};

template< class T, class = void >
struct has_y : std::false_type {};

template< class T >
struct has_y< T, std::void_t< decltype( std::declval< T & >().y ) > > : std::true_type {};

template< class T, class = void >
struct has_z : std::false_type {};

template< class T >
struct has_z< T, std::void_t< decltype( std::declval< T & >().z ) > > : std::true_type {};

/**
 * @brief Checks the position inside the cell, if a quantity named `x` exists
 *
 * @details Checks that the .x / .y / .z components of `p.x` (when present)
 *          are in [-0.5, 0.5). This must be a template so that the
 *          `if constexpr` branches are discarded when `x` (or its components)
 *          do not exist; in a non-template function the discarded branches
 *          would still be compiled.
 *
 * @param p         Particle values
 * @param i         Particle index inside tile (for error message)
 * @param rank      MPI rank (for error message)
 * @param tile_idx  Tile index (for error message)
 * @return int      1 if the position is invalid, 0 otherwise
 */
template< class P >
__device__
inline int check_cell_position( P const & p, int const i, int const rank, int3 const tile_idx ) {
    int err = 0;
    if constexpr ( has_x< P >::value ) {
        using X = std::remove_cv_t< decltype( p.x ) >;
        if constexpr ( has_x< X >::value ) {
            if ( p.x.x < -0.5f || p.x.x >= 0.5f ) {
                printf( "[%d] [%d,%d,%d] Invalid x[%d].x position (%f), range = [-0.5,0.5[\n",
                    rank, tile_idx.x, tile_idx.y, tile_idx.z, i, double( p.x.x ) );
                err = 1;
            }
        }
        if constexpr ( has_y< X >::value ) {
            if ( p.x.y < -0.5f || p.x.y >= 0.5f ) {
                printf( "[%d] [%d,%d,%d] Invalid x[%d].y position (%f), range = [-0.5,0.5[\n",
                    rank, tile_idx.x, tile_idx.y, tile_idx.z, i, double( p.x.y ) );
                err = 1;
            }
        }
        if constexpr ( has_z< X >::value ) {
            if ( p.x.z < -0.5f || p.x.z >= 0.5f ) {
                printf( "[%d] [%d,%d,%d] Invalid x[%d].z position (%f), range = [-0.5,0.5[\n",
                    rank, tile_idx.x, tile_idx.y, tile_idx.z, i, double( p.x.z ) );
                err = 1;
            }
        }
    }
    return err;
}

} // namespace particle_detail

// Compile time checks on quantity types
PARTICLES_QUANTITIES( PARTICLES_CHECK_TYPE_ )

/**
 * @brief Values of a single particle (all quantities)
 *
 * @note Used to move particles between buffers, see `particles_view::load()`
 *       and `particles_view::store()`
 */
struct particle_t {
    /// @brief Particle position (cell index inside the tile)
    int3 ix;
    // Additional quantities
    PARTICLES_QUANTITIES( PARTICLES_DECL_VALUE_ )
};

/**
 * @brief Byte offsets of each quantity block inside a packed message
 *
 * @details Messages are packed as `np` cell indices, followed by `np`
 *          values of each of the additional quantities, in the order
 *          they are defined. Offsets are relative to the start of the
 *          message.
 */
struct packed_offsets {
    size_t ix;
    PARTICLES_QUANTITIES( PARTICLES_DECL_OFFSET_ )

    /**
     * @brief Construct a new packed offsets object
     *
     * @param offset_   Number of particles in the message before this group
     * @param total_    Total number of particles in the message
     */
    __host__ __device__
    explicit packed_offsets( size_t const offset_, uint32_t const total_ ) {
        /// @brief Size (bytes) of all previous quantities (single particle)
        [[maybe_unused]] size_t prev_ = sizeof( int3 );
        ix = offset_ * sizeof( int3 );
#define PARTICLES_SET_OFFSET_( T, n, d ) \
        n = offset_ * sizeof( T ) + total_ * prev_; prev_ += sizeof( T );
        PARTICLES_QUANTITIES( PARTICLES_SET_OFFSET_ )
#undef PARTICLES_SET_OFFSET_
    }
};

/**
 * @brief   View of a particle buffer (no memory management), to be passed to
 *          kernels
 *
 * @note    Declaring a function parameter as `func(particles_view p)` and calling
 *          the function with a `particles` object parameter will automatically
 *          cast the value to `particles_view`. This means that we will not be
 *          creating a full copy of the `particles` object and therefore data
 *          will not be destroyed when the function reaches the end.
 */
struct particles_view {

    /// @brief Global number of tiles
    uint3 global_ntiles;
    /// @brief Local number of tiles
    uint3 local_ntiles;
    /// @brief Tile grid size
    const uint3 tile_dims;
    /// @brief Start position of local tiles in global tile grid
    uint3 local_tile_start;

    /// @brief Number of particles in tile [local + edge tiles]
    int * tile_np;
    /// @brief Tile particle position on global array [local + edge tiles]
    int * tile_offset;

    /// @brief Particle position (cell index inside the tile)
    int3 *ix;
    // Additional quantities (pointers to device buffers)
    PARTICLES_QUANTITIES( PARTICLES_DECL_PTR_ )

    /// @brief Maximum number of particles in the buffer
    uint32_t max_part;

    /**
     * @brief Reads all quantities of a single particle
     *
     * @param idx_          Particle index in global buffer
     * @return particle_t   Particle values
     */
    __device__ __forceinline__
    particle_t load( int const idx_ ) const {
        particle_t p_;
        p_.ix = this -> ix[ idx_ ];
#define PARTICLES_LOAD_( T, n, d ) p_.n = this -> n[ idx_ ];
        PARTICLES_QUANTITIES( PARTICLES_LOAD_ )
#undef PARTICLES_LOAD_
        return p_;
    }

    /**
     * @brief Writes all quantities of a single particle
     *
     * @param idx_      Particle index in global buffer
     * @param p_        Particle values
     */
    __device__ __forceinline__
    void store( int const idx_, particle_t const & p_ ) const {
        this -> ix[ idx_ ] = p_.ix;
#define PARTICLES_STORE_( T, n, d ) this -> n[ idx_ ] = p_.n;
        PARTICLES_QUANTITIES( PARTICLES_STORE_ )
#undef PARTICLES_STORE_
    }

    /**
     * @brief Packs particle data into a message buffer
     *
     * @warning Must be called by all threads in the block
     *
     * @param buffer_   Message buffer (for this direction)
     * @param off_      Offsets inside message buffer
     * @param src_      Index of first particle to pack in global buffer
     * @param np_       Number of particles to pack
     */
    __device__
    void pack( uint8_t * __restrict__ buffer_, packed_offsets const & off_, int const src_, int const np_ ) const {
        particle_detail::pack_words( &buffer_[ off_.ix ], &( this -> ix[ src_ ] ), np_ );
#define PARTICLES_PACK_( T, n, d ) \
        particle_detail::pack_words( &buffer_[ off_.n ], &( this -> n[ src_ ] ), np_ );
        PARTICLES_QUANTITIES( PARTICLES_PACK_ )
#undef PARTICLES_PACK_
    }

    /**
     * @brief Unpacks particle data from a message buffer
     *
     * @warning Must be called by all threads in the block
     *
     * @param buffer_   Message buffer (for this direction)
     * @param off_      Offsets inside message buffer
     * @param dst_      Index of first particle in global buffer
     * @param np_       Number of particles to unpack
     */
    __device__
    void unpack( uint8_t const * __restrict__ buffer_, packed_offsets const & off_, int const dst_, int const np_ ) const {
        particle_detail::unpack_words( &( this -> ix[ dst_ ] ), &buffer_[ off_.ix ], np_ );
#define PARTICLES_UNPACK_( T, n, d ) \
        particle_detail::unpack_words( &( this -> n[ dst_ ] ), &buffer_[ off_.n ], np_ );
        PARTICLES_QUANTITIES( PARTICLES_UNPACK_ )
#undef PARTICLES_UNPACK_
    }

    /**
     * @brief Checks that all floating point values of a particle are finite
     *
     * @note Prints an error message for each invalid quantity
     *
     * @param idx_          Particle index in global buffer
     * @param rank_         MPI rank (for error message)
     * @param tile_idx_     Tile index (for error message)
     * @return int          1 if any invalid values were found, 0 otherwise
     */
    __device__
    int check_finite( int const idx_, int const rank_, int3 const tile_idx_ ) const {
        int err_ = 0;
#define PARTICLES_CHECK_FINITE_( T, n, d ) \
        if ( ! particle_detail::finite( this -> n[ idx_ ] ) ) { \
            printf( "[%d] [%d,%d,%d] Invalid " #n "[%d] value (not finite)\n", \
                rank_, tile_idx_.x, tile_idx_.y, tile_idx_.z, idx_ ); \
            err_ = 1; \
        }
        PARTICLES_QUANTITIES( PARTICLES_CHECK_FINITE_ )
#undef PARTICLES_CHECK_FINITE_
        return err_;
    }
};

/**
 * @brief Tiled 3D particle buffer
 *
 */
class particles {

    /// @brief Global number of tiles
    uint3 global_ntiles;
    /// @brief Local number of tiles
    uint3 local_ntiles;
    /// @brief Tile grid size
    const uint3 tile_dims;
    /// @brief Start position of local tiles in global tile grid
    uint3 local_tile_start;

    /// @brief Number of particles in tile [local + edge tiles]
    int * tile_np;
    /// @brief Tile particle position on global array [local + edge tiles]
    int * tile_offset;

    /// @brief Particle position (cell index inside the tile)
    int3 *ix;
    // Additional quantities (pointers to device buffers)
    PARTICLES_QUANTITIES( PARTICLES_DECL_PTR_ )

    /// @brief Maximum number of particles in the buffer
    uint32_t max_part;

    /// @brief Device variable for returning uint32 values
    gpu::device::var<uint32_t> dev_tmp_uint32;

    /// @brief Temporary storage for the device-wide scans of the tile counts
    ///        (see update_tile_info()) and of the incoming edge tile counts
    ///        (see irecv_msg())
    void * scan_tmp;
    /// @brief Size of scan_tmp (bytes)
    size_t scan_tmp_bytes;

    protected:

    /// @brief Global periodic boundaries
    int3 periodic;

    /// @brief Local node boundary type
    part3d::bnd_type local_bnd;

    /// @brief Outgoing particle data messages
    part3d::particle_message send;

    /// @brief Incoming particle data messages
    part3d::particle_message recv;

    /**
     * @brief Copies the number of incoming particles per message to the
     *        host, posts the particle data receives and sets the position of
     *        each incoming edge tile in the messages (sort.recv.offset)
     *
     * @param sort      Sort data, after exchange_np()
     * @param recv      Receive message object
     */
    void irecv_msg( part3d::particle_sort & sort, part3d::particle_message & recv );

    /**
     * @brief Packs the particles leaving the node (edge tiles of tmp) into
     *        the send message buffer and starts the sends
     *
     * @param tmp       Temporary buffer holding the particles leaving the
     *                  node in its edge tiles
     * @param sort      Sort data, after exchange_np()
     * @param send      Send message object
     */
    void isend_msg( particles & tmp, part3d::particle_sort & sort, part3d::particle_message & send );

    /**
     * @brief Unpacks received particle data into the local tiles
     *
     * @note Must be called after recv.wait()
     *
     * @param sort      Sort data
     * @param recv      Receive message object
     */
    void unpack_msg( part3d::particle_sort & sort, part3d::particle_message & recv );

    public:

    /// @brief Parallel partition
    const mpi::cart3d & parallel;

    /**
     * @brief Construct a new particles object
     *
     * @param global_ntiles     Global number of tiles
     * @param tile_dims         Tile size
     * @param max_part          Maximum number of particles
     * @param parallel          Parallel partition
     * @param periodic          Global periodic boundaries for particles
     */
    particles( const uint3 global_ntiles, const uint3 tile_dims, const uint32_t max_part,
               const mpi::cart3d & parallel, const int3 periodic ) :
        global_ntiles( global_ntiles ), tile_dims( tile_dims ), max_part( max_part ),
        periodic( periodic ),
        send( parallel, periodic ), recv( parallel, periodic ),
        parallel( parallel )
    {
        // Grid parameters
        if ( global_ntiles.x == 0 || global_ntiles.y == 0 || global_ntiles.z == 0 ) {
            util::fatal( "Invalid number of tiles: " + to_string(global_ntiles) );
        }

        if ( tile_dims.x == 0 || tile_dims.y == 0 || tile_dims.z == 0 ) {
            util::fatal( "Invalid tile dimensions: " + to_string(tile_dims) );
        }

        // Parallel partition and periodic boundaries
        char const axis[] = { 'x', 'y', 'z' };
        unsigned int const pdims[]  = { parallel.dims.x, parallel.dims.y, parallel.dims.z };
        unsigned int const ntiles[] = { global_ntiles.x, global_ntiles.y, global_ntiles.z };
        int const pper[] = { parallel.periodic.x, parallel.periodic.y, parallel.periodic.z };
        int const per[]  = { periodic.x, periodic.y, periodic.z };

        for( int i = 0; i < 3; i++ ) {
            if ( pdims[i] > ntiles[i] ) {
                util::fatal ( std::string( "Number of parallel nodes along " ) + axis[i] + " (" +
                             std::to_string( pdims[i] ) +
                             ") is larger than number of tiles along " + axis[i] + " (" +
                             std::to_string( ntiles[i] ) + ')');
            }
            if ( per[i] && ( ! pper[i] ) && ( pdims[i] > 1 ) ) {
                util::fatal( std::string( "Periodic boundaries (" ) + axis[i] +
                             ") on non-periodic parallel direction." );
            }
        }

        // Get local number of tiles and position on tile grid
        parallel.grid_local( global_ntiles, local_ntiles, local_tile_start );

        // Tile information: local and edge tiles
        const size_t bsize = part3d::all_tiles( local_ntiles );
        tile_np     = gpu::device::malloc<int>( bsize );
        tile_offset = gpu::device::malloc<int>( bsize );

        // Initially empty
        gpu::device::zero( tile_np, bsize );
        gpu::device::zero( tile_offset, bsize );

        // Temporary storage for the device-wide scans of the tile counts (local
        // and edge tiles, see update_tile_info()) and of the incoming edge tile
        // counts (edge tiles only, see irecv_msg())
        {
            size_t bytes_all = 0, bytes_msg = 0;
            gpu::check_err(
                cub::DeviceScan::ExclusiveSum( nullptr, bytes_all, (int *) nullptr, (int *) nullptr, (int) bsize ),
                "Unable to get temporary storage size for tile offset scan" );
            gpu::check_err(
                cub::DeviceScan::ExclusiveSum( nullptr, bytes_msg, (int *) nullptr, (int *) nullptr,
                    part3d::msg_tiles( local_ntiles ) ),
                "Unable to get temporary storage size for message offset scan" );
            scan_tmp_bytes = std::max( bytes_all, bytes_msg );
        }
        scan_tmp = gpu::device::malloc<char>( scan_tmp_bytes > 0 ? scan_tmp_bytes : 1 );

        // Particle data - cell
        ix = gpu::device::malloc<int3>( max_part );
        // Particle data - remaining quantities
        PARTICLES_QUANTITIES( PARTICLES_ALLOC_ )

        // Set local bnd values
        update_local_bnd();
    }

    /**
     * @brief Construct a new particles object, periodic boundaries taken from
     *        the parallel partition
     *
     * @param global_ntiles     Global number of tiles
     * @param tile_dims         Tile size
     * @param max_part          Maximum number of particles
     * @param parallel          Parallel partition
     */
    particles( const uint3 global_ntiles, const uint3 tile_dims, const uint32_t max_part,
               const mpi::cart3d & parallel ) :
        particles( global_ntiles, tile_dims, max_part, parallel, parallel.periodic ) {}

    /**
     * @brief Destroy the particles object
     */
    ~particles() {
        PARTICLES_QUANTITIES( PARTICLES_FREE_ )
        gpu::device::free( ix );

        gpu::device::free( tile_offset );
        gpu::device::free( tile_np );
        gpu::device::free( (char *) scan_tmp );
    }

    particles( const particles & ) = delete;
    particles( particles && ) = delete;
    particles & operator=( const particles & ) = delete;
    particles & operator=( particles && ) = delete;

    /**
     * @brief Returns a view of the particle buffer, to be passed to kernels
     */
    particles_view view() noexcept {
        return {
            global_ntiles,
            local_ntiles,
            tile_dims,
            local_tile_start,
            tile_np,
            tile_offset,
            ix,
            PARTICLES_QUANTITIES( PARTICLES_NAME_LIST_ )
            max_part
        };
    }

    /// @brief Tile particle offsets (device memory) [local + edge tiles]
    int * get_tile_offset() const noexcept { return tile_offset; }
    /// @brief Number of particles per tile (device memory) [local + edge tiles]
    int * get_tile_np() const noexcept { return tile_np; }
    /// @brief Temporary storage for the tile count scan (device memory), see update_tile_info()
    void * get_scan_tmp( size_t & bytes ) const noexcept { bytes = scan_tmp_bytes; return scan_tmp; }
    /// @brief Tile size
    uint3 get_tile_dims() const noexcept { return tile_dims; }
    /// @brief Local number of tiles
    uint3 get_local_ntiles() const noexcept { return local_ntiles; }
    /// @brief Start position of local tiles in global tile grid
    uint3 get_local_tile_start() const noexcept { return local_tile_start; }
    /// @brief Global number of tiles
    uint3 get_global_ntiles() const noexcept { return global_ntiles; }
    /// @brief Local grid size
    uint3 get_local_dims() const noexcept { return local_ntiles * tile_dims; }
    /// @brief Global grid size
    uint3 get_global_dims() const noexcept { return global_ntiles * tile_dims; }
    /// @brief Maximum number of particles in the buffer
    uint32_t get_max_part() const noexcept { return max_part; }
    /// @brief Parallel partition
    const mpi::cart3d & get_parallel() const noexcept { return parallel; }

    /**
     * @brief Sets the local node boundary types from the parallel partition
     *        and the global periodic boundaries
     */
    void update_local_bnd() {
        // Default to none
        local_bnd = part3d::bnd_t::none;

        // Get communication boundaries
        if ( part3d::shift_neighbor(-1, 0, 0, parallel, periodic) >= 0 ) local_bnd.x.lower = part3d::bnd_t::comm;
        if ( part3d::shift_neighbor(+1, 0, 0, parallel, periodic) >= 0 ) local_bnd.x.upper = part3d::bnd_t::comm;
        if ( part3d::shift_neighbor( 0,-1, 0, parallel, periodic) >= 0 ) local_bnd.y.lower = part3d::bnd_t::comm;
        if ( part3d::shift_neighbor( 0,+1, 0, parallel, periodic) >= 0 ) local_bnd.y.upper = part3d::bnd_t::comm;
        if ( part3d::shift_neighbor( 0, 0,-1, parallel, periodic) >= 0 ) local_bnd.z.lower = part3d::bnd_t::comm;
        if ( part3d::shift_neighbor( 0, 0,+1, parallel, periodic) >= 0 ) local_bnd.z.upper = part3d::bnd_t::comm;

        // Correct for local node periodic
        if ( periodic.x && parallel.dims.x == 1 )
            local_bnd.x.lower = local_bnd.x.upper = part3d::bnd_t::periodic;
        if ( periodic.y && parallel.dims.y == 1 )
            local_bnd.y.lower = local_bnd.y.upper = part3d::bnd_t::periodic;
        if ( periodic.z && parallel.dims.z == 1 )
            local_bnd.z.lower = local_bnd.z.upper = part3d::bnd_t::periodic;

        // Neighbors for particle data messages
        send.update_neighbors( parallel, periodic );
        recv.update_neighbors( parallel, periodic );
    }

    /**
     * @brief Local node boundary types
     */
    part3d::bnd_type get_local_bnd() const { return local_bnd; }

    /**
     * @brief Sets the global periodic boundaries for particles
     *
     * @param new_periodic  Periodic boundaries
     */
    void set_periodic( int3 new_periodic ) {
        char const axis[] = { 'x', 'y', 'z' };
        unsigned int const pdims[] = { parallel.dims.x, parallel.dims.y, parallel.dims.z };
        int const pper[] = { parallel.periodic.x, parallel.periodic.y, parallel.periodic.z };
        int const per[]  = { new_periodic.x, new_periodic.y, new_periodic.z };

        for( int i = 0; i < 3; i++ ) {
            if ( per[i] && ( ! pper[i] ) && ( pdims[i] > 1 ) ) {
                util::fatal( std::string( "particles::set_periodic() - Attempting to set periodic " ) + axis[i] +
                             " boundaries on non-periodic parallel direction." );
            }
        }

        periodic = new_periodic;
        update_local_bnd();
    }

    /**
     * @brief Global periodic boundaries for particles
     */
    int3 get_periodic( ) const { return periodic; }

    /**
     * @brief Sets the number of particles in all tiles to 0
     */
    void zero_np() {
        gpu::device::zero( tile_np, part3d::all_tiles( local_ntiles ) );
    }

    /**
     * @brief Grows the particle buffers, if necessary
     *
     * @warning Particle data is not copied, previous values, if any,
     *          are destroyed
     *
     * @param new_max   New buffer size. Will be rounded up to multiple
     *                  of 64k.
     */
    void grow_buffer( uint32_t new_max ) {
        if ( new_max > max_part ) {
            PARTICLES_QUANTITIES( PARTICLES_FREE_ )
            gpu::device::free( ix );

            // Grow in multiples 64k blocks
            max_part = roundup<65536>(new_max);

            ix = gpu::device::malloc<int3>( max_part );
            PARTICLES_QUANTITIES( PARTICLES_ALLOC_ )
        }
    }

    /**
     * @brief Swaps the particle data (and tile information) of two buffers
     *
     * @param a     Object a
     * @param b     Object b
     */
    friend void swap_buffers( particles & a, particles & b ) {
        std::swap( a.ix, b.ix );
        PARTICLES_QUANTITIES( PARTICLES_SWAP_ )

        std::swap( a.max_part, b.max_part );

        std::swap( a.tile_np,     b.tile_np );
        std::swap( a.tile_offset, b.tile_offset );
    }

    /**
     * @brief Total number of particles in the local node
     */
    uint32_t local_np(); // implemented in particles3d_impl.cuh

    /**
     * @brief Total number of particles in all nodes
     *
     * @param all   If true, the result is returned on all nodes, otherwise
     *              only on the root node (0 elsewhere)
     */
    uint64_t global_np( bool all = false ) {
        uint64_t local = local_np();
        if ( parallel.get_size() > 1 ) {
            if ( all ) {
                uint64_t global;
                parallel.allreduce( &local, &global, 1, mpi::sum );
                return global;
            } else {
                parallel.reduce( &local, 1, mpi::sum );
                if ( ! parallel.root() ) local = 0;
                return local;
            }
        }
        return local;
    }

    /**
     * @brief Maximum number of particles in a single (local) tile
     */
    uint32_t tile_np_max(); // implemented in particles3d_impl.cuh

    /**
     * @brief Local grid range (local cell coordinates, inclusive on both ends)
     */
    bounds_3d<uint32_t> local_range() const {
        uint3 const dims = get_local_dims();

        bounds_3d<uint32_t> range;
        range.x = bounds<uint32_t>( 0, dims.x - 1 );
        range.y = bounds<uint32_t>( 0, dims.y - 1 );
        range.z = bounds<uint32_t>( 0, dims.z - 1 );

        return range;
    }

    /**
     * @brief Checks particle buffer data for errors (debug only)
     *
     * @details In case of invalid particle data prints out an error message and aborts
     *          the program
     *
     * @param msg   Message to print in case of error
     * @param over  Amount of extra cell indices beyond the tile limits
     *              allowed (e.g. 1 before tile_sort())
     */
    void validate( std::string msg, int const over = 0 );

    /**
     * @brief Moves particles to the correct tiles
     *
     * @note Particles are only expected to have moved no more than 1 tile
     *       in each direction
     *
     * @note If the particle buffer is too small to hold all particles after
     *       the sort (including incoming particles and `extra` space), the
     *       buffer is grown and all particles are copied in a single pass
     *       (`copy_sorted()`, the buffers of `*this` and `tmp` are swapped).
     *       Otherwise only the particles that leave their tile (or need
     *       shifting) are moved (`copy_out()` / `copy_in()`).
     *
     * @note Particles leaving the local node are sent to the
     *       corresponding neighbor (up to 26), and particles from other nodes
     *       are added to the local tiles.
     *
     * @warning Collective operation, must be called by all parallel nodes.
     *
     * @param tmp       Temporary particle buffer (same tile grid as *this)
     * @param sort      Temporary sort data
     * @param extra     (optional) Additional space to add to each local
     *                  tile, leaving room for particles to be injected later
     * @param bnd_checked   (optional) The particles leaving their tiles have
     *                  already been tracked by the particle advance kernel
     *                  (see tile_exit() and part3d::tile_exit), so the sort
     *                  data is not reset and bnd_check() is skipped. Defaults
     *                  to false.
     */
    void tile_sort( particles & tmp, part3d::particle_sort & sort, const int * extra = nullptr,
        bool const bnd_checked = false );

    /**
     * @brief Prepares the sort data for tracking particles leaving their
     *        tiles inside a particle advance kernel
     *
     * @details Resets the sort data and returns the data the kernel needs to
     *          track the particles leaving their tiles (see
     *          part3d::tile_exit). The following tile_sort() must then be
     *          called with `bnd_checked = true`.
     *
     * @param sort      Temporary sort data (same object to be used in
     *                  tile_sort())
     * @return part3d::tile_exit_view   Tracking data, to be passed to the kernel
     */
    part3d::tile_exit_view tile_exit( part3d::particle_sort & sort ) {
        sort.reset();
        return part3d::tile_exit_view {
            sort.view(),
            tile_offset,
            make_int3( tile_dims.x, tile_dims.y, tile_dims.z ),
            local_bnd
        };
    }

    /**
     * @brief Moves particles to the correct tiles
     *
     * @warning Provided for debug only; temporary buffers are created and
     *          destroyed on every call.
     *
     * @param extra     (optional) Additional space to add to each local tile
     */
    void tile_sort( const int * extra = nullptr ) {
        // Create temporary buffers
        particles tmp( global_ntiles, tile_dims, max_part, parallel, periodic );
        part3d::particle_sort sort( local_ntiles, max_part, parallel, periodic );

        // Call sort routine
        tile_sort( tmp, sort, extra );
    }

    /**
     * @brief Size (in bytes) of a single particle
     *
     * @return size_t
     */
    __host__ __device__
    static constexpr size_t particle_size() {
        return sizeof( int3 ) PARTICLES_QUANTITIES( PARTICLES_SIZE_SUM_ );
    };

    /// @brief Byte offsets of each quantity block inside a packed message
    using packed_offsets = PARTICLES_NAMESPACE::packed_offsets;
};

/**
 * @brief   Checks which particles have left their tile and determines the
 *          new number of particles per tile (local and edge tiles)
 *
 * @note    First stage of a tile sort. Sets sort.npt (particles leaving each
 *          tile, per direction), sort.nidx / sort.idx (indices of particles
 *          leaving each tile) and sort.new_np (new number of particles per
 *          local tile, not including particles coming from other nodes, and
 *          number of particles going to each edge tile).
 *
 * @warning The sort counters must be zeroed before (particle_sort::reset())
 *
 * @param data          Particle data
 * @param sort          Sort data
 * @param local_bnd     Local node boundary types
 */
void bnd_check( particles_view data, part3d::particle_sort_view sort, part3d::bnd_type const local_bnd );

/**
 * @brief   Sets the tile offsets of a (temporary) particle buffer after the
 *          sort, leaving room for incoming / additional particles
 *
 * @note    Uses the new number of particles per tile from bnd_check(), the
 *          number of particles coming from other nodes (from
 *          particle_sort::exchange_np()) and the optional extra space per
 *          local tile. The number of particles in all tiles of `tmp` is set
 *          to 0.
 *
 * @param tmp       (out) Particle buffer that will hold the sorted data
 * @param sort      Sort data
 * @param dev_np    (tmp) Device variable used to return the total
 * @param scan_tmp  (tmp) Temporary storage for the scan
 * @param scan_bytes Size of scan_tmp (bytes), as returned by
 *                  cub::DeviceScan::ExclusiveSum() for the number of local
 *                  and edge tiles (see particles::get_scan_tmp())
 * @param extra     (optional) Additional space for each local tile, e.g. for
 *                  particles to be injected later
 * @return uint32_t Total number of particles (local and edge tiles)
 */
uint32_t update_tile_info( particles_view tmp, part3d::particle_sort & sort,
    gpu::device::var<uint32_t> & dev_np, void * scan_tmp, size_t scan_bytes,
    const int * extra = nullptr );

/**
 * @brief   Copies particles leaving their tile (and particles that need to
 *          be shifted) to the temporary buffer
 *
 * @note    Particles leaving the local node go to the edge tiles of `tmp`.
 *          Requires bnd_check() and update_tile_info( tmp, ... ).
 *
 * @param data      Particle data
 * @param tmp       Temporary particle buffer (has new offsets)
 * @param sort      Sort data
 * @param local_bnd Local node boundary types
 */
void copy_out( particles_view data, particles_view tmp, const part3d::particle_sort_view sort,
    part3d::bnd_type const local_bnd );

/**
 * @brief   Copies particles from the temporary buffer into their final
 *          positions in the particle buffer, after copy_out()
 *
 * @param data      Particle data
 * @param tmp       Temporary particle buffer
 */
void copy_in( particles_view data, particles_view tmp );

/**
 * @brief   Copies all particles to their correct tiles in another buffer
 *
 * @note    Requires bnd_check() and update_tile_info( tmp, ... ). Particles
 *          leaving the local node go to the edge tiles of `tmp`.
 *
 * @param data      Particle data
 * @param tmp       Temporary particle buffer (has new offsets)
 * @param sort      Sort data
 * @param local_bnd Local node boundary types
 */
void copy_sorted( particles_view data, particles_view tmp, const part3d::particle_sort_view sort,
    part3d::bnd_type const local_bnd );

} // namespace PARTICLES_NAMESPACE

#undef PARTICLES_DECL_VALUE_
#undef PARTICLES_DECL_PTR_
#undef PARTICLES_DECL_OFFSET_
#undef PARTICLES_NAME_LIST_
#undef PARTICLES_SIZE_SUM_
#undef PARTICLES_ALLOC_
#undef PARTICLES_FREE_
#undef PARTICLES_SWAP_
#undef PARTICLES_CHECK_TYPE_

#undef PARTICLES_QUANTITIES
#undef PARTICLES_NAMESPACE
