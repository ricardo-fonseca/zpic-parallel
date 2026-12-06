#pragma once

/**
 * @file particles.hpp
 * @brief Tiled 3D particle buffer (development version)
 *
 * @details Concrete version of the 3D particle class, with fixed quantities:
 *
 *              int3   ix  - Cell index inside the tile
 *              float3 x   - Position inside the cell, normalized to the cell
 *                           size, in [-0.5, 0.5)
 *              float3 u   - Generalized velocity
 *
 *          Developed here first (step 2) and turned into the generic
 *          (PARTICLES_QUANTITIES based) common/part/particles3d_common.hpp
 *          afterwards. To make that step mechanical, code that does not need
 *          a specific quantity goes through particle_t / load() / store()
 *          (and, later, pack() / unpack()) instead of using ix / x / u.
 *
 *          Particles are stored per tile; tile_offset[] / tile_np[] hold the
 *          position and number of particles of each tile. These arrays also
 *          hold the edge tiles (see part_tiles3d.cuh), used for particles
 *          leaving the local node, plus one extra element so that the
 *          exclusive scan of the tile counts also gives the total.
 */

#include <cstdint>
#include <string>

#include "parallel/partition.hpp"
#include "core/vec_types.cuh"
#include "core/bounds.hpp"
#include "core/gpu.cuh"
#include "util/memory.cuh"
#include "util/math.hpp"

#include "bnd_type3d.hpp"
#include "part_tiles3d.cuh"
#include "sort3d.hpp"
#include "message3d.hpp"

namespace part3d {

/**
 * @brief Values of a single particle (all quantities)
 *
 * @note Used to move particles between buffers, see `particles_view::load()`
 *       and `particles_view::store()`
 */
struct particle_t {
    /// @brief Cell index inside the tile
    int3 ix;
    /// @brief Position inside the cell, normalized to the cell size, [-0.5,0.5)
    float3 x;
    /// @brief Generalized velocity
    float3 u;
};

/**
 * @brief Byte offsets of each quantity block inside a packed message
 *
 * @details Messages are packed as `np` cell indices, followed by `np`
 *          positions and `np` velocities, where `np` is the total number of
 *          particles in the message. Offsets are relative to the start of
 *          the message.
 */
struct packed_offsets {
    size_t ix;
    size_t x;
    size_t u;

    /**
     * @brief Construct a new packed offsets object
     * 
     * @param offset_   Number of particles in the message before this group
     * @param total_    Total number of particles in the message
     */
    __host__ __device__
    explicit packed_offsets( size_t const offset_, uint32_t const total_ ) {
        ix = offset_ * sizeof( int3 );
        x  = offset_ * sizeof( float3 ) + total_ * sizeof( int3 );
        u  = offset_ * sizeof( float3 ) + total_ * ( sizeof( int3 ) + sizeof( float3 ) );
    }
};

namespace detail {

/**
 * @brief Copies particle quantity data into / from a (packed) message buffer
 * 
 * @note Data is copied as 32 bit words, so that it works with the 4 byte
 *       alignment of the packed message buffer.
 * 
 * @warning Must be called by all threads in the block
 */
template< class T >
__device__ inline void pack_words( uint8_t * __restrict__ dst, T const * __restrict__ src, int const np ) {
    static_assert( sizeof( T ) % 4 == 0, "particle quantities must be a multiple of 4 bytes" );
    gpu::block::memcpy( reinterpret_cast< uint32_t * >( dst ),
                        reinterpret_cast< uint32_t const * >( src ),
                        np * ( sizeof( T ) / 4 ) );
}

template< class T >
__device__ inline void unpack_words( T * __restrict__ dst, uint8_t const * __restrict__ src, int const np ) {
    static_assert( sizeof( T ) % 4 == 0, "particle quantities must be a multiple of 4 bytes" );
    gpu::block::memcpy( reinterpret_cast< uint32_t * >( dst ),
                        reinterpret_cast< uint32_t const * >( src ),
                        np * ( sizeof( T ) / 4 ) );
}

} // namespace detail

/**
 * @brief View of a particle buffer (no memory management), to be passed to
 *        kernels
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

    /// @brief Cell index inside the tile
    int3   * ix;
    /// @brief Position inside the cell
    float3 * x;
    /// @brief Generalized velocity
    float3 * u;

    /// @brief Maximum number of particles in the buffer
    uint32_t max_part;

    /**
     * @brief Loads all values of particle `idx`
     */
    __device__ __forceinline__
    particle_t load( int const idx ) const {
        particle_t p;
        p.ix = ix[ idx ];
        p.x  = x[ idx ];
        p.u  = u[ idx ];
        return p;
    }

    /**
     * @brief Stores all values of particle `idx`
     */
    __device__ __forceinline__
    void store( int const idx, particle_t const & p ) const {
        ix[ idx ] = p.ix;
        x[ idx ]  = p.x;
        u[ idx ]  = p.u;
    }

    /**
     * @brief Packs particle data into a message buffer
     * 
     * @warning Must be called by all threads in the block
     * 
     * @param buffer_   Message buffer (for this direction)
     * @param off_      Offsets inside message buffer
     * @param src_      Index of first particle in this buffer
     * @param np_       Number of particles to pack
     */
    __device__
    void pack( uint8_t * __restrict__ buffer_, packed_offsets const & off_, int const src_, int const np_ ) const {
        detail::pack_words( &buffer_[ off_.ix ], &ix[ src_ ], np_ );
        detail::pack_words( &buffer_[ off_.x  ], &x[ src_ ],  np_ );
        detail::pack_words( &buffer_[ off_.u  ], &u[ src_ ],  np_ );
    }

    /**
     * @brief Unpacks particle data from a message buffer
     * 
     * @warning Must be called by all threads in the block
     * 
     * @param buffer_   Message buffer (for this direction)
     * @param off_      Offsets inside message buffer
     * @param dst_      Index of first particle in this buffer
     * @param np_       Number of particles to unpack
     */
    __device__
    void unpack( uint8_t const * __restrict__ buffer_, packed_offsets const & off_, int const dst_, int const np_ ) const {
        detail::unpack_words( &ix[ dst_ ], &buffer_[ off_.ix ], np_ );
        detail::unpack_words( &x[ dst_ ],  &buffer_[ off_.x  ], np_ );
        detail::unpack_words( &u[ dst_ ],  &buffer_[ off_.u  ], np_ );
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

    /// @brief Cell index inside the tile
    int3   * ix;
    /// @brief Position inside the cell
    float3 * x;
    /// @brief Generalized velocity
    float3 * u;

    /// @brief Maximum number of particles in the buffer
    uint32_t max_part;

    /// @brief Device variable for returning uint32 values
    gpu::device::var<uint32_t> dev_tmp_uint32;

    /// @brief Temporary storage for the device-wide scan of the tile counts
    ///        (see update_tile_info())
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
    void irecv_msg( particle_sort & sort, part3d::particle_message & recv );

    /**
     * @brief Packs the particles leaving the node (edge tiles of tmp) into
     *        the send message buffer and starts the sends
     * 
     * @param tmp       Temporary buffer holding the particles leaving the
     *                  node in its edge tiles
     * @param sort      Sort data, after exchange_np()
     * @param send      Send message object
     */
    void isend_msg( particles & tmp, particle_sort & sort, part3d::particle_message & send );

    /**
     * @brief Unpacks received particle data into the local tiles
     * 
     * @note Must be called after recv.wait()
     * 
     * @param sort      Sort data
     * @param recv      Receive message object
     */
    void unpack_msg( particle_sort & sort, part3d::particle_message & recv );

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
               const mpi::cart3d & parallel, const int3 periodic );

    /**
     * @brief Construct a new particles object, periodic boundaries taken from
     *        the parallel partition
     */
    particles( const uint3 global_ntiles, const uint3 tile_dims, const uint32_t max_part,
               const mpi::cart3d & parallel ) :
        particles( global_ntiles, tile_dims, max_part, parallel, parallel.periodic ) {}

    /**
     * @brief Destroy the particles object
     */
    ~particles();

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
            ix, x, u,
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
    void update_local_bnd();

    /**
     * @brief Local node boundary types
     */
    part3d::bnd_type get_local_bnd() const { return local_bnd; }

    /**
     * @brief Sets the global periodic boundaries for particles
     *
     * @param new_periodic  Periodic boundaries
     */
    void set_periodic( int3 new_periodic );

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
     * @warning Particle data is discarded
     *
     * @param new_max   New maximum number of particles
     */
    void grow_buffer( uint32_t new_max );

    /**
     * @brief Swaps the particle data (and tile information) of two buffers
     */
    friend void swap_buffers( particles & a, particles & b );

    /**
     * @brief Total number of particles in the local node
     */
    uint32_t local_np();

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
    uint32_t tile_np_max();

    /**
     * @brief Checks particle buffer data for errors (debug only)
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
     *       the sort (including `extra` space), the buffer is grown and all
     *       particles are copied in a single pass (`copy_sorted()`, the
     *       buffers of `*this` and `tmp` are swapped). Otherwise only the
     *       particles that leave their tile (or need shifting) are moved
     *       (`copy_out()` / `copy_in()`).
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
     */
    void tile_sort( particles & tmp, particle_sort & sort, const int * extra = nullptr );

    /**
     * @brief Moves particles to the correct tiles
     *
     * @warning Provided for debug only; temporary buffers are created and
     *          destroyed on every call.
     *
     * @param extra     (optional) Additional space to add to each local tile
     */
    void tile_sort( const int * extra = nullptr );

    /**
     * @brief Size of a single particle (all quantities), in bytes
     */
    __host__ __device__
    static constexpr size_t particle_size() {
        return sizeof( int3 ) + sizeof( float3 ) + sizeof( float3 );
    }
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
void bnd_check( particles_view data, particle_sort_view sort, part3d::bnd_type const local_bnd );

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
uint32_t update_tile_info( particles_view tmp, particle_sort & sort, 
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
void copy_out( particles_view data, particles_view tmp, const particle_sort_view sort,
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
void copy_sorted( particles_view data, particles_view tmp, const particle_sort_view sort,
    part3d::bnd_type const local_bnd );

}
