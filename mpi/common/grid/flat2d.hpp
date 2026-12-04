#pragma once

#include "../util/memory.hpp"
#include "../parallel/partition.hpp"
#include "../core/vec_types.hpp"
#include "zdf.hpp"

#include <sstream>
#include <string>
#include <functional>

namespace grid {

/**
 * @brief Deallocator for flat grid buffer
 * 
 * @tparam T 
 */
template< class T >
using flat2d_deleter = std::function< void( T * ) >;

/**
 * @brief Flat grid class with contiguous memory layout in an parallel partition
 * 
 * @tparam T    grid datatype
 */
template <class T>
class flat2d{

    protected:

    /// @brief Parallel partition
    const mpi::cart2d & part;

    /// @brief Local grid size
    uint2 local_dims;

    /// @brief Start position of local grid on global grid
    uint2 local_start;

    /// @brief Consider local boundaries periodic
    int2 local_periodic;

    /// @brief Data buffer
    T * d_buffer;

    /// @brief Global grid size
    uint2 global_dims;

    /// @brief Allocated buffer size (in elements), >= buffer_size()
    std::size_t capacity = 0;

    /// @brief Release function for d_buffer
    flat2d_deleter<T> release;

    public:

    /// @brief Object name
    std::string name ="flat_grid";
        
    /**
     * @brief Construct a new basic grid object
     * 
     * @note The granularity parameter controls how the the is split over multiple parallel domains.
     *       The local grid size will always be a multiple of this parameter.
     * 
     * @param global_dims   Global grid dimensions
     * @param gc            Number of guard cells
     * @param part          Parallel partition
     * @param granularity   Granularity for splitting grid across parallel nodes
     */
    flat2d( uint2 const global_dims, const mpi::cart2d & part, 
        uint2 const granularity = {1,1} ):
        part( part ),
        d_buffer( nullptr ), 
        global_dims( global_dims ) {
        
        if ( global_dims.x == 0 || global_dims.y == 0 ) {
            util::fatal( "Invalid global grid dimension " + to_string(global_dims) );
        }
        
        /// @brief global number of chunks
        auto global_chunks = global_dims / granularity;

        if ( global_chunks.x * granularity.x != global_dims.x || global_chunks.y * granularity.y != global_dims.y  ) {
            util::fatal(
                 "Invalid granularity " + to_string(granularity) +
                 ", the global_dims do not divide evenly by this value." );
        }
        
        /// @brief local number of chunks
        uint2 local_chunks;
        
        /// @brief position offset of local chunks on global grid
        uint2 local_chunk_offset;

        // Get local number of chunks and local offset
        part.grid_local( global_chunks, local_chunks, local_chunk_offset );

        // Set local grid size and position on global grid
        local_dims = local_chunks * granularity;
        local_start = local_chunk_offset * granularity;

        // Get local periodic flag
        local_periodic.x = part.periodic.x && (part.dims.x == 1);
        local_periodic.y = part.periodic.y && (part.dims.y == 1);

        // In this situation total capacity equals buffer size
        capacity = buffer_size();

        // Allocate main data buffer
        d_buffer = memory::malloc<T>( capacity );

        // Set buffer release function
        release = []( T * ptr ) { memory::free( ptr ); };
    }

    /**
     * @brief Move constructor
     *
     * @note Transfers ownership of the data buffer and message buffers from
     *       `other`. After the move, `other` is left in a valid but empty
     *       state: its pointers are null so its destructor is a no-op.
     *
     * @param other     Source grid (will be left empty)
     */
    flat2d( flat2d && other ) noexcept :
        part( other.part ),
        local_dims( other.local_dims ),
        local_start( other.local_start ),
        local_periodic( other.local_periodic ),
        d_buffer( other.d_buffer ),
        global_dims( other.global_dims ),
        capacity( other.capacity ),
        release( std::move( other.release ) ),
        name( std::move( other.name ) ) {
            
        // Leave `other` in a destructible but empty state.
        other.d_buffer       = nullptr;
        other.capacity       = 0;
        other.release        = nullptr;
    }

    /**
     * @brief Construct a new flat object from pre-allocated buffer
     * 
     * @warning The routine does not validate if the grid is consistent across
     *          the parallel domain
     *
     * @note The capacity parameter allows using data buffers larger than
     *       local_dims.y * local_dims.x, so the buffer can be used with
     *       libraries requiring some additional space (in particular, FFTW).
     *       The grid takes ownership of the buffer.
     * 
     * @param global_dims       Global grid dimensions
     * @param local_dims        Local grid dimensions
     * @param local_start       Start position of local grid
     * @param part              Parallel partition
     * @param source            Pre-allocated buffer
     * @param capacity          Capacity of pre-allocated buffer (number of elements)
     * @param release           Buffer release function (called when flat object is destroyed)
     *
     */
    flat2d( uint2 const global_dims, uint2 const local_dims, uint2 const local_start, const mpi::cart2d & part, 
        T * source, size_t capacity, flat2d_deleter<T> release ) :
        part( part ),
        local_dims ( local_dims ),
        local_start ( local_start ),
        d_buffer( source ),
        global_dims( global_dims ),
        capacity( capacity ),
        release( std::move( release ) )
        {

        // Get local periodic flag
        local_periodic.x = part.periodic.x && (part.dims.x == 1);
        local_periodic.y = part.periodic.y && (part.dims.y == 1);

        // Check source pointer
        if ( source == nullptr ) {
            util::fatal("Invalid source pointer");
        }

        // Check capacity
        if ( capacity < buffer_size() ) {
            util::fatal( "Provided capacity for flat2d<> grid is too small, "
                        "must be at least " + std::to_string(buffer_size()) + " elements");
        }
    }

    /**
     * @brief Destroy the basic grid object
     * 
     * @note Calls the buffer release function
     */
    ~flat2d() {
        if ( d_buffer != nullptr && release ) release( d_buffer );
    }

    /**
     * @brief Delete default copy constructor
     * 
     */
    flat2d(const flat2d&) = delete;

    /**
     * @brief Delete default copy constructor
     * 
     */
    flat2d& operator=(const flat2d&) = delete;

    /**
     * @brief Get a pointer to the data buffer
     * 
     * @return T* 
     */
    T* data() const noexcept { return d_buffer; }

    /**
     * @brief Get the global dims object
     * 
     * @return uint2 
     */
    uint2 get_global_dims() const noexcept { return global_dims; }

    /**
     * @brief Get the local dims object
     * 
     * @return uint2 
     */
    uint2 get_local_dims() const noexcept { return local_dims; }

    /**
     * @brief Get the local pos object
     * 
     * @return uint2 
     */
    uint2 get_local_start() const noexcept { return local_start; }

    /**
     * @brief Get the part object
     * 
     * @return const Partition& 
     */
    const mpi::cart2d & get_part() const noexcept { return  part; }

    /**
     * @brief Buffer size
     * 
     * @return total size of data buffers (in elements)
     */
    std::size_t buffer_size() const noexcept {
        return static_cast<std::size_t>( local_dims.y ) * local_dims.x;
    };

    /**
     * @brief Stream extraction
     * 
     * @param os 
     * @param obj 
     * @return std::ostream& 
     */
    friend std::ostream& operator<<(std::ostream& os, const flat2d<T>& obj) {
        return os << obj.name << '{'
           << "local: " << obj.local_dims
           << ", start: " << obj.local_start
           << ", global: " << obj.global_dims
           << '}';
    }

    /**
     * @brief zero device data on a grid grid
     * 
     */
    void zero( ) {
        memory::zero( d_buffer, buffer_size() );
    };

    /**
     * @brief Sets data to a constant value
     * 
     * @param val       Value
     */
    void set( T const & val ){
        #pragma omp parallel for
        for( size_t i = 0; i < buffer_size(); i++ ) {
            d_buffer[i] = val;
        }
    };

    /**
     * @brief Adds another grid object on top of local object
     * 
     * @param rhs         Other object to add
     */
    void add( const flat2d<T> &rhs ) {
        if ( rhs.local_dims != local_dims ) {
            std::ostringstream msg;
            msg << "add(): incompatible grid sizes (" << name << ": " << local_dims
                      << " vs " << rhs.name << ": " << rhs.local_dims << ')';
            util::fatal(msg.str());
        }
        
        size_t const size = buffer_size( );
        #pragma omp parallel for
        for( size_t i = 0; i < size; i++ ) d_buffer[i] += rhs.d_buffer[i];
    };

    /**
     * @brief Operator +=
     * 
     * @param rhs           Other grid to add
     * @return flat<T>& 
     */
    flat2d<T>& operator+=(const flat2d<T>& rhs) {
        add( rhs );
        return *this;
    }

    /**
     * @brief Transpose the grid
     * 
     * @note The operation requires a temporary buffer that must be at least
     *       local_dim.x * local_dim.y size
     * 
     * @param send_buffer   Temporary buffer for transpose operation
     */
    void transpose( T * send_buffer) {
        // Check parallel partition
        if ( part.dims.x != 1 ) {
            util::fatal( "only 1D parallel partitions along y are supported" );
        }

        if ( local_dims.x % part.dims.y != 0 ) {
            util::fatal( "The x dimension must divide evenly by the number of y parallel nodes" );
        }

        int2 block_dims = make_int2( local_dims.x / part.dims.y, local_dims.y );
        std::size_t block_size = static_cast<std::size_t> ( block_dims.x ) * block_dims.y;

        // Transpose data and pack send message buffer
        const T* __restrict__ data = &d_buffer[ 0 ];
        for( int p = 0; p < part.dims.y; p++ ) {
            // The loop order is optimized for the memory writes to be contiguous
            for( int ix = 0; ix < block_dims.x; ix++ ) {
                for( int iy = 0; iy < block_dims.y; iy++ ) {
                    send_buffer[ p * block_size + ix * block_dims.y + iy ] = 
                        data[ iy * local_dims.x + ( p * block_dims.x + ix ) ];
                }
            }
        }

        // Reshape grid - only grid parameters are modified, the data buffer remains unchanged
        local_start.y = (local_start.y * global_dims.x ) / global_dims.y;
        global_dims = { global_dims.y, global_dims.x };
        local_dims  = make_uint2( global_dims.x, block_dims.x );       

        // Prepare receive MPI type
        MPI_Datatype tmp_type, recv_type;
        MPI_Type_vector( block_dims.x, block_dims.y, local_dims.x, mpi::data_type<T>(), &tmp_type);
        MPI_Type_create_resized( tmp_type, 0, block_dims.y * sizeof(T), &recv_type );
        MPI_Type_free( &tmp_type );
        MPI_Type_commit( &recv_type );
        
        // Exchange data and unpack
        auto * __restrict__ out_data = & d_buffer[ 0 ];
        MPI_Alltoall( 
            send_buffer, block_size, mpi::data_type<T>(), 
            out_data, 1, recv_type, 
            part.get_comm()
        );

        // Free receive type
        MPI_Type_free( &recv_type );
    }

    /**
     * @brief Transpose the data
     * 
     * @note Guard cells are not correct after transpose, if required call
     *       copy_to_gc().
     * 
     */
    void transpose() {
        T* tmp = memory::malloc<T>( buffer_size() );
        transpose( tmp );
        memory::free( tmp );
    }

    /**
     * @brief Save grid values to disk
     * 
     * @param filename      Output file name (includes path)
     */
    void save( std::string filename ) {
        uint64_t global[2] = { global_dims.x, global_dims.y };
        uint64_t start[2]  = { local_start.x, local_start.y };
        uint64_t local[2]  = { local_dims.x, local_dims.y };

        zdf::save_grid( d_buffer, 2, global, start, local, name, filename, part.get_comm() );
    }

    /**
     * @brief Save grid values to disk with full metadata
     * 
     * @param info      Grid metadata
     * @param iter      Iteration value
     * @param path      File path
     */
    void save( zdf::grid_info &info, const zdf::iteration &iter, const std::string & path ) {
        // Fill in global grid dimensions
        info.ndims = 2;
        info.count[0] = global_dims.x;
        info.count[1] = global_dims.y;

        // Information on local chunk of grid data
        zdf::chunk chunk;
        chunk.count[0] = local_dims.x;
        chunk.count[1] = local_dims.y;
        chunk.start[0] = local_start.x;
        chunk.start[1] = local_start.y;
        chunk.stride[0] = chunk.stride[1] = 1;
        chunk.data = d_buffer;

        zdf::save_grid<T>( chunk, info, iter, path, part.get_comm() );
    }
};

}