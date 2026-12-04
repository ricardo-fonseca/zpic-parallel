#pragma once

#include "../util/memory.cuh"
#include "../util/error.hpp"
#include "../core/vec_types.cuh"
#include "zdf.hpp"

#include <sstream>
#include <string>
#include <functional>

namespace grid {

template<class T>
struct flat2d_view {
    /// @brief Data buffer
    T * d_buffer;
    /// @brief Grid size
    uint2 grid_dims;
};

/**
 * @brief Deallocator for flat grid buffer
 * 
 * @tparam T 
 */
template< class T >
using flat2d_deleter = std::function< void( T * ) >;

/**
 * @brief Flat grid class with contiguous memory layout
 * 
 * @tparam T    grid datatype
 */
template <class T>
class flat2d{

    protected:

    /// @brief Grid size
    uint2 grid_dims;

    /// @brief Data buffer
    T * d_buffer;

    /// @brief Allocated buffer size (in elements), >= buffer_size()
    std::size_t capacity = 0;

    /// @brief Release function for d_buffer
    flat2d_deleter<T> release;

    public:

    /// @brief Object name
    std::string name = "flat_grid";
        
    /**
     * @brief Construct a new flat grid object
     * 
     * @param dims          Grid dimensions
     */
    flat2d( uint2 const dims ):
        grid_dims( dims ),
        d_buffer( nullptr ) {

        if ( dims.x == 0 || dims.y == 0 ) {
            util::fatal( "Invalid grid dimensions " + to_string(dims) );
        }

        // In this situation total capacity equals buffer size
        capacity = buffer_size();

        // Allocate main data buffer
        d_buffer = gpu::device::malloc<T>( capacity );

        // Set buffer release function
        release = []( T * ptr ) { gpu::device::free( ptr ); };
    }

    /**
     * @brief Move constructor
     *
     * @note Transfers ownership of the data buffer from `other`. After the
     *       move, `other` is left in a valid but empty state: its pointer is
     *       null so its destructor is a no-op.
     *
     * @param other     Source grid (will be left empty)
     */
    flat2d( flat2d && other ) noexcept :
        grid_dims( other.grid_dims ),
        d_buffer( other.d_buffer ),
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
     * @note The capacity parameter allows using a data buffer larger than
     *       grid_dims.y * grid_dims.x, so the buffer can be used with
     *       libraries requiring some additional space (in particular, cuFFT
     *       in-place transforms). The grid takes ownership of the buffer.
     *
     * @param dims              Grid dimensions
     * @param source            Pre-allocated buffer
     * @param capacity          Capacity of pre-allocated buffer (number of elements)
     * @param release           Buffer release function (called when flat object is destroyed)
     *
     */
    flat2d( uint2 const dims, T * source, size_t capacity, flat2d_deleter<T> release ) :
        grid_dims( dims ),
        d_buffer( source ),
        capacity( capacity ),
        release( std::move( release ) )
        {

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
     * @brief Destroy the flat grid object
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
     * @brief Returns a view of the flat grid
     * 
     * @return flat2d_view<T> 
     */
    flat2d_view<T> view() noexcept {
        return { 
            d_buffer, 
            grid_dims
        };
    }

    /**
     * @brief Returns a read-only view of the flat grid
     * 
     * @note const qualified so that a const flat grid can still hand a view
     *       to a read-only kernel. view() stays non-const: handing out a
     *       mutable view is a mutating operation on the grid.
     * 
     * @return flat2d_view<const T> 
     */
    flat2d_view<const T> cview() const noexcept {
        return { 
            d_buffer, 
            grid_dims
        };
    }

    /**
     * @brief Get a pointer to the data buffer
     * 
     * @return T* 
     */
    T* data() const noexcept { return d_buffer; }

    /**
     * @brief Get the grid dimensions
     * 
     * @return uint2 
     */
    uint2 get_grid_dims() const noexcept { return grid_dims; }

    /**
     * @brief Buffer size
     * 
     * @return total size of data buffers (in elements)
     */
    std::size_t buffer_size() const noexcept {
        return static_cast<std::size_t>( grid_dims.y ) * grid_dims.x;
    };

    /**
     * @brief Stream extraction
     * 
     * @param os 
     * @param obj 
     * @return std::ostream& 
     */
    friend std::ostream& operator<<(std::ostream& os, const flat2d<T>& obj) {
        return os << obj.name << '{' << obj.grid_dims << '}';
    }

    /**
     * @brief zero device data on a grid grid
     * 
     */
    void zero( ) {
        gpu::device::zero( d_buffer, buffer_size() );
    };

    /**
     * @brief Sets data to a constant value
     * 
     * @param val       Value
     */
    void set( T const & val ){
        gpu::device::set( d_buffer, buffer_size(), val );
    };

    /**
     * @brief Adds another grid object on top of local object
     * 
     * @param rhs         Other object to add
     */
    void add( const flat2d<T> &rhs ) {
        if ( rhs.grid_dims != grid_dims ) {
            std::ostringstream msg;
            msg << "add(): incompatible grid sizes (" << name << ": " << grid_dims
                << " vs " << rhs.name << ": " << rhs.grid_dims << ')';
            util::fatal(msg.str());
        }
        
        gpu::device::add( d_buffer, rhs.d_buffer, buffer_size() );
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
     * @brief Save grid values to disk
     * 
     * @param filename      Output file name (includes path)
     */
    void save( std::string filename ) {
        uint64_t dims[2] = { grid_dims.x, grid_dims.y };

        T * h_buffer = gpu::host::malloc<T>( buffer_size() );
        gpu::device::memcpy_tohost( h_buffer, d_buffer, buffer_size() );

        zdf::save_grid( h_buffer, 2, dims, name, filename );

        gpu::host::free( h_buffer );
    }

    /**
     * @brief Save grid values to disk with full metadata
     * 
     * @param info      Grid metadata
     * @param iter      Iteration value
     * @param path      File path
     */
    void save( zdf::grid_info &info, const zdf::iteration &iter, const std::string & path ) {
        // Fill in grid dimensions
        info.ndims = 2;
        info.count[0] = grid_dims.x;
        info.count[1] = grid_dims.y;

        T * h_buffer = gpu::host::malloc<T>( buffer_size() );
        gpu::device::memcpy_tohost( h_buffer, d_buffer, buffer_size() );

        zdf::save_grid<T>( h_buffer, info, iter, path );

        gpu::host::free( h_buffer );
    }
};

}
