#pragma once

#include <array>

#include "mpi.hpp"
#include "../core/vec_types.cuh"
#include "../core/dims.hpp"

namespace mpi {

namespace detail {

/**
 * @brief Splits `global` items (e.g. tiles) along one direction over
 *        `nparts` partitions
 *
 * @note If `nparts` does not divide `global` evenly, the first
 *       `global % nparts` partitions get one additional item. All parallel
 *       partitions (cart2d, cart3d) use this function, so that grids are
 *       split the same way in all of them.
 *
 * @param global    Global number of items
 * @param nparts    Number of partitions along this direction
 * @param coord     Partition coordinate along this direction, in [0, nparts)
 * @param size      (out) Local number of items
 * @param start     (out) Position of the first local item in the global range
 */
inline void split( unsigned int const global, unsigned int const nparts, int const coord,
    unsigned int & size, unsigned int & start ) {

    unsigned int const c = coord;
    unsigned int const q = global / nparts;
    unsigned int const r = global % nparts;

    size  = q + ( ( c < r ) ? 1 : 0 );
    start = c * q + ( ( c < r ) ? c : r );
}

/**
 * @brief Coordinate of a neighbor along one direction
 *
 * @param coord     Neighbor coordinate, may be outside [0, n) by one
 * @param n         Number of partitions along this direction
 * @param periodic  Periodic partition along this direction
 * @return int      Neighbor coordinate (wrapped if periodic), or -1 if there
 *                  is no neighbor in this direction
 */
inline int neighbor_coord( int coord, unsigned int const n, int const periodic ) {
    if ( periodic ) {
        if ( coord < 0 ) coord += n;
        if ( coord >= static_cast<int>(n) ) coord -= n;
    }
    return ( coord >= 0 && coord < static_cast<int>(n) ) ? coord : -1;
}

} // namespace detail

/**
 * @brief Cartesian parallel partition, common part
 *
 * @note Holds the MPI cartesian communicator and the operations that do not
 *       depend on the dimension of the partition. Use cart2d or cart3d
 *       instead, this class cannot be instantiated on its own.
 */
class cart {
    protected:

    /// @brief MPI Communicator
    MPI_Comm comm;

    /// @brief Partition size
    int size;

    /// @brief Local rank
    int rank;

    /**
     * @brief Creates the MPI cartesian communicator
     *
     * @note Ranks are not reordered, so ranks in the partition communicator
     *       are the same as in MPI_COMM_WORLD. MPI assigns coordinates in
     *       row-major order (x varies slowest).
     *
     * @param ndims     Number of dimensions (2 or 3)
     * @param dims      Partition dimensions (only the first ndims are used)
     * @param periods   Periodicity (only the first ndims are used)
     */
    cart( int const ndims, std::array<unsigned int, 3> const dims,
          std::array<int, 3> const periods ) : comm( MPI_COMM_NULL ) {

        // Check if MPI has been initialized
        int flag; MPI_Initialized( &flag );

        if ( ! flag ) {
            std::cerr << "(*fatal*) Unable to create partition object, MPI has not been initialized\n"
                         "(*fatal*) aborting...\n";
            std::exit(1);
        }

        // Get communicator size
        size = mpi::size( MPI_COMM_WORLD );

        // Check dimensions
        char const axis[] = { 'x', 'y', 'z' };
        unsigned int total = 1;
        for( int i = 0; i < ndims; i++ ) {
            if ( dims[i] < 1 )
                util::fatal( std::string( "Invalid partition dims." ) + axis[i] +
                             " = " + std::to_string( dims[i] ) );
            total *= dims[i];
        }

        if ( total != (unsigned) size ) {
            if ( mpi::root() ) {
                std::cerr << "(*fatal*) Partition size (" << total << ") and number of MPI parallel nodes (" << size << ") don't match\n"
                          << "(*fatal*) aborting...\n";
            }
            mpi::abort(1);
        }

        int _dims[3], _periods[3];
        for( int i = 0; i < ndims; i++ ) {
            _dims[i] = dims[i];
            _periods[i] = periods[i];
        }

        // Create partition
        if ( MPI_Cart_create(MPI_COMM_WORLD, ndims, _dims, _periods, 0, &comm ) != MPI_SUCCESS ) {
            util::fatal("Unable to create cartesian topology");
        }

        // Get rank
        rank = mpi::rank( comm );
    }

    /**
     * @brief Move-construct a cart object
     *
     * @note Leaves `other` in a valid but empty state (its destructor becomes
     *       a no-op, since MPI_Comm_free() cannot be called twice on the same
     *       communicator)
     *
     * @param other     cart object to move from
     */
    cart( cart && other ) noexcept :
        comm( other.comm ), size( other.size ), rank( other.rank )
    {
        other.comm = MPI_COMM_NULL;
    }

    /**
     * @brief Destroy the cart object, freeing the communicator
     *
     */
    ~cart() {
        if ( comm != MPI_COMM_NULL ) MPI_Comm_free( & comm );
    }

    public:

    /**
     * @brief Delete the default copy constructor
     *
     */
    cart( const cart & ) = delete;

    /**
     * @brief Delete the default copy assignment
     *
     */
    cart & operator=( const cart & ) = delete;

    /**
     * @brief Delete the move assignment (see cart2d / cart3d)
     *
     */
    cart & operator=( cart && ) = delete;

    /**
     * @brief Returs the MPI communicator
     *
     * @return MPI_Comm     MPI Communicator
     */
    MPI_Comm get_comm() const noexcept  {
        return comm;
    }

    /**
     * @brief Get parallel partition size
     *
     * @return int  Partition size
     */
    int get_size() const noexcept  {
        return size;
    }

    /**
     * @brief Get the local process rank
     *
     * @return int  Local process rank
     */
    int get_rank() const noexcept {
        return rank;
    }

    /**
     * @brief Returns true if the local node is the root node
     *
     * @return bool
     */
    bool root() const { return rank == 0;}

    /**
     * @brief Performs an MPI_Barrier accross the partition
     *
     */
    void barrier() const {
        if ( MPI_Barrier( comm ) != MPI_SUCCESS ) {
            util::fatal( "Barrier failed" );
        }
    }

    /**
     * @brief Performs an MPI_Reduce operation in this parallel partition
     *
     * @tparam T        Data type, must be supported by MPI
     * @param data      Data buffer
     * @param count     Data size
     * @param op        MPI operation
     * @param root      Target node, defaults to 0
     */
    template< typename T >
    void reduce( T * data, int count, MPI_Op op, int root = 0 ) const {

        void *sendbuf = ( rank == root ) ? MPI_IN_PLACE : data;

        if ( MPI_Reduce( sendbuf, data, count, mpi::data_type<T>(), op, root,
                         comm ) != MPI_SUCCESS ) {
            util::fatal("Reduce operation failed");
        }
    }

    /**
     * @brief Performs an MPI_Allreduce operation in this parallel partition
     *
     *
     * @tparam T        Data type, must be supported by MPI
     * @param sendbuf   Input data
     * @param recvbuf   Output data (reduction result)
     * @param count     Number of data elements
     * @param op        Reduction operation
     */
    template< typename T >
    void allreduce( const T * sendbuf, T * recvbuf, int count, MPI_Op op ) const {

        if ( MPI_Allreduce( sendbuf, recvbuf, count, mpi::data_type<T>(), op, comm ) != MPI_SUCCESS ) {
            util::fatal( "Allreduce operation failed");
        }
    }

    /**
     * @brief Performs an in-place MPI_Allreduce operation in this parallel
     *        partition
     *
     * @note The operation is performed "in-place", i.e., the original data is
     * replaced by the reduction result
     *
     * @tparam T        Data type, must be supported by MPI
     * @param data      Input data / reduction result
     * @param count     Number of data elements
     * @param op        Reduction operation
     */
    template< typename T >
    void allreduce( T * data, int count, MPI_Op op ) const {
        if ( MPI_Allreduce( MPI_IN_PLACE, data, count, mpi::data_type<T>(), op, comm ) != MPI_SUCCESS ) {
            util::fatal( "Allreduce operation failed");
        }
    }
};

/**
 * @brief 2D cartesian parallel partition
 *
 */
class cart2d : public cart {
    private:

    /// @brief Local coordinates in partition
    int2 coords;

    /**
     * @brief Neighbor ranks
     *
     * @note Organized as `neighbor[ydir][xdir]` where `ydir`/`xdir` take the
     * values: `0` - lower, `1` - central, `2` -upper
     */
    std::array<std::array<int, 3>, 3> neighbor;

    public:

    /// @brief Dimensions of the parallel partition
    const uint2 dims;

    /// @brief Periodicity of the parallel partition
    const int2 periodic;

    /**
     * @brief Construct a new 2D cartesian topology object
     *
     * @param dims      Partition dimension
     * @param periods   Peridocity (defaults to true on both directions)
     */
    cart2d( uint2 dims, int2 periodic = make_int2(1,1) ) :
        cart( 2, { dims.x, dims.y, 1 }, { periodic.x, periodic.y, 0 } ),
        dims(dims), periodic(periodic)
    {
        int lcoords[2];
        if ( MPI_Cart_coords( comm, rank, 2, lcoords ) != MPI_SUCCESS ) {
            util::fatal( "Unable to get cartesian coordinates" );
        };
        coords = make_int2( lcoords[0], lcoords[1] );

        // Get neighbors
        // Since we also need the corner neighbors we cannot use MPI_Cart_shift()
        for( int iy = 0; iy < 3; iy ++) {
            int neighbor_coords[2];
            neighbor_coords[1] = detail::neighbor_coord( coords.y + iy - 1, dims.y, periodic.y );

            for( int ix = 0; ix < 3; ix ++) {
                neighbor_coords[0] = detail::neighbor_coord( coords.x + ix - 1, dims.x, periodic.x );

                if ( neighbor_coords[0] >= 0 && neighbor_coords[1] >= 0 ) {
                    MPI_Cart_rank( comm, neighbor_coords, & neighbor[ iy ][ ix ] );
                } else {
                    neighbor[ iy ][ ix ] = -1;
                }
            }
        }

        // Sanity check - this should never happen
        if ( neighbor[1][1] != rank ) {
            util::fatal( "Invalid neighbor (bad partition)" );
        };
    };

    /// @brief Tag type selecting the transposing constructor
    struct transpose_t {};

    /**
     * @brief Construct a transposed copy of an existing partition
     *
     * @note Creates a new cartesian communicator with x and y swapped, keeping
     *       the same MPI ranks. This is only possible if `src` is a 1D
     *       partition (src.dims.x == 1 or src.dims.y == 1): MPI assigns
     *       coordinates in row-major order, so for general 2D partitions the
     *       transposed topology would require reordering ranks.
     * @note Collective: must be called by all processes.
     *
     * @param src   Source partition
     */
    cart2d( const cart2d & src, transpose_t ) :
        cart2d( transposed_dims( src ), make_int2( src.periodic.y, src.periodic.x ) )
    {
        // Sanity checks: same rank, transposed position in the parallel domain
        if ( rank != src.rank ) {
            util::fatal( "Transposed partition: rank mismatch (" + std::to_string( rank ) +
                        " vs " + std::to_string( src.rank ) + ")" );
        }

        if ( coords.x != src.coords.y || coords.y != src.coords.x ) {
            util::fatal( "Transposed partition: coordinates " + to_string( coords ) +
                        " are not the transpose of " + to_string( src.coords ) );
        }
    }

    /**
     * @brief Delete the default copy constructor
     *
     */
    cart2d(const cart2d&) = delete;

    /**
     * @brief Delete the default copy constructor
     *
     * @return cart2d&
     */
    cart2d& operator=(const cart2d&) = delete;

    /**
     * @brief Move-construct a cart2d object
     *
     * @note Leaves `other` in a valid but empty state (its destructor becomes
     *       a no-op, since MPI_Comm_free() cannot be called twice on the same
     *       communicator)
     *
     * @param other     cart2d object to move from
     */
    cart2d( cart2d && other ) noexcept :
        cart( std::move( other ) ), coords( other.coords ),
        neighbor( other.neighbor ), dims( other.dims ), periodic( other.periodic )
    { }

    // Move assignment is not available: `dims` and `periodic` are const
    // members, so they cannot be reassigned after construction. If you need
    // move-assignable cart2d objects, those members would have to lose
    // their `const` qualifier.
    cart2d& operator=(cart2d&&) = delete;

    /**
     * @brief Prints information about local node
     *
     */
    void info() const {
        mpi::cout << '[' << rank << '/' << size << "] - coords " << coords << '\n';
    }

    /**
     * @brief Get the neighbor process rank
     *
     * @param shiftx    Shift along x direction, should be -1, 0 or +1
     * @param shifty    Shift along y direction, should be -1, 0 or +1
     * @return int      neighbor rank
     */
    int get_neighbor( int shiftx, int shifty ) const noexcept {
        return neighbor[ 1 + shifty ][ 1 + shiftx ];
    }

    /**
     * @brief Get local coordinates
     *
     * @param local_coords     Local process coordinates
     */
    int2 get_coords( ) const {
        return coords;
    }

    /**
     * @brief Get coordinates of a specific process
     *
     * @param target_rank       Target process rank
     * @param target_coords     Target process coordinates
     */
    int2 get_coords_rank( const int target_rank ) const {
        int _coords[2];
        if ( MPI_Cart_coords( comm, target_rank, 2, _coords ) != MPI_SUCCESS )
            util::fatal("Unable to get coordinates for rank " + std::to_string(target_rank));
        int2 target_coords = make_int2( _coords[0], _coords[1] );
        return target_coords;
    }

    /**
     * @brief Gets the rank of the process at specific coordinates
     *
     * @param target_coords     Target coordinates
     * @return int              Target process rank
     */
    int get_rank_coords( const int2 target_coords ) const {
        int cart_rank;
        int _coords[2] = { target_coords.x, target_coords.y };
        if ( MPI_Cart_rank( comm, _coords, &cart_rank ) != MPI_SUCCESS )
            util::fatal( "Unable to get rank from coordinates " +
                to_string(target_coords));
        return cart_rank;
    }

    /**
     * @brief Returns a unique integer based on the local coords
     *
     * @note Uses the same ordering as MPI_Cart_create() (row-major, i.e.
     *       x varies slowest), so the result matches the rank of the local
     *       node in the partition communicator (see get_rank_coords()).
     *
     * @return int
     */
    int coords_id( ) const {
        return coords.x * dims.y + coords.y;
    }

    private:

    /**
     * @brief Transposed partition dimensions, verifying that `src` is 1D
     *
     * @note Evaluated before the communicator is created, and gives the same
     *       result on all ranks
     */
    static uint2 transposed_dims( const cart2d & src ) {
        if ( src.dims.x != 1 && src.dims.y != 1 ) {
            util::fatal( "Transposed partition requires a 1D partition (dims.x == 1 "
                        "or dims.y == 1), got " + std::to_string( src.dims.x ) + " x " +
                        std::to_string( src.dims.y ) );
        }
        return make_uint2( src.dims.y, src.dims.x );
    }

    /**
     * @brief Checks whether given coordinates lie on the requested edge of
     *        the partition
     *
     * @param coord         Coordinate to check (coord::cart2d::x, coord::cart2d::y)
     * @param edge          Edge to check (edge::lower, edge::upper)
     * @param node_coords   Coordinates to test
     * @return int          Returns 1 if node_coords is on the requested edge
     */
    int on_edge_impl( coord::cart2d coord, edge::pos edge, int2 node_coords ) const {
        switch (coord) {
        case coord::cart2d::x:
            switch(edge) {
                case edge::lower: return node_coords.x == 0;
                case edge::upper: return node_coords.x == (int) (dims.x-1);
            }
            break;
        case coord::cart2d::y:
            switch(edge) {
                case edge::lower: return node_coords.y == 0;
                case edge::upper: return node_coords.y == (int) (dims.y-1);
            }
            break;
        default: break;
        }
        return 0;
    }

    public:

    /**
     * @brief Returns true if local node is on the edge of the partition
     *
     * @param coord     Coordinate to check (coord::cart2d::x, coord::cart2d::y)
     * @param edge      Edge to check (edge::lower, edge::upper)
     * @return int      Returns 1 if node in on the requested edge
     */
    int on_edge( coord::cart2d coord, edge::pos edge ) const {
        return on_edge_impl( coord, edge, coords );
    }

    /**
     * @brief Returns true if target node is on the edge of the partition
     *
     * @param coord         Coordinate to check (coord::cart2d::x, coord::cart2d::y)
     * @param edge          Edge to check (edge::lower, edge::upper)
     * @param target_rank   Target node rank
     * @return int          Returns 1 if node in on the requested edge
     */
    int on_edge( coord::cart2d coord, edge::pos edge, int target_rank ) const {
        return on_edge_impl( coord, edge, get_coords_rank( target_rank ) );
    }

    /**
     * @brief Returns the local dimensions of a parallel grid
     *
     * @note If the number of parallel nodes does not divide the global grid
     *       size evenly, the local grid will not have the same size on all
     *       nodes
     *
     * @param global_size   Global grid size (x,y)
     * @return uint2        Local grid size (x,y)
     */
    inline uint2 grid_size( const uint2 global_size ) const {
        uint2 local_size, local_start;
        grid_local( global_size, local_size, local_start );
        return local_size;
    }

    /**
     * @brief Returns the local offset of a parallel grid
     *
     * @note If the number of parallel nodes does not divide the global grid
     *       size evenly, the local grid will not have the same size on all
     *       nodes
     *
     * @param global_size   Global grid size (x,y)
     * @return uint2        Local offset on global grid (x,y)
     */
    inline uint2 grid_off( const uint2 global_size ) const {
        uint2 local_size, local_start;
        grid_local( global_size, local_size, local_start );
        return local_start;
    }

    /**
     * @brief Get local dimensions / offset of a parallel grid
     *
     * @note If the number of parallel nodes does not divide the global grid
     *       size evenly, the local grid will not have the same size on all
     *       nodes
     *
     * @param global_size   Global grid size (x,y)
     * @param local_size    Local grid size (x,y)
     * @param local_start   Local start position on global grid (x,y)
     */
    void grid_local( const uint2 global_size, uint2 & local_size, uint2 & local_start ) const {
        detail::split( global_size.x, dims.x, coords.x, local_size.x, local_start.x );
        detail::split( global_size.y, dims.y, coords.y, local_size.y, local_start.y );
    }
};

/**
 * @brief 3D cartesian parallel partition
 *
 */
class cart3d : public cart {
    private:

    /// @brief Local coordinates in partition
    int3 coords;

    /**
     * @brief Neighbor ranks
     *
     * @note Organized as `neighbor[zdir][ydir][xdir]` where `zdir`/`ydir`/`xdir`
     * take the values: `0` - lower, `1` - central, `2` -upper
     */
    std::array<std::array<std::array<int, 3>, 3>, 3> neighbor;

    public:

    /// @brief Dimensions of the parallel partition
    const uint3 dims;

    /// @brief Periodicity of the parallel partition
    const int3 periodic;

    /**
     * @brief Construct a new 3D cartesian topology object
     *
     * @param dims      Partition dimension
     * @param periods   Peridocity (defaults to true on all directions)
     */
    cart3d( uint3 dims, int3 periodic = make_int3(1,1,1) ) :
        cart( 3, { dims.x, dims.y, dims.z }, { periodic.x, periodic.y, periodic.z } ),
        dims(dims), periodic(periodic)
    {
        int lcoords[3];
        if ( MPI_Cart_coords( comm, rank, 3, lcoords ) != MPI_SUCCESS ) {
            util::fatal( "Unable to get cartesian coordinates" );
        };
        coords = make_int3( lcoords[0], lcoords[1], lcoords[2] );

        // Get neighbors
        // Since we also need the edge and corner neighbors we cannot use
        // MPI_Cart_shift()
        for( int iz = 0; iz < 3; iz ++) {
            int neighbor_coords[3];
            neighbor_coords[2] = detail::neighbor_coord( coords.z + iz - 1, dims.z, periodic.z );

            for( int iy = 0; iy < 3; iy ++) {
                neighbor_coords[1] = detail::neighbor_coord( coords.y + iy - 1, dims.y, periodic.y );

                for( int ix = 0; ix < 3; ix ++) {
                    neighbor_coords[0] = detail::neighbor_coord( coords.x + ix - 1, dims.x, periodic.x );

                    if ( neighbor_coords[0] >= 0 && neighbor_coords[1] >= 0 && neighbor_coords[2] >= 0 ) {
                        MPI_Cart_rank( comm, neighbor_coords, & neighbor[ iz ][ iy ][ ix ] );
                    } else {
                        neighbor[ iz ][ iy ][ ix ] = -1;
                    }
                }
            }
        }

        // Sanity check - this should never happen
        if ( neighbor[1][1][1] != rank ) {
            util::fatal( "Invalid neighbor (bad partition)" );
        };
    };

    /// @brief Tag type selecting the y / z swapping constructor
    struct swap_yz_t {};

    /**
     * @brief Construct a copy of an existing partition with the y and z
     *        directions swapped
     *
     * @note Creates a new cartesian communicator with y and z swapped, keeping
     *       the same MPI ranks (e.g. a (1,1,P) z slab partition becomes a
     *       (1,P,1) y slab partition). This is used for the k-space grids of
     *       3D FFTs, which are distributed along ky. As for the cart2d
     *       transposed partition, it is only possible for partitions along a
     *       single direction (y or z, with dims.x == 1), since MPI assigns
     *       coordinates in row-major order.
     * @note Collective: must be called by all processes.
     *
     * @param src   Source partition
     */
    cart3d( const cart3d & src, swap_yz_t ) :
        cart3d( swapped_yz_dims( src ), make_int3( src.periodic.x, src.periodic.z, src.periodic.y ) )
    {
        // Sanity checks: same rank, swapped position in the parallel domain
        if ( rank != src.rank ) {
            util::fatal( "Swapped (y/z) partition: rank mismatch (" + std::to_string( rank ) +
                        " vs " + std::to_string( src.rank ) + ")" );
        }

        if ( coords.x != src.coords.x || coords.y != src.coords.z || coords.z != src.coords.y ) {
            util::fatal( "Swapped (y/z) partition: coordinates " + to_string( coords ) +
                        " are not the y/z swap of " + to_string( src.coords ) );
        }
    }

    /**
     * @brief Delete the default copy constructor
     *
     */
    cart3d(const cart3d&) = delete;

    /**
     * @brief Delete the default copy assignment
     *
     */
    cart3d& operator=(const cart3d&) = delete;

    /**
     * @brief Move-construct a cart3d object
     *
     * @note Leaves `other` in a valid but empty state (its destructor becomes
     *       a no-op, since MPI_Comm_free() cannot be called twice on the same
     *       communicator)
     *
     * @param other     cart3d object to move from
     */
    cart3d( cart3d && other ) noexcept :
        cart( std::move( other ) ), coords( other.coords ),
        neighbor( other.neighbor ), dims( other.dims ), periodic( other.periodic )
    { }

    // Move assignment is not available: `dims` and `periodic` are const
    // members (see cart2d)
    cart3d& operator=(cart3d&&) = delete;

    /**
     * @brief Prints information about local node
     *
     */
    void info() const {
        mpi::cout << '[' << rank << '/' << size << "] - coords " << coords << '\n';
    }

    /**
     * @brief Partition dimensions with y and z swapped
     *
     * @note Calls util::fatal() if `src` is not a partition along y or z only
     *
     * @param src       Source partition
     * @return uint3    Swapped dimensions
     */
    static uint3 swapped_yz_dims( const cart3d & src ) {
        if ( src.dims.x != 1 || ( src.dims.y != 1 && src.dims.z != 1 ) ) {
            util::fatal( "Swapped (y/z) partition requires a partition along y or z only, got " +
                         to_string( src.dims ) );
        }
        return make_uint3( src.dims.x, src.dims.z, src.dims.y );
    }

    /**
     * @brief Get the neighbor process rank
     *
     * @param shiftx    Shift along x direction, should be -1, 0 or +1
     * @param shifty    Shift along y direction, should be -1, 0 or +1
     * @param shiftz    Shift along z direction, should be -1, 0 or +1
     * @return int      neighbor rank, -1 if there is no neighbor in that
     *                  direction
     */
    int get_neighbor( int shiftx, int shifty, int shiftz ) const noexcept {
        return neighbor[ 1 + shiftz ][ 1 + shifty ][ 1 + shiftx ];
    }

    /**
     * @brief Get local coordinates
     *
     * @return int3     Local process coordinates
     */
    int3 get_coords( ) const {
        return coords;
    }

    /**
     * @brief Get coordinates of a specific process
     *
     * @param target_rank   Target process rank
     * @return int3         Target process coordinates
     */
    int3 get_coords_rank( const int target_rank ) const {
        int _coords[3];
        if ( MPI_Cart_coords( comm, target_rank, 3, _coords ) != MPI_SUCCESS )
            util::fatal("Unable to get coordinates for rank " + std::to_string(target_rank));
        return make_int3( _coords[0], _coords[1], _coords[2] );
    }

    /**
     * @brief Gets the rank of the process at specific coordinates
     *
     * @param target_coords     Target coordinates
     * @return int              Target process rank
     */
    int get_rank_coords( const int3 target_coords ) const {
        int cart_rank;
        int _coords[3] = { target_coords.x, target_coords.y, target_coords.z };
        if ( MPI_Cart_rank( comm, _coords, &cart_rank ) != MPI_SUCCESS )
            util::fatal( "Unable to get rank from coordinates " +
                to_string(target_coords));
        return cart_rank;
    }

    /**
     * @brief Returns a unique integer based on the local coords
     *
     * @note Uses the same ordering as MPI_Cart_create() (row-major, i.e.
     *       x varies slowest), so the result matches the rank of the local
     *       node in the partition communicator (see get_rank_coords()).
     *
     * @return int
     */
    int coords_id( ) const {
        return ( coords.x * dims.y + coords.y ) * dims.z + coords.z;
    }

    private:

    /**
     * @brief Checks whether given coordinates lie on the requested edge of
     *        the partition
     *
     * @param coord         Coordinate to check (coord::cart3d::x, y or z)
     * @param edge          Edge to check (edge::lower, edge::upper)
     * @param node_coords   Coordinates to test
     * @return int          Returns 1 if node_coords is on the requested edge
     */
    int on_edge_impl( coord::cart3d coord, edge::pos edge, int3 node_coords ) const {
        int c = 0, n = 0;
        switch (coord) {
            case coord::cart3d::x: c = node_coords.x; n = dims.x; break;
            case coord::cart3d::y: c = node_coords.y; n = dims.y; break;
            case coord::cart3d::z: c = node_coords.z; n = dims.z; break;
            default: return 0;
        }
        switch(edge) {
            case edge::lower: return c == 0;
            case edge::upper: return c == n - 1;
        }
        return 0;
    }

    public:

    /**
     * @brief Returns true if local node is on the edge of the partition
     *
     * @param coord     Coordinate to check (coord::cart3d::x, y or z)
     * @param edge      Edge to check (edge::lower, edge::upper)
     * @return int      Returns 1 if node in on the requested edge
     */
    int on_edge( coord::cart3d coord, edge::pos edge ) const {
        return on_edge_impl( coord, edge, coords );
    }

    /**
     * @brief Returns true if target node is on the edge of the partition
     *
     * @param coord         Coordinate to check (coord::cart3d::x, y or z)
     * @param edge          Edge to check (edge::lower, edge::upper)
     * @param target_rank   Target node rank
     * @return int          Returns 1 if node in on the requested edge
     */
    int on_edge( coord::cart3d coord, edge::pos edge, int target_rank ) const {
        return on_edge_impl( coord, edge, get_coords_rank( target_rank ) );
    }

    /**
     * @brief Returns the local dimensions of a parallel grid
     *
     * @note If the number of parallel nodes does not divide the global grid
     *       size evenly, the local grid will not have the same size on all
     *       nodes
     *
     * @param global_size   Global grid size (x,y,z)
     * @return uint3        Local grid size (x,y,z)
     */
    inline uint3 grid_size( const uint3 global_size ) const {
        uint3 local_size, local_start;
        grid_local( global_size, local_size, local_start );
        return local_size;
    }

    /**
     * @brief Returns the local offset of a parallel grid
     *
     * @param global_size   Global grid size (x,y,z)
     * @return uint3        Local offset on global grid (x,y,z)
     */
    inline uint3 grid_off( const uint3 global_size ) const {
        uint3 local_size, local_start;
        grid_local( global_size, local_size, local_start );
        return local_start;
    }

    /**
     * @brief Get local dimensions / offset of a parallel grid
     *
     * @note If the number of parallel nodes does not divide the global grid
     *       size evenly, the local grid will not have the same size on all
     *       nodes
     *
     * @param global_size   Global grid size (x,y,z)
     * @param local_size    Local grid size (x,y,z)
     * @param local_start   Local start position on global grid (x,y,z)
     */
    void grid_local( const uint3 global_size, uint3 & local_size, uint3 & local_start ) const {
        detail::split( global_size.x, dims.x, coords.x, local_size.x, local_start.x );
        detail::split( global_size.y, dims.y, coords.y, local_size.y, local_start.y );
        detail::split( global_size.z, dims.z, coords.z, local_size.z, local_start.z );
    }
};

}
