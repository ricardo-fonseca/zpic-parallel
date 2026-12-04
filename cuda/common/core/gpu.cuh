#pragma once

/**
 * @file gpu.hpp
 * @brief CUDA support routines: error handling, device query, and
 *        warp / block / device level primitives.
 * 
 */

#include <cuda_runtime.h>

#include <iostream>
#include <string>
#include <string_view>
#include <source_location>
#include <cstdlib>
#include <cstdint>
#include <stdexcept>

namespace gpu {

/**
 * @brief CUDA Number of threads per warp
 * 
 */
constexpr int warp_size = 32;

/**
 * @brief CUDA Maximum number of warps per block
 * 
 */
constexpr int max_warps = 32;

/**
 * @brief Full participation mask for warp shuffle intrinsics
 */
constexpr unsigned int full_mask = 0xffffffffu;

static_assert( warp_size == 32,
    "The warp level routines use 32-bit shuffle masks and assume a 32 lane warp. "
    "Porting to a 64 lane wavefront requires 64-bit masks throughout." );

static_assert( max_warps <= warp_size,
    "The block level scan requires max_warps <= warp_size so that a single "
    "warp can scan all per-warp partial sums." );

/**
 * @brief CUDA error, thrown instead of terminating the program when
 *        ZPIC_FATAL_THROWS is defined (e.g. when building a Python wrapper)
 *
 * @note Some CUDA errors (e.g. an illegal memory access in a kernel) leave the
 *       CUDA context unusable ("sticky" errors): all later CUDA calls fail as
 *       well, and the process must be restarted.
 */
class error : public std::runtime_error {
public:
    /// @brief CUDA error code (cudaErrorUnknown if not set by a CUDA call)
    const cudaError_t code;

    error( const std::string & msg, cudaError_t code = cudaErrorUnknown ) :
        std::runtime_error( msg ), code( code ) {}
};

namespace detail {
    /**
     * @brief Error message: description, CUDA error and call location
     */
    inline std::string error_message(
        const std::string & msg, const cudaError_t err,
        const std::source_location & location )
    {
        std::string s = msg;
        if ( err != cudaSuccess ) {
            s += " [CUDA error " + std::to_string( static_cast<int>( err ) ) +
                 ": " + cudaGetErrorString( err ) + "]";
        }
        s += std::string(" (") + location.file_name() + ':' +
             std::to_string( location.line() ) + ")";
        return s;
    }
}

/**
 * @brief Checks if the operation was successuful, otherwise aborts code
 *
 * @note This will reset the CUDA device
 * 
 * @note If ZPIC_FATAL_THROWS is defined a gpu::error is thrown instead, and
 *       the device is not reset (resetting it would invalidate all the device
 *       memory still held by live objects)
 *
 * @param err       Error code
 * @param msg       Error message to print in case of error
 * @param location  call location (set automatically)
 */
inline void check_err(
    const cudaError_t err, const std::string& msg,
    const std::source_location location =
          std::source_location::current() )
{
    if ( err != cudaSuccess ) {
#ifdef ZPIC_FATAL_THROWS
        // Clear the error state (only effective for non-sticky errors)
        (void) cudaGetLastError();
        throw gpu::error( detail::error_message( msg, err, location ), err );
#else
        std::cerr << "(*error*) " << msg << '\n'
                  << "(*error*) code: " << err << ", reason: " << cudaGetErrorString(err) << '\n'
                  << "(*error*) error state in " 
                  << location.file_name() << ':' << location.line()
                  << " " << location.function_name() << '\n'
                  << "(*error*) aborting..." << std::endl;;
        cudaDeviceReset();
        std::exit(1);
#endif
    } 
}

/**
 * @brief Checks if the operation was successful, for use in destructors and
 *        other paths that must not throw (e.g. freeing memory)
 *
 * @note Without ZPIC_FATAL_THROWS this is the same as check_err(). With
 *       ZPIC_FATAL_THROWS the error is reported on stderr and execution
 *       continues: an exception leaving a destructor would terminate the
 *       program.
 *
 * @param err       Error code
 * @param msg       Error message to print in case of error
 * @param location  call location (set automatically)
 */
inline void check_err_noexcept(
    const cudaError_t err, const std::string& msg,
    const std::source_location location =
          std::source_location::current() ) noexcept
{
#ifdef ZPIC_FATAL_THROWS
    // cudaErrorCudartUnloading: objects destroyed after the CUDA runtime has
    // been shut down (e.g. at Python exit), nothing to report
    if ( err != cudaSuccess && err != cudaErrorCudartUnloading ) {
        (void) cudaGetLastError();
        try {
            std::cerr << "(*warning*) " << detail::error_message( msg, err, location ) << std::endl;
        } catch ( ... ) {}
    }
#else
    check_err( err, msg, location );
#endif
}

/**
 * @brief Aborts code
 *
 * @note This will reset the CUDA device
 * 
 * @note If ZPIC_FATAL_THROWS is defined a gpu::error is thrown instead
 *
 * @param msg       Error message to print
 * @param location  call location (set automatically)
 */
[[noreturn]] inline void abort(
    const std::string& msg,
    const std::source_location location =
          std::source_location::current() )
{
#ifdef ZPIC_FATAL_THROWS
    throw gpu::error( detail::error_message( msg, cudaSuccess, location ) );
#else
    std::cerr << "(*error*) " << msg << '\n'
                << "(*error*) abort issued in " 
                << location.file_name() << ':' << location.line()
                << " " << location.function_name() << '\n'
                << "(*error*) aborting..." << std::endl;;
    cudaDeviceReset();
    std::exit(1);
#endif
}

/**
 * @brief Prints GPU device info
 * 
 */
inline void print_info( bool verbose = false ) {

    int device, nDevices;
    cudaDeviceProp prop;

    gpu::check_err( cudaGetDevice( & device ), 
               "unable to get current device" );
    gpu::check_err( cudaGetDeviceCount( & nDevices ),
               "unable to get number of devices" );
    gpu::check_err( cudaGetDeviceProperties(&prop, device),
               "unable to get device properties" );

    std::cout << "Device Number           : " << device << " (of " << nDevices << ")\n";
    std::cout << "  Device name           : " << prop.name << '\n';

    if ( verbose ) {
        std::cout << "  Memory Bus Width      : " << prop.memoryBusWidth << " (bits) \n";
        std::cout << "  Multiprocessors       : " << prop.multiProcessorCount << '\n';
        std::cout << "  Global memory         : " << prop.totalGlobalMem / (1024*1024) << " (MB) \n";
    }

    std::cout << "  Max. block size       : " << prop.maxThreadsPerBlock << "\n";
    std::cout << "  Warp size             : " << prop.warpSize << "\n";
    std::cout << "  Max. warps/block      : " << prop.maxThreadsPerBlock / prop.warpSize << "\n";
    std::cout << "  Shared memory (def.)  : " << prop.sharedMemPerBlock / 1024 << " (kB) \n";
    std::cout << "  Shared memory (optin) : " << prop.sharedMemPerBlockOptin / 1024 << " (kB) \n";

    if ( prop.warpSize != gpu::warp_size ) {
        std::cerr << "(*warning*) device warp size (" << prop.warpSize
                  << ") differs from compile time gpu::warp_size ("
                  << gpu::warp_size << ")\n";
    }
}

/**
 * @brief Warp level routines
 * 
 * @warning These assume that the block is 1D, i.e., that only threadIdx.x is used
 */
namespace warp {

    /**
     * @brief Number of threads in warp
     * 
     * @return int 
     */
    __device__ __forceinline__ 
    constexpr int num_threads() {
        return gpu::warp_size;
    }
    
    /**
     * @brief Thread rank inside warp (lane id)
     */
    __device__ __forceinline__ int thread_rank() {
        return threadIdx.x & ( gpu::warp_size - 1 );
    }

    /**
     * @brief Warp ID inside block
     */
    __device__ __forceinline__ int group_rank() {
        return threadIdx.x / gpu::warp_size;
    }

    /**
     * @brief Warp level ballot
     *
     * @details Returns a mask with bit `i` set if `pred` is true for lane `i`
     *
     * @warning All threads in the warp must participate
     *
     * @param pred              Predicate
     * @return unsigned int     Ballot mask
     */
    __device__ __forceinline__ unsigned int ballot( bool const pred ) {
        return __ballot_sync( gpu::full_mask, pred );
    }

    /**
     * @brief Warp level reduce add
     *
     * @warning All threads in the warp must participate
     */
    template<typename T>
    __device__ __inline__ T reduce_add( T const input ) {
        if constexpr ( std::is_same_v<T,int> || std::is_same_v<T,unsigned int> ) {
            return __reduce_add_sync( gpu::full_mask, input );
        } else {
            T value = input;
            #pragma unroll
            for( int i = 1; i < gpu::warp_size; i <<= 1 )
                value += __shfl_xor_sync( gpu::full_mask, value, i );
            return value;
        }
    }

    /**
     * @brief Warp level reduce max
     *
     * @warning All threads in the warp must participate
     */
    template<typename T>
    __device__ __inline__ T reduce_max( T const input ) {
        if constexpr ( std::is_same_v<T,int> || std::is_same_v<T,unsigned int> ) {
            return __reduce_max_sync( gpu::full_mask, input );
        } else {
            T value = input;
            #pragma unroll
            for( int i = 1; i < gpu::warp_size; i <<= 1 ) {
                T tmp = __shfl_xor_sync( gpu::full_mask, value, i );
                if ( tmp > value ) value = tmp;
            }
            return value;
        }
    }

    /**
     * @brief Warp level reduce min
     *
     * @warning All threads in the warp must participate
     */
    template<typename T>
    __device__ __inline__ T reduce_min( T const input ) {
        if constexpr ( std::is_same_v<T,int> || std::is_same_v<T,unsigned int> ) {
            return __reduce_min_sync( gpu::full_mask, input );
        } else {
            T value = input;
            #pragma unroll
            for( int i = 1; i < gpu::warp_size; i <<= 1 ) {
                T tmp = __shfl_xor_sync( gpu::full_mask, value, i );
                if ( tmp < value ) value = tmp;
            }
            return value;
        }
    }
    
    /**
     * @brief Warp level exclusive scan (add)
     *
     * @warning All threads in the warp must participate
     */
    template<class T>
    __device__ __inline__ T exscan_add( T const input ) {
        T value = input;
        const int laneId = thread_rank();
        #pragma unroll
        for( int i = 1; i < gpu::warp_size; i <<= 1 ) {
            T tmp = __shfl_up_sync( gpu::full_mask, value, i );
            if ( laneId >= i ) value += tmp;
        }

        value = __shfl_up_sync( gpu::full_mask, value, 1 );
        return ( laneId > 0 ) ? value : T{};
    }
    
    /**
     * @brief Warp level inclusive scan (add)
     *
     * @warning All threads in the warp must participate
     */
    template<class T>
    __device__ __inline__ T inscan_add( T const input ) {
        T value = input;
        const int laneId = thread_rank();
        #pragma unroll
        for( int i = 1; i < gpu::warp_size; i <<= 1 ) {
            T tmp = __shfl_up_sync( gpu::full_mask, value, i );
            if ( laneId >= i ) value += tmp;
        }
        return value;
    }
    
    /**
     * @brief Warp level reverse inclusive scan (add)
     *
     * @note Same as an inclusive scan but in the opposite order (right to left)
     *
     * @warning All threads in the warp must participate
     */
    template<class T>
    __device__ __inline__ T rev_inscan_add( T const input ) {
        T value = input;
        const int laneId = thread_rank();
        #pragma unroll
        for( int i = 1; i < gpu::warp_size; i <<= 1 ) {
            T tmp = __shfl_down_sync( gpu::full_mask, value, i );
            if ( laneId < gpu::warp_size - i ) value += tmp;
        }
        return value;
    }

} // namespace warp

/**
 * @brief Block level routines
 * 
 */
namespace block {

    /**
     * @brief Thread Id inside block
     *
     * Same as block.thread_rank() in CUDA cooperative groups.
     */
    __device__ __forceinline__
    int thread_rank() { return threadIdx.x; }

    /**
     * @brief Number of threads inside block
     *
     * Same as block.num_threads() in CUDA cooperative groups.
     */
    __device__ __forceinline__
    int num_threads() { return blockDim.x; }

    /**
     * @brief Number of warps inside block (rounded up)
     */
    __device__ __forceinline__
    int num_warps() {
        return ( blockDim.x + gpu::warp_size - 1 ) / gpu::warp_size;
    }

    /**
     * @brief Synchronize threads inside block
     *
     * Same as block.sync() in CUDA cooperative groups.
     */
    __device__ __forceinline__
    void sync() { __syncthreads(); }

    /**
     * @brief Returns pointer to (block) shared memory region
     * 
     * @tparam T    Datatype (defaults to char)
     * @return T *  Datatype pointer to shared memory
     */
    template < typename T = char >
    __device__ __inline__
    T * shared_mem() { 
        extern __shared__ char block_shm[];
        return reinterpret_cast<T *>(block_shm);
    }

    /**
    * @brief Simple class for managing dynamic block shared memory
    * 
    */
    struct shared_buffer {
        private:

        /// @brief  Current offset inside shared memory region (in bytes)
        size_t offset;

        /// @brief  Base address of shared memory region
        uint8_t * shm;

        public:

        /**
        * @brief Construct a new shared buffer object
        * @note If two or more objects are created inside the same kernel block
        *       they will share the same memory
        */
        __device__
        shared_buffer() : shm( shared_mem<uint8_t>() ), offset(0) { }
        
        /**
        * @brief Reserve memory in the shared memory space
        * 
        * @note 
        * 
        * @tparam T        Type of data
        * @param count     Number of elements (not byte size)
        * @return T*       Pointer to shared memory space
        */
        template< class T >
        __device__
        inline T * get( size_t count ) {
            T * r = reinterpret_cast< T * > ( & shm [ offset ] );
            offset += sizeof( T ) * count;
            return r;
        }
    };

    /**
     * @brief Returns max. shared memory per block (opt. in)
     *
     * @param id            Device id, defaults to active device
     * @return size_t       Maximum shared memory per block (opt. in) in bytes
     */
    __host__ inline
    size_t shared_mem_size( int id = -1 ) {
        if ( id < 0 )
            gpu::check_err( cudaGetDevice( & id ),
               "unable to get current device" );
        
        cudaDeviceProp prop;
        gpu::check_err( cudaGetDeviceProperties( &prop, id ),
                        "unable to query device properties" );
        return prop.sharedMemPerBlockOptin;
    }

    /**
     * @brief Default (non opt-in) shared memory limit per block
     *
     * @param id            Device id, defaults to 0
     * @return size_t       Default shared memory per block in bytes
     */
    __host__ inline
    size_t default_shared_mem_size( int id = -1 ) {
        if ( id < 0 )
            gpu::check_err( cudaGetDevice( & id ),
               "unable to get current device" );

        int v = 0;
        gpu::check_err(
            cudaDeviceGetAttribute( &v, cudaDevAttrMaxSharedMemoryPerBlock, id ),
            "unable to query default shared memory limit" );
        return static_cast<size_t>( v );
    }

    /**
     * @brief Set the shared memory size for the specified kernel
     * @note If requested memory is below 48kb (the default size) this call is silently ignored
     * 
     * @tparam T            Kernel type (const void)
     * @param entry         Kernel function
     * @param shm_size      Requested size in bytes
     * @return cudaError_t  Error code for operation
     */
    template<class T>
    __host__ inline
    cudaError_t set_shmem_size( T *entry, size_t shm_size ) {
        if ( shm_size > 49152 ) {
            return cudaFuncSetAttribute( 
                entry, cudaFuncAttributeMaxDynamicSharedMemorySize, 
                static_cast<int>( shm_size ));
        }
        return cudaSuccess;
    }
    
    /**
     * @brief Atomic fetch-add operation (block level)
     */
    template< typename T >
    __device__ __forceinline__
    auto atomic_fetch_add( T * address, T val ) {
        return atomicAdd_block( address, val );
    }

    /**
     * @brief Atomic fetch-max operation (block level)
     */
    template< typename T >
    __device__ __forceinline__
    auto atomic_fetch_max( T * address, T val ) {
        return atomicMax_block( address, val );
    }
    
    /**
     * @brief Atomic fetch-min operation (block level)
     */
    template< typename T >
    __device__ __forceinline__
    auto atomic_fetch_min( T * address, T val ) {
        return atomicMin_block( address, val );
    }

    /**
     * @brief Atomic fetch-max for float (block level)
     *
     * @note CUDA has no floating point atomicMax. This uses the standard
     *       ordering trick on the IEEE-754 bit pattern: for non-negative
     *       values the signed integer order matches the float order, and for
     *       negative values the unsigned order is reversed.
     *
     * @warning Undefined for NaN operands.
     */
    __device__ __forceinline__
    float atomic_fetch_max( float * address, float val ) {
        return ( val >= 0.0f )
            ? __int_as_float(  atomicMax_block( reinterpret_cast<int *>(address),
                                                __float_as_int(val) ) )
            : __uint_as_float( atomicMin_block( reinterpret_cast<unsigned int *>(address),
                                                __float_as_uint(val) ) );
    }

    /**
     * @brief Atomic fetch-min for float (block level)
     *
     * @warning Undefined for NaN operands.
     */
    __device__ __forceinline__
    float atomic_fetch_min( float * address, float val ) {
        return ( val >= 0.0f )
            ? __int_as_float(  atomicMin_block( reinterpret_cast<int *>(address),
                                                __float_as_int(val) ) )
            : __uint_as_float( atomicMax_block( reinterpret_cast<unsigned int *>(address),
                                                __float_as_uint(val) ) );
    }
    
    /**
     * @brief Block level, exclusive scan (add) (scalar)
     *
     * @warning Must be called by all threads in the block. The block must
     *          contain a whole number of warps.
     *
     * @note The routine synchronizes on entry and on exit, so consecutive
     *       calls are safe.
     *
     * @tparam T        Type
     * @param input     Input value
     * @return T        Exclusive prefix sum for this thread
     */
    template<typename T>
    __device__ __inline__ T exscan_add( T const input ) {

        __shared__ T tmp[ gpu::max_warps ];

        const int nwarps = num_warps();

        // Protects tmp[] against a previous call still reading it
        sync();

        T v = warp::exscan_add( input );

        if ( warp::thread_rank() == gpu::warp_size - 1 )
            tmp[ warp::group_rank() ] = v + input;
        sync();

        // Only warp 0 does this. max_warps <= warp_size, so one pass suffices.
        if ( warp::group_rank() == 0 ) {
            const int lane = warp::thread_rank();
            // Lanes beyond the number of populated warps contribute zero
            T t = ( lane < nwarps ) ? tmp[ lane ] : T{};
            t = warp::exscan_add( t );
            if ( lane < nwarps ) tmp[ lane ] = t;
        }
        sync();

        // Add in contribution from previous warps
        v += tmp[ warp::group_rank() ];
        sync();

        return v;
    }

    /**
    * @brief Block level memcpy
    *
    * When both pointers are 16 byte aligned the data is copied with 16 byte
    * (uint4) loads / stores, and any remainder byte by byte; otherwise element
    * by element. The result is the same in both cases.
    *
    * @warning Must be called by all threads in the block
    */
    template< class T >
    __device__
    inline void memcpy( T * __restrict__ dst, const T * __restrict__ src, size_t n ) {
        static_assert( std::is_trivially_copyable_v<T>, "gpu::block::memcpy requires a trivially copyable type" );

        const size_t nbytes = n * sizeof(T);
        const auto align = reinterpret_cast<uintptr_t>( dst ) | reinterpret_cast<uintptr_t>( src );

        if ( ( align & 15 ) == 0 ) {
            // Bulk: 16 byte vector copies
            auto * __restrict__       d16 = reinterpret_cast< uint4 * >( dst );
            auto const * __restrict__ s16 = reinterpret_cast< uint4 const * >( src );
            const size_t n16 = nbytes / 16;
            for( size_t i = thread_rank(); i < n16; i += num_threads() )
                d16[i] = s16[i];

            // Remainder (< 16 bytes)
            auto * __restrict__       d1 = reinterpret_cast< unsigned char * >( dst );
            auto const * __restrict__ s1 = reinterpret_cast< unsigned char const * >( src );
            for( size_t i = 16 * n16 + thread_rank(); i < nbytes; i += num_threads() )
                d1[i] = s1[i];
        } else {
            for( size_t i = thread_rank(); i < n; i += num_threads() )
                dst[i] = src[i];
        }
    }

    /**
    * @brief Block level zero
    *
    * When the pointer is 16 byte aligned the data is zeroed with 16 byte
    * (uint4) stores, and any remainder byte by byte; otherwise element by
    * element (T{}).
    *
    * @note The vector path sets all bits to 0, which is the value of T{} for
    *       the arithmetic, complex and cyl3 types used in the code (+0.0 for
    *       floating point), so both paths give the same result.
    *
    * @warning Must be called by all threads in the block
    */
    template< class T >
    __device__
    inline void zero( T * __restrict__ dst, size_t n ) {
        static_assert( std::is_trivially_copyable_v<T>, "gpu::block::zero requires a trivially copyable type" );

        const size_t nbytes = n * sizeof(T);

        if ( ( reinterpret_cast<uintptr_t>( dst ) & 15 ) == 0 ) {
            // Bulk: 16 byte vector stores
            auto * __restrict__ d16 = reinterpret_cast< uint4 * >( dst );
            const size_t n16 = nbytes / 16;
            for( size_t i = thread_rank(); i < n16; i += num_threads() )
                d16[i] = uint4{ 0, 0, 0, 0 };

            // Remainder (< 16 bytes)
            auto * __restrict__ d1 = reinterpret_cast< unsigned char * >( dst );
            for( size_t i = 16 * n16 + thread_rank(); i < nbytes; i += num_threads() )
                d1[i] = 0;
        } else {
            for( size_t i = thread_rank(); i < n; i += num_threads() )
                dst[i] = T{};
        }
    }

    /**
    * @brief Block level exclusive scan (add) (inplace)
    *
    * @note All data is processed by a single block
    *
    * @warning The block size must be a multiple of gpu::warp_size: the warp
    *          level scans use full mask shuffles, so all warp lanes must be
    *          present (see gpu::device::detail::scan_block_size())
    * 
    * @tparam T        Data type
    * @param data      Source data
    * @param size      Number of elements
    * @return T        Reduction (sum) of all elements
    */
    template < typename T >
    __device__
    inline T exscan_add( T * data, size_t const size ) {

        /// @brief [shared] Sum of previous warp
        __shared__ int prev;
        /// @brief [shared] Temporary results from each warp
        __shared__ int tmp[ gpu::max_warps ];

        if ( block::thread_rank() == 0 ) prev = T{};
        block::sync();

        const int nthreads = gpu::block::num_threads();
        const int nwarps   = gpu::block::num_warps();
        const int lane     = gpu::warp::thread_rank();
        const int wid      = gpu::warp::group_rank();

        for( int base = 0; base < size; base += nthreads ) {
            const int i = base + gpu::block::thread_rank();
            auto s = ( i < size ) ? data[i] : T{};

            auto v = gpu::warp::exscan_add( s );

            // Last lane of each warp publishes that warp's total
            if ( lane == gpu::warp_size - 1 ) tmp[ wid ] = v + s;
            gpu::block::sync();

            // Only warp 0 does this. The number of warps is always <= the warp
            // size, so a single pass suffices.
            if ( wid == 0 ) {
                // Lanes beyond the populated warps contribute zero rather than
                // whatever was left in tmp[] by the previous iteration
                T t = ( lane < nwarps ) ? tmp[ lane ] : T{};
                t = gpu::warp::exscan_add( t );
                if ( lane < nwarps ) tmp[ lane ] = t + prev;
            }
            gpu::block::sync();

            // Add in contribution from previous warps and chunks
            v += tmp[ wid ];
            if ( i < size ) data[i] = v;

            // Running total for the next chunk. The last thread of the block
            // always holds it, since out-of-range elements contribute zero.
            if ( gpu::block::thread_rank() == nthreads - 1 ) prev = v + s;
            gpu::block::sync();
        }

        // Return reduction (sum)
        return prev;
    }

    /**
    * @brief Block level exclusive scan (add)
    *
    * @note All data is processed by a single block
    *
    * @warning The block size must be a multiple of gpu::warp_size, see the
    *          in place version
    * 
    * @tparam T        Data type
    * @param in        Input data
    * @param out       Output data
    * @param size      Number of elements
    * @return T        Reduction (sum) of all elements
    */
    template < typename T >
    __device__
    inline T exscan_add( T * __restrict__ out, T const * __restrict__ in, size_t const size ) {

        /// @brief [shared] Sum of previous warp
        __shared__ int prev;
        /// @brief [shared] Temporary results from each warp
        __shared__ int tmp[ gpu::max_warps ];

        if ( block::thread_rank() == 0 ) prev = T{};
        block::sync();

        const int nthreads = gpu::block::num_threads();
        const int nwarps   = gpu::block::num_warps();
        const int lane     = gpu::warp::thread_rank();
        const int wid      = gpu::warp::group_rank();

        for( int base = 0; base < size; base += nthreads ) {
            const int i = base + gpu::block::thread_rank();
            auto s = ( i < size ) ? in[i] : T{};

            auto v = gpu::warp::exscan_add( s );

            // Last lane of each warp publishes that warp's total
            if ( lane == gpu::warp_size - 1 ) tmp[ wid ] = v + s;
            gpu::block::sync();

            // Only warp 0 does this. The number of warps is always <= the warp
            // size, so a single pass suffices.
            if ( wid == 0 ) {
                // Lanes beyond the populated warps contribute zero rather than
                // whatever was left in tmp[] by the previous iteration
                T t = ( lane < nwarps ) ? tmp[ lane ] : T{};
                t = gpu::warp::exscan_add( t );
                if ( lane < nwarps ) tmp[ lane ] = t + prev;
            }
            gpu::block::sync();

            // Add in contribution from previous warps and chunks
            v += tmp[ wid ];
            if ( i < size ) out[i] = v;

            // Running total for the next chunk. The last thread of the block
            // always holds it, since out-of-range elements contribute zero.
            if ( gpu::block::thread_rank() == nthreads - 1 ) prev = v + s;
            gpu::block::sync();
        }

        // Return reduction (sum)
        return prev;
    }

} // namespace block

namespace grid {
    /**
    * @brief Thread Id inside grid
    * 
    * same as grid.thread_rank() in CUDA cooperative groups, assuming that only 
    * threadIdx.x and blockIdx.x are used.
    * 
    */
    __device__ __forceinline__
    int thread_rank() {
        return threadIdx.x + blockIdx.x * blockDim.x;
    }

    /**
     * @brief Total number of threads in grid
     */
    __device__ __forceinline__
    int num_threads() {
        return blockDim.x * gridDim.x;
    }
}

/**
 * @brief Device routines
 * 
 */
namespace device {
    
    /**
     * @brief Class representing a scalar variable in device memory
     * 
     * @note This class simplifies the creation of scalar variables in unified
     *       memory. Note that getting the variable in the host (`get()`) will
     *       always cause a memcpy from device to host.
     * 
     * @tparam T    variable datatype
     */
    template< typename T> class var {
        private:
    
        T * data = nullptr;
    
        public:
    
        /**
         * @brief Construct a new var<T> object
         * 
         */
        var() {
            gpu::check_err( cudaMalloc( &data, sizeof(T) ), 
                            "Unable to allocate memory for device::var" );
        }
    
        /**
         * @brief Construct a new var<T> object and set value to val
         * 
         * @param val 
         */
        explicit var( const T val ) : var() { set( val ); }
    
        /**
         * @brief Destroy the var<T> object
         * 
         */
        ~var() {
            if ( data ) {
                gpu::check_err_noexcept( cudaFree( data ),
                "Unable to free memory for device::var" );
            }
        }

        /**
         * @brief Delete copy constructor
         * 
         */
        var( var const & ) = delete;

        /**
         * @brief Delete copy assignement
         * 
         * @return var& 
         */
        var & operator=( var const & ) = delete;
        
        /**
         * @brief Move constructor
         * 
         * @param other 
         */
        var( var && other ) noexcept : data( other.data ) { 
            other.data = nullptr; 
        }

        /**
         * @brief Move assigment
         * 
         * @param other 
         * @return var& 
         */
        var & operator=( var && other ) noexcept {
            if ( this != &other ) {
                if ( data ) cudaFree( data );
                data = other.data;
                other.data = nullptr;
            }
            return *this;
        }

        /**
         * @brief Pointer to variable data
         * 
         * @return T* 
         */
        inline T * ptr() const { return data; }

        /**
         * @brief Sets the value of the var<T> object
         * 
         * @note Data is copied to device using cudaMemcpyAsync()
         * 
         * @param val       value to set
         * @return T const  returns same value
         */
        inline T const set( const T val ) {
            auto err = cudaMemcpyAsync( data, &val, sizeof(T), cudaMemcpyHostToDevice );
            gpu::check_err( err, "Failed to copy value to device on device::var.set()" );

            return val;
        }
    
    
        /**
         * @brief Returns value of variable
         * 
         * @warning This will always perform a cudaMemcpy()
         * 
         * @return T const 
         */
        inline T const get() const { 
            
            T val;

            auto err = cudaMemcpy( &val, data, sizeof(T), cudaMemcpyDeviceToHost );
            gpu::check_err( err, "Failed to copy data from device on device::var.get()" );

            return val;
        }

        /**
         * @brief Stream << operator - outputs value of variable.
         * 
         * @warning Device operations will be synchcronized first.
         * 
         * @tparam U 
         * @param os 
         * @param d 
         * @return std::ostream& 
         */
        friend std::ostream& operator<< (std::ostream& os, device::var<T> const & d) { 
            return os << d.get();
        }
    };

    /**
     * @brief Resets the GPU device, stopping any active kernels and clearing error states.
     */
    inline cudaError_t reset() {
        return cudaDeviceReset();
    }


    /**
     * @brief Wait for compute device to finish.
     * 
     * @return      If the GPU is in an error state, the function will return an error
     */
    __host__ inline
    cudaError_t sync() {
        return cudaDeviceSynchronize();
    }

    /**
     * @brief Checks for synchronous (launch) errors only.
     *
     * @note Cheap: does not synchronize. Safe to call after every kernel
     *       launch in production builds.
     */
    inline void check_launch(
        const std::source_location location =
            std::source_location::current() )
    {
        auto err = cudaPeekAtLastError();
        if ( err != cudaSuccess ) {
#ifdef ZPIC_FATAL_THROWS
            (void) cudaGetLastError();
            throw gpu::error( detail::error_message( "CUDA kernel launch failed", err, location ), err );
#endif
            std::cerr << "(*error*) CUDA kernel launch failed at "
                      << location.file_name() << ':' << location.line()
                      << " " << location.function_name() << '\n'
                      << "(*error*) " << cudaGetErrorString(err)
                      << " (" << static_cast<int>(err) << ")\n";
            cudaDeviceReset();
            std::exit(1);
        }
    }

    /**
    * @brief Checks if there are any synchronous or asynchronous errors from CUDA calls
    * 
    * @note If any errors are found the routine will print out the error messages and exit
    *       the program
    */
    inline void check(
        const std::source_location location =
            std::source_location::current() )
    {
        auto err_sync = cudaPeekAtLastError();
        auto err_async = cudaDeviceSynchronize();
        if (( err_sync != cudaSuccess ) || ( err_async != cudaSuccess )) {
#ifdef ZPIC_FATAL_THROWS
            (void) cudaGetLastError();
            const cudaError_t err = ( err_async != cudaSuccess ) ? err_async : err_sync;
            throw gpu::error( detail::error_message( "CUDA device is on error state", err, location ), err );
#endif
            std::cerr << "(*error*) CUDA device is on error state at " 
                    << location.file_name() << ':' << location.line()
                    << " " << location.function_name() << '\n';
            if ( err_sync != cudaSuccess )
                std::cerr << "(*error*) Sync. error message: " 
                        << cudaGetErrorString(err_sync) 
                        << " (" << err_sync << ") \n";
            if ( err_async != cudaSuccess )
                std::cerr << "(*error*) Async. error message: " 
                        << cudaGetErrorString(err_async) 
                        << " (" << err_async << ") \n";
            cudaDeviceReset();
            std::exit(1);
        }
    }


    /**
     * @brief Atomic fetch-add operation. Returns the value before the operation.
     */
    template< typename T >
    __device__ __forceinline__
    auto atomic_fetch_add( T * address, T val ) {
        return atomicAdd( address, val );
    }

    /**
     * @brief Atomic fetch-max operation. Returns the value before the operation.
     */
    template< typename T >
    __device__ __forceinline__
    auto atomic_fetch_max( T * address, T val ) {
        return atomicMax( address, val );
    }

    /**
     * @brief Atomic fetch-min operation. Returns the value before the operation.
     */
    template< typename T >
    __device__ __forceinline__
    auto atomic_fetch_min( T * address, T val ) {
        return atomicMin( address, val );
    }

    /**
     * @brief Atomic fetch-max for float
     *
     * @note CUDA has no floating point atomicMax; see block::atomic_fetch_max.
     * @warning Undefined for NaN operands.
     */
    __device__ __forceinline__
    float atomic_fetch_max( float * address, float val ) {
        return ( val >= 0.0f )
            ? __int_as_float(  atomicMax( reinterpret_cast<int *>(address),
                                          __float_as_int(val) ) )
            : __uint_as_float( atomicMin( reinterpret_cast<unsigned int *>(address),
                                          __float_as_uint(val) ) );
    }

    /**
     * @brief Atomic fetch-min for float
     *
     * @warning Undefined for NaN operands.
     */
    __device__ __forceinline__
    float atomic_fetch_min( float * address, float val ) {
        return ( val >= 0.0f )
            ? __int_as_float(  atomicMin( reinterpret_cast<int *>(address),
                                          __float_as_int(val) ) )
            : __uint_as_float( atomicMax( reinterpret_cast<unsigned int *>(address),
                                          __float_as_uint(val) ) );
    }
    
    namespace detail {
    
    /**
     * @brief Single block exclusive scan (add) kernel
     *
     * Every thread in the block executes every loop iteration, with
     * out-of-range elements contributing zero.
     *
     * Because the inactive lanes contribute zero, the running total carried in
     * `prev` is still correct in the final partial chunk.
     *
     * @note `out` and `in` may alias (in place operation), so neither is
     *       marked __restrict__.
     *
     * @tparam T            Template datatype
     * @param out           Output data buffer
     * @param in            Input data buffer
     * @param size          Data buffer size (number of elements)
     * @param reduction     Output reduction (optional). Set to a non-null
     *                      pointer to store the global sum on this address.
     */
    template < typename T >
    __global__
    void exscan_add_kernel( T * out, T const * in, size_t const size, T * reduction )
    {
        T sum = block::exscan_add(out, in, size);

        // The reduction (sum) value is also available, store it if requested
        if ( reduction != nullptr && block::thread_rank() == 0 ) *reduction = sum;
    }

    /**
     * @brief Block size for the single block scan.
     *
     * Rounded to a whole number of warps, as required by the full-mask warp
     * primitives, and capped at max_warps * warp_size.
     */
    __host__ inline
    unsigned int scan_block_size( size_t const size ) {
        constexpr unsigned int max_block = gpu::max_warps * gpu::warp_size;
        if ( size == 0 ) return gpu::warp_size;
        size_t rounded = ( ( size + gpu::warp_size - 1 ) / gpu::warp_size ) * gpu::warp_size;
        return ( rounded < max_block ) ? static_cast<unsigned int>( rounded ) : max_block;
    }

    } // namespace detail
    
    /**
     * @brief Perform exclusive scan (add) operation on device (in place)
     *
     * @warning This runs on a single block, i.e. a single SM, so it does not
     *          scale with array size. For large buffers use
     *          cub::DeviceScan::ExclusiveSum instead.
     *
     * @tparam T        Template data type
     * @param data      Data buffer (input/output)
     * @param size      Data buffer size (number of elements)
     */
    template< typename T >
    __host__ inline
    void exscan_add( T * const data, size_t const size )
    {
        if ( size == 0 ) return;
        const unsigned int block = detail::scan_block_size( size );
        detail::exscan_add_kernel<<< 1, block >>>( data, data, size, static_cast<T*>(nullptr) );
        check_launch();
    }

    /**
     * @brief Perform exclusive scan (add) operation on device
     *
     * @warning Single block; see the in place overload.
     *
     * @tparam T        Template data type
     * @param out       Output buffer
     * @param in        Input buffer
     * @param size      Data buffer size (number of elements)
     */
    template< typename T >
    __host__ inline
    void exscan_add( T * const out, T const * const in, size_t const size )
    {
        if ( size == 0 ) return;
        const unsigned int block = detail::scan_block_size( size );
        detail::exscan_add_kernel<<< 1, block >>>( out, in, size, static_cast<T*>(nullptr) );
        check_launch();
    }
    

    /**
     * @brief Perform exclusive scan (add) on device, return the total on host
     *
     * @note This synchronizes with the device.
     * @warning Single block; see the in place overload.
     *
     * @tparam T        Template data type
     * @param data      Data buffer (input/output)
     * @param size      Data buffer size (number of elements)
     * @return T        Sum of all elements
     */
    template< typename T >
    __host__ inline
    T exscan_reduce_add( T * const data, size_t const size )
    {
        if ( size == 0 ) return T{};
        var<T> sum;
        const unsigned int block = detail::scan_block_size( size );
        detail::exscan_add_kernel<<< 1, block >>>( data, data, size, sum.ptr() );
        check_launch();
        return sum.get();
    }

        template< typename T >
    __host__ inline
    T exscan_reduce_add( T * const out, T const * const in, size_t const size )
    {
        if ( size == 0 ) return T{};
        var<T> sum;
        const unsigned int block = detail::scan_block_size( size );
        detail::exscan_add_kernel<<< 1, block >>>( out, in, size, sum.ptr() );
        check_launch();
        return sum.get();
    }

} // namespace device

} // namespace gpu

