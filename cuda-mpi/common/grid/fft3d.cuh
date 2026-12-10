#pragma once

/**
 * @file fft3d.cuh
 * @brief 3D real to complex / complex to real FFTs using cuFFTMp
 *
 * @details Uses the cuFFTMp built-in slab data distributions:
 *
 *  - Real space data is split along z (the slowest dimension), i.e. the
 *    parallel partition must be (1, 1, P). The real data is padded along x
 *    to 2 * (nx/2 + 1) values for the in-place transforms.
 *  - k-space data (x = kx, nx/2 + 1 values; y = ky; z = kz) is split along
 *    ky. Each rank holds a natural order [kz][ky_local][kx] block, i.e. kx
 *    varies fastest, then ky, then kz. The k-space grids use the (1, P, 1)
 *    partition obtained by swapping y and z in the real space partition
 *    (mpi::cart3d::swap_yz_t).
 *
 * @note The k-space layout is the one documented for the single process,
 *       multi-GPU cuFFT API (each GPU holds the full x and z extents, split
 *       along y after the transform); it is checked by the em3ds FFT unit
 *       tests.
 */

#include <iostream>
#include <cstddef>
#include <string>
#include <memory>
#include <algorithm>
#include <vector>

#include "fft.cuh"

#include "../core/vec_types.cuh"
#include "../parallel/parallel.hpp"
#include "tiled3d.cuh"
#include "tiled3d_vec3.cuh"
#include "flat3d.cuh"
#include "flat3d_xyz.cuh"

namespace grid {

namespace fft {

/**
 * @brief Returns k-space coordinates from global k-space grid coordinates
 *
 * @note kx runs from 0 to nx/2 (r2c half spectrum), ky and kz are stored in
 *       FFT order (0, 1, ..., n/2-1 or (n-1)/2, then the negative modes)
 *
 * @param gix       Global k-space grid coordinate
 * @param gdims     Global k-space grid dimensions
 * @param dk        k-space cell size
 * @return float3
 */
__host__ __device__
inline float3 k( const int3 gix, const uint3 gdims, const float3 dk ) {
    static_assert( kspace_transposed == false , "this only works for normal k-space layout");
    return {
        gix.x * dk.x,
        (( 2 * gix.y < int(gdims.y) ) ? gix.y : ( gix.y - static_cast<int>(gdims.y) ) ) * dk.y,
        (( 2 * gix.z < int(gdims.z) ) ? gix.z : ( gix.z - static_cast<int>(gdims.z) ) ) * dk.z
    };
}

/**
 * @brief Get cell size in k-space
 *
 * @param box       Box size in real space (not number of cells)
 * @return float3   k-space cell size
 */
inline float3 dk( float3 box ) {
    constexpr float pi = 3.14159265358979323846f;
    return float3{ 2 * pi / box.x, 2 * pi / box.y, 2 * pi / box.z };
}

/**
 * @brief Global dimension of complex grid for r2c and c2r transforms
 *
 * @note x is kx (nx/2+1 values), y is ky (ny values), z is kz (nz values)
 *
 * @param global_dims   Global real space dimensions
 * @return uint3
 */
inline uint3 global_kdims( const uint3 global_dims ) {
    return make_uint3( global_dims.x/2 + 1, global_dims.y, global_dims.z );
}

/**
 * @brief Get local dimensions for a 3D R2C/C2R transform
 *
 * @note Real space is split along z; k-space (x = kx, y = ky, z = kz) is
 *       split along ky, following the cuFFTMp built-in slab distributions
 *       (the first n % P ranks get one extra slab)
 *
 * @param global_dims   (in) Global real space dimensions
 * @param part          (in) Parallel partition, must be (1, 1, P)
 * @param local_dims    (out) Local real grid dimensions
 * @param local_start   (out) Start position of local real grid
 * @param local_kdims   (out) Local k-space grid dimension
 * @param local_kstart  (out) Start position of local k-space grid
 * @return std::size_t  Required capacity (number of complex elements)
 */
inline std::size_t local_size_3d(
    uint3 const global_dims, const mpi::cart3d & part,
    uint3 & local_dims, uint3 & local_start,
    uint3 & local_kdims, uint3 & local_kstart ) {

    if ( part.dims.x != 1 || part.dims.y != 1 ) {
        util::fatal("3D FFT operations require that the domain is only"
                    " partitioned along the z direction" );
    }

    ///@brief number of parallel nodes (along z)
    int size = part.dims.z;
    ///@brief node rank (along z)
    int rank = part.get_coords().z;

    // cuFFTMp assigns slabs by communicator rank, which must match the z coordinate
    int comm_rank;
    MPI_Comm_rank( part.get_comm(), & comm_rank );
    if ( comm_rank != rank ) {
        util::fatal( "FFT: communicator rank does not match partition z coordinate" );
    }

    ///@brief Number of complex elements along x (and kx)
    unsigned int nxc = global_dims.x / 2 + 1;

    if ( global_dims.z < static_cast<unsigned>(size) ||
         global_dims.y < static_cast<unsigned>(size) ) {
        util::fatal( "3D FFT: cuFFTMp requires at least one z plane and one ky plane per rank" );
    }

    /**
    * @brief cuFFTMp built-in slab distribution of n items over P ranks
    */
    auto slab = [ size, rank ] ( const int n, unsigned & count, unsigned & start ) {
        const int q = n / size;
        const int r = n % size;
        count = q + ( rank < r ? 1 : 0 );
        start = rank * q + std::min( rank, r );
    };

    // Spatial coordinate partition (partition along z)
    local_dims.x  = global_dims.x;
    local_start.x = 0;
    local_dims.y  = global_dims.y;
    local_start.y = 0;
    slab( global_dims.z, local_dims.z, local_start.z );

    // k-space partition (along ky)
    local_kdims.x  = nxc;
    local_kstart.x = 0;
    slab( global_dims.y, local_kdims.y, local_kstart.y );
    local_kdims.z  = global_dims.z;
    local_kstart.z = 0;

    // Minimum number of complex elements to allocate
    return std::max(
            static_cast<std::size_t>( local_dims.z ) * local_dims.y * nxc,              // padded real data
            static_cast<std::size_t>( local_kdims.z ) * local_kdims.y * local_kdims.x   // complex data
        );
}

/**
 * @brief 3D FFT plan (base class for r2c_plan3d / c2r_plan3d)
 *
 */
class fft_plan3d {

    protected:

    /// @brief cufftMp plan
    cufftHandle plan = 0;

    /**
     * @brief Size (in elements) of k-space grid (complex values)
     *
     * @note NVSHMEM requires the same allocation size on every PE, so the
     *       size is the maximum local size over all ranks
     */
    std::size_t capacity = 0;

    /**
     * @brief Allocate k-space buffer for use with transform
     *
     * @note The buffer will have space for `capacity` complex values. This
     *       value is initialized in the constructor and is the same on all
     *       PEs.
     * @warning Collective (symmetric allocation)
     *
     * @return complex_t*
     */
    complex_t * kspace_buffer() {
        const std::size_t bytes = capacity * sizeof( complex_t );
        complex_t * ptr = static_cast<complex_t *>( nvshmem_malloc( bytes ) );
        if ( ptr == nullptr ) {
            util::fatal( "nvshmem_malloc failed for " +
                    std::to_string( bytes ) +
                    " bytes, consider increasing NVSHMEM_SYMMETRIC_SIZE" );
        }
        return ptr;
    }

    /**
     * @brief Padded real data stride (values), x varies fastest
     */
    uint3 real_stride() const noexcept {
        const unsigned nxp = 2 * ( global_dims.x / 2 + 1 );
        return make_uint3( 1, nxp, nxp * global_dims.y );
    }

    private:

    /// @brief Local real space dimension
    uint3 local_dims;

    /// @brief Position of local real space grid on global grid
    uint3 local_start;

    /// @brief Local k-space grid dimension
    uint3 local_kdims;

    /// @brief Position of local k-space grid on global grid
    uint3 local_kstart;

    /// @brief Internal workspace used
    std::size_t workspace;

    /// @brief MPI communicator (cuFFTMp keeps a pointer to it, must outlive the plan)
    MPI_Comm comm;

    /**
     * @brief Checks that a tiled grid matches the plan's real space partition
     *
     * @note Calls mpi::abort() on failure
     */
    void check_source( const uint3 in_local_dims, const uint3 in_local_start ) const {
        if (( in_local_dims.x != local_dims.x ) ||
            ( in_local_dims.y != local_dims.y ) ||
            ( in_local_dims.z != local_dims.z )) {
            mpi::cout << "Source grid local dimensions (" << in_local_dims
                      << ") and FFT plan local dimensions (" << local_dims
                      << ") don't match. For tiled grids the number of z tiles must"
                         " be divisible by the number of processes, aborting.\n";
            mpi::abort(1);
        }

        if (( in_local_start.x != local_start.x ) ||
            ( in_local_start.y != local_start.y ) ||
            ( in_local_start.z != local_start.z )) {
            mpi::cout << "Source grid local start positions don't match FFT plan."
                         " For tiled grids the number of z tiles must be divisible"
                         " by the number of processes, aborting.\n";
            mpi::abort(1);
        }
    }

    public:

    /// @brief Real space global data dimensions
    const uint3 global_dims;

    /// @brief Parallel partition (real space)
    const mpi::cart3d & part;

    /**
     * @brief k-space parallel partition, (1, P, 1)
     *
     * @note k-space grids created by this plan keep a reference to it, so
     *       they must be destroyed before the plan
     */
    std::unique_ptr<mpi::cart3d> part_kspace;

    /**
     * @brief Construct a new fft plan object
     *
     * @note Collective
     *
     * @param global_dims   Global real space dimensions
     * @param part          Parallel partition, must be (1, 1, P)
     * @param type          Transform type (R2C/C2R)
     */
    fft_plan3d( const uint3 global_dims, const mpi::cart3d & part, const cufftType type ) :
        global_dims( global_dims ), part( part ) {

        // Initialize dimensions of local real / k-space grids (also validates
        // the parallel partition)
        capacity = local_size_3d( global_dims, part,
            local_dims, local_start, local_kdims, local_kstart );

        // For NVSHMEM, capacity must be the maximum of all nodes
        part.allreduce( &capacity, 1, mpi::max );

        comm = part.get_comm();

        // Create the plan
        CUFFT_CHECK( cufftCreate(&plan) );
        // Attach the MPI communicator to the plan
        CUFFT_CHECK( cufftMpAttachComm( plan, CUFFT_COMM_MPI, &comm));

        // Set default subformats
        CUFFT_CHECK(cufftXtSetSubformatDefault(plan, CUFFT_XT_FORMAT_INPLACE, CUFFT_XT_FORMAT_INPLACE_SHUFFLED));

        // Make the 3D transform plan (C order: slowest dimension, z, first)
        CUFFT_CHECK(cufftMakePlan3d(plan, global_dims.z, global_dims.y, global_dims.x, type, &workspace) );

        // k-space grids use the y / z swapped partition
        part_kspace = std::make_unique<mpi::cart3d>( part, mpi::cart3d::swap_yz_t {} );
    }

    /**
     * @brief Construct a new fft plan object from a tiled grid source
     *
     * @param source    Tiled grid source
     * @param type      Transform type (R2C/C2R)
     */
    fft_plan3d( const grid::tiled3d<float> & source, const cufftType type ):
        fft_plan3d( source.get_global_dims(), source.get_part(), type ) {
        check_source( source.get_local_dims(), source.get_local_tile_start() * source.tile_dims );
    }

    /**
     * @brief Construct a new fft plan object from a tiled vec3 grid source
     *
     * @param source    Tiled grid source
     * @param type      Transform type (R2C/C2R)
     */
    fft_plan3d( const grid::tiled3d_vec3<float> & source, const cufftType type ):
        fft_plan3d( source.get_global_dims(), source.get_part(), type ) {
        check_source( source.get_local_dims(), source.get_local_tile_start() * source.tile_dims );
    }

    fft_plan3d( const fft_plan3d & ) = delete;
    fft_plan3d & operator=( const fft_plan3d & ) = delete;

    /**
     * @brief Destroy the plan object
     *
     */
    ~fft_plan3d() {
        cufftDestroy( plan );
    }

    /**
     * @brief Set stream for the transforms
     *
     * @param stream    CUDA stream
     */
    void set_stream( const cudaStream_t stream ) {
        CUFFT_CHECK( cufftSetStream( plan, stream ) );
    }

    inline uint3 get_global_dims() const noexcept { return global_dims; }

    /**
    * @brief Global dimension of complex grid (x = kx, y = ky, z = kz)
    * @return uint3
    */
    inline uint3 get_global_kdims( ) const noexcept { return ::grid::fft::global_kdims( global_dims ); }

    inline uint3 get_local_dims( ) const noexcept { return local_dims; }
    inline uint3 get_local_start( ) const noexcept { return local_start; }
    inline uint3 get_local_kdims( ) const noexcept { return local_kdims; }
    inline uint3 get_local_kstart( ) const noexcept { return local_kstart; }
    inline std::size_t get_capacity() const noexcept { return capacity; }

    /**
     * @brief Create a flat grid for the k-space data
     *
     * @warning Collective (symmetric allocation). The grid references this
     *          plan's k-space partition, so it must not outlive the plan.
     *
     * @return grid::flat3d<complex_t>
     */
    inline grid::flat3d<complex_t> kspace_grid( ) {
        auto release = [ ] (complex_t * p ){ nvshmem_free( p ); };
        return grid::flat3d<complex_t> (
            global_kdims( global_dims ), local_kdims, local_kstart, *part_kspace,
            kspace_buffer(), capacity, release
        );
    }

    /**
     * @brief Allocate a new flat grid for the k-space data
     *
     * @return grid::flat3d<complex_t>*
     */
    inline grid::flat3d<complex_t>* new_kspace_grid () {
        return new grid::flat3d<complex_t>( kspace_grid() );
    }

    /**
     * @brief Create a flat3d_xyz grid for the k-space data
     *
     * @warning Collective (symmetric allocation). The grid references this
     *          plan's k-space partition, so it must not outlive the plan.
     *
     * @return grid::flat3d_xyz<complex_t>
     */
    inline grid::flat3d_xyz<complex_t> kspace_grid3( ) {
        auto release = [ ] (complex_t * p ){ nvshmem_free( p ); };
        return grid::flat3d_xyz<complex_t> (
            global_kdims( global_dims ), local_kdims, local_kstart, *part_kspace,
            kspace_buffer(), kspace_buffer(), kspace_buffer(),
            capacity, release
        );
    }

    /**
     * @brief Allocate a new flat3d_xyz grid for the k-space data
     *
     * @return grid::flat3d_xyz<complex_t>*
     */
    inline grid::flat3d_xyz<complex_t>* new_kspace_grid3() {
        return new grid::flat3d_xyz<complex_t>( kspace_grid3() );
    }
};

/**
 * @brief Real to complex 3D FFT plan
 *
 */
class r2c_plan3d : public fft_plan3d {

    public:

    /**
     * @brief Construct a new r2c plan object
     *
     * @param global_dims   Global dimensions of real space data
     * @param part          Parallel partition
     */
    r2c_plan3d( const uint3 global_dims, const mpi::cart3d & part ) :
        fft_plan3d( global_dims, part, CUFFT_R2C ) { }

    /**
     * @brief Construct an FFT plan object from a tiled grid object
     *
     * @param source    Source object. Only global dimensions, parallel
     *                  partition and local position are used.
     */
    r2c_plan3d( const grid::tiled3d<float> & source ):
        fft_plan3d( source, CUFFT_R2C ) { }

    r2c_plan3d( const grid::tiled3d_vec3<float> & source ):
        fft_plan3d( source, CUFFT_R2C ) { }

    /**
     * @brief Stream extraction
     */
    friend std::ostream& operator<<(std::ostream& os, r2c_plan3d & obj) {
        os << "FFT r2c 3D plan, dims: " << obj.global_dims;
        return os;
    }

    /**
     * @brief Perform real to complex transform
     *
     * @note Collective
     *
     * @param output        Output grid (complex)
     * @param input         Input grid (real)
     */
    void transform( grid::flat3d<complex_t> & output, const grid::tiled3d<float> & input ) {

        float * data = reinterpret_cast<float *>( output.data() );

        // Gather input data (padded along x)
        input.gather( data, real_stride() );

        CUFFT_CHECK(
            cufftExecR2C( plan,
            reinterpret_cast<cufftReal *>( data ),
            reinterpret_cast<cufftComplex *>( data ) )
        );
    }

    /**
     * @brief Perform real to complex transform of all vector components
     *
     * @note Collective
     *
     * @param output        Output grid (complex)
     * @param input         Input grid (real)
     */
    void transform( grid::flat3d_xyz<complex_t> & output, const grid::tiled3d_vec3<float> & input ) {

        float * x_data = reinterpret_cast<float *>(output.x());
        float * y_data = reinterpret_cast<float *>(output.y());
        float * z_data = reinterpret_cast<float *>(output.z());

        input.gather( x_data, y_data, z_data, real_stride() );

        // Perform the transforms in-place
        CUFFT_CHECK( cufftExecR2C( plan, reinterpret_cast<cufftReal *>(x_data), reinterpret_cast<cufftComplex*>(x_data) ) );
        CUFFT_CHECK( cufftExecR2C( plan, reinterpret_cast<cufftReal *>(y_data), reinterpret_cast<cufftComplex*>(y_data) ) );
        CUFFT_CHECK( cufftExecR2C( plan, reinterpret_cast<cufftReal *>(z_data), reinterpret_cast<cufftComplex*>(z_data) ) );
    }
};

/**
 * @brief Complex to real 3D FFT plan
 *
 */
class c2r_plan3d : public fft_plan3d {
    private:

    /// @brief Scratch buffer (symmetric), so transform() preserves its input
    complex_t * scratch = nullptr;

    /// @brief Additional scratch memory for vec3 transform (y)
    complex_t * scratch_y = nullptr;

    /// @brief Additional scratch memory for vec3 transform (z)
    complex_t * scratch_z = nullptr;

    public:

    /**
     * @brief Construct a new c2r plan object
     *
     * @param global_dims   Global dimensions of real space data
     * @param part          Parallel partition
     */
    c2r_plan3d( const uint3 global_dims, const mpi::cart3d & part ) :
        fft_plan3d( global_dims, part, CUFFT_C2R ) { }

    /**
     * @brief Construct a new c2r plan object from a tiled grid object
     *
     * @param dest      Destination object. Only global dimensions, parallel
     *                  partition and local position are used.
     */
    c2r_plan3d( const grid::tiled3d<float> & dest ):
        fft_plan3d( dest, CUFFT_C2R ) { }

    c2r_plan3d( const grid::tiled3d_vec3<float> & dest ):
        fft_plan3d( dest, CUFFT_C2R ) { }

    /**
     * @brief Destroy the c2r plan object
     *
     * @warning Collective if the scratch buffers were allocated (symmetric
     *          memory)
     */
    ~c2r_plan3d( ){
        if ( scratch   != nullptr ) nvshmem_free( scratch  );
        if ( scratch_y != nullptr ) nvshmem_free( scratch_y );
        if ( scratch_z != nullptr ) nvshmem_free( scratch_z );
    }

    /**
     * @brief Normalization factor
     *
     * @return float    1/(dims.x * dims.y * dims.z)
     */
    inline float norm( ) const {
        return 1.f / ( static_cast<float>( global_dims.x ) * global_dims.y * global_dims.z );
    }

    /**
     * @brief Stream extraction
     */
    friend std::ostream& operator<<(std::ostream& os, const c2r_plan3d& obj) {
        return os << "FFT c2r 3D plan, dims: " << obj.global_dims;
    }

    /**
     * @brief Perform complex to real transform (normalized)
     *
     * @note Collective. The input grid is not modified (the transform is done
     *       on an internal scratch buffer). Output guard cells are updated.
     *
     * @param output        Output grid (real)
     * @param input         Input grid (complex)
     */
    void transform( grid::tiled3d<float> & output, const grid::flat3d<complex_t> & input ) {

        // If scratch buffers have not been allocated yet, do so now
        if ( scratch == nullptr ) scratch = kspace_buffer();

        // Copy input data to scratch
        gpu::device::memcpy_todevice( scratch, input.data(), input.buffer_size() );

        // Perform in-place transform of scratch
        CUFFT_CHECK( cufftExecC2R( plan, reinterpret_cast<cufftComplex *>( scratch ), reinterpret_cast<cufftReal *>( scratch ) ) );

        // Buffer now holds padded real-space slabs
        output.scatter( reinterpret_cast<float *>(scratch), norm(), real_stride() );
    }

    /**
     * @brief Perform complex to real transform of all vector components
     *        (normalized)
     *
     * @note Collective. The input grid is not modified (the transforms are
     *       done on internal scratch buffers). Output guard cells are updated.
     *
     * @param output        Output grid (real)
     * @param input         Input grid (complex)
     */
    void transform( grid::tiled3d_vec3<float> & output, const grid::flat3d_xyz<complex_t> & input ) {

        // If scratch buffers have not been allocated yet, do so now
        if ( scratch   == nullptr ) scratch   = kspace_buffer();
        if ( scratch_y == nullptr ) scratch_y = kspace_buffer();
        if ( scratch_z == nullptr ) scratch_z = kspace_buffer();

        // Copy input data to scratch
        gpu::device::memcpy_todevice( scratch  , input.x(), input.buffer_size() );
        gpu::device::memcpy_todevice( scratch_y, input.y(), input.buffer_size() );
        gpu::device::memcpy_todevice( scratch_z, input.z(), input.buffer_size() );

        // Perform in-place transforms of scratch buffers
        CUFFT_CHECK( cufftExecC2R( plan, reinterpret_cast<cufftComplex *>( scratch   ), reinterpret_cast<cufftReal *>( scratch   ) ) );
        CUFFT_CHECK( cufftExecC2R( plan, reinterpret_cast<cufftComplex *>( scratch_y ), reinterpret_cast<cufftReal *>( scratch_y ) ) );
        CUFFT_CHECK( cufftExecC2R( plan, reinterpret_cast<cufftComplex *>( scratch_z ), reinterpret_cast<cufftReal *>( scratch_z ) ) );

        // Scatter data into output grid and normalize
        output.scatter(
            reinterpret_cast<float *>( scratch   ),
            reinterpret_cast<float *>( scratch_y ),
            reinterpret_cast<float *>( scratch_z ),
            norm(), real_stride() );
    }
};

/**
 * @brief Rotates local k-space data so that the ky and kz axes are monotonic
 *
 * @note k-space data is stored in FFT order along ky and kz (see
 *       grid::fft::k()). Rotating by ceil(n/2) gives a monotonic axis running
 *       from -floor(n/2) to floor((n-1)/2) modes. kz is local to each rank
 *       (rotated locally); ky is split across ranks, so the rotated ky rows
 *       are exchanged between ranks. Each rank keeps its local number of ky
 *       rows and its local start position, i.e. the output has the same
 *       local extent as the input.
 * @note Collective
 *
 * @param h_in          Host buffer with local k-space data, stored as
 *                      [kz][ky_local][kx]
 * @param local_dims    Local grid dimensions (x = kx, y = ky, z = kz)
 * @param local_start   Start position of local grid
 * @param global_dims   Global grid dimensions
 * @param comm          k-space grid communicator (rank order must follow
 *                      the ky split)
 * @return              Host buffer with the rotated data (same layout and
 *                      size as the input)
 */
inline std::vector<complex_t> kspace_rotate( const complex_t * h_in,
    const uint3 local_dims, const uint3 local_start, const uint3 global_dims, MPI_Comm comm ) {

    if ( local_dims.x != global_dims.x || local_dims.z != global_dims.z ||
         local_start.x != 0 || local_start.z != 0 ) {
        util::fatal( "kspace_rotate(): k-space data must be split along ky only" );
    }

    const int nx = local_dims.x;
    const int ny = global_dims.y;
    const int nz = global_dims.z;
    const int n  = local_dims.y;
    const int s  = local_start.y;

    // Output row j' takes input row (j' + yroll) % ny, output plane k' takes
    // input plane (k' + zroll) % nz
    const int yroll = ( ny + 1 ) / 2;
    const int zroll = ( nz + 1 ) / 2;

    const std::size_t row_size = static_cast<std::size_t>( nx ) * nz;   // one ky row, all kz planes
    std::vector<complex_t> out( row_size * n );

    // Copies (rotated) ky row j_in (local) into a packed row buffer [kz][kx]
    auto pack = [&]( const int j_in, complex_t * dst ) {
        for( int k = 0; k < nz; k++ ) {
            const complex_t * src = & h_in[ ( static_cast<std::size_t>( ( k + zroll ) % nz ) * n + j_in ) * nx ];
            std::copy( src, src + nx, & dst[ static_cast<std::size_t>( k ) * nx ] );
        }
    };

    // Stores a packed row buffer as (output) ky row j_out (local)
    auto unpack = [&]( const complex_t * src, const int j_out ) {
        for( int k = 0; k < nz; k++ ) {
            const complex_t * row = & src[ static_cast<std::size_t>( k ) * nx ];
            std::copy( row, row + nx, & out[ ( static_cast<std::size_t>( k ) * n + j_out ) * nx ] );
        }
    };

    int nproc, rank;
    MPI_Comm_size( comm, &nproc );
    MPI_Comm_rank( comm, &rank );

    if ( nproc == 1 ) {
        std::vector<complex_t> row( row_size );
        for( int j = 0; j < n; j++ ) {
            pack( ( j + yroll ) % ny, row.data() );
            unpack( row.data(), j );
        }
        return out;
    }

    // Local ky range of every rank
    int my_range[2] = { s, n };
    std::vector<int> range( 2 * nproc );
    MPI_Allgather( my_range, 2, MPI_INT, range.data(), 2, MPI_INT, comm );

    // Owner of each (input) ky row
    std::vector<int> owner( ny, -1 );
    for( int r = 0; r < nproc; r++ )
        for( int j = range[2*r]; j < range[2*r] + range[2*r+1]; j++ ) owner[j] = r;

    // Rows to send to each rank (in ascending output order of the
    // destination) and to receive from each rank (in ascending local output
    // order)
    std::vector<int> scount( nproc, 0 ), rcount( nproc, 0 );
    std::vector<int> send_rows;
    for( int q = 0; q < nproc; q++ ) {
        for( int jo = range[2*q]; jo < range[2*q] + range[2*q+1]; jo++ ) {
            const int ji = ( jo + yroll ) % ny;
            if ( owner[ji] == rank ) { send_rows.push_back( ji - s ); scount[q]++; }
        }
    }
    for( int jo = s; jo < s + n; jo++ ) rcount[ owner[ ( jo + yroll ) % ny ] ]++;

    std::vector<int> sdispl( nproc, 0 ), rdispl( nproc, 0 );
    for( int r = 1; r < nproc; r++ ) {
        sdispl[r] = sdispl[r-1] + scount[r-1];
        rdispl[r] = rdispl[r-1] + rcount[r-1];
    }

    std::vector<complex_t> sbuf( row_size * send_rows.size() );
    for( std::size_t i = 0; i < send_rows.size(); i++ ) pack( send_rows[i], & sbuf[ i * row_size ] );

    std::vector<complex_t> rbuf( row_size * n );

    // Each message element is one packed ky row
    MPI_Datatype row_type;
    MPI_Type_contiguous( 2 * row_size, MPI_FLOAT, &row_type );
    MPI_Type_commit( &row_type );
    MPI_Alltoallv( sbuf.data(), scount.data(), sdispl.data(), row_type,
                   rbuf.data(), rcount.data(), rdispl.data(), row_type, comm );
    MPI_Type_free( &row_type );

    // Rows from each source rank arrive in ascending output order
    std::vector<int> rpos( rdispl );
    for( int jo = s; jo < s + n; jo++ ) {
        const int p = owner[ ( jo + yroll ) % ny ];
        unpack( & rbuf[ rpos[p]++ * row_size ], jo - s );
    }

    return out;
}

/**
 * @brief Select one component of a vector k-space grid
 *
 * @param cf    Vector k-space grid
 * @param fc    Field component
 * @return      Device pointer to the component data
 */
inline const complex_t * kspace_component( const grid::flat3d_xyz<complex_t> & cf, const fcomp::cart fc ) {
    switch( fc ) {
    case fcomp::cart::x : return cf.x();
    case fcomp::cart::y : return cf.y();
    case fcomp::cart::z : return cf.z();
    default:
        util::fatal( "kspace_save(): invalid field component" );
    }
    return nullptr;
}

namespace detail {

/**
 * @brief Copies local k-space data to the host and rotates ky / kz
 *        (see kspace_rotate())
 */
inline std::vector<complex_t> kspace_rotated_host( const complex_t * d_data,
    const uint3 local_dims, const uint3 local_start, const uint3 global_dims, MPI_Comm comm ) {

    const std::size_t size = static_cast<std::size_t>( local_dims.x ) * local_dims.y * local_dims.z;
    std::vector<complex_t> h( size );
    gpu::device::memcpy_tohost( h.data(), d_data, size );
    return kspace_rotate( h.data(), local_dims, local_start, global_dims, comm );
}

/**
 * @brief Saves local k-space data (device buffer) with full metadata,
 *        rotating ky / kz
 */
inline void kspace_save( const complex_t * d_data,
    const uint3 local_dims, const uint3 local_start, const uint3 global_dims, MPI_Comm comm,
    zdf::grid_info &info, const zdf::iteration &iter, const std::string &path ) {

    auto h = kspace_rotated_host( d_data, local_dims, local_start, global_dims, comm );

    // Fill in global grid dimensions
    info.ndims = 3;
    info.count[0] = global_dims.x;
    info.count[1] = global_dims.y;
    info.count[2] = global_dims.z;

    // Information on local chunk of grid data
    zdf::chunk chunk;
    chunk.data = h.data();
    chunk.count[0] = local_dims.x;
    chunk.count[1] = local_dims.y;
    chunk.count[2] = local_dims.z;
    chunk.start[0] = local_start.x;
    chunk.start[1] = local_start.y;
    chunk.start[2] = local_start.z;
    chunk.stride[0] = chunk.stride[1] = chunk.stride[2] = 1;

    zdf::save_grid<complex_t>( chunk, info, iter, path, comm );
}

/**
 * @brief Saves local k-space data (device buffer) without metadata,
 *        rotating ky / kz
 */
inline void kspace_save( const complex_t * d_data,
    const uint3 local_dims, const uint3 local_start, const uint3 global_dims, MPI_Comm comm,
    const std::string & name, const std::string & filename ) {

    auto h = kspace_rotated_host( d_data, local_dims, local_start, global_dims, comm );

    uint64_t global[3] = { global_dims.x, global_dims.y, global_dims.z };
    uint64_t start[3]  = { local_start.x, local_start.y, local_start.z };
    uint64_t local[3]  = { local_dims.x, local_dims.y, local_dims.z };

    zdf::save_grid( h.data(), 3, global, start, local, name, filename, comm );
}

} // namespace detail

/**
 * @brief Saves a 3D k-space grid with full metadata, correcting the ky / kz
 *        layout
 *
 * @note Collective. The ky and kz axis metadata in `info` must describe the
 *       rotated layout, i.e. run from -floor(n/2)*dk to floor((n-1)/2)*dk
 *
 * @param cf        k-space grid
 * @param info      Grid metadata
 * @param iter      Iteration metadata
 * @param path      File path
 */
inline void kspace_save( const grid::flat3d<complex_t> & cf, zdf::grid_info &info, const zdf::iteration &iter, const std::string &path ) {
    detail::kspace_save( cf.data(), cf.get_local_dims(), cf.get_local_start(), cf.get_global_dims(),
        cf.get_part().get_comm(), info, iter, path );
}

/**
 * @brief Saves one component of a 3D vector k-space grid with full
 *        metadata, correcting the ky / kz layout
 *
 * @note Collective. The ky and kz axis metadata in `info` must describe the
 *       rotated layout, i.e. run from -floor(n/2)*dk to floor((n-1)/2)*dk
 *
 * @param cf        Vector k-space grid
 * @param fc        Field component to save
 * @param info      Grid metadata
 * @param iter      Iteration metadata
 * @param path      File path
 */
inline void kspace_save( const grid::flat3d_xyz<complex_t> & cf, const fcomp::cart fc, zdf::grid_info &info, const zdf::iteration &iter, const std::string &path ) {
    detail::kspace_save( kspace_component( cf, fc ), cf.get_local_dims(), cf.get_local_start(), cf.get_global_dims(),
        cf.get_part().get_comm(), info, iter, path );
}

/**
 * @brief Saves a 3D k-space grid (no metadata), correcting the ky / kz
 *        layout
 *
 * @note Collective
 *
 * @param cf        k-space grid
 * @param filename  Output file name (includes path)
 */
inline void kspace_save( const grid::flat3d<complex_t> & cf, const std::string & filename ) {
    detail::kspace_save( cf.data(), cf.get_local_dims(), cf.get_local_start(), cf.get_global_dims(),
        cf.get_part().get_comm(), cf.name, filename );
}

/**
 * @brief Saves one component of a 3D vector k-space grid (no metadata),
 *        correcting the ky / kz layout
 *
 * @note Collective
 *
 * @param cf        Vector k-space grid
 * @param fc        Field component to save
 * @param filename  Output file name (includes path)
 */
inline void kspace_save( const grid::flat3d_xyz<complex_t> & cf, const fcomp::cart fc, const std::string & filename ) {
    detail::kspace_save( kspace_component( cf, fc ), cf.get_local_dims(), cf.get_local_start(), cf.get_global_dims(),
        cf.get_part().get_comm(), cf.name, filename );
}

/**
 * @brief k-space axis limits for the rotated layout written by kspace_save()
 *
 * @param n     Number of modes (global k-space dimension, ky or kz)
 * @param dk    k-space cell size
 * @return      { min, max } = { -floor(n/2) dk, floor((n-1)/2) dk }
 */
inline double2 kspace_axis_range( const unsigned n, const float dk ) {
    return make_double2( - static_cast<double>( dk ) * ( n / 2 ), static_cast<double>( dk ) * ( ( n - 1 ) / 2 ) );
}

} // namespace fft

} // namespace grid
