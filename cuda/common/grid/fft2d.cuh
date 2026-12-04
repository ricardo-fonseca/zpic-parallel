#pragma once

#include <iostream>
#include <cstddef>
#include <string>
#include <algorithm>

#include <cufft.h>

#include "../core/vec_types.cuh"
#include "../core/dims.hpp"
#include "../util/complex.hpp"
#include "../util/math.hpp"
#include "../util/memory.cuh"
#include "../util/error.hpp"
#include "zdf.hpp"

#include "tiled2d.cuh"
#include "flat2d.cuh"

#include "tiled2d_vec3.cuh"
#include "flat2d_xyz.cuh"

namespace grid {

namespace fft {

using complex_t = util::complex64;

static_assert( sizeof( complex_t ) == sizeof( cufftComplex ),
    "complex_t must be layout compatible with cufftComplex" );

/**
 * @brief kspace grid layout
 *
 * @note cuFFT uses the normal (non-transposed) layout, same as the cuFFTMp
 *       (cuda-mpi) and serial FFTW (openmp) versions: x is kx (nx/2+1
 *       values), y is ky (ny values)
 */
inline constexpr bool kspace_transposed = false;

/**
 * @brief Returns k-space coordinate from k-space grid coordinates
 * 
 * @param gix       k-space grid coordinate
 * @param gdims     k-space grid dimensions
 * @param dk        K-space cell size
 * @return float2 
 */
__host__ __device__
inline float2 k( const int2 gix, const uint2 gdims, const float2 dk ) {
    static_assert( kspace_transposed == false , "this only works for normal k-space layout");
    return {
        gix.x * dk.x,
        (( 2 * gix.y < int(gdims.y) ) ? gix.y : ( gix.y - static_cast<int>(gdims.y) ) ) * dk.y
    };
}

namespace detail {

/**
 * @brief Returns a string containing the name of an error code in the enum. 
 *
 * If the error code is not recognized, "Unknown error." is returned.
 * 
 * @param error             Error code to convert to string
 * @return const char*      pointer to a NULL-terminated string
 */
inline const char* getCufftErrStr(cufftResult error) {
  switch (error) {
    case CUFFT_SUCCESS:
      return "The cuFFT operation was successful.";
    case CUFFT_INVALID_PLAN:
      return "cuFFT was passed an invalid plan handle.";
    case CUFFT_ALLOC_FAILED:
      return "cuFFT failed to allocate GPU or CPU memory.";
    case CUFFT_INVALID_VALUE:
      return "User specified an invalid pointer or parameter.";
    case CUFFT_INTERNAL_ERROR:
      return "Driver or internal cuFFT library error.";
    case CUFFT_EXEC_FAILED:
      return "Failed to execute an FFT on the GPU.";
    case CUFFT_SETUP_FAILED:
      return "The cuFFT library failed to initialize.";
    case CUFFT_INVALID_SIZE:
      return "User specified an invalid transform size.";
    case CUFFT_INVALID_DEVICE:
      return "Execution of a plan was on different GPU than plan creation.";
    case CUFFT_NO_WORKSPACE:
      return "No workspace has been provided prior to plan execution.";
    case CUFFT_NOT_IMPLEMENTED:
      return "Function does not implement functionality for parameters given.";
    case CUFFT_NOT_SUPPORTED:
      return "Operation is not supported for parameters given.";
    default:
      return "Unknown error.";
  }
}

}

// The CUFFT_CHECK macro definition
#define CUFFT_CHECK(call)                                                    \
    do {                                                                     \
        cufftResult status = (call);                                         \
        if (status != CUFFT_SUCCESS) {                                       \
            ::util::fatal( std::string( #call ) + " failed with " + ::grid::fft::detail::getCufftErrStr( status ) ); \
        }                                                                    \
    } while (0)

/**
 * @brief Initialize FFT library
 * 
 * @note Does nothing for cuFFT, kept for compatibility with the other
 *       versions of the code
 */
inline void init( ) { }

/**
 * @brief Cleanup FFT library
 * 
 * @note Does nothing for cuFFT, kept for compatibility with the other
 *       versions of the code
 */
inline void cleanup( ) { }

/**
* @brief Get cell size in k-space
* 
* @param box       Box size in real space (not number of cells)
* @return float2   Cell size in k space
*/
inline float2 dk( float2 box ) {
    // Value from GLIBC math.h M_PIf
    constexpr float pi = 3.14159265358979323846f;
    return float2{ 2 * pi / box.x, 2 * pi / box.y };
}

/**
 * @brief Dimensions of complex grid for r2c and c2r transforms
 *
 * @note The k-space grid uses the normal layout: x is kx (nx/2+1 values),
 *       y is ky (ny values)
 * 
 * @param dims      Dimensions of real grid
 * @return uint2 
 */
inline uint2 grid_kdims( const uint2 dims ) {
    static_assert( kspace_transposed == false , "this only works for normal k-space layout");
    return make_uint2( dims.x/2 + 1, dims.y );
}

/**
 * @brief Size of k-space buffers for a 2D R2C/C2R transform
 * 
 * @note The buffers hold either the k-space data or the padded real space
 *       data (in-place transforms). The size is rounded up to a multiple
 *       of 32 complex values (256 bytes), so that vec3 buffers placed
 *       contiguously all share the alignment of the first one
 * 
 * @param dims          Real space dimensions
 * @return std::size_t  Required capacity (number of complex elements)
 */
inline std::size_t size_2d( uint2 const dims ) {
    const auto kdims = grid_kdims( dims );
    return roundup<32>( static_cast<std::size_t>( kdims.x ) * kdims.y );
}

class fft_plan {

    protected:

    /// @brief cuFFT plan (single grid)
    cufftHandle plan = 0;

    /// @brief plan has been created
    bool has_plan = false;

    /**
     * @brief cuFFT plan for vec3 grids (3 transforms in one call)
     * 
     * @note Only created for plans built from a tiled2d_vec3 grid. It requires
     *       the 3 components to be stored contiguously, `capacity` elements
     *       apart, as allocated by kspace_grid3()
     */
    cufftHandle plan3 = 0;

    /// @brief plan3 has been created
    bool has_plan3 = false;

    /**
     * @brief Size (in elements) of k-space buffers (complex values)
     *
     * @note This may be larger than the k-space grid size (real space data
     *       and alignment)
     */
    std::size_t capacity = 0;

    /**
     * @brief Allocate k-space buffer (device memory) for use with transform
     *
     * @note The buffer will have space for `count * capacity` complex values.
     *       Free it with gpu::device::free()
     * 
     * @param count     Number of grids (1 or 3)
     * @return complex_t* 
     */
    complex_t * kspace_buffer( const std::size_t count = 1 ) const {
        return gpu::device::malloc<complex_t>( count * capacity );
    }

    /**
     * @brief Checks if the 3 buffers of a vec3 k-space grid are stored
     *        contiguously (as required by plan3)
     * 
     * @param x     x component buffer
     * @param y     y component buffer
     * @param z     z component buffer
     * @return true if plan3 can be used on these buffers
     */
    bool use_plan3( const complex_t * x, const complex_t * y, const complex_t * z ) const noexcept {
        return has_plan3 && ( y == x + capacity ) && ( z == x + 2 * capacity );
    }

    private:

    /**
     * @brief Create in-place cuFFT plan
     * 
     * @param type      Transform type (CUFFT_R2C/CUFFT_C2R)
     * @param howmany   Number of transforms (1 or 3)
     * @return cufftHandle 
     */
    cufftHandle create( const cufftType type, const int howmany ) {

        const int nx  = grid_dims.x;
        const int ny  = grid_dims.y;
        const int nxc = nx/2 + 1;

        // C order: slowest dimension (y) first
        int n[]           = { ny, nx };
        int real_embed[]  = { ny, 2 * nxc };    // padded real layout (in-place)
        int cplx_embed[]  = { ny, nxc };

        // Distance between transforms, in units of the respective type
        const int cdist = static_cast<int>( capacity );
        const int rdist = 2 * cdist;

        cufftHandle p;

        switch( type ) {
        case CUFFT_R2C:
            CUFFT_CHECK( cufftPlanMany( &p, 2, n,
                real_embed, 1, rdist,
                cplx_embed, 1, cdist,
                CUFFT_R2C, howmany ) );
            break;
        case CUFFT_C2R:
            CUFFT_CHECK( cufftPlanMany( &p, 2, n,
                cplx_embed, 1, cdist,
                real_embed, 1, rdist,
                CUFFT_C2R, howmany ) );
            break;
        default:
            util::fatal( "Unsupported cuFFT transform type" );
        }

        return p;
    }

    /**
     * @brief Verify that a source grid matches the FFT plan
     * 
     * @param in_dims     Source grid dimensions
     */
    void check_source( const uint2 in_dims ) const {
        if (( in_dims.x != grid_dims.x ) ||
            ( in_dims.y != grid_dims.y )) {
            util::fatal( "Source grid dimensions " + to_string( in_dims ) +
                        " and FFT plan dimensions " + to_string( grid_dims ) +
                        " don't match" );
        }
    }

    public:

    /// @brief Real space data dimensions
    const uint2 grid_dims;

    /**
     * @brief Construct a new fft plan object
     * 
     * @param dims      Real space dimensions
     * @param type      Transform type (CUFFT_R2C/CUFFT_C2R)
     * @param vec3      Also create the vec3 (3 transforms) plan
     */
    fft_plan( const uint2 dims, const cufftType type, const bool vec3 = false ) : 
        grid_dims( dims ) {

        if ( dims.x == 0 || dims.y == 0 ) {
            util::fatal( "Invalid FFT dimensions: " + to_string( dims ) );
        }

        // Size of k-space buffers
        capacity = size_2d( grid_dims );

        // Single grid plan
        plan = create( type, 1 );
        has_plan = true;

        // Vec3 grid plan
        if ( vec3 ) {
            plan3 = create( type, 3 );
            has_plan3 = true;
        }
    }

    /**
     * @brief Construct a new fft plan object from a tiled grid source
     * 
     * @param source    Tiled grid source
     * @param type      Transform type (CUFFT_R2C/CUFFT_C2R)
     */
    fft_plan( const grid::tiled2d<float> & source, const cufftType type ):
        fft_plan( source.get_grid_dims(), type ) {

        // Verify that the FFT dimensions match the source
        check_source( source.get_grid_dims() );
    }

    /**
     * @brief Construct a new fft plan object from a tiled2d_vec3 grid source
     * 
     * @param source    Tiled grid source
     * @param type      Transform type (CUFFT_R2C/CUFFT_C2R)
     */
    fft_plan( const grid::tiled2d_vec3<float> & source, const cufftType type ):
        fft_plan( source.get_grid_dims(), type, true ) {

        // Verify that the FFT dimensions match the source
        check_source( source.get_grid_dims() );
    }

    fft_plan( const fft_plan & ) = delete;
    fft_plan & operator=( const fft_plan & ) = delete;

    /**
     * @brief Destroy the plan object
     * 
     */
    ~fft_plan() {
        if ( has_plan  ) cufftDestroy( plan );
        if ( has_plan3 ) cufftDestroy( plan3 );
    }

    /**
     * @brief Set stream for the transforms
     * 
     * @param stream    CUDA stream
     */
    void set_stream( const cudaStream_t stream ) {
        if ( has_plan  ) CUFFT_CHECK( cufftSetStream( plan,  stream ) );
        if ( has_plan3 ) CUFFT_CHECK( cufftSetStream( plan3, stream ) );
    }

    inline uint2 get_grid_dims() const noexcept {
        return grid_dims;
    }

    /**
    * @brief Dimension of complex grid (x = kx, y = ky)
    * @return uint2 
    */
    inline uint2 get_grid_kdims( ) const noexcept {
        return ::grid::fft::grid_kdims( grid_dims );
    }

    inline std::size_t get_capacity() const noexcept {
        return capacity;
    }

    /**
     * @brief Create a flat grid for the k-space data
     * 
     * @note The grid does not reference the plan, so it may outlive it
     * 
     * @return grid::flat2d<complex_t> 
     */
    inline grid::flat2d<complex_t> kspace_grid( ) const {

        // Build buffer destructor
        auto release = [ ] ( complex_t * p ){ 
            gpu::device::free( p );
        };

        // Build flat grid object
        return grid::flat2d<complex_t> ( 
            ::grid::fft::grid_kdims( grid_dims ), 
            kspace_buffer(), capacity, release
        );
    }

    /**
     * @brief Allocate a new flat grid for the k-space data
     * 
     * @return grid::flat2d<complex_t>* 
     */
    inline grid::flat2d<complex_t>* new_kspace_grid () const {
        return new grid::flat2d<complex_t>( kspace_grid() );
    }

    /**
     * @brief Create a flat2d_xyz grid for the k-space data
     * 
     * @note The 3 buffers are allocated as a single block (x, y, z,
     *       `capacity` elements apart) so that vec3 transforms can be done
     *       with a single cuFFT call. The grid does not reference the plan,
     *       so it may outlive it
     * 
     * @return grid::flat2d_xyz<complex_t> 
     */
    inline grid::flat2d_xyz<complex_t> kspace_grid3( ) const {

        complex_t * base = kspace_buffer( 3 );

        // Build buffer destructor, only the x buffer (start of the block)
        // is released
        auto release = [ base ] ( complex_t * p ){ 
            if ( p == base ) gpu::device::free( p );
        };

        // Build flat grid object
        return grid::flat2d_xyz<complex_t> ( 
            ::grid::fft::grid_kdims( grid_dims ),
            base, base + capacity, base + 2 * capacity,
            capacity, release
        );
    }

    /**
     * @brief Allocate a new flat2d_xyz grid for the k-space data
     * 
     * @return grid::flat2d_xyz<complex_t>* 
     */
    inline grid::flat2d_xyz<complex_t>* new_kspace_grid3() const {
        return new grid::flat2d_xyz<complex_t>( kspace_grid3() );
    }
};

/**
 * @brief Real to complex FFT plan
 * 
 */
class r2c_plan : public fft_plan {

    public:

    /**
     * @brief Construct a new r2c plan object
     * 
     * @param dims      Dimensions of real space data
     */
    r2c_plan( const uint2 dims ) :
        fft_plan( dims, CUFFT_R2C ) { }

    /**
     * @brief Construct an FFT plan object from a `grid::tiled2d<float>` object
     * 
     * @param source    Source object. Only dimensions are used (source data
     *                  is not modified)
     */
    r2c_plan( const grid::tiled2d<float> & source ):
        fft_plan( source, CUFFT_R2C ) { }

    /**
     * @brief Construct an FFT plan object from a `grid::tiled2d_vec3<float>` object
     * 
     * @param source    Source object. Only dimensions are used (source data
     *                  is not modified)
     */
    r2c_plan( const grid::tiled2d_vec3<float> & source ):
        fft_plan( source, CUFFT_R2C ) { }

    /**
     * @brief Stream extraction
     * 
     * @param os    Output stream
     * @param obj   r2c_plan object
     * @return std::ostream& 
     */
    friend std::ostream& operator<<(std::ostream& os, const r2c_plan & obj) {
        return os << "FFT r2c plan, dims: " << obj.grid_dims;
    }

    /**
     * @brief Perform real to complex transform
     * 
     * @param output        Ouput grid (complex), must have been created by
     *                      kspace_grid() / new_kspace_grid()
     * @param input         Input grid (real)
     */
    void transform( grid::flat2d<complex_t> & output, const grid::tiled2d<float> & input ) {

        float * data = reinterpret_cast<float *>( output.data() );

        // Gather input data (padded real layout)
        input.gather( data, make_uint2(1, 2 * (grid_dims.x / 2 + 1)) );

        // Perform the transform in-place
        CUFFT_CHECK( 
            cufftExecR2C( plan,
            reinterpret_cast<cufftReal *>( data ),
            reinterpret_cast<cufftComplex *>( data ) ) 
        );
    }
    
    /**
     * @brief Perform real to complex transform
     * 
     * @param output        Ouput grid (complex), must have been created by
     *                      kspace_grid3() / new_kspace_grid3()
     * @param input         Input grid (real)
     */
    void transform( grid::flat2d_xyz<complex_t> & output, const grid::tiled2d_vec3<float> & input ) {

        float * x_data = reinterpret_cast<float *>(output.x());
        float * y_data = reinterpret_cast<float *>(output.y());
        float * z_data = reinterpret_cast<float *>(output.z());
        
        // Gather input data (padded real layout)
        input.gather( x_data, y_data, z_data, make_uint2(1, 2 * (grid_dims.x / 2 + 1)) );

        // Perform the transforms in-place
        if ( use_plan3( output.x(), output.y(), output.z() ) ) {
            CUFFT_CHECK( cufftExecR2C( plan3, reinterpret_cast<cufftReal *>(x_data), reinterpret_cast<cufftComplex*>(x_data) ) );
        } else {
            CUFFT_CHECK( cufftExecR2C( plan, reinterpret_cast<cufftReal *>(x_data), reinterpret_cast<cufftComplex*>(x_data) ) );
            CUFFT_CHECK( cufftExecR2C( plan, reinterpret_cast<cufftReal *>(y_data), reinterpret_cast<cufftComplex*>(y_data) ) );
            CUFFT_CHECK( cufftExecR2C( plan, reinterpret_cast<cufftReal *>(z_data), reinterpret_cast<cufftComplex*>(z_data) ) );
        }
    }
};

/**
 * @brief Complex to real FFT plan
 * 
 */
class c2r_plan : public fft_plan {
    private:

    /// @brief Scratch buffer, so transform() preserves its input
    complex_t * scratch = nullptr;

    /// @brief Scratch buffer for vec3 transforms (3 contiguous buffers)
    complex_t * scratch3 = nullptr;

    public:

    /**
     * @brief Construct a new c2r plan object
     * 
     * @param dims      Dimensions of real space data
     */
    c2r_plan( const uint2 dims ) :
        fft_plan( dims, CUFFT_C2R ) { }

    /**
     * @brief Construct a new c2r plan object from a `grid::tiled2d<float>` object
     * 
     * @param dest      Destination object. Only dimensions are used (data is
     *                  not modified)
     */
    c2r_plan( const grid::tiled2d<float> & dest ):
        fft_plan( dest, CUFFT_C2R ) { }

    /**
     * @brief Construct a new c2r plan object from a `grid::tiled2d_vec3<float>` object
     * 
     * @param dest      Destination object. Only dimensions are used (data is
     *                  not modified)
     */
    c2r_plan( const grid::tiled2d_vec3<float> & dest ):
        fft_plan( dest, CUFFT_C2R ) { }

    /**
     * @brief Destroy the c2r plan object
     * 
     */
    ~c2r_plan( ){
        // Destroy internal scratch space
        if ( scratch  != nullptr ) gpu::device::free( scratch  );
        if ( scratch3 != nullptr ) gpu::device::free( scratch3 );
    }

    /**
     * @brief Normalization factor
     * 
     * @return float    1/(dims.x * dims.y)
     */
    inline float norm( ) const {
        return 1.f / ( static_cast<float>( grid_dims.x ) * grid_dims.y );
    }

    /**
     * @brief Stream extraction
     * 
     * @param os 
     * @param obj 
     * @return std::ostream& 
     */
    friend std::ostream& operator<<(std::ostream& os, const c2r_plan& obj) {
        return os << "FFT c2r plan, dims: " << obj.grid_dims;
    }

    /**
     * @brief Perform complex to real transform
     * 
     * @note Input data is preserved
     * 
     * @param output        Output grid (real)
     * @param input         Input grid (complex)
     */
    void transform( grid::tiled2d<float> & output, const grid::flat2d<complex_t> & input ) {

        // If scratch buffer has not been allocated yet, do so now
        if ( scratch == nullptr ) scratch = kspace_buffer();

        // Copy input data to scratch
        gpu::device::memcpy_todevice( scratch, input.data(), input.buffer_size() );

        // Perform in-place transform of scratch
        float * data = reinterpret_cast<float *>( scratch );
        CUFFT_CHECK( cufftExecC2R( plan, reinterpret_cast<cufftComplex *>( scratch ), reinterpret_cast<cufftReal *>( data ) ) );

        // Buffer now holds padded real-space data, scatter and normalize
        output.scatter( data, norm(), make_uint2(1, 2 * (grid_dims.x / 2 + 1)) );
    }

    /**
     * @brief Perform complex to real transform
     * 
     * @note Input data is preserved
     * 
     * @param output        Output grid (real)
     * @param input         Input grid (complex)
     */
    void transform( grid::tiled2d_vec3<float> & output, const grid::flat2d_xyz<complex_t> & input ) {

        // If scratch buffers have not been allocated yet, do so now
        if ( scratch3 == nullptr ) scratch3 = kspace_buffer( 3 );

        complex_t * scratch_x = scratch3;
        complex_t * scratch_y = scratch3 + capacity;
        complex_t * scratch_z = scratch3 + 2 * capacity;

        // Copy input data to scratch
        gpu::device::memcpy_todevice( scratch_x, input.x(), input.buffer_size() );
        gpu::device::memcpy_todevice( scratch_y, input.y(), input.buffer_size() );
        gpu::device::memcpy_todevice( scratch_z, input.z(), input.buffer_size() );

        float * data_x = reinterpret_cast<float *>( scratch_x );
        float * data_y = reinterpret_cast<float *>( scratch_y );
        float * data_z = reinterpret_cast<float *>( scratch_z );

        // Perform in-place transforms of scratch buffers
        if ( has_plan3 ) {
            CUFFT_CHECK( cufftExecC2R( plan3, reinterpret_cast<cufftComplex *>( scratch_x ), reinterpret_cast<cufftReal *>( data_x ) ) );
        } else {
            CUFFT_CHECK( cufftExecC2R( plan, reinterpret_cast<cufftComplex *>( scratch_x ), reinterpret_cast<cufftReal *>( data_x ) ) );
            CUFFT_CHECK( cufftExecC2R( plan, reinterpret_cast<cufftComplex *>( scratch_y ), reinterpret_cast<cufftReal *>( data_y ) ) );
            CUFFT_CHECK( cufftExecC2R( plan, reinterpret_cast<cufftComplex *>( scratch_z ), reinterpret_cast<cufftReal *>( data_z ) ) );
        }

        // Scatter data into output grid and normalize
        output.scatter( data_x, data_y, data_z, norm(), make_uint2(1, 2 * (grid_dims.x / 2 + 1)) );
    }
};

/**
 * @brief Copy a k-space buffer to host memory, rotating ky so that negative
 *        modes come first
 * 
 * @note The output layout matches the other versions of the code so that
 *       files are identical: x is kx, y is ky. k-space data is stored in FFT
 *       order along ky (see grid::fft::k()). Rotating by ceil(ny/2) rows
 *       gives a monotonic ky axis running from -floor(ny/2) to
 *       floor((ny-1)/2) modes.
 * 
 * @param d_data        Device k-space buffer (x = kx, y = ky)
 * @param dims          k-space grid dimensions (x = kx, y = ky)
 * @return              Host buffer with rotated data, of size
 *                      dims.x * dims.y; free it with gpu::host::free()
 */
inline complex_t * kspace_to_host( const complex_t * d_data, const uint2 dims ) {

    const std::size_t size = static_cast<std::size_t>( dims.x ) * dims.y;
    complex_t * h_buffer = gpu::host::malloc<complex_t>( size );
    gpu::device::memcpy_tohost( h_buffer, d_data, size );

    // Rotate whole rows: out[j] = in[(j + yroll) % ny]
    const std::size_t row   = dims.x;
    const std::size_t yroll = ( dims.y + 1 ) / 2;     // ceil(ny/2)
    std::rotate( h_buffer,
                 h_buffer + ( yroll % dims.y ) * row,
                 h_buffer + size );

    return h_buffer;
}

/**
 * @brief Select one component of a vector k-space grid
 * 
 * @param cf    Vector k-space grid
 * @param fc    Field component
 * @return      Device pointer to the component data
 */
inline const complex_t * kspace_component( const grid::flat2d_xyz<complex_t> & cf, const fcomp::cart fc ) {
    switch( fc ) {
    case fcomp::cart::x : return cf.x();
    case fcomp::cart::y : return cf.y();
    case fcomp::cart::z : return cf.z();
    }
    util::fatal( "kspace_save(): invalid field component" );
}

namespace detail {

/**
 * @brief Saves k-space data with full metadata, correcting the layout
 * 
 * @param d_data        k-space data (device)
 * @param dims          k-space grid dimensions (x = kx, y = ky)
 * @param info          Grid metadata
 * @param iter          Iteration metadata
 * @param path          File path
 */
inline void kspace_save( const complex_t * d_data, const uint2 dims,
    zdf::grid_info &info, const zdf::iteration &iter, const std::string &path ) {

    complex_t * h_buffer = kspace_to_host( d_data, dims );

    // Fill in grid dimensions (x = kx, y = ky)
    info.ndims = 2;
    info.count[0] = dims.x;
    info.count[1] = dims.y;

    zdf::save_grid<complex_t>( h_buffer, info, iter, path );

    gpu::host::free( h_buffer );
}

/**
 * @brief Saves k-space data (no metadata), correcting the layout
 * 
 * @param d_data        k-space data (device)
 * @param dims          k-space grid dimensions (x = kx, y = ky)
 * @param name          Grid name
 * @param filename      Output file name (includes path)
 */
inline void kspace_save( const complex_t * d_data, const uint2 dims,
    const std::string & name, const std::string & filename ) {

    // x = kx, y = ky
    uint64_t count[2] = { dims.x, dims.y };

    complex_t * h_buffer = kspace_to_host( d_data, dims );

    zdf::save_grid( h_buffer, 2, count, name, filename );

    gpu::host::free( h_buffer );
}

}

/**
 * @brief Saves a k-space grid with full metadata, correcting the layout
 * 
 * @note The ky axis metadata in `info` must describe the rotated layout,
 *       i.e. run from -floor(ny/2)*dk.y to floor((ny-1)/2)*dk.y
 * 
 * @param cf        k-space grid
 * @param info      Grid metadata
 * @param iter      Iteration metadata
 * @param path      File path
 */
inline void kspace_save( const grid::flat2d<complex_t> & cf, zdf::grid_info &info, const zdf::iteration &iter, const std::string &path ) {
    detail::kspace_save( cf.data(), cf.get_grid_dims(), info, iter, path );
}

/**
 * @brief Saves one component of a vector k-space grid with full metadata,
 *        correcting the layout
 * 
 * @note The ky axis metadata in `info` must describe the rotated layout,
 *       i.e. run from -floor(ny/2)*dk.y to floor((ny-1)/2)*dk.y
 * 
 * @param cf        Vector k-space grid
 * @param fc        Field component to save
 * @param info      Grid metadata
 * @param iter      Iteration metadata
 * @param path      File path
 */
inline void kspace_save( const grid::flat2d_xyz<complex_t> & cf, const fcomp::cart fc, zdf::grid_info &info, const zdf::iteration &iter, const std::string &path ) {
    detail::kspace_save( kspace_component( cf, fc ), cf.get_grid_dims(), info, iter, path );
}

/**
 * @brief Saves a k-space grid (no metadata), correcting the layout
 * 
 * @param cf        k-space grid
 * @param filename  Output file name (includes path)
 */
inline void kspace_save( const grid::flat2d<complex_t> & cf, const std::string & filename ) {
    detail::kspace_save( cf.data(), cf.get_grid_dims(), cf.name, filename );
}

/**
 * @brief Saves one component of a vector k-space grid (no metadata),
 *        correcting the layout
 * 
 * @param cf        Vector k-space grid
 * @param fc        Field component to save
 * @param filename  Output file name (includes path)
 */
inline void kspace_save( const grid::flat2d_xyz<complex_t> & cf, const fcomp::cart fc, const std::string & filename ) {
    detail::kspace_save( kspace_component( cf, fc ), cf.get_grid_dims(), cf.name, filename );
}

} // namespace fft

} // namespace grid
