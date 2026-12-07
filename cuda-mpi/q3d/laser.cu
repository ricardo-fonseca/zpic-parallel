#include "core/gpu.cuh"
#include "cyl3/tiled_cyl3.cuh"
#include "laser.hpp"

#include <iostream>
#include <cassert>
#include <cmath>

#include "filter.hpp"

namespace q3d {

namespace laser {
namespace kernel {

// Note: Plain-data copies of the laser parameters are passed to the kernels
// because objects of classes with virtual functions may not be passed as
// arguments to __global__ functions.

/**
 * @brief Gets longitudinal laser envelope at a given position
 * 
 * @param env       Envelope parameters
 * @param z         Position
 * @return double   Laser envelope
 */
__device__
inline double lon_env( const laser::envelope & env, const double z ) {

    if ( z > env.start ) {
        // Ahead of laser
        return 0.0;
    } else if ( z > env.start - env.rise ) {
        // Laser rise
        const double csi = z - env.start;
        const double e = sin( M_PI_2 * csi / env.rise );
        return e*e;
    } else if ( z > env.start - ( env.rise + env.flat ) ) {
        // Flat-top
        return 1.0;
    } else if ( z > env.start - ( env.rise + env.flat + env.fall ) ) {
        // Laser fall
        const double csi = z - ( env.start - env.rise - env.flat - env.fall );
        const double e = sin( M_PI_2 * csi / env.fall );
        return e*e;
    }

    // Before laser
    return 0.0;
}

/**
 * @brief Plane wave vector potential profile
 * 
 * @note a(z) = a0 env(z) sin(k z), see laser_fields()
 */
struct plane_wave_A {
    /// @brief Longitudinal envelope
    envelope env;
    /// @brief Wavenumber (= omega0, normalized units)
    double k;
    /// @brief Vector potential amplitude (a0)
    double a0;

    __device__ double operator()( const double z, const double ) const {
        return a0 * lon_env( env, z ) * sin( k * z );
    }
};

/**
 * @brief Gaussian beam vector potential profile
 * 
 * @note Paraxial 3D Gaussian beam, amplitude W0/W(z) and Gouy phase
 *       atan(z/z0), with z measured from the focal plane:
 *       a(z,r) = a0 env(z) (W0/W) exp(-r²/W²) sin( k (z + r²/2R) - gouy ),
 *       see laser_fields()
 */
struct gaussian_A {
    /// @brief Longitudinal envelope
    envelope env;
    /// @brief Laser frequency
    double omega0;
    /// @brief Beam waist
    double W0;
    /// @brief Focal plane position
    double focus;
    /// @brief Vector potential amplitude (a0)
    double a0;

    __device__ double operator()( const double z, const double r ) const {
        const double r2   = r * r;
        const double zf   = z - focus;
        const double z0   = omega0 * ( W0 * W0 ) / 2;
        const double curv = 0.5 * r2 * zf / ( z0*z0 + zf*zf );
        const double rWl2 = ( z0*z0 ) / ( z0*z0 + zf*zf );
        const double gouy = atan2( zf, z0 );

        return a0 * lon_env( env, z ) * sqrt( rWl2 ) * exp( - r2 * rWl2 / ( W0 * W0 ) ) *
               sin( omega0 * ( zf + curv ) - gouy );
    }
};

/**
 * @brief Sets the mode m = 1 laser fields from the vector potential
 * 
 * @note The laser is polarized along (cos φ, sin φ), with transverse vector
 *       potential A = a( z - t, r ) (cos φ, sin φ), i.e. for mode m = 1
 *       (F = Re( F_1 exp(iθ) )):
 * 
 *          Ar_1 = a exp(-iφ), Aθ_1 = i a exp(-iφ), Az_1 = 0
 * 
 *       The fields are obtained as E⊥ = - ∂A/∂t = ∂A/∂z and B = ∇ × A
 *       (with ∂/∂θ = i), using centered differences on the Yee grid
 *       positions (cell j centred at r = j Δr; E.z is set later by lon_z(),
 *       if required):
 * 
 *          Er (i, j)       = [ Ar(i+½) - Ar(i-½) ] / Δz
 *          Eθ (i, j-½)     = [ Aθ(i+½) - Aθ(i-½) ] / Δz
 *          Br (i+½, j-½)   = - [ Aθ(i+1) - Aθ(i) ] / Δz
 *          Bθ (i+½, j)     = [ Ar(i+1) - Ar(i) ] / Δz
 *          Bz (i, j)       = [ ( r Aθ )(j+½) - ( r Aθ )(j-½) - i Δr Ar(j) ] / ( r Δr )
 * 
 *       B is the discrete curl of A (same operator as the field solver), so
 *       div B = 0 exactly, and the sums along z of the transverse E
 *       components vanish (for A = 0 at both ends), so the longitudinal
 *       component E.z obtained by lon_z() is 0 behind the pulse. A is
 *       evaluated in double precision.
 * 
 * @note The values are set inside the tile and on the first upper guard
 *       cell along z and r (upper PEC / PMC wall nodes); on internal tile /
 *       node boundaries these are overwritten by the guard cell update. The
 *       axial cell (global j = 0) is set to 0, and must be corrected
 *       afterwards with axial_m1(). Launch with grid( local_ntiles.x,
 *       local_ntiles.y ), requires at least 1 upper guard cell along z and
 *       r.
 * 
 * @tparam V        Vector potential profile, V( z, r ) returns a
 * @param A         Vector potential profile
 * @param pol       Polarization { cos φ, sin φ }
 * @param E_fld     E field grid
 * @param B_fld     B field grid
 * @param dx        Cell size
 */
template< class V >
__global__
void laser_fields(
    V const A, float2 const pol,
    grid::tiled_cyl3_view<complex_t> E_fld, grid::tiled_cyl3_view<complex_t> B_fld, 
    float2 const dx )
{
    const uint2 tile_idx = { blockIdx.x, blockIdx.y };

    auto * const __restrict__ E = E_fld.tile_data( tile_idx );
    auto * const __restrict__ B = B_fld.tile_data( tile_idx );

    const int i0 = ( E_fld.local_tile_start.x + tile_idx.x ) * E_fld.tile_dims.x;
    const int j0 = ( E_fld.local_tile_start.y + tile_idx.y ) * E_fld.tile_dims.y;
    const int jstride = E_fld.tile_ystride();

    const double dz = dx.x, dr = dx.y;

    ///@brief exp( -I pol )
    const complex_double_t pol_r{ pol.x, -pol.y };
    ///@brief I exp( -I pol )
    const complex_double_t pol_th{ pol.y, +pol.x };

    // Vector potential profile at global grid position (gi, gj) (cell units)
    auto a = [&]( const double gi, const double gj ) {
        return A( gi * dz, gj * dr );
    };

    // Interior + first upper guard cell
    const int nz = E_fld.tile_dims.x + 1;
    const int nr = E_fld.tile_dims.y + 1;

    for( int idx = gpu::block::thread_rank(); idx < nz * nr; idx += gpu::block::num_threads() ) {
        const int i = idx % nz;
        const int j = idx / nz;

        const int k = i + j * jstride;

        const double gi = i0 + i;
        const double gj = j0 + j;

        if ( j0 + j == 0 ) {
            // Axial cell, see axial_m1()
            E[ k ] = cyl3<complex_t>{ complex_t{0,0}, complex_t{0,0}, complex_t{0,0} };
            B[ k ] = cyl3<complex_t>{ complex_t{0,0}, complex_t{0,0}, complex_t{0,0} };
            continue;
        }

        // a at r = j Δr (Ar) and r = (j-½) Δr (Aθ), integer z positions
        const double ar_0  = a( gi,     gj );
        const double ar_1  = a( gi + 1, gj );
        const double ath_0 = a( gi,     gj - 0.5 );
        const double ath_1 = a( gi + 1, gj - 0.5 );

        const double Er  = ( a( gi + 0.5, gj       ) - a( gi - 0.5, gj       ) ) / dz;
        const double Eth = ( a( gi + 0.5, gj - 0.5 ) - a( gi - 0.5, gj - 0.5 ) ) / dz;

        const double Br  = - ( ath_1 - ath_0 ) / dz;
        const double Bth =   ( ar_1  - ar_0  ) / dz;

        // Bz = [ ∂(r Aθ)/∂r - i Ar ] / r, with Aθ = i a exp(-iφ) and
        // i Ar = i a exp(-iφ), i.e. Bz = ( ∂(r a)/∂r - a ) / r * i exp(-iφ)
        const double Bz  = ( ( gj + 0.5 ) * a( gi, gj + 0.5 ) - ( gj - 0.5 ) * ath_0 - ar_0 ) / ( gj * dr );

        E[ k ].z  = complex_t{ 0, 0 };
        E[ k ].r  = complex_t( Er  * pol_r );
        E[ k ].th = complex_t( Eth * pol_th );

        B[ k ].z  = complex_t( Bz  * pol_th );
        B[ k ].r  = complex_t( Br  * pol_th );
        B[ k ].th = complex_t( Bth * pol_r );
    }
}

/**
 * @brief Divergence correction - Prefix scan local data to get longitudinal
 *        component E.z
 * 
 * Grid layout (cell j centred at r = j Δr):
 *  E: Ez at (i+1/2, j-1/2), Er at (i, j), Eθ at (i, j-1/2)
 * 
 * For each row the transverse divergence of mode m = 1 is integrated
 * right to left along z, so that div.E = 0.
 * 
 * @note One warp per row (j) of the local grid, with a right to left
 *       inclusive warp scan along z. Rows include the first upper r guard
 *       cell of every tile (upper wall nodes, see laser_fields()), i.e.
 *       there are local_ntiles.y * ( tile_dims.y + 1 ) rows. The axial cell
 *       (global j = 0) is not processed here, see lon_z_axis().
 * 
 * @note Must be called with grid( nrows ) and block( gpu::warp_size ).
 *       Guard cells must be valid on entry.
 *
 * @param E_grid        E field grid
 * @param dx            Cell size
 * @param sendbuf       Message send buffer (final sums, one per row)
 */
__global__
void lon_z_scan (
    grid::tiled_cyl3_view<complex_t> E_grid, 
    float2 const dx, complex_double_t * const __restrict__ sendbuf
)
{
    // Row is block ID
    const int row = blockIdx.x;

    // Get tile index and tile j coordinate
    const int tile_idx_y = row / ( E_grid.tile_dims.y + 1 );
    const int j          = row - tile_idx_y * ( E_grid.tile_dims.y + 1 );

    ///@brief global j coordinate
    const int global_j = ( E_grid.local_tile_start.y + tile_idx_y ) * E_grid.tile_dims.y + j;

    const int jstride = E_grid.tile_ystride();
    const int nz      = E_grid.tile_dims.x;
    const int laneId  = gpu::block::thread_rank();

    // Running sum, kept in registers (same value on all lanes)
    complex_double_t divEz = 0;

    if ( global_j > 0 ) { // non-axial values

        ///@brief r/Δr at center of cell
        const double rc  = global_j;
        ///@brief r/Δr at center of lower (j-1) cell
        const double rcm = global_j - 1;
        ///@brief r/Δr at lower edge of cell
        const double rm  = global_j - 0.5;

        ///@brief Δz/r at lower edge of cell
        const double dz_rm = dx.x / ( rm * dx.y );

        /// @brief imaginary unit
        constexpr complex_double_t I{0,1};

        // Start of the rightmost warp-sized chunk in a tile
        const int start = ( ( nz - 1 ) / gpu::warp_size ) * gpu::warp_size;

        // Process tiles right to left
        for( int tile_idx_x = E_grid.local_ntiles.x - 1; tile_idx_x >= 0; tile_idx_x-- ) {

            auto * const __restrict__ tile_E = E_grid.tile_data( tile_idx_x, tile_idx_y ) + j * jstride;

            // All lanes leave this loop on the same iteration, so full mask
            // warp operations are safe
            for( int i = start + laneId; i >= 0; i -= gpu::warp_size ) {

                complex_double_t dEz = 0;

                // If inside tile read transverse divergence
                if ( i < nz ) {
                    dEz = dz_rm * (
                            ( rc * complex_double_t( tile_E[ i+1 ].r ) - rcm * complex_double_t( tile_E[ i+1 - jstride ].r ) ) + 
                            I * complex_double_t( tile_E[ i+1 ].th )
                        );
                }

                // Do a right to left inclusive scan
                #pragma unroll
                for( int k = 1; k < gpu::warp_size; k <<= 1 ) {
                    const double re = __shfl_down_sync( gpu::full_mask, dEz.real(), k );
                    const double im = __shfl_down_sync( gpu::full_mask, dEz.imag(), k );
                    if ( laneId < gpu::warp_size - k ) dEz += complex_double_t{ re, im };
                }

                // If inside tile store longitudinal component
                if ( i < nz ) tile_E[ i ].z = complex_t( divEz + dEz );

                // Lane 0 holds the chunk total, broadcast it to all lanes
                divEz += complex_double_t{ 
                    __shfl_sync( gpu::full_mask, dEz.real(), 0 ),
                    __shfl_sync( gpu::full_mask, dEz.imag(), 0 ) };
            }
        }
    }
    
    if ( laneId == 0 ) {
        // Copy final divergence value to send buffer
        sendbuf[ row ] = divEz;
    }
}

/**
 * @brief Divergence correction - Add contribution from other parallel nodes
 * 
 * @note Must be called with grid( nrows ), see lon_z_scan()
 * 
 * @param E_grid        E field grid
 * @param recvbuf       Message receive buffer (one value per row)
 */
__global__
void lon_z_sum (
    grid::tiled_cyl3_view<complex_t> E_grid, 
    complex_double_t const * const __restrict__ recvbuf
)
{
    // Row is block ID
    const int row = blockIdx.x;

    const complex_double_t divEz = recvbuf[ row ];

    // Get tile index and tile j coordinate
    const int tile_idx_y = row / ( E_grid.tile_dims.y + 1 );
    const int j          = row - tile_idx_y * ( E_grid.tile_dims.y + 1 );

    const int jstride = E_grid.tile_ystride();

    for( int tile_idx_x = 0; tile_idx_x < (int) E_grid.local_ntiles.x; tile_idx_x++ ) {

        auto * const __restrict__ tile_E = E_grid.tile_data( tile_idx_x, tile_idx_y ) + j * jstride;

        for( int i = gpu::block::thread_rank(); i < (int) E_grid.tile_dims.x; i += gpu::block::num_threads() ) {
            tile_E[ i ].z += divEz;
        }
    }    
}

/**
 * @brief Mode m = 1 axial cell correction for the transverse components
 * 
 * Sets the axial cell (row j = 0) values to match the field solver axial
 * cell treatment:
 * 
 *  E: Ez = 0, Er = ( 4 Er(1) - Er(2) ) / 3, Eθ = Eθ(1)
 *  B: Bz = 0, Br = Br(1), Bθ = i ( 9 Br(1) - Br(2) ) / 8
 * 
 * and zeroes the j = -1 guard row (unused for linear interpolation). The
 * longitudinal component Ez is set later by lon_z() / lon_z_axis(). The
 * first upper z guard cell is also processed (upper z wall node).
 * 
 * @note Must be called with grid( local_ntiles.x ), on the node holding the
 *       axis, after the field kernel (laser_fields) has completed.
 *       Requires tile_dims.y >= 3.
 * 
 * @param E_grid        E field grid
 * @param B_grid        B field grid
 */
__global__
void axial_m1 (
    grid::tiled_cyl3_view<complex_t> E_grid,
    grid::tiled_cyl3_view<complex_t> B_grid
)
{
    auto * const __restrict__ E = E_grid.tile_data( blockIdx.x, 0 );
    auto * const __restrict__ B = B_grid.tile_data( blockIdx.x, 0 );
    const int jstride = E_grid.tile_ystride();

    ///@brief imaginary unit
    constexpr complex_t I{0,1};

    for( int i = gpu::block::thread_rank(); i <= static_cast<int>( E_grid.tile_dims.x ); i += gpu::block::num_threads() ) {
        E[ i + 0 * jstride ].z  = complex_t{0,0};
        E[ i + 0 * jstride ].r  = ( 4.f * E[ i + 1*jstride ].r - E[ i + 2*jstride ].r ) / 3.f;
        E[ i + 0 * jstride ].th = E[ i + 1*jstride ].th;

        B[ i + 0 * jstride ].z  = complex_t{0,0};
        B[ i + 0 * jstride ].r  = B[ i + 1*jstride ].r;
        B[ i + 0 * jstride ].th = 0.125f * I * ( 9.f * B[ i + 1*jstride ].r - B[ i + 2*jstride ].r );

        // values for j < 0 are unused for linear interpolation
        E[ i + (-1) * jstride ] = cyl3<complex_t>{ complex_t{0,0}, complex_t{0,0}, complex_t{0,0} };
        B[ i + (-1) * jstride ] = cyl3<complex_t>{ complex_t{0,0}, complex_t{0,0}, complex_t{0,0} };
    }
}

/**
 * @brief Divergence correction - Longitudinal component on the axial cell
 * 
 * Axial cell (row j = 0) value, matching the field solver axial cell
 * treatment for m = 1: Ez(0) = -Ez(1) (Ez = 0 on the axis). Bz(0) = 0 is
 * already set by axial_m1().
 * 
 * @note Must be called with grid( local_ntiles.x ), on the node holding the
 *       axis, after lon_z_scan() / lon_z_sum()
 * 
 * @param E_grid        E field grid
 */
__global__
void lon_z_axis (
    grid::tiled_cyl3_view<complex_t> E_grid
)
{
    auto * const __restrict__ tile_E = E_grid.tile_data( blockIdx.x, 0 );
    const int jstride = E_grid.tile_ystride();

    for( int i = gpu::block::thread_rank(); i < static_cast<int>( E_grid.tile_dims.x ); i += gpu::block::num_threads() ) {
        tile_E[ i ].z = - tile_E[ i + jstride ].z;
    }
}

} // namespace kernel
} // namespace laser

namespace {

/**
 * @brief Apply the mode m = 1 axial cell correction on the node holding the axis
 */
void axial_m1( grid::tiled_cyl3<laser::complex_t> & E, grid::tiled_cyl3<laser::complex_t> & B ) {
    if ( E.get_local_tile_start().y == 0 ) {
        laser::kernel::axial_m1 <<< dim3( E.get_local_ntiles().x ), dim3( 64 ) >>> (
            E.view(), B.view() );
    }
}

/**
 * @brief Get cell size from box size and global grid dimensions
 */
template< typename T >
float2 cell_size( const grid::tiled_cyl3<T> & E, const float2 box ) {
    return make_float2(
        box.x / E.get_global_dims().x,
        box.y / E.get_global_dims().y
    );
}

} // anonymous namespace

/**
 * @brief Validates laser parameters
 * 
 * @note Invalid parameters cause the simulation to stop (util::fatal)
 */
void laser::pulse::validate() const {

    if ( a0 <= 0 ) {
        util::fatal( "Invalid laser parameter (a0), must be > 0" );
    }    

    if ( omega0 <= 0 ) {
        util::fatal( "Invalid laser parameter (omega0), must be > 0" );
    }    

    // If fwhm > 0 it overrides the rise/flat/fall parameters, so these are
    // only checked when it is not set
    if ( fwhm <= 0 ) {
        if ( rise <= 0 ) {
            util::fatal( "Invalid laser parameter (rise), must be > 0" );
        }

        if ( flat < 0 ) {
            util::fatal( "Invalid laser parameter (flat), must be >= 0" );
        }

        if ( fall <= 0 ) {
            util::fatal( "Invalid laser parameter (fall), must be > 0" );
        }
    }
}

/**
 * @brief Get the longitudinal envelope
 * 
 * @note If fwhm > 0 this returns rise = fall = fwhm and flat = 0, otherwise
 *       the rise, flat and fall parameters are used
 * 
 * @return laser::envelope 
 */
laser::envelope laser::pulse::get_envelope() const {
    if ( fwhm > 0 ) {
        return laser::envelope{ start, fwhm, 0.0f, fwhm };
    }
    return laser::envelope{ start, rise, flat, fall };
}

/**
 * @brief Get the polarization direction
 * 
 * @note Uses cos_pol / sin_pol if either is set, otherwise these are
 *       calculated from the polarization angle
 * 
 * @return float2   { cos(polarization), sin(polarization) }
 */
float2 laser::pulse::get_polarization() const {
    if (( cos_pol == 0 ) && ( sin_pol == 0 )) {
        return make_float2( std::cos( polarization ), std::sin( polarization ) );
    }
    return make_float2( cos_pol, sin_pol );
}

/**
 * @brief Adds a new laser pulse onto an EMF object
 * 
 * @param emf   EMF object
 * @return      Returns 0 on success
 */
int laser::pulse::add( emf & emf ) const {

    if ( emf.nmodes < 2 ) {
        util::fatal( "laser pulses require at least 2 cylindrical modes (m = 0,1)");
    }

    // Create temporary grids for m=1 fields, with the same layout as the
    // simulation grids
    const auto & E1 = emf.E -> mode(1);
    const auto & B1 = emf.B -> mode(1);
    grid::tiled_cyl3<complex_t> tmp_E( E1.global_ntiles, E1.tile_dims, E1.gc, E1.get_part() );
    grid::tiled_cyl3<complex_t> tmp_B( B1.global_ntiles, B1.tile_dims, B1.gc, B1.get_part() );

    // copy_to_gc() never writes guard cells on non-periodic global
    // boundaries, so these must start at zero
    tmp_E.zero();
    tmp_B.zero();

    // Get mode m = 1 laser fields
    int ierr = launch( tmp_E, tmp_B, emf.box );

    // Add laser to simulation
    if ( ! ierr ) {
        // Get longitudinal components if needed
        lon_z( tmp_E, tmp_B, cell_size( tmp_E, emf.box ) );

        if ( filter > 0 ) {
            // Filtering along z commutes with the discrete divergence (and
            // preserves the axial cell relations), so the filtered field
            // remains divergence free. The first upper guard cell is also
            // filtered (upper wall nodes)
            filter::compensated fcomp( filter::axis::z, filter );
            fcomp.apply( tmp_E, true );
            fcomp.apply( tmp_B, true );
        }
        emf.E -> mode(1).add( tmp_E );
        emf.B -> mode(1).add( tmp_B );

        // Update guard cells, including the image values outside conducting
        // walls (tmp_E / tmp_B only have valid guard cells between tiles /
        // nodes and across periodic boundaries)
        emf.update_gc();
    }

    return ierr;
}

/**
 * @brief Launches a plane wave
 * 
 * The E and B tiled grids have the complete laser field.
 * 
 * @param E     Electric field
 * @param B     Magnetic field
 * @param box   Box size
 * @return      Returns 0 on success
 */
int laser::plane_wave::launch( grid::tiled_cyl3<complex_t>& E, grid::tiled_cyl3<complex_t>& B, const float2 box ) const {

    validate();

    if ( E.gc.x.upper < 1 || E.gc.y.upper < 1 ) {
        util::fatal( "laser::plane_wave::launch() requires at least 1 upper guard cell along z and r" );
    }

    const float2 dx  = cell_size( E, box );
    const float2 pol = get_polarization();

    const kernel::plane_wave_A A {
        get_envelope(), omega0, a0
    };

    dim3 block( 64 );
    dim3 grid( E.get_local_ntiles().x, E.get_local_ntiles().y );

    kernel::laser_fields <<< grid, block >>> (
        A, pol, E.view(), B.view(), dx
    );

    // Correct axial cell values, see field solver
    axial_m1( E, B );

    E.copy_to_gc();
    B.copy_to_gc();

    return 0;
}

/**
 * @brief Validate Gaussian laser parameters
 * 
 * @note Invalid parameters cause the simulation to stop (util::fatal)
 */
void laser::gaussian::validate() const {
    
    laser::pulse::validate();

    if ( W0 <= 0 ) {
        util::fatal( "Invalid laser parameter (W0), must be > 0" );
    }
}

/**
 * @brief Launches a Gaussian pulse
 * 
 * The E and B tiled grids have the complete laser field, except for E.z
 * (see lon_z())
 * 
 * @param E     Electric field
 * @param B     Magnetic field
 * @param box   Box size
 * @return      Returns 0 on success
 */
int laser::gaussian::launch( grid::tiled_cyl3<complex_t>& E, grid::tiled_cyl3<complex_t>& B, const float2 box ) const {

    validate();

    if ( E.gc.x.upper < 1 || E.gc.y.upper < 1 ) {
        util::fatal( "laser::gaussian::launch() requires at least 1 upper guard cell along z and r" );
    }

    const float2 dx  = cell_size( E, box );
    const float2 pol = get_polarization();

    const kernel::gaussian_A A {
        get_envelope(), omega0, W0, focus, a0
    };

    dim3 block( 64 );
    dim3 grid( E.get_local_ntiles().x, E.get_local_ntiles().y );

    kernel::laser_fields <<< grid, block >>> (
        A, pol, E.view(), B.view(), dx
    );

    // Correct axial cell values, see field solver
    axial_m1( E, B );

    // lon_z() reads neighboring cells across tile / node boundaries, so the
    // guard cells must be valid first
    E.copy_to_gc();
    B.copy_to_gc();

    return 0;
}

/**
 * @brief Sets the longitudinal component of E to ensure 0 divergence
 * 
 * @note B is not modified: B.z is obtained from the vector potential in
 *       launch(), and div B = 0 by construction.
 * 
 * @note Guard cells must be valid on entry. Guard cells are updated on exit.
 * 
 * @note Ez is obtained by integrating div E = 0 along z, from right to
 *       left. Since the transverse fields are z derivatives of the vector
 *       potential, Ez is 0 behind the pulse (no static tail).
 * 
 * @warning The algorithm assumes 0 field at the right boundary of the box
 *          (Ez = 0 at z = (nz + 1/2) Δz), i.e. the laser pulse must not
 *          extend beyond the right boundary.
 * 
 * @param E     E field
 * @param B     B field (not used)
 * @param dx    Cell size
 * @return      Returns 0 on success
 */
int laser::gaussian::lon_z( grid::tiled_cyl3<complex_t>& E, grid::tiled_cyl3<complex_t>&, const float2 dx ) const {

    if ( E.gc.y.lower < 1 || E.gc.x.upper < 1 || E.gc.y.upper < 1 ) {
        util::fatal( "laser::gaussian::lon_z() requires at least 1 lower r guard cell and 1 upper guard cell along z and r" );
    }

    // Rows include the first upper r guard cell of every tile
    const unsigned int nrows = E.get_local_ntiles().y * ( E.tile_dims.y + 1 );

    auto * __restrict__ sendbuf = gpu::device::malloc<complex_double_t>( nrows );

    dim3 grid( nrows );
    dim3 block( gpu::warp_size );

    laser::kernel::lon_z_scan <<< grid, block >>> ( 
        E.view(), dx, sendbuf
    );

    // If there is a parallel partition along x, add in contribution from nodes to the right
    auto & part = E.get_part();
    if ( part.dims.x > 1 ) {
        auto * __restrict__ recvbuf = gpu::device::malloc<complex_double_t>( nrows );
        
        // Create a communicator with nodes having the same y coordinate
        int color = part.get_coords().y;
        // Reorder ranks right to left
        int key   = part.dims.x - 1 - part.get_coords().x;
        MPI_Comm newcomm;
        MPI_Comm_split( part.get_comm(), color, key, &newcomm );
        
        // Ensure all device data is up to date
        gpu::device::sync();

        // Add contribution from all nodes to the right
        // Note: device buffers, requires CUDA-aware MPI
        MPI_Exscan( sendbuf, recvbuf, nrows, mpi::data_type<complex_double_t>(), MPI_SUM, newcomm );

        // Add result to local grid
        // Rightmost node should not do this because the exscan result is undetermined
        // i.e. not necessarily 0
        if ( key > 0 ) {
            laser::kernel::lon_z_sum <<< grid, block >>> ( 
                E.view(), recvbuf );
        }

        MPI_Comm_free( &newcomm );
        gpu::device::free( recvbuf );
    }

    // Free temporary memory
    gpu::device::free( sendbuf );

    // Longitudinal component on the axial cell
    if ( E.get_local_tile_start().y == 0 ) {
        laser::kernel::lon_z_axis <<< dim3( E.get_local_ntiles().x ), dim3( 64 ) >>> (
            E.view() );
    }

    // Correct longitudinal values on guard cells
    E.copy_to_gc();

    return 0;
}

} // namespace q3d
