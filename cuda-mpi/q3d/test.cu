/**
 * @file test.cu
 * @brief q3d unit tests (built with `make test`)
 *
 * @note Run with e.g. ./mpgrun 2 ./zpic_test; each test runs on all the 2D
 *       partitions of the number of MPI processes that fit the test grid.
 *
 * @note Modelled on cuda-mpi/em2d/test.cu. The deposit and push tests
 *       compare against host (double precision) versions of the algorithms;
 *       the q3d test grids use few tiles, so the kernels always run with
 *       multiple blocks per tile (atomic adds to global memory).
 */

#include <iostream>
#include <cstdio>
#include <cstdint>
#include <vector>
#include <string>
#include <algorithm>
#include <cmath>
#include <functional>
#include <complex>
#include <random>
#include <array>
#include <type_traits>
#include <tuple>
#include <cstring>

#include "core/gpu.cuh"
#include "parallel/mpi.hpp"
#include "parallel/partition.hpp"
#include "util/term.hpp"

#include "q3d.hpp"

/// @brief Number of failed checks on the local process
static int nerr = 0;

/// @brief Checks a condition, printing the first few failures
#define CHECK( cond, ... ) do { if ( !(cond) ) { nerr++; if ( nerr < 10 ) { \
    printf( "[%d] FAIL %s:%d: ", mpi::rank(), __FILE__, __LINE__ ); \
    printf( __VA_ARGS__ ); printf("\n"); } } } while(0)

/**
 * @brief Prints test name (root only)
 */
void test_header( std::string const & name ) {
    if ( mpi::root() ) {
        std::cout << ansi::bold << "Running " << name << "()..." << ansi::reset << std::endl;
    }
}

/**
 * @brief Reports test result (collective), returns number of errors
 */
int test_result( std::string const & name, int const nconfig ) {
    int total;
    MPI_Allreduce( &nerr, &total, 1, MPI_INT, MPI_SUM, MPI_COMM_WORLD );
    if ( mpi::root() ) {
        std::cout << "  " << name << ": " << nconfig << " configurations, "
                  << ( total ? ansi::red + "FAILED" : ansi::green + "OK" ) << ansi::reset
                  << " (" << total << " errors)\n";
    }
    nerr = 0;
    return total;
}

/**
 * @brief Runs f( partition ) for all 2D partitions (dx, P/dx) of the number
 *        of MPI processes that fit the global number of tiles
 */
int for_all_partitions( uint2 const ntiles, std::function< void( uint2 ) > f ) {
    unsigned const P = mpi::size();
    int n = 0;
    for( unsigned dx = 1; dx <= P; dx++ ) {
        if ( P % dx ) continue;
        uint2 const p = make_uint2( dx, P / dx );
        if ( p.x > ntiles.x || p.y > ntiles.y ) continue;
        f( p );
        n++;
    }
    return n;
}

// -----------------------------------------------------------------------------
// Particles
// -----------------------------------------------------------------------------

/**
 * @brief Host copy of a single particle
 */
struct host_part {
    int cell[2];        // Global cell (z, r)
    float2 x;           // Position inside cell [-0.5, 0.5)
    float3 u;           // Generalized velocity (u_x, u_y, u_z)
    float2 th;          // { cos θ, sin θ }
    float q;            // Particle charge
    int tile;           // Local tile index
    int2 lix;           // Cell index inside the tile
    /// @brief Global z position (cell units)
    double Z() const { return cell[0] + 0.5 + (double) x.x; }
    /// @brief Global r position (cell units), as used in the particle push
    double R() const { return cell[1] + (double) x.y; }
};

/**
 * @brief Copies the local particles to the host (in device buffer order,
 *        tile by tile)
 */
std::vector<host_part> host_particles( cyl_part::particles & p, std::vector<int> & np, std::vector<int> & off ) {
    auto v = p.view();
    uint2 const nt = p.get_local_ntiles();
    int const nlt  = nt.x * nt.y;
    np.resize( nlt ); off.resize( nlt );
    gpu::device::memcpy_tohost( np.data(), v.tile_np, nlt );
    gpu::device::memcpy_tohost( off.data(), v.tile_offset, nlt );
    size_t size = 0;
    for( int t = 0; t < nlt; t++ ) size = std::max<size_t>( size, off[t] + np[t] );
    std::vector<int2> ix( size ); std::vector<float2> x( size ), th( size ); std::vector<float3> u( size );
    std::vector<float> q( size );
    if ( size ) {
        gpu::device::memcpy_tohost( ix.data(), v.ix, size );
        gpu::device::memcpy_tohost( x.data(), v.x, size );
        gpu::device::memcpy_tohost( u.data(), v.u, size );
        gpu::device::memcpy_tohost( th.data(), v.th, size );
        gpu::device::memcpy_tohost( q.data(), v.q, size );
    }
    uint2 const ts = p.get_local_tile_start();
    uint2 const td = p.get_tile_dims();
    std::vector<host_part> out;
    for( int t = 0; t < nlt; t++ ) {
        int const g[2] = { (int) ts.x + t % (int) nt.x, (int) ts.y + t / (int) nt.x };
        for( int i = 0; i < np[t]; i++ ) {
            host_part h;
            int2 const c = ix[ off[t] + i ];
            h.cell[0] = g[0] * (int) td.x + c.x;
            h.cell[1] = g[1] * (int) td.y + c.y;
            h.x  = x[ off[t] + i ];
            h.u  = u[ off[t] + i ];
            h.th = th[ off[t] + i ];
            h.q  = q[ off[t] + i ];
            h.tile = t;
            h.lix = c;
            out.push_back( h );
        }
    }
    return out;
}

/**
 * @brief Sets the velocity of all local particles, u = f( particle )
 */
template< class F >
void set_u( cyl_part::particles & p, F f ) {
    std::vector<int> np, off;
    auto hp = host_particles( p, np, off );
    size_t size = 0;
    for( size_t t = 0; t < np.size(); t++ ) size = std::max<size_t>( size, off[t] + np[t] );
    std::vector<float3> u( size, make_float3( 0, 0, 0 ) );
    auto v = p.view();
    if ( size ) gpu::device::memcpy_tohost( u.data(), v.u, size );
    size_t k = 0;
    for( size_t t = 0; t < np.size(); t++ ) for( int i = 0; i < np[t]; i++, k++ ) u[ off[t] + i ] = f( hp[k] );
    if ( size ) gpu::device::memcpy_todevice( v.u, u.data(), size );
}

// -----------------------------------------------------------------------------
// Fields
// -----------------------------------------------------------------------------

/// @brief |v|^2 (real values)
inline double sq( float const v ) { return (double) v * v; }
/// @brief |v|^2 (complex values)
inline double sq( util::complex<float> const v ) { return (double) v.real() * v.real() + (double) v.imag() * v.imag(); }

/**
 * @brief Conducting walls of the global box (for host_mode_energy())
 */
struct host_walls {
    bool z_lower, z_upper, r_upper;
};

/**
 * @brief Host field energy of one mode (local values), computed from the
 *        tile buffers (including guard cells) and the control volume of each
 *        field node clipped to the box
 *
 * @details Node positions (cell units, global indices i, J):
 *          - z: E_r, E_θ, B_z at z = i, E_z, B_r, B_θ at z = i + 1/2
 *          - r: E_r, B_θ, B_z at r = J, E_z, E_θ, B_r at r = J - 1/2
 *          The control volume of each node extends 1/2 cell to each side.
 *          With conducting walls the box is 0 < z < N_z (wall nodes i = 0 and
 *          i = N_z) and r < R = N_r - 1/2 (wall node J = N_r), and the
 *          control volumes are clipped to the box. Without walls only the
 *          nodes i < N_z / J < N_r are used, unclipped. Control volumes are
 *          also clipped to r > 0 (axis row: E_r, B_θ, B_z hold r < 1/2,
 *          E_z, E_θ, B_r at r = -1/2 have zero volume).
 */
template< class T, class V >
double host_mode_energy( V const & Eg, V const & Bg, int const m, float2 const dx,
    uint2 const gdims, host_walls const walls ) {

    uint2 const lnt   = Eg.get_local_ntiles();
    uint2 const tdims = Eg.tile_dims;
    uint2 const t0    = Eg.get_local_tile_start();
    size_t const n    = Eg.tile_vol * lnt.x * lnt.y;

    std::vector<T> E( n ), B( n );
    gpu::device::memcpy_tohost( E.data(), Eg.buffer(), n );
    gpu::device::memcpy_tohost( B.data(), Bg.buffer(), n );

    // Clipped interval lengths (z) and annulus volumes / ( 2π Δr ) (r)
    double const zmin = 0, zmax = gdims.x;
    double const R = gdims.y - 0.5;
    auto wz = [&]( double z ) {
        double const z1 = walls.z_lower ? std::max( z - 0.5, zmin ) : z - 0.5;
        double const z2 = walls.z_upper ? std::min( z + 0.5, zmax ) : z + 0.5;
        return std::max( z2 - z1, 0.0 );
    };
    auto wr = [&]( double r ) {
        double const r1 = std::max( r - 0.5, 0.0 );
        double const r2 = walls.r_upper ? std::min( r + 0.5, R ) : r + 0.5;
        return ( r2 > r1 ) ? 0.5 * ( r2 * r2 - r1 * r1 ) * dx.y : 0.0;
    };

    // Global node ranges
    int const imax = walls.z_upper ? gdims.x : gdims.x - 1;
    int const jmax = walls.r_upper ? gdims.y : gdims.y - 1;

    double ene = 0;
    for( unsigned ty = 0; ty < lnt.y; ty++ ) {
        for( unsigned tx = 0; tx < lnt.x; tx++ ) {
            size_t const off = ( ty * lnt.x + tx ) * Eg.tile_vol + Eg.inner_offset;
            // Tile cells plus the first upper guard cell
            for( int j = 0; j <= (int) tdims.y; j++ ) {
                int const J = ( t0.y + ty ) * tdims.y + j;
                // Each global node is used once (from the tile that holds it)
                if ( J > jmax || ( j == (int) tdims.y && J < (int) gdims.y ) ) continue;
                for( int i = 0; i <= (int) tdims.x; i++ ) {
                    int const I = ( t0.x + tx ) * tdims.x + i;
                    if ( I > imax || ( i == (int) tdims.x && I < (int) gdims.x ) ) continue;
                    auto const & e = E[ off + j * Eg.tile_ext_dims.x + i ];
                    auto const & b = B[ off + j * Eg.tile_ext_dims.x + i ];
                    // z = I (E_r, E_θ, B_z) / I + 1/2; r = J (E_r, B_θ, B_z) / J - 1/2
                    double const zn = wz( I ), zc = wz( I + 0.5 );
                    double const rc = wr( J ), rm = wr( J - 0.5 );
                    ene += zn * rc * sq( e.r ) + zn * rm * sq( e.th ) + zc * rm * sq( e.z ) +
                           zc * rm * sq( b.r ) + zc * rc * sq( b.th ) + zn * rc * sq( b.z );
                }
            }
        }
    }
    return ene * dx.x * dx.y * M_PI * ( ( m == 0 ) ? 1.0 : 0.5 );
}

// -----------------------------------------------------------------------------
// Host reference deposit / push
// -----------------------------------------------------------------------------

/// @brief Host complex type (mode 0 values have a zero imaginary part)
using hcomplex = std::complex<double>;

inline hcomplex to_hc( float const v ) { return hcomplex( v, 0 ); }
inline hcomplex to_hc( util::complex<float> const v ) { return hcomplex( v.real(), v.imag() ); }

/**
 * @brief exp( -i m θ ) from ( cos θ, sin θ ), m >= 0 (host, double precision)
 */
inline hcomplex host_expmimt( int const m, double const c, double const s ) {
    hcomplex const e1( c, -s );
    hcomplex e( 1, 0 );
    for( int k = 0; k < m; k++ ) e *= e1;
    return e;
}

/**
 * @brief Global host grid of cyl3 values (one mode), periodic along z, holding
 *        rows y0 to y1 (which may lie outside the simulation domain)
 *
 * @note Used for raw (not normalized) charge / current values; for charge
 *       only the z component is used
 */
struct hgrid {
    int nx, y0, ny;
    std::vector<hcomplex> z, r, th;

    hgrid( int const nx, int const y0, int const y1 ) : nx( nx ), y0( y0 ), ny( y1 - y0 + 1 ),
        z( nx * ny ), r( nx * ny ), th( nx * ny ) {}

    /// @brief Row j holds the value at global (i, j), i is wrapped (periodic)
    int idx( int i, int const j ) const {
        i %= nx; if ( i < 0 ) i += nx;
        if ( j < y0 || j >= y0 + ny ) {
            fprintf( stderr, "[%d] hgrid: row %d outside [%d, %d]\n", mpi::rank(), j, y0, y0 + ny - 1 );
            mpi::abort( 1 );
        }
        return ( j - y0 ) * nx + i;
    }

    /// @brief Sums the values from all processes (collective)
    void allreduce() {
        for( auto * v : { &z, &r, &th } )
            MPI_Allreduce( MPI_IN_PLACE, reinterpret_cast<double *>( v -> data() ), 2 * v -> size(),
                MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD );
    }
};

/**
 * @brief Adds the complete (including guard cells) local tiles of a cyl3 grid to
 *        a global host grid
 *
 * @note Values in the guard cells are added to the cell they overlap, so that
 *       a raw deposit (before add_from_gc() / boundary processing) is summed
 *       correctly, including the values deposited outside the domain
 */
template< class T >
void add_tiles( grid::tiled_cyl3<T> & g, hgrid & h ) {
    auto v = g.view();
    uint2 const nt = v.local_ntiles;
    int const nlt  = nt.x * nt.y;
    size_t const n = v.tile_vol * nlt;
    std::vector< cyl3<T> > buf( n );
    gpu::device::memcpy_tohost( buf.data(), v.d_buffer, n );
    uint2 const ext = v.tile_ext_dims;
    for( int t = 0; t < nlt; t++ ) {
        int const gx0 = ( v.local_tile_start.x + t % nt.x ) * v.tile_dims.x - v.gc.x.lower;
        int const gy0 = ( v.local_tile_start.y + t / nt.x ) * v.tile_dims.y - v.gc.y.lower;
        for( unsigned je = 0; je < ext.y; je++ ) {
            for( unsigned ie = 0; ie < ext.x; ie++ ) {
                auto const & c = buf[ t * v.tile_vol + je * ext.x + ie ];
                int const k = h.idx( gx0 + ie, gy0 + je );
                h.z[k] += to_hc( c.z ); h.r[k] += to_hc( c.r ); h.th[k] += to_hc( c.th );
            }
        }
    }
}

/**
 * @brief Raw (not normalized) mode m charge of a point particle, added to h.z
 *
 * @param i, j      Global cell
 * @param z, r      Position inside the cell [-0.5, 0.5)
 * @param c, s      cos θ, sin θ
 */
inline void host_charge_pt( int const i, int const j, double const z, double const r,
    double const c, double const s, double const q, int const m, hgrid & h ) {
    hcomplex const qm = q * host_expmimt( m, c, s );
    h.z[ h.idx( i  , j   ) ] += ( 0.5 - r ) * ( 0.5 - z ) * qm;
    h.z[ h.idx( i+1, j   ) ] += ( 0.5 - r ) * ( 0.5 + z ) * qm;
    h.z[ h.idx( i  , j+1 ) ] += ( 0.5 + r ) * ( 0.5 - z ) * qm;
    h.z[ h.idx( i+1, j+1 ) ] += ( 0.5 + r ) * ( 0.5 + z ) * qm;
}

/**
 * @brief Raw mode m charge of a set of particles, added to h.z
 *
 * @param norm  Normalize ( cos θ, sin θ ) to 1 (the stored values are only
 *              normalized to roundoff)
 */
void host_charge( std::vector<host_part> const & hp, int const m, hgrid & h, bool const norm = false ) {
    for( auto const & p : hp ) {
        double c = p.th.x, s = p.th.y;
        if ( norm ) { double const n = std::hypot( c, s ); c /= n; s /= n; }
        host_charge_pt( p.cell[0], p.cell[1], p.x.x, p.x.y, c, s, p.q, m, h );
    }
}

/**
 * @brief Trajectory segment inside a single cell (host)
 */
struct hseg {
    int i, j;                   // Global cell
    double z0, r0, z1, r1;      // Initial / final position inside the cell
    double tx0, ty0, tx1, ty1;  // Initial / final transverse (x,y) position
};

/**
 * @brief Host (double precision) particle motion and trajectory split,
 *        following the move kernels and split_points()
 *
 * @note The split points are computed directly from the (curved) path,
 *       r(ε) = | t0 + ε Δt |
 *
 * @return Number of segments (1 to 3)
 */
int host_split( host_part const & p, double const dt_dz, double const dt_dr, hseg seg[3] ) {
    double const ux = p.u.x, uy = p.u.y, uz = p.u.z;
    double const rg = 1.0 / std::sqrt( 1.0 + ux*ux + uy*uy + uz*uz );
    double const dtx = dt_dr * rg * ux;
    double const dty = dt_dr * rg * uy;
    double const dz  = dt_dz * rg * uz;

    int const i  = p.cell[0];
    int const j  = p.cell[1];
    double const z0 = p.x.x, r0 = p.x.y;
    double const ri = j + r0;
    double const tx0 = ri * p.th.x, ty0 = ri * p.th.y;
    double const tx1 = tx0 + dtx,   ty1 = ty0 + dty;

    double const z1 = z0 + dz;
    double const r1 = std::hypot( tx1, ty1 ) - j;

    int const di = ( z1 >= 0.5 ) - ( z1 < -0.5 );
    int const dj = ( r1 >= 0.5 ) - ( r1 < -0.5 );
    double const zs = 0.5 * di, rs = 0.5 * dj;

    // z-split
    double ez = 0, xz = 0, yz = 0, rz = 0;
    if ( di ) {
        ez = ( zs - z0 ) / dz;
        xz = tx0 + ez * dtx; yz = ty0 + ez * dty;
        rz = std::hypot( xz, yz ) - j;
    }

    // r-split: first crossing of | t0 + ε Δt | = R, R = j + rs
    double er = 0, xr = 0, yr = 0, zr = 0;
    if ( dj ) {
        double const a = dtx * dtx + dty * dty;
        double const b = tx0 * dtx + ty0 * dty;
        double const c = ri * ri - ( j + rs ) * ( j + rs );
        double const d = std::sqrt( std::max( b * b - a * c, 0.0 ) );
        double const e1 = ( -b - d ) / a, e2 = ( -b + d ) / a;
        er = std::min( std::max( ( e1 >= 0 ) ? e1 : e2, 0.0 ), 1.0 );
        xr = tx0 + er * dtx; yr = ty0 + er * dty; zr = z0 + er * dz;
    }

    if ( ! di && ! dj ) {
        seg[0] = { i, j, z0, r0, z1, r1, tx0, ty0, tx1, ty1 };
        return 1;
    }
    if ( di && ! dj ) {
        seg[0] = { i     , j, z0 , r0, zs     , rz, tx0, ty0, xz , yz  };
        seg[1] = { i + di, j, -zs, rz, z1 - di, r1, xz , yz , tx1, ty1 };
        return 2;
    }
    if ( ! di && dj ) {
        seg[0] = { i, j     , z0, r0 , zr, rs     , tx0, ty0, xr , yr  };
        seg[1] = { i, j + dj, zr, -rs, z1, r1 - dj, xr , yr , tx1, ty1 };
        return 2;
    }
    if ( ez < er ) {
        seg[0] = { i     , j     , z0     , r0 , zs     , rz     , tx0, ty0, xz , yz  };
        seg[1] = { i + di, j     , -zs    , rz , zr - di, rs     , xz , yz , xr , yr  };
        seg[2] = { i + di, j + dj, zr - di, -rs, z1 - di, r1 - dj, xr , yr , tx1, ty1 };
    } else {
        seg[0] = { i     , j     , z0 , r0     , zr     , rs     , tx0, ty0, xr , yr  };
        seg[1] = { i     , j + dj, zr , -rs    , zs     , rz - dj, xr , yr , xz , yz  };
        seg[2] = { i + di, j + dj, -zs, rz - dj, z1 - di, r1 - dj, xz , yz , tx1, ty1 };
    }
    return 3;
}

/**
 * @brief Host (double precision) current deposit of one segment, mode m,
 *        following dep_current_seg_0() (m = 0) and dep_current_seg() (m > 0)
 */
void host_dep( hseg const & s, double const q, int const m, hgrid & J ) {
    double const S0z0 = 0.5 - s.z0, S0z1 = 0.5 + s.z0;
    double const S1z0 = 0.5 - s.z1, S1z1 = 0.5 + s.z1;
    double const S0r0 = 0.5 - s.r0, S0r1 = 0.5 + s.r0;
    double const S1r0 = 0.5 - s.r1, S1r1 = 0.5 + s.r1;

    double const wp10 = 0.5 * ( S0r0 + S1r0 ), wp11 = 0.5 * ( S0r1 + S1r1 );
    double const wp20 = 0.5 * ( S0z0 + S1z0 ), wp21 = 0.5 * ( S0z1 + S1z1 );

    double const xif = s.tx0 + s.tx1, yif = s.ty0 + s.ty1;
    int const i = s.i, j = s.j;

    if ( m == 0 ) {
        double const wl1 = q * ( s.z1 - s.z0 );
        double const wl2 = q * ( s.r1 - s.r0 );
        double const jth = q * ( - ( s.tx1 - s.tx0 ) * yif + ( s.ty1 - s.ty0 ) * xif ) / ( 3 * std::hypot( xif, yif ) );

        J.z[ J.idx( i, j   ) ] += wl1 * wp10;
        J.z[ J.idx( i, j+1 ) ] += wl1 * wp11;
        J.r[ J.idx( i  , j ) ] += wl2 * wp20;
        J.r[ J.idx( i+1, j ) ] += wl2 * wp21;
        J.th[ J.idx( i  , j   ) ] += jth * ( S0z0 * S0r0 + S1z0 * S1r0 + ( S0z0 * S1r0 + S1z0 * S0r0 ) / 2 );
        J.th[ J.idx( i+1, j   ) ] += jth * ( S0z1 * S0r0 + S1z1 * S1r0 + ( S0z1 * S1r0 + S1z1 * S0r0 ) / 2 );
        J.th[ J.idx( i  , j+1 ) ] += jth * ( S0z0 * S0r1 + S1z0 * S1r1 + ( S0z0 * S1r1 + S1z0 * S0r1 ) / 2 );
        J.th[ J.idx( i+1, j+1 ) ] += jth * ( S0z1 * S0r1 + S1z1 * S1r1 + ( S0z1 * S1r1 + S1z1 * S0r1 ) / 2 );
    } else {
        double const rn0 = std::hypot( s.tx0, s.ty0 );
        double const rn1 = std::hypot( s.tx1, s.ty1 );
        double const rnm = std::hypot( xif, yif );
        hcomplex const cm = host_expmimt( m, xif / rnm, yif / rnm );
        hcomplex const c0 = host_expmimt( m, s.tx0 / rn0, s.ty0 / rn0 ) - cm;
        hcomplex const c1 = host_expmimt( m, s.tx1 / rn1, s.ty1 / rn1 ) - cm;

        J.z[ J.idx( i, j   ) ] += q * ( s.z1 - s.z0 ) * cm * wp10;
        J.z[ J.idx( i, j+1 ) ] += q * ( s.z1 - s.z0 ) * cm * wp11;
        J.r[ J.idx( i  , j ) ] += q * ( s.r1 - s.r0 ) * cm * wp20;
        J.r[ J.idx( i+1, j ) ] += q * ( s.r1 - s.r0 ) * cm * wp21;
        J.th[ J.idx( i  , j   ) ] += q * ( S1z0 * S1r0 * c1 - S0z0 * S0r0 * c0 );
        J.th[ J.idx( i+1, j   ) ] += q * ( S1z1 * S1r0 * c1 - S0z1 * S0r0 * c0 );
        J.th[ J.idx( i  , j+1 ) ] += q * ( S1z0 * S1r1 * c1 - S0z0 * S0r1 * c0 );
        J.th[ J.idx( i+1, j+1 ) ] += q * ( S1z1 * S1r1 * c1 - S0z1 * S0r1 * c0 );
    }
}

/**
 * @brief Maximum residual of the discrete continuity equation (raw values),
 *
 *      ρ1 - ρ0 + Jz(i,j) - Jz(i-1,j) + Jr(i,j) - Jr(i,j-1) - [m > 0] Jθ(i,j) = 0
 *
 *        over all the nodes of the host grids
 */
double continuity( hgrid const & J, hgrid const & rho0, hgrid const & rho1, int const m ) {
    double res = 0;
    for( int j = J.y0; j < J.y0 + J.ny; j++ ) {
        for( int i = 0; i < J.nx; i++ ) {
            int const k = J.idx( i, j );
            hcomplex d = rho1.z[k] - rho0.z[k] + J.z[k] - J.z[ J.idx( i - 1, j ) ] + J.r[k];
            if ( j > J.y0 ) d -= J.r[ J.idx( i, j - 1 ) ];
            if ( m > 0 ) d -= J.th[k];
            res = std::max( res, std::abs( d ) );
        }
    }
    return res;
}

/// @brief Maximum absolute value of a host grid component
double max_abs( std::vector<hcomplex> const & v ) {
    double r = 0; for( auto const & x : v ) r = std::max( r, std::abs( x ) ); return r;
}

/// @brief Maximum absolute difference between host grid components
double max_diff( std::vector<hcomplex> const & a, std::vector<hcomplex> const & b ) {
    double r = 0; for( size_t k = 0; k < a.size(); k++ ) r = std::max( r, std::abs( a[k] - b[k] ) ); return r;
}

/**
 * @brief Pseudo-random value in [0,1) from the particle state (global cell,
 *        position, angle), independent of the particle order
 *
 * @param p     Particle
 * @param seed  Seed
 * @param k     Value index (different values for the same particle)
 * @return      Pseudo-random value in [0,1)
 */
inline double part_rand( host_part const & p, uint64_t const seed, int const k ) {
    // splitmix64 finalizer
    auto mix64 = []( uint64_t z ) {
        z += 0x9E3779B97F4A7C15ull;
        z = ( z ^ ( z >> 30 ) ) * 0xBF58476D1CE4E5B9ull;
        z = ( z ^ ( z >> 27 ) ) * 0x94D049BB133111EBull;
        return z ^ ( z >> 31 );
    };
    auto bits = []( float const f ) { uint32_t b; std::memcpy( &b, &f, sizeof(b) ); return uint64_t( b ); };
    uint64_t h = mix64( seed * 64 + k );
    h = mix64( h ^ ( uint64_t( uint32_t( p.cell[0] ) ) | ( uint64_t( uint32_t( p.cell[1] ) ) << 32 ) ) );
    h = mix64( h ^ ( bits( p.x.x )  | ( bits( p.x.y )  << 32 ) ) );
    h = mix64( h ^ ( bits( p.th.x ) | ( bits( p.th.y ) << 32 ) ) );
    return ( h >> 11 ) * 0x1.0p-53;
}

/**
 * @brief Creates a simulation with a single electron species (z periodic,
 *        reflecting upper r wall) with randomized particle positions and
 *        velocities, for the deposit / push tests
 *
 * @note The positions are randomized by free streaming the particles a few
 *       time steps with random velocities (species::advance(), which also
 *       sorts the particles)
 */
struct test_setup {
    q3d::simulation sim;
    q3d::species elec;
    std::mt19937 gen;

    /**
     * @param reflecting    Reflecting upper r boundary (otherwise open)
     * @param mov_window    Use a moving window (otherwise z is periodic)
     */
    test_setup( int const nmodes, uint2 const ntiles, uint2 const tile_dims, float2 const box,
        float const dt, uint2 const partition, uint3 const ppc, float const umax,
        bool const reflecting = true, bool const mov_window = false ) :
        sim( nmodes, ntiles, tile_dims, box, dt, partition, mov_window ? axis_type::moving_window : axis_type::periodic ),
        elec( "electrons", -1.0f, ppc ),
        gen( 1234 + mpi::rank() )
    {
        if ( reflecting ) {
            auto sbc = elec.get_bc(); sbc.y.upper = q3d::species::bc::reflecting; elec.set_bc( sbc );
            auto ebc = sim.emf.get_bc(); ebc.y.upper = q3d::emf::bc::pec; sim.emf.set_bc( ebc );
            auto cbc = sim.current.get_bc(); cbc.y.upper = q3d::current::bc::pec; sim.current.set_bc( cbc );
        }
        sim.add_species( elec );
        sim.init();

        for( int k = 0; k < 3; k++ ) {
            random_u( umax );
            elec.advance();
        }
        random_u( umax );
    }

    /// @brief Number of random_u() calls (varies the random values)
    uint64_t nrand = 0;

    /**
     * @brief Sets random velocities, u_i in [-umax, umax]; ~1 in 8 particles
     *        have no transverse motion and ~1 in 16 do not move
     *
     * @note The random values are a function of the particle state (see
     *       part_rand()), not of the particle order in the buffer, which
     *       depends on the (non deterministic) order of the global atomics
     *       in the particle sort on the GPU. Identical particle sets get
     *       identical velocities.
     */
    void random_u( float const umax ) {
        uint64_t const seed = ++nrand;
        set_u( elec.get_particles(), [&]( host_part const & p ) {
            auto U = [&]( int const k ) { return float( umax * ( 2 * part_rand( p, seed, k ) - 1 ) ); };
            float3 u = make_float3( U(0), U(1), U(2) );
            if ( part_rand( p, seed, 3 ) < 1.0 / 8  ) { u.x = u.y = 0; }
            if ( part_rand( p, seed, 4 ) < 1.0 / 16 ) { u = make_float3( 0, 0, 0 ); }
            return u;
        });
    }
};

// -----------------------------------------------------------------------------
// Tests
// -----------------------------------------------------------------------------

/**
 * @brief Tests the particle charge bound used by the fixed64 current
 *        accumulator, |q| < species::get_q_max()
 *
 * @details Electrons (m_q < 0) and positrons (m_q > 0) with n0 = 2.5, ppc
 *          along r from 2 to 5 (odd / even, different axial cell
 *          corrections), uniform density (density::uniform) and a z step
 *          (density::step, mask injection) with a moving window, so that
 *          particles are also injected at the upper z edge as the window
 *          moves. The particles move with random velocities (reflecting
 *          upper r wall). Checks that max |q| < q_max, and that the bound is
 *          tight (max |q| > 0.9 q_max).
 */
int test_q_max() {
    test_header( __func__ );

    int const nmodes      = 2;
    uint2 const tile_dims = make_uint2( 16, 16 );
    uint2 const ntiles    = make_uint2( 4, 2 );
    uint2 const gdims     = make_uint2( ntiles.x * tile_dims.x, ntiles.y * tile_dims.y );
    float2 const dx       = make_float2( 0.25f, 0.2f );
    float2 const box      = make_float2( dx.x * gdims.x, dx.y * gdims.y );
    float const dt        = 0.95f * q3d::simulation::courant( nmodes, dx );

    int nconfig = 0;
    for( unsigned ppcr = 2; ppcr <= 5; ppcr++ ) {
        for( int mw = 0; mw < 2; mw++ ) {
            for( float const m_q : { -1.0f, 1.0f } ) {
                nconfig += for_all_partitions( ntiles, [&]( uint2 const partition ) {
                    q3d::simulation sim( nmodes, ntiles, tile_dims, box, dt, partition,
                        mw ? axis_type::moving_window : axis_type::periodic );
                    q3d::species sp( "species", m_q, make_uint3( 2, ppcr, 3 ) );
                    if ( mw ) sp.set_density( q3d::density::step( coord::cyl::z, 2.5, 0.5 * box.x ) );
                    else      sp.set_density( q3d::density::uniform( 2.5 ) );
                    auto sbc = sp.get_bc(); sbc.y.upper = q3d::species::bc::reflecting; sp.set_bc( sbc );
                    auto ebc = sim.emf.get_bc(); ebc.y.upper = q3d::emf::bc::pec; sim.emf.set_bc( ebc );
                    auto cbc = sim.current.get_bc(); cbc.y.upper = q3d::current::bc::pec; sim.current.set_bc( cbc );
                    sim.add_species( sp );
                    sim.init();

                    std::mt19937 gen( 4321 + mpi::rank() );
                    std::uniform_real_distribution<float> U( -0.5, 0.5 );
                    set_u( sp.get_particles(), [&]( host_part const & ) { return make_float3( U(gen), U(gen), U(gen) ); } );

                    // With the moving window, run until the plasma fills the box
                    int const niter = mw ? std::ceil( 0.5 * box.x / dt ) + 2 : 20;
                    for( int i = 0; i < niter; i++ ) {
                        sim.advance();
                    }

                    std::vector<int> np, off;
                    auto hp = host_particles( sp.get_particles(), np, off );
                    double qmax = 0;
                    bool sign_ok = true;
                    for( auto const & p : hp ) {
                        qmax = std::max( qmax, (double) std::abs( p.q ) );
                        sign_ok = sign_ok && ( p.q * m_q > 0 );
                    }
                    MPI_Allreduce( MPI_IN_PLACE, &qmax, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD );
                    uint64_t const total = sp.global_np( true );

                    double const bound = sp.get_q_max();
                    if ( mpi::root() && partition.x == 1 && partition.y == 1 )
                        printf( "  ppc.r %u, %s, m_q %+g: %lu particles, max |q| / q_max = %.4f\n", ppcr,
                            mw ? "step + moving window" : "uniform", m_q, (unsigned long) total, qmax / bound );
                    CHECK( sign_ok, "particle charge with the wrong sign" );
                    CHECK( qmax < bound, "max |q| = %g >= q_max = %g (ppc.r %u, mw %d)", qmax, bound, ppcr, mw );
                    CHECK( qmax > 0.9 * bound, "max |q| = %g much smaller than q_max = %g", qmax, bound );
                    CHECK( total > 0, "no particles" );
                });
            }
        }
    }

    return test_result( __func__, nconfig );
}

/**
 * @brief Tests the energy diagnostic (simulation::advance( true ),
 *        simulation::get_energy())
 *
 * @details Cold electron plasma oscillation along z (reflecting particles at
 *          the upper r boundary), 2 cylindrical modes, with an initial
 *          velocity perturbation
 *
 *              u_z = A sin( 2 π z / L_z ) ( 1 + 0.5 ( r / R ) cos θ )
 *
 *          so that both modes 0 and 1 have field energy. The energy
 *          diagnostic is computed on every iteration. Runs with a pec / pmc
 *          upper r wall and periodic z or pec / pmc z walls (reflecting
 *          particles). Checks:
 *          - the field energy reported by simulation::get_energy() (per mode)
 *            is the global field energy before the advance, as returned by
 *            emf::get_energy(), and the latter matches the energy computed
 *            on the host from the tile buffers (wall and axis nodes included)
 *          - the total energy is conserved, and much better than with the
 *            field energy taken after the field advance (1 time step after
 *            the particle energy)
 *          - the energy data is only available after advance( true )
 *
 * @note With a pmc r wall the E_z, E_θ, B_r values on the wall row are not
 *       zero; leaving out the wall row gives an energy variation of ~3e-2
 *       for this setup.
 */
int test_energy() {
    test_header( __func__ );

    int const nmodes = 2;
    // 16 x 16 tiles (256 cells, all warps of the energy kernel hold data)
    uint2 const tile_dims = make_uint2( 16, 16 );
    uint2 const ntiles    = make_uint2( 2, 2 );
    uint2 const gdims     = make_uint2( ntiles.x * tile_dims.x, ntiles.y * tile_dims.y );
    float2 const dx       = make_float2( 0.3f, 0.25f );
    float2 const box      = make_float2( dx.x * gdims.x, dx.y * gdims.y );
    float const dt        = 0.05;

    // Wall configurations: r wall, z walls (none: periodic z)
    struct wall_cfg { q3d::emf::bc::type r, z; };
    wall_cfg const cfgs[] = {
        { q3d::emf::bc::pec, q3d::emf::bc::none },
        { q3d::emf::bc::pmc, q3d::emf::bc::none },
        { q3d::emf::bc::pec, q3d::emf::bc::pec },
        { q3d::emf::bc::pmc, q3d::emf::bc::pmc },
    };
    auto bc_name = []( q3d::emf::bc::type t ) {
        return ( t == q3d::emf::bc::pec ) ? "pec" : ( ( t == q3d::emf::bc::pmc ) ? "pmc" : "periodic" );
    };

    int nconfig = 0;
    for( auto const cfg : cfgs ) {
        bool const zwall = ( cfg.z != q3d::emf::bc::none );
        if ( mpi::root() ) printf( "  r wall %s, z %s\n", bc_name( cfg.r ), bc_name( cfg.z ) );

        nconfig += for_all_partitions( ntiles, [&]( uint2 const partition ) {

            q3d::simulation sim( nmodes, ntiles, tile_dims, box, dt, partition,
                zwall ? axis_type::bounded : axis_type::periodic );

            // Same wall type for E/B and J
            auto const cur_bc = []( q3d::emf::bc::type t ) {
                return ( t == q3d::emf::bc::pec ) ? q3d::current::bc::pec : q3d::current::bc::pmc;
            };

            auto ebc = sim.emf.get_bc(); ebc.y.upper = cfg.r;
            auto cbc = sim.current.get_bc(); cbc.y.upper = cur_bc( cfg.r );
            if ( zwall ) {
                ebc.x.lower = ebc.x.upper = cfg.z;
                cbc.x.lower = cbc.x.upper = cur_bc( cfg.z );
            }
            sim.emf.set_bc( ebc );
            sim.current.set_bc( cbc );

            // No neutralizing background is required: the charge conserving
            // deposit / Yee solver do not use the charge density
            q3d::species elec( "electrons", -1.0f, make_uint3( 1, 2, 4 ) );
            auto sbc = elec.get_bc(); sbc.y.upper = q3d::species::bc::reflecting;
            if ( zwall ) sbc.x.lower = sbc.x.upper = q3d::species::bc::reflecting;
            elec.set_bc( sbc );
            sim.add_species( elec );
            sim.init();

            host_walls const walls = { zwall, zwall, true };

            float const A = 1e-2;
            set_u( elec.get_particles(), [&]( host_part const & h ) {
                double const uz = A * std::sin( 2 * M_PI * h.Z() / gdims.x ) * ( 1 + 0.5 * h.R() / gdims.y * h.th.x );
                return make_float3( 0, 0, uz );
            } );

            CHECK( ! sim.has_energy(), "energy data available before the first iteration" );

            // Global field energy of each mode from emf::get_energy()
            auto emf_energy = [&]( std::vector<double> & e ) {
                e.resize( nmodes );
                for( int m = 0; m < nmodes; m++ ) {
                    cyl_double3 eE, eB;
                    sim.emf.get_energy( eE, eB, m );
                    e[m] = eE.z + eE.r + eE.th + eB.z + eB.r + eB.th;
                }
                sim.parallel.allreduce( e.data(), nmodes, mpi::sum );
            };

            // About 1 plasma period
            int const niter = 130;
            std::vector<double> tot( niter ), lag( niter );
            bool iter_ok = true;
            double max_fld_diff = 0, max_host_diff = 0, max_m1 = 0, max_fld = 0;
            for( int it = 0; it < niter; it++ ) {
                std::vector<double> before;
                emf_energy( before );

                if ( it % 20 == 10 ) {
                    double h[2] = {
                        host_mode_energy<cyl_float3>( sim.emf.E -> mode0(), sim.emf.B -> mode0(), 0, dx, gdims, walls ),
                        host_mode_energy<cyl_cfloat3>( sim.emf.E -> mode(1), sim.emf.B -> mode(1), 1, dx, gdims, walls )
                    };
                    sim.parallel.allreduce( h, 2, mpi::sum );
                    for( int m = 0; m < nmodes; m++ )
                        max_host_diff = std::max( max_host_diff, std::abs( before[m] - h[m] ) / h[m] );
                }

                sim.advance( true );
                iter_ok = iter_ok && ( sim.get_energy_iter() == it );

                std::vector<double> pe;
                std::vector< cyl_double3 > eE, eB;
                sim.get_energy( pe, eE, eB );

                double fld = 0;
                for( int m = 0; m < nmodes; m++ ) {
                    double const e = eE[m].z + eE[m].r + eE[m].th + eB[m].z + eB[m].r + eB[m].th;
                    if ( before[m] > 0 ) max_fld_diff = std::max( max_fld_diff, std::abs( e - before[m] ) / before[m] );
                    fld += e;
                }
                max_m1  = std::max( max_m1, before[1] );
                max_fld = std::max( max_fld, before[0] + before[1] );
                tot[it] = pe[0] + fld;

                // Field energy after the field advance (1 time step later)
                std::vector<double> after;
                emf_energy( after );
                lag[it] = pe[0] + after[0] + after[1];
            }
            CHECK( iter_ok, "wrong energy data iteration" );
            CHECK( max_fld_diff < 1e-12, "stored field energy differs from emf::get_energy() before the advance by %g", max_fld_diff );
            CHECK( max_host_diff < 1e-6, "emf::get_energy() differs from the host field energy by %g", max_host_diff );
            CHECK( max_m1 > 0.01 * max_fld, "mode 1 field energy too small (%g, total %g)", max_m1, max_fld );

            // Energy data is not available after advance( false )
            sim.advance();
            CHECK( ! sim.has_energy() && sim.get_energy_iter() == -1, "energy data available after advance( false )" );

            auto variation = []( std::vector<double> const & v ) {
                double const vmin = *std::min_element( v.begin(), v.end() );
                double const vmax = *std::max_element( v.begin(), v.end() );
                double mean = 0; for( double x : v ) mean += x;
                mean /= v.size();
                return ( vmax - vmin ) / mean;
            };
            double const var = variation( tot ), var_lag = variation( lag );
            if ( mpi::root() ) {
                printf( "  partition %u,%u: total energy variation %.2e (field energy 1 step later: %.2e), mode 1 / total field energy %.2f\n",
                        partition.x, partition.y, var, var_lag, max_m1 / max_fld );
                printf( "  field energy vs. emf::get_energy() %.1e, vs. host %.1e\n", max_fld_diff, max_host_diff );
            }

            // Measured 0.8e-3 - 1.3e-3 (second order in ω_p Δt plus finite grid error);
            // with the lagged field energy the error is first order, ~ ω_p Δt
            CHECK( var < 3e-3, "total energy variation %g (partition %u,%u)", var, partition.x, partition.y );
            CHECK( var_lag > 10 * var, "energy variation %g not much smaller than with the lagged field energy %g", var, var_lag );
        });
    }

    return test_result( __func__, nconfig );
}

/**
 * @brief Checks the current deposited by a particle move and the new
 *        particle positions
 *
 * @details For each mode, the raw deposit (all tile values, including guard
 *          cells) must satisfy the discrete continuity equation (with the
 *          particle charge before and after the move) and match a host
 *          (double precision) trajectory split and deposit. The new particle
 *          positions must match the host motion.
 *
 * @param Jg        Current deposited by the move (zeroed before the move)
 * @param nmodes    Number of modes
 * @param p0        Particles before the move, with the momenta used in the move
 * @param p1        Particles after the move (same order)
 * @param dt        Time step
 * @param dx        Cell size
 * @param gdims     Global grid dimensions
 * @param label     Label for the output
 * @param ncross    [out] Number of cell crossings along z only, r only and
 *                  both (all processes)
 * @param shift     Cell index shift applied after the move
 */
void check_move( cyl_modes::tiled_cyl3<float> & Jg, int const nmodes,
    std::vector<host_part> const & p0, std::vector<host_part> const & p1,
    float const dt, float2 const dx, uint2 const gdims, char const * label, long ncross[3],
    int2 const shift = make_int2( 0, 0 ) )
{
    // Host grid rows (raw values extend beyond the domain)
    int const y0 = -2, y1 = gdims.y + 3;

    ncross[0] = ncross[1] = ncross[2] = 0;
    CHECK( p0.size() == p1.size(), "%s: number of particles changed in move", label );
    if ( p0.size() != p1.size() ) return;

    // Particles after the move, without the cell shift (the current is
    // deposited using the unshifted positions)
    auto p1s = p1;
    for( auto & p : p1s ) { p.cell[0] -= shift.x; p.cell[1] -= shift.y; }

    // Host trajectory split
    double const dt_dz = dt / dx.x, dt_dr = dt / dx.y;
    std::vector< std::array<hseg,3> > seg( p0.size() );
    std::vector< int > nseg( p0.size() );
    for( size_t k = 0; k < p0.size(); k++ ) {
        nseg[k] = host_split( p0[k], dt_dz, dt_dr, seg[k].data() );
        if ( nseg[k] > 1 ) {
            auto const & l = seg[k][ nseg[k] - 1 ];
            int const di = l.i != p0[k].cell[0], dj = l.j != p0[k].cell[1];
            ncross[ ( di && dj ) ? 2 : ( dj ? 1 : 0 ) ]++;
        }
    }
    MPI_Allreduce( MPI_IN_PLACE, ncross, 3, MPI_LONG, MPI_SUM, MPI_COMM_WORLD );

    for( int m = 0; m < nmodes; m++ ) {
        hgrid J( gdims.x, y0, y1 ), Jref( gdims.x, y0, y1 );
        hgrid rho0( gdims.x, y0, y1 ), rho1( gdims.x, y0, y1 );
        hgrid rho0ref( gdims.x, y0, y1 ), rho1ref( gdims.x, y0, y1 );

        if ( m == 0 ) add_tiles( Jg.mode0(), J );
        else          add_tiles( Jg.mode(m), J );

        host_charge( p0, m, rho0 );
        host_charge( p1s, m, rho1 );
        host_charge( p0, m, rho0ref, true );

        for( size_t k = 0; k < p0.size(); k++ ) {
            for( int s = 0; s < nseg[k]; s++ ) host_dep( seg[k][s], p0[k].q, m, Jref );
            // Final position from the host motion
            auto const & l = seg[k][ nseg[k] - 1 ];
            double const rf = std::hypot( l.tx1, l.ty1 );
            host_charge_pt( l.i, l.j, l.z1, l.r1, l.tx1 / rf, l.ty1 / rf, p0[k].q, m, rho1ref );
        }

        J.allreduce(); Jref.allreduce();
        rho0.allreduce(); rho1.allreduce(); rho0ref.allreduce(); rho1ref.allreduce();

        double const scale = max_abs( rho0.z );
        double const res     = continuity( J, rho0, rho1, m ) / scale;
        double const res_ref = continuity( Jref, rho0ref, rho1ref, m ) / scale;

        double const jmax = std::max( { max_abs( Jref.z ), max_abs( Jref.r ), max_abs( Jref.th ) } );
        double const dz  = max_diff( J.z , Jref.z  ) / jmax;
        double const dr  = max_diff( J.r , Jref.r  ) / jmax;
        double const dth = max_diff( J.th, Jref.th ) / jmax;

        double const jth = max_abs( Jref.th ) / jmax;

        if ( mpi::root() ) {
            printf( "  %s, m = %d: continuity %.1e (host %.1e), J - Jref: z %.1e, r %.1e, θ %.1e (max. J_θ %.1e)\n",
                label, m, res, res_ref, dz, dr, dth, jth );
        }

        CHECK( res < 1e-6, "%s, m %d: continuity equation residual %g", label, m, res );
        CHECK( res_ref < 1e-10, "%s, m %d: host deposit continuity residual %g", label, m, res_ref );
        CHECK( dz < 1e-5 && dr < 1e-5 && dth < 1e-5,
            "%s, m %d: deposit differs from host deposit (z %g, r %g, θ %g)", label, m, dz, dr, dth );
        CHECK( jth > 1e-2, "%s, m %d: J_θ too small (%g)", label, m, jth );
    }

    // New positions (global position, to allow for roundoff at the
    // cell edges)
    double dpos = 0, dth_pos = 0;
    for( size_t k = 0; k < p0.size(); k++ ) {
        auto const & l = seg[k][ nseg[k] - 1 ];
        auto const & d = p1[k];
        double const rf = std::hypot( l.tx1, l.ty1 );
        dpos = std::max( { dpos, std::abs( ( d.cell[0] + (double) d.x.x ) - ( l.i + shift.x + l.z1 ) ),
                                 std::abs( ( d.cell[1] + (double) d.x.y ) - ( l.j + shift.y + l.r1 ) ) } );
        dth_pos = std::max( { dth_pos, std::abs( d.th.x - l.tx1 / rf ), std::abs( d.th.y - l.ty1 / rf ) } );
    }
    double r[2] = { dpos, dth_pos };
    MPI_Allreduce( MPI_IN_PLACE, r, 2, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD );
    CHECK( r[0] < 1e-5 && r[1] < 1e-5, "%s: new positions differ from host motion (z,r %g, θ %g)", label, r[0], r[1] );
}

/**
 * @brief Tests the current deposit (species::move( J ))
 *
 * @details Electron species with random positions and velocities (up to
 *          ~0.4 cells per time step along z and r, with particles crossing
 *          the cell edges along z, r and both, near and away from the axis),
 *          1, 2 and 3 modes (move_deposit_0, move_deposit_1, and deposit_m +
 *          move_deposit_0 for nmodes > 2). The raw deposit (all the tile
 *          values, including guard cells, before add_from_gc() and boundary
 *          processing) of each mode is compared with:
 *          - the discrete continuity equation, using the charge of the
 *            particles before and after the move
 *
 *              Δρ_m + Jz(i,j) - Jz(i-1,j) + Jr(i,j) - Jr(i,j-1) - [m>0] Jθ(i,j) = 0
 *
 *          - a host (double precision) version of the trajectory split and
 *            deposit, which also checks J_θ for mode 0 (not constrained by
 *            charge conservation). The host deposit itself must satisfy the
 *            continuity equation to roundoff.
 *
 *          Both accumulators are tested (deposit::fixed64 and deposit::fp32),
 *          and fixed64 also with small particle sets (deposit_max_np = 37),
 *          so that each block processes several sets.
 *
 * @note The differences are relative to the maximum |J| of the mode. With
 *       float positions the absolute roundoff of the trajectory grows with r
 *       (~2e-6 cells at r = 32 cells for J_r)
 */
int test_deposit() {
    test_header( __func__ );

    uint2 const tile_dims = make_uint2( 16, 16 );
    uint2 const ntiles    = make_uint2( 4, 2 );
    uint2 const gdims     = make_uint2( ntiles.x * tile_dims.x, ntiles.y * tile_dims.y );
    float2 const dx       = make_float2( 0.25f, 0.2f );
    float2 const box      = make_float2( dx.x * gdims.x, dx.y * gdims.y );
    float const dt        = 0.95f * q3d::simulation::courant( 3, dx );

    /// @brief Accumulator configurations: type, max. particles per set
    struct dep_config { q3d::species::deposit type; int max_np; char const * name; };
    dep_config const dep_configs[] = {
        { q3d::species::deposit::fixed64, q3d::species::deposit_fixed64_max_np, "fixed64" },
        { q3d::species::deposit::fixed64, 37, "fixed64, 37 part./set" },
        { q3d::species::deposit::fp32, 0, "fp32" }
    };

    int nconfig = 0;
    for( auto const & dc : dep_configs ) {
    for( int nmodes = 1; nmodes <= 3; nmodes++ ) {
        nconfig += for_all_partitions( ntiles, [&]( uint2 const partition ) {

            test_setup ts( nmodes, ntiles, tile_dims, box, dt, partition, make_uint3( 2, 2, 2 * nmodes - 1 ), 2.0f );
            auto & part = ts.elec.get_particles();
            ts.elec.deposit_type = dc.type;
            if ( dc.max_np > 0 ) ts.elec.deposit_max_np = dc.max_np;

            std::vector<int> np, off;
            auto p0 = host_particles( part, np, off );

            ts.sim.current.zero();
            ts.elec.move( * ts.sim.current.J );

            auto p1 = host_particles( part, np, off );

            char label[64];
            snprintf( label, sizeof(label), "%s, nmodes %d, partition %u,%u", dc.name, nmodes, partition.x, partition.y );
            long ncross[3];
            check_move( * ts.sim.current.J, nmodes, p0, p1, dt, dx, gdims, label, ncross );

            if ( mpi::root() && nmodes == 1 && &dc == &dep_configs[0] )
                printf( "  cell crossings: z %ld, r %ld, z and r %ld\n", ncross[0], ncross[1], ncross[2] );
            CHECK( ncross[0] > 100 && ncross[1] > 100 && ncross[2] > 100, "too few cell crossings (%ld, %ld, %ld)",
                ncross[0], ncross[1], ncross[2] );
        });
    }
    }

    return test_result( __func__, nconfig );
}

/**
 * @brief Local (interior) values of a tiled2d grid, on the host
 *
 * @param L     [out] Local grid dimensions
 * @param l0    [out] Global position of the local grid
 */
template< class T >
std::vector<hcomplex> local_values( grid::tiled2d<T> & g, uint2 & L, uint2 & l0 ) {
    L  = g.get_local_dims();
    l0 = g.get_local_tile_start() * g.tile_dims;
    size_t const n = (size_t) L.x * L.y;
    T * d = gpu::device::malloc<T>( n );
    g.gather( d );
    std::vector<T> h( n );
    gpu::device::memcpy_tohost( h.data(), d, n );
    gpu::device::free( d );
    std::vector<hcomplex> out( n );
    for( size_t k = 0; k < n; k++ ) out[k] = to_hc( h[k] );
    return out;
}

/**
 * @brief Tests the charge deposit diagnostic (species::deposit_charge_0(),
 *        species::deposit_charge_m())
 *
 * @details Random particle positions, 3 modes. The charge of each mode, after
 *          add_from_gc(), is compared with a host deposit normalized by
 *          scale / ( | j - 1/2 | Δr ) (scale = 1 for m = 0, 2 for m > 0), with
 *          row 0 (r = -Δr/2) folded into row 1 with parity (-1)^m
 */
int test_charge() {
    test_header( __func__ );

    int const nmodes      = 3;
    uint2 const tile_dims = make_uint2( 16, 16 );
    uint2 const ntiles    = make_uint2( 4, 2 );
    uint2 const gdims     = make_uint2( ntiles.x * tile_dims.x, ntiles.y * tile_dims.y );
    float2 const dx       = make_float2( 0.25f, 0.2f );
    float2 const box      = make_float2( dx.x * gdims.x, dx.y * gdims.y );
    float const dt        = 0.95f * q3d::simulation::courant( nmodes, dx );

    auto nconfig = for_all_partitions( ntiles, [&]( uint2 const partition ) {

        test_setup ts( nmodes, ntiles, tile_dims, box, dt, partition, make_uint3( 2, 2, 2 * nmodes - 1 ), 2.0f );
        auto & part = ts.elec.get_particles();

        std::vector<int> np, off;
        auto hp = host_particles( part, np, off );

        bounds_2d<unsigned int> gc;
        gc.x = {0,1};
        gc.y = {0,1};

        for( int m = 0; m < nmodes; m++ ) {
            // Device charge (local interior values)
            uint2 L, l0;
            std::vector<hcomplex> dev;
            auto get = [&]( auto & charge ) { dev = local_values( charge, L, l0 ); };
            if ( m == 0 ) {
                grid::tiled2d<float> charge( part.get_global_ntiles(), tile_dims, gc, ts.sim.parallel );
                charge.zero();
                ts.elec.deposit_charge_0( charge );
                charge.add_from_gc();
                get( charge );
            } else {
                grid::tiled2d<util::complex<float>> charge( part.get_global_ntiles(), tile_dims, gc, ts.sim.parallel );
                charge.zero();
                ts.elec.deposit_charge_m( m, charge );
                charge.add_from_gc();
                get( charge );
            }

            // Host charge, normalized and folded across the axis
            hgrid rho( gdims.x, 0, gdims.y + 1 );
            host_charge( hp, m, rho );
            rho.allreduce();
            double const scale = ( m == 0 ) ? 1.0 : 2.0;
            for( int j = 0; j <= (int) gdims.y; j++ )
                for( int i = 0; i < (int) gdims.x; i++ )
                    rho.z[ rho.idx( i, j ) ] *= scale / ( std::abs( j - 0.5 ) * dx.y );
            double const parity = ( m % 2 ) ? -1.0 : 1.0;
            for( int i = 0; i < (int) gdims.x; i++ ) {
                rho.z[ rho.idx( i, 1 ) ] += parity * rho.z[ rho.idx( i, 0 ) ];
                rho.z[ rho.idx( i, 0 ) ]  = parity * rho.z[ rho.idx( i, 1 ) ];
            }

            double rmax = 0, diff = 0;
            for( unsigned j = 0; j < L.y; j++ ) {
                for( unsigned i = 0; i < L.x; i++ ) {
                    hcomplex const ref = rho.z[ rho.idx( l0.x + i, l0.y + j ) ];
                    rmax = std::max( rmax, std::abs( ref ) );
                    diff = std::max( diff, std::abs( dev[ j * L.x + i ] - ref ) );
                }
            }
            double v[2] = { rmax, diff };
            MPI_Allreduce( MPI_IN_PLACE, v, 2, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD );
            if ( mpi::root() )
                printf( "  partition %u,%u, m = %d: max. charge %.3g, rel. difference %.1e\n",
                    partition.x, partition.y, m, v[0], v[1] / v[0] );
            CHECK( v[1] < 2e-6 * v[0], "m %d: charge differs from host value by %g (max %g)", m, v[1], v[0] );
        }
    });

    return test_result( __func__, nconfig );
}

/// @brief Host cyl3 value (complex)
struct hcyl3 { hcomplex z, r, th; };

/**
 * @brief Fills all the tile values (including guard cells) of a field grid
 *        with random values in [-amp, amp], returns a host copy
 */
template< class T >
std::vector<hcyl3> fill_random( grid::tiled_cyl3<T> & g, std::mt19937 & gen, float const amp ) {
    auto v = g.view();
    size_t const n = v.tile_vol * v.local_ntiles.x * v.local_ntiles.y;
    std::uniform_real_distribution<float> U( -amp, amp );
    std::vector< cyl3<T> > buf( n );
    std::vector< hcyl3 > h( n );
    for( size_t k = 0; k < n; k++ ) {
        if constexpr ( std::is_same_v< T, float > ) {
            buf[k].z = U(gen); buf[k].r = U(gen); buf[k].th = U(gen);
        } else {
            buf[k].z  = T{ U(gen), U(gen) };
            buf[k].r  = T{ U(gen), U(gen) };
            buf[k].th = T{ U(gen), U(gen) };
        }
        h[k] = { to_hc( buf[k].z ), to_hc( buf[k].r ), to_hc( buf[k].th ) };
    }
    gpu::device::memcpy_todevice( v.d_buffer, buf.data(), n );
    return h;
}

/**
 * @brief Host (double precision) field interpolation, following
 *        interpolate_fld()
 *
 * @param F         Field tile values (host copy, all tiles)
 * @param base      Offset of cell (0,0) of the particle tile
 * @param ystride   Tile y stride
 * @param efld      true for E staggering, false for B staggering
 */
hcyl3 host_interp( std::vector<hcyl3> const & F, size_t const base, int const ystride,
    bool const efld, int2 const ix, float2 const x ) {
    int const i = ix.x, j = ix.y;
    double const z = x.x, r = x.y;
    double const s0z = 0.5 - z, s1z = 0.5 + z;
    double const s0r = 0.5 - r, s1r = 0.5 + r;
    int const hz = z < 0, hr = r < 0;
    int const ih = i - hz, jh = j - hr;
    double const s0zh = ( 1 - hz ) - z, s1zh = hz + z;
    double const s0rh = ( 1 - hr ) - r, s1rh = hr + r;
    auto f = [&]( int ii, int jj ) -> hcyl3 const & { return F[ base + jj * ystride + ii ]; };

    hcyl3 v;
    if ( efld ) {
        v.z  = ( f(ih,j ).z * s0zh + f(ih+1,j ).z * s1zh ) * s0r + ( f(ih,j+1 ).z * s0zh + f(ih+1,j+1 ).z * s1zh ) * s1r;
        v.r  = ( f(i ,jh).r * s0z  + f(i+1 ,jh).r * s1z  ) * s0rh + ( f(i ,jh+1).r * s0z  + f(i+1 ,jh+1).r * s1z  ) * s1rh;
        v.th = ( f(i ,j ).th * s0z + f(i+1 ,j ).th * s1z ) * s0r + ( f(i ,j+1 ).th * s0z + f(i+1 ,j+1 ).th * s1z ) * s1r;
    } else {
        v.z  = ( f(i ,jh).z * s0z  + f(i+1 ,jh).z * s1z  ) * s0rh + ( f(i ,jh+1).z * s0z  + f(i+1 ,jh+1).z * s1z  ) * s1rh;
        v.r  = ( f(ih,j ).r * s0zh + f(ih+1,j ).r * s1zh ) * s0r + ( f(ih,j+1 ).r * s0zh + f(ih+1,j+1 ).r * s1zh ) * s1r;
        v.th = ( f(ih,jh).th * s0zh + f(ih+1,jh).th * s1zh ) * s0rh + ( f(ih,jh+1).th * s0zh + f(ih+1,jh+1).th * s1zh ) * s1rh;
    }
    return v;
}

/**
 * @brief Host (double precision) momentum advance, following dudt_boris()
 *        and dudt_boris_euler()
 *
 * @param ekin  [out] Time centered kinetic energy
 */
void host_dudt( q3d::species::pusher const type, double const alpha,
    double e[3], double b[3], double u[3], double & ekin ) {
    for( int k = 0; k < 3; k++ ) e[k] *= alpha;
    double ut[3] = { u[0] + e[0], u[1] + e[1], u[2] + e[2] };
    double const utsq = ut[0]*ut[0] + ut[1]*ut[1] + ut[2]*ut[2];
    double const gamma = std::sqrt( 1 + utsq );
    ekin = utsq / ( gamma + 1 );

    if ( type == q3d::species::pusher::boris ) {
        for( int k = 0; k < 3; k++ ) b[k] *= alpha / gamma;
        double up[3] = {
            ut[0] + b[2] * ut[1] - b[1] * ut[2],
            ut[1] + b[0] * ut[2] - b[2] * ut[0],
            ut[2] + b[1] * ut[0] - b[0] * ut[1]
        };
        double const ot = 2 / ( 1 + b[0]*b[0] + b[1]*b[1] + b[2]*b[2] );
        for( int k = 0; k < 3; k++ ) b[k] *= ot;
        u[0] = ut[0] + b[2] * up[1] - b[1] * up[2] + e[0];
        u[1] = ut[1] + b[0] * up[2] - b[2] * up[0] + e[1];
        u[2] = ut[2] + b[1] * up[0] - b[0] * up[1] + e[2];
    } else {
        for( int k = 0; k < 3; k++ ) b[k] *= 2 * alpha / gamma;
        double const bn = std::sqrt( b[0]*b[0] + b[1]*b[1] + b[2]*b[2] );
        double const s = -( ( bn > 0 ) ? std::sin( bn / 2 ) / bn : 0.5 );
        double const ra = std::cos( bn / 2 ), rb = b[0] * s, rc = b[1] * s, rd = b[2] * s;
        double const r11 = ra*ra + rb*rb - rc*rc - rd*rd, r12 = 2*(rb*rc + ra*rd), r13 = 2*(rb*rd - ra*rc);
        double const r21 = 2*(rb*rc - ra*rd), r22 = ra*ra + rc*rc - rb*rb - rd*rd, r23 = 2*(rc*rd + ra*rb);
        double const r31 = 2*(rb*rd + ra*rc), r32 = 2*(rc*rd - ra*rb), r33 = ra*ra + rd*rd - rb*rb - rc*rc;
        u[0] = r11 * ut[0] + r21 * ut[1] + r31 * ut[2] + e[0];
        u[1] = r12 * ut[0] + r22 * ut[1] + r32 * ut[2] + e[1];
        u[2] = r13 * ut[0] + r23 * ut[1] + r33 * ut[2] + e[2];
    }
}

/**
 * @brief Host (double precision) push of a single particle
 *
 * @param p         Particle
 * @param Eh, Bh    E and B tile values of each mode (host copies, see
 *                  fill_random())
 * @param v         Field grid view (tile layout)
 * @param type      Pusher type
 * @param alpha     Normalization parameter (0.5 dt / m_q, float precision)
 * @param u         [out] New momentum
 * @param ekin      [out] Time centered kinetic energy
 */
void host_push( host_part const & p, std::vector< std::vector<hcyl3> > const & Eh,
    std::vector< std::vector<hcyl3> > const & Bh, grid::tiled_cyl3_view<float> const & v,
    q3d::species::pusher const type, double const alpha, double u[3], double & ekin )
{
    int const nmodes = Eh.size();
    size_t const base = p.tile * v.tile_vol + v.inner_offset;
    int const ystride = v.tile_ystride();
    double const c = p.th.x, s = p.th.y;

    hcyl3 e{}, b{};
    for( int m = 0; m < nmodes; m++ ) {
        // exp( i m θ )
        hcomplex const em = std::conj( host_expmimt( m, c, s ) );
        hcyl3 const fe = host_interp( Eh[m], base, ystride, true , p.lix, p.x );
        hcyl3 const fb = host_interp( Bh[m], base, ystride, false, p.lix, p.x );
        e.z += ( fe.z * em ).real(); e.r += ( fe.r * em ).real(); e.th += ( fe.th * em ).real();
        b.z += ( fb.z * em ).real(); b.r += ( fb.r * em ).real(); b.th += ( fb.th * em ).real();
    }
    double ec[3] = { e.r.real() * c - e.th.real() * s, e.r.real() * s + e.th.real() * c, e.z.real() };
    double bc[3] = { b.r.real() * c - b.th.real() * s, b.r.real() * s + b.th.real() * c, b.z.real() };
    u[0] = p.u.x; u[1] = p.u.y; u[2] = p.u.z;
    host_dudt( type, alpha, ec, bc, u, ekin );
}

/**
 * @brief Fills E and B (all modes) with random values, returns host copies
 *
 * @note B is large enough for a significant rotation (2 α |B| / γ up to ~1)
 */
void random_fields( test_setup & ts, int const nmodes,
    std::vector< std::vector<hcyl3> > & Eh, std::vector< std::vector<hcyl3> > & Bh )
{
    Eh.resize( nmodes ); Bh.resize( nmodes );
    for( int m = 0; m < nmodes; m++ ) {
        if ( m == 0 ) {
            Eh[m] = fill_random( ts.sim.emf.E -> mode0(), ts.gen, 5.0f );
            Bh[m] = fill_random( ts.sim.emf.B -> mode0(), ts.gen, 10.0f );
        } else {
            Eh[m] = fill_random( ts.sim.emf.E -> mode(m), ts.gen, 5.0f );
            Bh[m] = fill_random( ts.sim.emf.B -> mode(m), ts.gen, 10.0f );
        }
    }
}

/**
 * @brief Tests the particle push (species::push()), field interpolation and
 *        the reconstruction of the field from the cylindrical modes
 *
 * @details Random particle positions and velocities, random E and B values in
 *          all the tile values (including guard cells) of every mode, 1, 2 and
 *          3 modes (push_0, push_1 and push_n), Boris and Euler pushers. The
 *          new momenta and the time centered kinetic energy
 *          (species::get_energy()) are compared with a host (double
 *          precision) push using
 *
 *              F(θ) = F_0 + Σ_{m>0} Re( F_m exp( i m θ ) )
 */
int test_push() {
    test_header( __func__ );

    uint2 const tile_dims = make_uint2( 16, 16 );
    uint2 const ntiles    = make_uint2( 4, 2 );
    uint2 const gdims     = make_uint2( ntiles.x * tile_dims.x, ntiles.y * tile_dims.y );
    float2 const dx       = make_float2( 0.25f, 0.2f );
    float2 const box      = make_float2( dx.x * gdims.x, dx.y * gdims.y );
    float const dt        = 0.95f * q3d::simulation::courant( 3, dx );

    int nconfig = 0;
    for( int nmodes = 1; nmodes <= 3; nmodes++ ) {
        for( auto type : { q3d::species::pusher::boris, q3d::species::pusher::euler } ) {
            nconfig += for_all_partitions( ntiles, [&]( uint2 const partition ) {

                test_setup ts( nmodes, ntiles, tile_dims, box, dt, partition, make_uint3( 2, 2, 2 * nmodes - 1 ), 2.0f );
                auto & part = ts.elec.get_particles();

                // Random fields
                std::vector< std::vector<hcyl3> > Eh, Bh;
                random_fields( ts, nmodes, Eh, Bh );
                auto v = ts.sim.emf.E -> mode0().view();

                std::vector<int> np, off;
                auto p0 = host_particles( part, np, off );

                ts.elec.push_type = type;
                ts.elec.push( * ts.sim.emf.E, * ts.sim.emf.B );

                auto p1 = host_particles( part, np, off );
                CHECK( p0.size() == p1.size(), "number of particles changed in push" );
                if ( p0.size() != p1.size() ) return;

                double const alpha = (float) ( 0.5 * dt / ts.elec.m_q );
                double max_du = 0, ene = 0;
                bool same_pos = true;
                for( size_t k = 0; k < p0.size(); k++ ) {
                    auto const & p = p0[k];
                    double u[3], ekin;
                    host_push( p, Eh, Bh, v, type, alpha, u, ekin );
                    ene += p.q * ekin;

                    auto const & d = p1[k];
                    double const du = std::sqrt( (d.u.x - u[0]) * (d.u.x - u[0]) + (d.u.y - u[1]) * (d.u.y - u[1]) +
                                                 (d.u.z - u[2]) * (d.u.z - u[2]) ) /
                                      ( 1 + std::sqrt( u[0]*u[0] + u[1]*u[1] + u[2]*u[2] ) );
                    max_du = std::max( max_du, du );
                    same_pos = same_pos && d.cell[0] == p.cell[0] && d.cell[1] == p.cell[1] &&
                        d.x.x == p.x.x && d.x.y == p.x.y && d.th.x == p.th.x && d.th.y == p.th.y;
                }
                ene *= ts.elec.m_q * dx.x * dx.y * 2 * M_PI;
                double const gpu_ene = ts.elec.get_energy();
                double const dene = std::abs( gpu_ene - ene ) / ene;

                double r[2] = { max_du, dene };
                MPI_Allreduce( MPI_IN_PLACE, r, 2, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD );
                if ( mpi::root() )
                    printf( "  nmodes %d, %s, partition %u,%u: max. rel. Δu %.1e, energy %.1e\n", nmodes,
                        ( type == q3d::species::pusher::boris ) ? "boris" : "euler", partition.x, partition.y, r[0], r[1] );

                CHECK( same_pos, "push changed the particle positions" );
                CHECK( max_du < 2e-6, "nmodes %d: momentum differs from host push by %g", nmodes, max_du );
                CHECK( dene < 1e-6, "nmodes %d: energy differs from host value by %g", nmodes, dene );
            });
        }
    }

    return test_result( __func__, nconfig );
}

/**
 * @brief Tests the fused push / move / deposit (species::push_move())
 *
 * @details Random particle positions and velocities, random E and B values in
 *          all modes. The new momenta and energy are compared with a host
 *          push (see test_push()), and the current and new positions with a
 *          host move using the new momenta (see check_move()). Covers 1 and
 *          2 modes (fused kernel), both pushers and accumulators, all block
 *          sizes, small fixed64 sets, the cell index shift (moving window),
 *          and the fallback to push() + move() (general kernels,
 *          fused_push = false and 3 modes). Also checks use_fused(): 2
 *          modes with 32 x 32 tiles do not fit in shared memory with fixed64
 *          (177 kB) but do with fp32 (133 kB).
 */
int test_push_move() {
    test_header( __func__ );

    uint2 const tile_dims = make_uint2( 16, 16 );
    uint2 const ntiles    = make_uint2( 4, 2 );
    uint2 const gdims     = make_uint2( ntiles.x * tile_dims.x, ntiles.y * tile_dims.y );
    float2 const dx       = make_float2( 0.25f, 0.2f );
    float2 const box      = make_float2( dx.x * gdims.x, dx.y * gdims.y );
    float const dt        = 0.95f * q3d::simulation::courant( 3, dx );

    using pusher  = q3d::species::pusher;
    using deposit = q3d::species::deposit;

    struct pm_config {
        int nmodes; deposit dep; int max_np; pusher type; int block; bool fused; int shift;
    };
    pm_config const configs[] = {
        { 1, deposit::fixed64, 0 , pusher::boris, 0  , true , 0  },
        { 1, deposit::fp32   , 0 , pusher::euler, 128, true , -1 },
        { 2, deposit::fixed64, 0 , pusher::euler, 0  , true , 0  },
        { 2, deposit::fixed64, 37, pusher::boris, 512, true , 0  },
        { 2, deposit::fp32   , 0 , pusher::boris, 384, true , 0  },
        { 2, deposit::fixed64, 0 , pusher::boris, 256, true , -1 },
        { 2, deposit::fixed64, 0 , pusher::boris, 256, false, -1 },
        { 3, deposit::fixed64, 0 , pusher::euler, 0  , true , 0  },
    };

    int nconfig = 0;
    for( auto const & c : configs ) {
        nconfig += for_all_partitions( ntiles, [&]( uint2 const partition ) {

            test_setup ts( c.nmodes, ntiles, tile_dims, box, dt, partition, make_uint3( 2, 2, 2 * c.nmodes - 1 ), 2.0f );
            auto & part = ts.elec.get_particles();
            ts.elec.deposit_type = c.dep;
            if ( c.max_np > 0 ) ts.elec.deposit_max_np = c.max_np;
            ts.elec.push_type  = c.type;
            ts.elec.push_block = c.block;
            ts.elec.fused_push = c.fused;

            bool const fused = ts.elec.use_fused( * ts.sim.emf.E, * ts.sim.emf.B, * ts.sim.current.J );
            CHECK( fused == ( c.fused && c.nmodes <= 2 ), "use_fused() returned %d", fused );

            char label[128];
            snprintf( label, sizeof(label), "nmodes %d, %s%s, %s, block %d%s%s, partition %u,%u", c.nmodes,
                ( c.dep == deposit::fixed64 ) ? "fixed64" : "fp32", ( c.max_np > 0 ) ? " (37 part./set)" : "",
                ( c.type == pusher::boris ) ? "boris" : "euler", c.block, fused ? "" : " (push + move)",
                c.shift ? ", shift -1" : "", partition.x, partition.y );
            int2 const shift = make_int2( c.shift, 0 );

            // Random fields
            std::vector< std::vector<hcyl3> > Eh, Bh;
            random_fields( ts, c.nmodes, Eh, Bh );
            auto v = ts.sim.emf.E -> mode0().view();

            std::vector<int> np, off;
            auto p0 = host_particles( part, np, off );

            uint64_t const nmove0 = ts.elec.get_nmove();
            ts.sim.current.zero();
            ts.elec.push_move( * ts.sim.emf.E, * ts.sim.emf.B, * ts.sim.current.J, shift );
            uint64_t const nmove = ts.elec.get_nmove() - nmove0;

            auto p1 = host_particles( part, np, off );
            CHECK( p0.size() == p1.size(), "%s: number of particles changed", label );
            if ( p0.size() != p1.size() ) return;
            CHECK( nmove == p0.size(), "%s: particle pushes %lu, expected %lu", label,
                (unsigned long) nmove, (unsigned long) p0.size() );

            // Host push
            double const alpha = (float) ( 0.5 * dt / ts.elec.m_q );
            double max_du = 0, ene = 0;
            auto p0u = p0;
            for( size_t k = 0; k < p0.size(); k++ ) {
                double u[3], ekin;
                host_push( p0[k], Eh, Bh, v, c.type, alpha, u, ekin );
                ene += p0[k].q * ekin;
                p0u[k].u = make_float3( u[0], u[1], u[2] );

                auto const & d = p1[k];
                double const du = std::sqrt( (d.u.x - u[0]) * (d.u.x - u[0]) + (d.u.y - u[1]) * (d.u.y - u[1]) +
                                             (d.u.z - u[2]) * (d.u.z - u[2]) ) /
                                  ( 1 + std::sqrt( u[0]*u[0] + u[1]*u[1] + u[2]*u[2] ) );
                max_du = std::max( max_du, du );
            }
            ene *= ts.elec.m_q * dx.x * dx.y * 2 * M_PI;
            double const dene = std::abs( ts.elec.get_energy() - ene ) / ene;

            double r[2] = { max_du, dene };
            MPI_Allreduce( MPI_IN_PLACE, r, 2, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD );
            if ( mpi::root() ) printf( "  %s: max. rel. Δu %.1e, energy %.1e\n", label, r[0], r[1] );
            CHECK( max_du < 2e-6, "%s: momentum differs from host push by %g", label, max_du );
            CHECK( dene < 1e-6, "%s: energy differs from host value by %g", label, dene );

            // Current and new positions (host move with the host momenta)
            long ncross[3];
            check_move( * ts.sim.current.J, c.nmodes, p0u, p1, dt, dx, gdims, label, ncross, shift );
        });
    }

    // Shared memory limit (32 x 32 tiles, 2 modes)
    uint2 const td = make_uint2( 32, 32 );
    uint2 const nt = make_uint2( 4, 2 );
    nconfig += for_all_partitions( nt, [&]( uint2 const partition ) {
        float2 const bx = make_float2( dx.x * nt.x * td.x, dx.y * nt.y * td.y );
        q3d::simulation sim( 2, nt, td, bx, dt, partition, axis_type::periodic );
        q3d::species sp( "electrons", -1.0f, make_uint3( 1, 2, 3 ) );
        sim.add_species( sp );
        sim.init();
        sp.deposit_type = deposit::fixed64;
        bool const f64 = sp.use_fused( * sim.emf.E, * sim.emf.B, * sim.current.J );
        sp.deposit_type = deposit::fp32;
        bool const f32 = sp.use_fused( * sim.emf.E, * sim.emf.B, * sim.current.J );
        CHECK( ! f64 && f32, "32 x 32 tiles, 2 modes: use_fused() fixed64 %d (expected 0), fp32 %d (expected 1)", f64, f32 );
    });

    return test_result( __func__, nconfig );
}

/**
 * @brief Tests the particle cell shift of the moving window
 *        (species::advance() with a moving window)
 *
 * @details Uniform plasma at rest (ppc.z = 2, positions inside the cell
 *          ±0.25) and no fields, so the particles do not move. After the
 *          window moves (a few cells), the number of particles must not
 *          change (the particles leaving at the lower z edge are replaced by
 *          the ones injected at the upper edge), the positions inside the
 *          cell must still be ±0.25, and every z column must have the same
 *          number of particles. Fused kernel (1 and 2 modes) and separate
 *          push + move.
 */
int test_moving_window() {
    test_header( __func__ );

    uint2 const tile_dims = make_uint2( 16, 16 );
    uint2 const ntiles    = make_uint2( 4, 2 );
    uint2 const gdims     = make_uint2( ntiles.x * tile_dims.x, ntiles.y * tile_dims.y );
    float2 const dx       = make_float2( 0.25f, 0.2f );
    float2 const box      = make_float2( dx.x * gdims.x, dx.y * gdims.y );

    struct mw_config { int nmodes; bool fused; };
    mw_config const configs[] = { { 1, true }, { 2, true }, { 2, false } };

    int nconfig = 0;
    for( auto const & c : configs ) {
        nconfig += for_all_partitions( ntiles, [&]( uint2 const partition ) {
            float const dt = 0.95f * q3d::simulation::courant( c.nmodes, dx );
            q3d::simulation sim( c.nmodes, ntiles, tile_dims, box, dt, partition, axis_type::moving_window );
            q3d::species sp( "electrons", -1.0f, make_uint3( 2, 2, 2 * c.nmodes - 1 ) );
            auto sbc = sp.get_bc(); sbc.y.upper = q3d::species::bc::reflecting; sp.set_bc( sbc );
            auto ebc = sim.emf.get_bc(); ebc.y.upper = q3d::emf::bc::pec; sim.emf.set_bc( ebc );
            auto cbc = sim.current.get_bc(); cbc.y.upper = q3d::current::bc::pec; sim.current.set_bc( cbc );
            sp.fused_push = c.fused;
            sim.add_species( sp );
            sim.init();

            uint64_t const np0 = sp.global_np( true );

            // Window moves 3 cells
            int const niter = std::ceil( 3.5 * dx.x / dt );
            for( int i = 0; i < niter; i++ ) sim.advance();

            uint64_t const np1 = sp.global_np( true );

            std::vector<int> np, off;
            auto hp = host_particles( sp.get_particles(), np, off );
            std::vector<long> col( gdims.x, 0 );
            double dpos = 0;
            for( auto const & p : hp ) {
                if ( p.cell[0] >= 0 && p.cell[0] < (int) gdims.x ) col[ p.cell[0] ]++;
                dpos = std::max( dpos, std::abs( std::abs( (double) p.x.x ) - 0.25 ) );
            }
            MPI_Allreduce( MPI_IN_PLACE, col.data(), gdims.x, MPI_LONG, MPI_SUM, MPI_COMM_WORLD );
            MPI_Allreduce( MPI_IN_PLACE, &dpos, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD );
            long const cmin = * std::min_element( col.begin(), col.end() );
            long const cmax = * std::max_element( col.begin(), col.end() );

            if ( mpi::root() && partition.x == 1 && partition.y == 1 )
                printf( "  nmodes %d, %s: %d iterations (t = %g), particles %lu -> %lu, per column %ld - %ld\n",
                    c.nmodes, c.fused ? "fused" : "push + move", niter, sim.get_t(),
                    (unsigned long) np0, (unsigned long) np1, cmin, cmax );

            CHECK( np1 == np0, "nmodes %d, fused %d: number of particles changed (%lu -> %lu)", c.nmodes, c.fused,
                (unsigned long) np0, (unsigned long) np1 );
            CHECK( cmin == cmax, "nmodes %d, fused %d: particles per column %ld - %ld", c.nmodes, c.fused, cmin, cmax );
            CHECK( dpos < 1e-6, "nmodes %d, fused %d: particle z positions changed (%g)", c.nmodes, c.fused, dpos );
        });
    }

    // Only particles at rest or cold beams moving forward can be used with a
    // moving window
    {
        float3 const u0 = make_float3( 0, 0, 0 ), u1 = make_float3( 0.1, 0.1, 0.1 );
        using namespace q3d::udist;
        CHECK( none().moving_window() && cold( u0 ).moving_window(), "particles at rest must be allowed with a moving window" );
        CHECK( none().clone() -> moving_window() && cold( u1 ).clone() -> moving_window(), "wrong moving_window() in clones" );
        CHECK( cold( make_float3( 0, 0, 1e6 ) ).moving_window(), "forward beams must be allowed with a moving window" );
        CHECK( ! cold( make_float3( 0, 0, -0.1 ) ).moving_window(), "backward drifts must not be allowed with a moving window" );
        for( auto const u : { make_float3( 0.1, 0, 0 ), make_float3( 0, 0.1, 0 ) } )
            CHECK( ! cold( u ).moving_window(), "transverse drifts must not be allowed with a moving window" );
        CHECK( ! thermal( u1 ).moving_window() && ! thermal( u1, u1 ).moving_window() && ! thermal_corr( u1, u1 ).moving_window(),
            "thermal distributions must not be allowed with a moving window" );
    }

    return test_result( __func__, nconfig );
}

/**
 * @brief Randomly permutes the particles inside each local tile
 *
 * @note Used to test that a result does not depend on the particle order
 *       inside the tiles (which is not deterministic on the GPU)
 */
void permute_tiles( cyl_part::particles & part, std::mt19937 & gen ) {
    auto v = part.view();
    uint2 const nt = part.get_local_ntiles();
    int const nlt  = nt.x * nt.y;
    std::vector<int> np( nlt ), off( nlt );
    gpu::device::memcpy_tohost( np.data(), v.tile_np, nlt );
    gpu::device::memcpy_tohost( off.data(), v.tile_offset, nlt );
    size_t size = 0;
    for( int t = 0; t < nlt; t++ ) size = std::max<size_t>( size, off[t] + np[t] );
    if ( size == 0 ) return;

    std::vector<int> perm( size );
    for( size_t i = 0; i < size; i++ ) perm[i] = i;
    for( int t = 0; t < nlt; t++ ) std::shuffle( perm.begin() + off[t], perm.begin() + off[t] + np[t], gen );

    auto apply = [&]( auto * d ) {
        using T = std::remove_pointer_t< decltype( d ) >;
        std::vector<T> a( size ), b( size );
        gpu::device::memcpy_tohost( a.data(), d, size );
        for( size_t i = 0; i < size; i++ ) b[i] = a[ perm[i] ];
        gpu::device::memcpy_todevice( d, b.data(), size );
    };
    apply( v.ix ); apply( v.x ); apply( v.u ); apply( v.th ); apply( v.q );
}

/**
 * @brief Tests the tracking of the particles leaving their tiles in the
 *        move kernels (species::tile_exit_mode, see species::track_exit())
 *
 * @details Two identical simulations (same random positions, velocities and
 *          fields), one tracking the particles leaving their tiles in the
 *          move kernels (inside the particle loop or after it, see
 *          species::exit_track) and skipping bnd_check() in the sort, the
 *          other one
 *          using bnd_check(). Open upper r boundary (particles leaving are
 *          removed), periodic z or moving window (cell shift and injection).
 *          The particles of the reference are randomly permuted inside each
 *          tile, as the particle order is not deterministic on the GPU.
 *          After a few iterations (species::advance( emf, current ), the
 *          fields are not advanced) the particles
 *          of each tile must be the same (in any order) and inside their
 *          tile. 1 mode (fused kernel), 2 modes (fused, and push + move
 *          with the general kernels) and 3 modes (deposit_m +
 *          move_deposit_0), fixed64
 *          and fp32. Also checks that track_exit() is false with a
 *          reflecting boundary.
 */
int test_tile_exit() {
    test_header( __func__ );

    uint2 const tile_dims = make_uint2( 16, 16 );
    uint2 const ntiles    = make_uint2( 4, 2 );
    uint2 const gdims     = make_uint2( ntiles.x * tile_dims.x, ntiles.y * tile_dims.y );
    float2 const dx       = make_float2( 0.25f, 0.2f );
    float2 const box      = make_float2( dx.x * gdims.x, dx.y * gdims.y );
    float const dt        = 0.95f * q3d::simulation::courant( 3, dx );

    using deposit = q3d::species::deposit;
    using exit_track = q3d::species::exit_track;
    struct te_config { int nmodes; bool fused; deposit dep; bool mw; exit_track mode; };
    te_config const configs[] = {
        { 1, true , deposit::fixed64, false, exit_track::after },
        { 1, true , deposit::fp32   , true , exit_track::loop  },
        { 2, true , deposit::fixed64, false, exit_track::loop  },
        { 2, true , deposit::fixed64, true , exit_track::after },
        { 2, false, deposit::fp32   , false, exit_track::after },
        { 2, false, deposit::fixed64, true , exit_track::loop  },
        { 3, true , deposit::fixed64, false, exit_track::loop  },
        { 3, true , deposit::fixed64, true , exit_track::after },
    };

    /// @brief Particle data, for comparison
    using pdata = std::tuple< int, int, float, float, float, float, float, float, float, float >;

    // Particles of each local tile (sorted), number of particles outside
    // their tile
    auto tile_particles = [&]( q3d::species & sp, int & nbad ) {
        auto & part = sp.get_particles();
        std::vector<int> np, off;
        auto hp = host_particles( part, np, off );
        std::vector< std::vector< pdata > > r( np.size() );
        for( auto const & p : hp ) {
            r[ p.tile ].push_back( pdata{ p.cell[0], p.cell[1], p.x.x, p.x.y, p.u.x, p.u.y, p.u.z,
                p.th.x, p.th.y, p.q } );
            if ( p.lix.x < 0 || p.lix.x >= (int) tile_dims.x || p.lix.y < 0 || p.lix.y >= (int) tile_dims.y ) nbad++;
        }
        for( auto & t : r ) std::sort( t.begin(), t.end() );
        return r;
    };

    // Compares the particles of each tile: same number of particles and same
    // cells, same values to roundoff (the tracked and untracked kernels are
    // different template instances, which the compiler may optimize
    // differently)
    auto same = []( std::vector< std::vector< pdata > > const & a, std::vector< std::vector< pdata > > const & b ) {
        if ( a.size() != b.size() ) return false;
        auto close = []( float const x, float const y ) { return std::abs( x - y ) <= 1e-5f * ( 1 + std::abs( x ) ); };
        for( size_t t = 0; t < a.size(); t++ ) {
            if ( a[t].size() != b[t].size() ) return false;
            for( size_t i = 0; i < a[t].size(); i++ ) {
                auto const & p = a[t][i]; auto const & q = b[t][i];
                if ( std::get<0>(p) != std::get<0>(q) || std::get<1>(p) != std::get<1>(q) ) return false;
                if ( ! ( close( std::get<2>(p), std::get<2>(q) ) && close( std::get<3>(p), std::get<3>(q) ) &&
                         close( std::get<4>(p), std::get<4>(q) ) && close( std::get<5>(p), std::get<5>(q) ) &&
                         close( std::get<6>(p), std::get<6>(q) ) && close( std::get<7>(p), std::get<7>(q) ) &&
                         close( std::get<8>(p), std::get<8>(q) ) && close( std::get<9>(p), std::get<9>(q) ) ) ) return false;
            }
        }
        return true;
    };

    int nconfig = 0;
    for( auto const & c : configs ) {
        nconfig += for_all_partitions( ntiles, [&]( uint2 const partition ) {
            uint3 const ppc = make_uint3( 2, 2, 2 * c.nmodes - 1 );
            test_setup ta( c.nmodes, ntiles, tile_dims, box, dt, partition, ppc, 2.0f, false, c.mw );
            test_setup tb( c.nmodes, ntiles, tile_dims, box, dt, partition, ppc, 2.0f, false, c.mw );

            std::vector< std::vector<hcyl3> > Eh, Bh;
            random_fields( ta, c.nmodes, Eh, Bh );
            random_fields( tb, c.nmodes, Eh, Bh );

            for( auto * ts : { &ta, &tb } ) {
                ts -> elec.fused_push   = c.fused;
                ts -> elec.deposit_type = c.dep;
            }
            ta.elec.tile_exit_mode = c.mode;
            tb.elec.tile_exit_mode = exit_track::off;
            permute_tiles( tb.elec.get_particles(), tb.gen );

            CHECK( ta.elec.track_exit() && ! tb.elec.track_exit(), "track_exit() %d / %d, expected 1 / 0",
                ta.elec.track_exit(), tb.elec.track_exit() );

            uint64_t const np0 = ta.elec.global_np( true );
            {
                int nbad0 = 0;
                CHECK( tile_particles( ta.elec, nbad0 ) == tile_particles( tb.elec, nbad0 ),
                    "initial particles differ (nmodes %d), the test setup is not deterministic", c.nmodes );
            }
            for( int i = 0; i < 4; i++ ) {
                for( auto * ts : { &ta, &tb } ) {
                    ts -> elec.advance( ts -> sim.emf, ts -> sim.current );
                }
            }

            int nbad = 0;
            auto const ra = tile_particles( ta.elec, nbad );
            auto const rb = tile_particles( tb.elec, nbad );
            uint64_t const np[2] = { ta.elec.global_np( true ), tb.elec.global_np( true ) };

            char label[96];
            snprintf( label, sizeof(label), "nmodes %d, %s, %s, %s, %s, partition %u,%u", c.nmodes,
                c.fused ? "fused" : "push + move", ( c.dep == deposit::fixed64 ) ? "fixed64" : "fp32",
                c.mw ? "moving window" : "periodic z", ( c.mode == exit_track::loop ) ? "loop" : "after",
                partition.x, partition.y );
            if ( mpi::root() )
                printf( "  %s: %lu -> %lu particles (reference %lu)\n", label, (unsigned long) np0,
                    (unsigned long) np[0], (unsigned long) np[1] );

            CHECK( same( ra, rb ), "%s: particles differ from reference (bnd_check())", label );
            CHECK( nbad == 0, "%s: %d particles outside their tile", label, nbad );
            CHECK( np[0] == np[1], "%s: %lu particles, reference %lu", label,
                (unsigned long) np[0], (unsigned long) np[1] );
            CHECK( np[0] != np0, "%s: no particles left the domain", label );
        });
    }

    // Reflecting boundaries cannot be tracked
    nconfig += for_all_partitions( ntiles, [&]( uint2 const partition ) {
        test_setup ts( 1, ntiles, tile_dims, box, dt, partition, make_uint3( 1, 2, 1 ), 0.0f, true, false );
        CHECK( ! ts.elec.track_exit(), "track_exit() true with a reflecting boundary" );
    });

    return test_result( __func__, nconfig );
}

/**
 * @brief Sets the boundary conditions of one edge of a simulation
 *
 * @param sim   Simulation
 * @param sp    Species
 * @param loc   Edge: "z lower", "z upper" or "r upper"
 * @param e     EM field boundary
 * @param j     Current boundary
 * @param s     Species boundary
 */
void set_edge( q3d::simulation & sim, q3d::species & sp, std::string const & loc,
    q3d::emf::bc::type const e, q3d::current::bc::type const j, q3d::species::bc::type const s )
{
    auto edge_of = [ & loc ]( auto & bc ) -> auto & {
        return ( loc == "z lower" ) ? bc.x.lower : ( loc == "z upper" ) ? bc.x.upper : bc.y.upper;
    };
    auto ebc = sim.emf.get_bc();     edge_of( ebc ) = e; sim.emf.set_bc( ebc );
    auto jbc = sim.current.get_bc(); edge_of( jbc ) = j; sim.current.set_bc( jbc );
    auto sbc = sp.get_bc();          edge_of( sbc ) = s; sp.set_bc( sbc );
}

/**
 * @brief Wall configurations (z lower, z upper, r upper) for the current
 *        boundary tests, periodic z when z_lo is periodic
 */
struct wall_config {
    q3d::current::bc::type z_lo, z_up, r_up;

    bool periodic() const { return z_lo == q3d::current::bc::periodic; }
    std::string name() const {
        using cbc = q3d::current::bc;
        return "z " + cbc::name( z_lo ) + " / " + cbc::name( z_up ) + ", r " + cbc::name( r_up );
    }
};

std::vector< wall_config > const wall_configs = [] {
    using cbc = q3d::current::bc;
    return std::vector< wall_config >{
        { cbc::none         , cbc::none         , cbc::none          },
        { cbc::pec          , cbc::pec          , cbc::pec           },
        { cbc::pmc          , cbc::pmc          , cbc::pmc           },
        { cbc::pec_absorbing, cbc::pec_absorbing, cbc::pec_absorbing },
        { cbc::pec          , cbc::pec_absorbing, cbc::pmc           },
        { cbc::pec_absorbing, cbc::pmc          , cbc::none          },
        { cbc::periodic     , cbc::periodic     , cbc::pec_absorbing },
    };
}();

/**
 * @brief Host reference of the wall / axis boundary conditions and of the
 *        normalization of the current, mode m
 *
 * @details Node positions (cell units): Jz at ( i + 1/2, j - 1/2 ), Jr at
 *          ( i, j ), Jθ at ( i, j - 1/2 ). The walls sit at z = 0, z = N_z and
 *          r = N_r - 1/2, and the axis at r = 0.
 *          1. The raw current beyond a pec / pmc wall is mirrored into the
 *             domain (normal component reversed), and dropped beyond a
 *             pec_absorbing wall; the current at r < 0 is mirrored with the
 *             parity of the mode
 *          2. The tangential current on the wall is doubled for pmc, and 0
 *             for pec and pec_absorbing
 *          3. Normalization for ring particles
 *          4. The values beyond walls / axis are the images of the domain
 *
 * @param raw   Raw global deposit (including guard cells). The z size of the
 *              grid must be larger than N_z if z is not periodic, so that the
 *              nodes beyond the walls are not wrapped into the domain.
 * @return      Reference values
 */
hgrid host_current_bc( hgrid const & raw, wall_config const & w, int const m,
    uint2 const gdims, float2 const dx, double const dt ) {

    using cbc = q3d::current::bc;
    int const nz = gdims.x, nr = gdims.y;
    int const i0 = w.periodic() ? 0 : -1, i1 = w.periodic() ? nz - 1 : nz + 1;
    double const sz = ( m & 1 ) ? -1 : 1;       // Axis parity of Jz (-sz for Jr, Jθ)

    std::vector<hcomplex> hgrid::* const comp[3] = { &hgrid::z, &hgrid::r, &hgrid::th };

    // Finds the mirror of a node beyond a wall / axis, returns the wall type
    // (periodic if inside the domain)
    auto mirror_z = [&]( int const c, int & i ) {
        if ( w.periodic() ) return cbc::periodic;
        bool const normal = ( c == 0 );
        if ( i < 0 ) { i = normal ? -1 - i : -i; return w.z_lo; }
        if ( normal ? i >= nz : i > nz ) { i = normal ? 2 * nz - 1 - i : 2 * nz - i; return w.z_up; }
        return cbc::periodic;
    };
    auto mirror_r = [&]( int const c, int & j ) {
        bool const normal = ( c == 1 );
        if ( normal ? j < 0 : j < 1 ) { j = normal ? -j : 1 - j; return cbc::axial; }
        if ( normal ? j >= nr : j > nr ) { j = normal ? 2 * nr - 1 - j : 2 * nr - j; return w.r_up; }
        return cbc::periodic;
    };

    // Factor of a mirrored value, for the fold and for the images
    auto fold = [&]( int const c, cbc::type const t, bool const normal ) -> double {
        switch( t ) {
            case cbc::axial:         return ( c == 0 ) ? sz : -sz;
            case cbc::pec_absorbing: return 0;
            case cbc::pec:
            case cbc::pmc:           return normal ? -1 : 1;
            default:                 return 1;
        }
    };
    auto image = [&]( int const c, cbc::type const t, bool const normal ) -> double {
        switch( t ) {
            case cbc::axial:         return ( c == 0 ) ? sz : -sz;
            case cbc::pec:
            case cbc::pec_absorbing: return normal ? 1 : -1;
            case cbc::pmc:           return normal ? -1 : 1;
            default:                 return 1;
        }
    };
    // Tangential current on the wall
    auto on_wall = []( cbc::type const t ) -> double {
        switch( t ) {
            case cbc::pmc:           return 2;
            case cbc::pec:
            case cbc::pec_absorbing: return 0;
            default:                 return 1;
        }
    };

    hgrid A( raw.nx, raw.y0, raw.y0 + raw.ny - 1 ), R = A;
    for( int c = 0; c < 3; c++ ) {
        auto const & src = raw.*comp[c];
        auto & a = A.*comp[c];
        auto & r = R.*comp[c];

        // Fold (open boundaries: values beyond the boundary are not changed)
        for( int j = -1; j <= nr + 1; j++ ) for( int i = i0; i <= i1; i++ ) {
            int k = i, l = j;
            auto const tz = mirror_z( c, k ); if ( tz == cbc::none ) k = i;
            auto const tr = mirror_r( c, l ); if ( tr == cbc::none ) l = j;
            a[ A.idx( k, l ) ] += fold( c, tz, c == 0 ) * fold( c, tr, c == 1 ) * src[ raw.idx( i, j ) ];
        }

        // Wall nodes and normalization
        double const fm = ( m == 0 ) ? 1 : 2;
        for( int j = -1; j <= nr + 1; j++ ) for( int i = i0; i <= i1; i++ ) {
            hcomplex f = 1;
            if ( c != 0 && ! w.periodic() ) {
                if ( i == 0  ) f *= on_wall( w.z_lo );
                if ( i == nz ) f *= on_wall( w.z_up );
            }
            if ( c != 1 && j == nr ) f *= on_wall( w.r_up );

            double const rl = std::abs( j - 0.5 ) * dx.y;
            if ( c == 0 ) f *= fm * dx.x / dt / rl;
            if ( c == 1 ) f *= ( j == 0 ) ? 0.0 : fm * dx.y / dt / ( std::abs( j ) * dx.y );
            if ( c == 2 ) f *= ( m == 0 ) ? hcomplex( dx.y / dt / rl ) : hcomplex( 0, 2 / ( m * dt ) );
            a[ A.idx( i, j ) ] *= f;
        }

        // Images
        for( int j = -1; j <= nr + 1; j++ ) for( int i = i0; i <= i1; i++ ) {
            int k = i, l = j;
            auto const tz = mirror_z( c, k ); if ( tz == cbc::none ) k = i;
            auto const tr = mirror_r( c, l ); if ( tr == cbc::none ) l = j;
            r[ R.idx( i, j ) ] = image( c, tz, c == 0 ) * image( c, tr, c == 1 ) * a[ A.idx( k, l ) ];
        }
    }
    return R;
}

/**
 * @brief Tests the wall / axis boundary conditions of current::advance()
 *
 * @details A random raw deposit (all tile values, including guard cells) is
 *          advanced with current::advance() (no filter), and all tile values,
 *          including guard cells, are compared with a host reference, see
 *          host_current_bc(). 1, 2 and 3 modes, all wall types on the z lower,
 *          z upper and r upper boundaries (see wall_configs).
 */
int test_current_walls() {
    test_header( __func__ );

    uint2 const tile_dims = make_uint2( 8, 8 );
    uint2 const ntiles    = make_uint2( 4, 4 );
    uint2 const gdims     = make_uint2( ntiles.x * tile_dims.x, ntiles.y * tile_dims.y );
    float2 const dx       = make_float2( 0.25f, 0.2f );
    float2 const box      = make_float2( dx.x * gdims.x, dx.y * gdims.y );
    float const dt        = 0.95f * q3d::simulation::courant( 3, dx );

    // Maximum relative difference between the tile values of J and the reference
    auto compare = []( auto & g, hgrid const & ref ) {
        auto v = g.view();
        uint2 const nt = v.local_ntiles, ext = v.tile_ext_dims;
        size_t const n = v.tile_vol * nt.x * nt.y;
        using T = std::remove_cv_t< std::remove_reference_t< decltype( v.d_buffer[0] ) > >;
        std::vector<T> buf( n );
        gpu::device::memcpy_tohost( buf.data(), v.d_buffer, n );
        double d = 0;
        for( unsigned t = 0; t < nt.x * nt.y; t++ ) {
            int const gx0 = ( v.local_tile_start.x + t % nt.x ) * v.tile_dims.x - v.gc.x.lower;
            int const gy0 = ( v.local_tile_start.y + t / nt.x ) * v.tile_dims.y - v.gc.y.lower;
            for( unsigned j = 0; j < ext.y; j++ ) for( unsigned i = 0; i < ext.x; i++ ) {
                auto const & c = buf[ t * v.tile_vol + j * ext.x + i ];
                int const k = ref.idx( gx0 + i, gy0 + j );
                d = std::max( { d, std::abs( to_hc( c.z ) - ref.z[k] ), std::abs( to_hc( c.r ) - ref.r[k] ),
                    std::abs( to_hc( c.th ) - ref.th[k] ) } );
            }
        }
        MPI_Allreduce( MPI_IN_PLACE, &d, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD );
        return d / std::max( { max_abs( ref.z ), max_abs( ref.r ), max_abs( ref.th ) } );
    };

    int nconfig = 0;
    for( auto const & w : wall_configs ) {
        double max_err = 0;
        for( int nmodes = 1; nmodes <= 3; nmodes++ ) {
            nconfig += for_all_partitions( ntiles, [&]( uint2 const partition ) {
                q3d::simulation sim( nmodes, ntiles, tile_dims, box, dt, partition,
                    w.periodic() ? axis_type::periodic : axis_type::bounded );
                auto b = sim.current.get_bc();
                b.x.lower = w.z_lo; b.x.upper = w.z_up; b.y.upper = w.r_up;
                sim.current.set_bc( b );

                std::mt19937 gen( 5678 + mpi::rank() );
                auto & J = * sim.current.J;
                fill_random( J.mode0(), gen, 1.0f );
                for( int m = 1; m < nmodes; m++ ) fill_random( J.mode(m), gen, 1.0f );

                // Non periodic z: 1 / 2 more nodes below / above
                std::vector< hgrid > ref;
                for( int m = 0; m < nmodes; m++ ) {
                    hgrid raw( gdims.x + ( w.periodic() ? 0 : 3 ), -1, gdims.y + 1 );
                    if ( m == 0 ) add_tiles( J.mode0(), raw ); else add_tiles( J.mode(m), raw );
                    raw.allreduce();
                    ref.push_back( host_current_bc( raw, w, m, gdims, dx, dt ) );
                }

                sim.current.advance();

                for( int m = 0; m < nmodes; m++ ) {
                    double const err = ( m == 0 ) ? compare( J.mode0(), ref[0] ) : compare( J.mode(m), ref[m] );
                    max_err = std::max( max_err, err );
                    CHECK( err < 1e-6, "%s, nmodes %d, mode %d, partition %u,%u: difference from reference %g",
                        w.name().c_str(), nmodes, m, partition.x, partition.y, err );
                }
            });
        }
        if ( mpi::root() ) printf( "  %s: max. difference %.2g\n", w.name().c_str(), max_err );
    }

    return test_result( __func__, nconfig );
}

/**
 * @brief Tests that particles are removed on open / pec_absorbing walls, and
 *        that the current next to every wall type conserves charge
 *
 * @details Electrons with random positions and velocities are advanced (free
 *          streaming, species::advance( current )), followed by
 *          current::advance() (no filter), for a few iterations. On every
 *          iteration checks:
 *          - the number of particles, which must drop by the number of
 *            particles that cross an open / pec_absorbing wall
 *          - the discrete continuity equation (see continuity()) for the
 *            final current, with the normalization removed, and the charge
 *            of the particles before / after the advance, on all the nodes
 *            that are not on a wall or next to the axis. The particles that
 *            were absorbed must not leave any charge / current behind.
 */
int test_absorption() {
    test_header( __func__ );

    uint2 const tile_dims = make_uint2( 8, 8 );
    uint2 const ntiles    = make_uint2( 4, 2 );
    uint2 const gdims     = make_uint2( ntiles.x * tile_dims.x, ntiles.y * tile_dims.y );
    float2 const dx       = make_float2( 0.25f, 0.2f );
    float2 const box      = make_float2( dx.x * gdims.x, dx.y * gdims.y );
    float const dt        = 0.95f * q3d::simulation::courant( 3, dx );
    int const nz = gdims.x, nr = gdims.y;

    using cbc = q3d::current::bc;
    auto absorbs = []( cbc::type const t ) { return t == cbc::none || t == cbc::pec_absorbing; };
    auto emf_bc = []( cbc::type const t ) {
        return ( t == cbc::none ) ? q3d::emf::bc::none : ( t == cbc::pmc ) ? q3d::emf::bc::pmc :
            ( t == cbc::periodic ) ? q3d::emf::bc::periodic : q3d::emf::bc::pec;
    };
    auto sp_bc = [&]( cbc::type const t ) {
        return absorbs( t ) ? q3d::species::bc::open :
            ( t == cbc::periodic ) ? q3d::species::bc::periodic : q3d::species::bc::reflecting;
    };

    int nconfig = 0;
    for( auto const & w : wall_configs ) {
        double max_res = 0;
        long absorbed = 0;
        for( int nmodes = 1; nmodes <= 3; nmodes++ ) {
            nconfig += for_all_partitions( ntiles, [&]( uint2 const partition ) {
                q3d::simulation sim( nmodes, ntiles, tile_dims, box, dt, partition,
                    w.periodic() ? axis_type::periodic : axis_type::bounded );
                q3d::species elec( "electrons", -1.0f, make_uint3( 2, 2, 2 * nmodes - 1 ) );
                if ( ! w.periodic() ) {
                    set_edge( sim, elec, "z lower", emf_bc( w.z_lo ), w.z_lo, sp_bc( w.z_lo ) );
                    set_edge( sim, elec, "z upper", emf_bc( w.z_up ), w.z_up, sp_bc( w.z_up ) );
                }
                set_edge( sim, elec, "r upper", emf_bc( w.r_up ), w.r_up, sp_bc( w.r_up ) );
                sim.add_species( elec );
                sim.init();

                auto & part = elec.get_particles();
                std::vector<int> np, off;

                // Raw charge of all modes
                int const nzg = nz + ( w.periodic() ? 0 : 3 );
                auto charge = [&]( std::vector<host_part> const & hp ) {
                    std::vector<hgrid> rho;
                    for( int m = 0; m < nmodes; m++ ) {
                        rho.emplace_back( nzg, -1, nr + 1 );
                        host_charge( hp, m, rho.back(), true );
                        rho.back().allreduce();
                    }
                    return rho;
                };

                for( int iter = 0; iter < 4; iter++ ) {
                    set_u( part, [&]( host_part const & p ) {
                        auto U = [&]( int const k ) { return float( 2 * ( 2 * part_rand( p, 31 + iter, k ) - 1 ) ); };
                        return make_float3( U(0), U(1), U(2) );
                    });

                    auto const p0 = host_particles( part, np, off );
                    long count[3] = { (long) p0.size(), 0, 0 };
                    for( auto const & p : p0 ) {
                        hseg seg[3];
                        auto const & l = seg[ host_split( p, dt / dx.x, dt / dx.y, seg ) - 1 ];
                        if ( ( ! w.periodic() && ( ( l.i < 0 && absorbs( w.z_lo ) ) || ( l.i >= nz && absorbs( w.z_up ) ) ) ) ||
                             ( l.j >= nr && absorbs( w.r_up ) ) ) count[1]++;
                    }

                    sim.current.zero();
                    elec.advance( sim.current );
                    sim.current.advance();

                    auto const p1 = host_particles( part, np, off );
                    count[2] = p1.size();
                    MPI_Allreduce( MPI_IN_PLACE, count, 3, MPI_LONG, MPI_SUM, MPI_COMM_WORLD );
                    CHECK( count[2] == count[0] - count[1], "%s, nmodes %d, partition %u,%u: %ld particles, expected %ld - %ld",
                        w.name().c_str(), nmodes, partition.x, partition.y, count[2], count[0], count[1] );
                    absorbed += count[1];

                    auto const rho0 = charge( p0 ), rho1 = charge( p1 );
                    for( int m = 0; m < nmodes; m++ ) {
                        // Global current (interior values), normalization removed
                        hgrid J( nzg, -1, nr + 1 );
                        auto add = [&]( auto & g ) {
                            auto v = g.view();
                            using T = std::remove_cv_t< std::remove_reference_t< decltype( v.d_buffer[0] ) > >;
                            uint2 const nt = v.local_ntiles;
                            std::vector<T> buf( v.tile_vol * nt.x * nt.y );
                            gpu::device::memcpy_tohost( buf.data(), v.d_buffer, buf.size() );
                            double const fm = ( m == 0 ) ? 1 : 2;
                            for( unsigned t = 0; t < nt.x * nt.y; t++ )
                                for( unsigned jj = 0; jj < tile_dims.y; jj++ ) for( unsigned ii = 0; ii < tile_dims.x; ii++ ) {
                                    int const i = ( v.local_tile_start.x + t % nt.x ) * tile_dims.x + ii;
                                    int const j = ( v.local_tile_start.y + t / nt.x ) * tile_dims.y + jj;
                                    auto const & c = buf[ t * v.tile_vol + ( jj + v.gc.y.lower ) * v.tile_ext_dims.x + ii + v.gc.x.lower ];
                                    int const k = J.idx( i, j );
                                    double const rl = std::abs( j - 0.5 ) * dx.y;
                                    J.z[k]  = to_hc( c.z ) * rl * (double) dt / ( fm * dx.x );
                                    J.r[k]  = to_hc( c.r ) * ( j * (double) dt / fm );
                                    J.th[k] = ( m == 0 ) ? to_hc( c.th ) : to_hc( c.th ) / hcomplex( 0, 2 / ( m * (double) dt ) );
                                }
                        };
                        if ( m == 0 ) add( sim.current.J -> mode0() ); else add( sim.current.J -> mode(m) );
                        J.allreduce();

                        double res = 0;
                        for( int j = 2; j < nr; j++ ) for( int i = w.periodic() ? 0 : 1; i < nz; i++ ) {
                            int const k = J.idx( i, j );
                            hcomplex d = rho1[m].z[k] - rho0[m].z[k] + J.z[k] - J.z[ J.idx( i-1, j ) ] +
                                J.r[k] - J.r[ J.idx( i, j-1 ) ];
                            if ( m > 0 ) d -= J.th[k];
                            res = std::max( res, std::abs( d ) );
                        }
                        // The charge of the modes m > 0 is initially 0 (uniform θ)
                        res /= max_abs( rho0[0].z );
                        max_res = std::max( max_res, res );
                        CHECK( res < 1e-5, "%s, nmodes %d, mode %d, partition %u,%u: continuity residual %g",
                            w.name().c_str(), nmodes, m, partition.x, partition.y, res );
                    }
                }
            });
        }
        if ( mpi::root() )
            printf( "  %s: %ld particles absorbed, continuity %.2g\n", w.name().c_str(), absorbed, max_res );
        bool const open = absorbs( w.z_lo ) || absorbs( w.z_up ) || absorbs( w.r_up );
        CHECK( ( absorbed > 100 ) == open, "%s: %ld particles absorbed", w.name().c_str(), absorbed );
    }

    return test_result( __func__, nconfig );
}

/**
 * @brief Tests the implementations of the filter along z
 *        (current::filter_mode)
 *
 * @details Three identical currents (random raw deposit in all tile values,
 *          including guard cells) advanced with current::advance() (guard
 *          cell sums, fold / normalization, guard cells / images, filter),
 *          with filter_mode pass (reference), z_gc and z_fused, must give
 *          identical results (all tile values, including guard cells). 1, 2
 *          and 3 modes, periodic z, open z, and pec / pmc / pec_absorbing z
 *          walls, open / pec / pmc / pec_absorbing upper r boundary, and the
 *          geometries / filters:
 *          - 4 x 4 tiles of 16 x 8: compensated order 4 (5 passes),
 *            binomial order 1 (1 pass)
 *          - 3 x 4 tiles of 8 x 8: compensated order 6 (7 passes, the
 *            largest fused filter for 8 cell tiles), binomial order 2
 *          - 1 x 4 tiles of 16 x 8 (a single tile along z): compensated
 *            order 4
 *          The fused kernel must be used if and only if there is a single
 *          rank along z.
 */
int test_filter_z() {
    test_header( __func__ );

    using bc = q3d::current::bc;
    struct fgc_config { bool periodic_z; bc::type z, r; char const * name; };
    fgc_config const configs[] = {
        { true , bc::periodic, bc::none, "periodic z, open r" },
        { true , bc::periodic, bc::pec , "periodic z, pec r" },
        { false, bc::none    , bc::pmc , "open z, pmc r" },
        { false, bc::pec     , bc::pmc , "pec z, pmc r" },
        { false, bc::pmc     , bc::pec , "pmc z, pec r" },
        { false, bc::pec_absorbing, bc::pec_absorbing, "pec_absorbing z, pec_absorbing r" },
    };

    struct flt_config { q3d::filter::digital f; char const * name; };
    struct geometry { uint2 tile_dims, ntiles; std::vector< flt_config > filters; };
    std::vector< geometry > const geometries = {
        { make_uint2( 16, 8 ), make_uint2( 4, 4 ), {
            { q3d::filter::compensated( q3d::filter::axis::z, 4 ), "compensated z, order 4" },
            { q3d::filter::binomial( q3d::filter::axis::z, 1 ), "binomial z, order 1" } } },
        { make_uint2( 8, 8 ), make_uint2( 3, 4 ), {
            { q3d::filter::compensated( q3d::filter::axis::z, 6 ), "compensated z, order 6" },
            { q3d::filter::binomial( q3d::filter::axis::z, 2 ), "binomial z, order 2" } } },
        { make_uint2( 16, 8 ), make_uint2( 1, 4 ), {
            { q3d::filter::compensated( q3d::filter::axis::z, 4 ), "compensated z, order 4" } } },
    };

    // All tile values of a grid (host copy)
    auto values = []( auto & g ) {
        auto v = g.view();
        size_t const n = v.tile_vol * v.local_ntiles.x * v.local_ntiles.y;
        using T = std::remove_reference_t< decltype( v.d_buffer[0] ) >;
        std::vector< std::remove_cv_t<T> > h( n );
        gpu::device::memcpy_tohost( h.data(), v.d_buffer, n );
        std::vector< uint8_t > b( n * sizeof( T ) );
        std::memcpy( b.data(), h.data(), b.size() );
        return b;
    };

    using impl = q3d::current::filter_impl;

    int nconfig = 0;
    for( auto const & geo : geometries ) {
        uint2 const tile_dims = geo.tile_dims;
        uint2 const ntiles    = geo.ntiles;
        uint2 const gdims     = make_uint2( ntiles.x * tile_dims.x, ntiles.y * tile_dims.y );
        float2 const dx       = make_float2( 0.25f, 0.2f );
        float2 const box      = make_float2( dx.x * gdims.x, dx.y * gdims.y );
        float const dt        = 0.95f * q3d::simulation::courant( 3, dx );

        for( int nmodes = 1; nmodes <= 3; nmodes++ ) {
            for( auto const & c : configs ) {
                for( auto const & fc : geo.filters ) {
                    nconfig += for_all_partitions( ntiles, [&]( uint2 const partition ) {
                        q3d::simulation sim( nmodes, ntiles, tile_dims, box, dt, partition,
                            c.periodic_z ? axis_type::periodic : axis_type::bounded );
                        q3d::current jr( nmodes, ntiles, tile_dims, box, dt, sim.parallel );
                        q3d::current jg( nmodes, ntiles, tile_dims, box, dt, sim.parallel );
                        q3d::current jf( nmodes, ntiles, tile_dims, box, dt, sim.parallel );
                        jr.filter_mode = impl::pass;
                        jg.filter_mode = impl::z_gc;
                        jf.filter_mode = impl::z_fused;

                        for( auto * j : { &jr, &jg, &jf } ) {
                            auto b = j -> get_bc();
                            b.x.lower = b.x.upper = c.z;
                            b.y.upper = c.r;
                            j -> set_bc( b );
                            j -> set_filter( fc.f );

                            // Identical random raw deposit
                            std::mt19937 gen( 2024 + mpi::rank() );
                            fill_random( j -> J -> mode0(), gen, 1.0f );
                            for( int m = 1; m < nmodes; m++ ) fill_random( j -> J -> mode(m), gen, 1.0f );
                        }
                        auto const raw = values( jr.J -> mode0() );

                        bool const fused = jf.filter_fused();
                        CHECK( fused == ( partition.x == 1 ), "filter_fused() %d with partition %u,%u",
                            fused, partition.x, partition.y );
                        CHECK( ! jr.filter_fused() && ! jg.filter_fused(), "filter_fused() true without z_fused" );

                        for( auto * j : { &jr, &jg, &jf } ) j -> advance();

                        bool same_g = true, same_f = true;
                        same_g = same_g && ( values( jg.J -> mode0() ) == values( jr.J -> mode0() ) );
                        same_f = same_f && ( values( jf.J -> mode0() ) == values( jr.J -> mode0() ) );
                        for( int m = 1; m < nmodes; m++ ) {
                            auto const ref = values( jr.J -> mode(m) );
                            same_g = same_g && ( values( jg.J -> mode(m) ) == ref );
                            same_f = same_f && ( values( jf.J -> mode(m) ) == ref );
                        }
                        int ok[2] = { same_g, same_f };
                        MPI_Allreduce( MPI_IN_PLACE, ok, 2, MPI_INT, MPI_MIN, MPI_COMM_WORLD );

                        if ( mpi::root() && partition.x == 1 && partition.y == 1 )
                            printf( "  %u x %u tiles of %u x %u, nmodes %d, %s, %s: z_gc %s, z_fused%s %s\n",
                                ntiles.x, ntiles.y, tile_dims.x, tile_dims.y, nmodes, c.name, fc.name,
                                ok[0] ? "identical" : "different", fused ? "" : " (not fused)",
                                ok[1] ? "identical" : "different" );
                        CHECK( same_g, "%u x %u tiles, nmodes %d, %s, %s, partition %u,%u: z_gc results differ",
                            ntiles.x, ntiles.y, nmodes, c.name, fc.name, partition.x, partition.y );
                        CHECK( same_f, "%u x %u tiles, nmodes %d, %s, %s, partition %u,%u: z_fused results differ",
                            ntiles.x, ntiles.y, nmodes, c.name, fc.name, partition.x, partition.y );
                        CHECK( values( jr.J -> mode0() ) != raw, "current not modified" );
                    });
                }
            }
        }
    }

    return test_result( __func__, nconfig );
}

/**
 * @brief Tests the moving window shift of E and B in the Yee kernels
 *        (emf::yee_shift)
 *
 * @details Pairs of identical simulations with a moving window (3 upper z
 *          guard cells), one with the shift in the Yee kernels and one with
 *          x_shift_left(), are advanced until the window moved ~4 cells,
 *          starting from random E and B (all values, including guard
 *          cells). The E and B values (all modes, all tile values) are
 *          compared:
 *          1. Fields only: emf::advance( current ) with a fixed random
 *             current (guard cells updated), and emf::advance() (no
 *             current). Deterministic, the values must be identical. 1, 2
 *             and 3 modes.
 *          2. Electrons with random velocities (fixed64 deposit), full
 *             simulation advance: the values must agree to roundoff, since
 *             the current deposit is not deterministic on the GPU (float
 *             atomics when several blocks process a tile, particle order).
 *             1 mode (fused kernel), 2 modes (fused, push + move), 3 modes.
 *          Open, pec and pmc upper r boundary.
 */
int test_window_shift() {
    test_header( __func__ );

    uint2 const tile_dims = make_uint2( 16, 8 );
    uint2 const ntiles    = make_uint2( 4, 2 );
    uint2 const gdims     = make_uint2( ntiles.x * tile_dims.x, ntiles.y * tile_dims.y );
    float2 const dx       = make_float2( 0.25f, 0.2f );
    float2 const box      = make_float2( dx.x * gdims.x, dx.y * gdims.y );

    using ebc = q3d::emf::bc;
    using cbc = q3d::current::bc;
    struct r_config { ebc::type e; cbc::type c; char const * name; };
    r_config const rbcs[] = {
        { ebc::none, cbc::none, "open r" },
        { ebc::pec , cbc::pec , "pec r" },
        { ebc::pmc , cbc::pmc , "pmc r" },
    };

    // E or B values (as floats), all values of all local tiles
    auto values = []( auto & g, std::vector<float> & out ) {
        auto v = g.view();
        size_t const n = v.tile_vol * v.local_ntiles.x * v.local_ntiles.y;
        using T = std::remove_cv_t< std::remove_reference_t< decltype( v.d_buffer[0] ) > >;
        constexpr int nf = sizeof( T ) / sizeof( float );
        std::vector< T > h( n );
        gpu::device::memcpy_tohost( h.data(), v.d_buffer, n );
        int const ys = v.tile_ystride();
        int const nx = v.tile_ext_dims.x;
        for( unsigned t = 0; t < v.local_ntiles.x * v.local_ntiles.y; t++ )
            for( unsigned j = 0; j < v.tile_ext_dims.y; j++ )
                for( int i = 0; i < nx; i++ ) {
                    float f[ nf ];
                    std::memcpy( f, & h[ t * v.tile_vol + j * ys + i ], sizeof( T ) );
                    out.insert( out.end(), f, f + nf );
                }
    };
    auto all_values = [&]( q3d::simulation & sim, int const nmodes ) {
        std::vector<float> out;
        values( sim.emf.E -> mode0(), out ); values( sim.emf.B -> mode0(), out );
        for( int m = 1; m < nmodes; m++ ) { values( sim.emf.E -> mode(m), out ); values( sim.emf.B -> mode(m), out ); }
        return out;
    };

    // Common setup: r boundaries, species, random fields
    auto setup = [&]( q3d::simulation & sim, int const nmodes, r_config const & rb, q3d::species * sp ) {
        if ( rb.e != ebc::none ) {
            auto eb = sim.emf.get_bc(); eb.y.upper = rb.e; sim.emf.set_bc( eb );
            auto cb = sim.current.get_bc(); cb.y.upper = rb.c; sim.current.set_bc( cb );
            if ( sp ) { auto sbc = sp -> get_bc(); sbc.y.upper = q3d::species::bc::reflecting; sp -> set_bc( sbc ); }
        }
        if ( sp ) sim.add_species( * sp );
        sim.init();

        std::mt19937 gen( 4321 + mpi::rank() );
        fill_random( sim.emf.E -> mode0(), gen, 0.5f );
        fill_random( sim.emf.B -> mode0(), gen, 0.5f );
        for( int m = 1; m < nmodes; m++ ) {
            fill_random( sim.emf.E -> mode(m), gen, 0.5f );
            fill_random( sim.emf.B -> mode(m), gen, 0.5f );
        }
        sim.emf.update_gc();
    };

    int nconfig = 0;

    // 1. Fields only, identical results
    for( int nmodes = 1; nmodes <= 3; nmodes++ ) {
        for( auto const & rb : rbcs ) {
            for( int with_j = 0; with_j < 2; with_j++ ) {
                nconfig += for_all_partitions( ntiles, [&]( uint2 const partition ) {
                    float const dt = 0.95f * q3d::simulation::courant( nmodes, dx );
                    int const niter = std::ceil( 4.5 * dx.x / dt );

                    unsigned gcu[2];
                    std::vector<float> res[2];
                    for( int k = 0; k < 2; k++ ) {
                        q3d::simulation sim( nmodes, ntiles, tile_dims, box, dt, partition, axis_type::moving_window );
                        setup( sim, nmodes, rb, nullptr );
                        sim.emf.yee_shift = ( k == 0 );
                        gcu[k] = sim.emf.E -> mode0().gc.x.upper;

                        if ( with_j ) {
                            // Fixed random current (same tiling in both runs)
                            std::mt19937 gen( 999 + mpi::rank() );
                            fill_random( sim.current.J -> mode0(), gen, 0.5f );
                            for( int m = 1; m < nmodes; m++ ) fill_random( sim.current.J -> mode(m), gen, 0.5f );
                            // Valid guard cells, as after current::advance() (see kernel::yee_store())
                            sim.current.J -> copy_to_gc();
                            for( int i = 0; i < niter; i++ ) sim.emf.advance( sim.current );
                        } else {
                            for( int i = 0; i < niter; i++ ) sim.emf.advance();
                        }
                        res[k] = all_values( sim, nmodes );
                    }

                    // == comparison, +0 and -0 are equal (see kernel::yee_store())
                    bool same = ( res[0].size() == res[1].size() );
                    for( size_t i = 0; same && i < res[0].size(); i++ ) same = ( res[0][i] == res[1][i] );
                    int ok = same;
                    MPI_Allreduce( MPI_IN_PLACE, &ok, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD );

                    if ( mpi::root() && partition.x == 1 && partition.y == 1 )
                        printf( "  fields only, nmodes %d, %s, %s: %d iterations, upper z gc %u / %u, %s\n",
                            nmodes, with_j ? "current" : "no current", rb.name, niter, gcu[0], gcu[1],
                            ok ? "identical" : "different" );

                    CHECK( gcu[0] == 3 && gcu[1] == 3, "upper z guard cells %u / %u (expected 3 / 3)", gcu[0], gcu[1] );
                    CHECK( same, "fields only, nmodes %d, %s, %s, partition %u,%u: results differ", nmodes,
                        with_j ? "current" : "no current", rb.name, partition.x, partition.y );
                });
            }
        }
    }

    // 2. With particles, results agree to roundoff
    struct ws_config { int nmodes; bool fused; };
    ws_config const configs[] = { { 1, true }, { 2, true }, { 2, false }, { 3, false } };
    double const tol = 1e-5;

    for( auto const & c : configs ) {
        for( auto const & rb : rbcs ) {
            nconfig += for_all_partitions( ntiles, [&]( uint2 const partition ) {
                float const dt = 0.95f * q3d::simulation::courant( c.nmodes, dx );
                int const niter = std::ceil( 4.5 * dx.x / dt );

                uint64_t np[2];
                bool fused[2];
                std::vector<float> res[2];
                for( int k = 0; k < 2; k++ ) {
                    q3d::simulation sim( c.nmodes, ntiles, tile_dims, box, dt, partition, axis_type::moving_window );
                    q3d::species sp( "electrons", -1.0f, make_uint3( 2, 2, 2 * c.nmodes - 1 ) );
                    sp.fused_push = c.fused;
                    sp.deposit_type = q3d::species::deposit::fixed64;
                    setup( sim, c.nmodes, rb, & sp );
                    sim.emf.yee_shift = ( k == 0 );

                    set_u( sp.get_particles(), [&]( host_part const & p ) {
                        auto U = [&]( int const i ) { return float( 0.5 * ( 2 * part_rand( p, 77, i ) - 1 ) ); };
                        return make_float3( U(0), U(1), U(2) );
                    });
                    fused[k] = sp.use_fused( * sim.emf.E, * sim.emf.B, * sim.current.J );

                    for( int i = 0; i < niter; i++ ) sim.advance();

                    res[k] = all_values( sim, c.nmodes );
                    np[k] = sp.global_np( true );
                }

                double fmax = 0, dmax = 0;
                bool const sizes = ( res[0].size() == res[1].size() );
                for( size_t i = 0; sizes && i < res[0].size(); i++ ) {
                    fmax = std::max( fmax, (double) std::abs( res[0][i] ) );
                    dmax = std::max( dmax, (double) std::abs( res[0][i] - res[1][i] ) );
                }
                MPI_Allreduce( MPI_IN_PLACE, &fmax, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD );
                MPI_Allreduce( MPI_IN_PLACE, &dmax, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD );
                double const rel = ( fmax > 0 ) ? dmax / fmax : dmax;

                if ( mpi::root() && partition.x == 1 && partition.y == 1 )
                    printf( "  particles, nmodes %d, %s, %s: %d iterations, particles %lu / %lu, max. rel. difference %.1e\n",
                        c.nmodes, fused[0] ? "fused" : "push + move", rb.name, niter,
                        (unsigned long) np[0], (unsigned long) np[1], rel );

                bool const expect_fused = c.fused && c.nmodes <= 2;
                CHECK( fused[0] == expect_fused && fused[1] == expect_fused,
                    "use_fused() %d / %d (expected %d)", fused[0], fused[1], expect_fused );
                CHECK( sizes && rel < tol, "particles, nmodes %d, fused %d, %s, partition %u,%u: max. rel. difference %g",
                    c.nmodes, c.fused, rb.name, partition.x, partition.y, rel );
                CHECK( np[0] == np[1], "particles, nmodes %d, fused %d, %s, partition %u,%u: particles %lu / %lu",
                    c.nmodes, c.fused, rb.name, partition.x, partition.y, (unsigned long) np[0], (unsigned long) np[1] );
            });
        }
    }

    return test_result( __func__, nconfig );
}

/**
 * @brief Tests the initialization of the species in simulation::init()
 *
 * @details Two thermal species with the same parameters, added to a
 *          simulation. The density and momentum distribution of the first one
 *          are only set after add_species(). The particles created by
 *          init() must be the same (bit-identical momenta) as those of
 *          species initialized directly, with ids 1 and 2 (the id sets the
 *          random numbers), and the two species must have different momenta.
 *
 *          The errors for calls in the wrong order are tested separately,
 *          see error_cases.
 */
int test_init() {
    test_header( __func__ );
    int nconfig = 0;

    int const nmodes = 2;
    uint2 const tile_dims = make_uint2( 4, 4 );
    uint2 const ntiles    = make_uint2( 4, 4 );

    for_all_partitions( ntiles, [&]( uint2 const dims ) {
        float2 const box = make_float2( 3.2, 3.2 );
        double const dt  = 0.02;
        auto const ppc   = make_uint3( 2, 2, 3 );
        q3d::density::step const density( coord::cyl::z, 0.5, 1.0 );
        q3d::udist::thermal const udist( make_float3( 0.1, 0.2, 0.3 ), make_float3( 0, 0, 0.5 ) );

        q3d::simulation sim( nmodes, ntiles, tile_dims, box, dt, dims, axis_type::periodic );
        q3d::species a( "a", -1.0f, ppc ), b( "b", -1.0f, ppc );
        sim.add_species( a );
        a.set_density( density );
        a.set_udist( udist );
        b.set_density( density );
        b.set_udist( udist );
        sim.add_species( b );

        CHECK( ! sim.is_initialized(), "simulation initialized before init()" );
        sim.init();
        CHECK( sim.is_initialized(), "simulation not initialized after init()" );

        q3d::species ref_a( "ref_a", -1.0f, ppc ), ref_b( "ref_b", -1.0f, ppc );
        ref_a.set_density( density );
        ref_a.set_udist( udist );
        ref_b.set_density( density );
        ref_b.set_udist( udist );
        ref_a.initialize( nmodes, box, ntiles, tile_dims, dt, 1, sim.parallel, false );
        ref_b.initialize( nmodes, box, ntiles, tile_dims, dt, 2, sim.parallel, false );

        // Local momenta, in the order of the particle buffer
        auto momenta = []( q3d::species const & s ) {
            size_t const np = s.local_np();
            std::vector<float> u( 3 * np );
            if ( np == 0 ) return u;
            float * d = gpu::device::malloc<float>( np );
            cyl_part::quantity const quants[] = { cyl_part::quantity::ux, cyl_part::quantity::uy, cyl_part::quantity::uz };
            for( int i = 0; i < 3; i++ ) {
                s.gather( quants[i], d );
                gpu::device::memcpy_tohost( & u[ i * np ], d, np );
            }
            gpu::device::free( d );
            return u;
        };

        // The density step is at z = 1, box.x = 3.2
        uint64_t const np = a.global_np( true );
        uint64_t const all = 12ull * 16 * 16;
        CHECK( np > all / 2 && np < all, "wrong number of particles %lu (set_density() ignored?)", np );

        auto const ua = momenta( a ), ub = momenta( b );
        CHECK( ua == momenta( ref_a ), "species a differs from the reference (id 1)" );
        CHECK( ub == momenta( ref_b ), "species b differs from the reference (id 2)" );
        CHECK( ua.empty() || ua != ub, "both species have the same momenta" );
        CHECK( a.get_q_max() == ref_a.get_q_max(), "wrong reference charge (q_max) %g / %g", a.get_q_max(), ref_a.get_q_max() );
        nconfig++;
    } );

    return test_result( __func__, nconfig );
}

/**
 * @brief Tests that simulation::validate_bc() accepts all valid boundary
 *        conditions
 *
 * @details All combinations of open, pec, pmc and pec_absorbing boundaries on
 *          the z lower, z upper and r upper edges, and all r upper boundaries with
 *          periodic z boundaries and with a moving window. Calls init(), that
 *          stops the code if the boundaries are rejected. The invalid
 *          combinations are tested separately, see error_cases.
 */
int test_validate_bc() {
    test_header( __func__ );
    using ebc = q3d::emf::bc;
    using jbc = q3d::current::bc;
    using sbc = q3d::species::bc;

    struct { ebc::type e; jbc::type j; sbc::type s; } const valid[] = {
        { ebc::none, jbc::none, sbc::open },
        { ebc::pec,  jbc::pec,  sbc::reflecting },
        { ebc::pmc,  jbc::pmc,  sbc::reflecting },
        { ebc::pec,  jbc::pec_absorbing, sbc::open }
    };

    uint2 const n = make_uint2( 4, 4 );
    int const count = for_all_partitions( n, [&]( uint2 const partition ) {
        for ( auto const z : { axis_type::bounded, axis_type::periodic, axis_type::moving_window } ) {
            for ( auto const & r : valid ) for ( auto const & lo : valid ) for ( auto const & up : valid ) {
                bool const bounded = ( z == axis_type::bounded );
                // (the z boundaries can only be set if the axis is bounded)
                if ( ! bounded && ( & lo != valid || & up != valid ) ) continue;

                q3d::simulation sim( 2, n, n, make_float2( 3.2, 3.2 ), 0.02, partition, z );
                q3d::species a( "a", -1.0f, make_uint3( 1, 2, 3 ) ), b( "b", -1.0f, make_uint3( 1, 2, 3 ) );
                for ( auto * sp : { & a, & b } ) {
                    set_edge( sim, *sp, "r upper", r.e, r.j, r.s );
                    if ( bounded ) {
                        set_edge( sim, *sp, "z lower", lo.e, lo.j, lo.s );
                        set_edge( sim, *sp, "z upper", up.e, up.j, up.s );
                    }
                    sim.add_species( *sp );
                }
                sim.init();
                CHECK( sim.is_initialized(), "simulation not initialized" );
            }
        }
    } );
    return test_result( __func__, count * ( 64 + 2 * 4 ) );
}

/**
 * @brief Test case for a fatal error
 */
struct error_case {
    /// @brief Name (-e option)
    char const * name;
    /// @brief Text expected in the error message
    char const * msg;
    /// @brief Code causing the error, called with a simulation that was not
    ///        initialized, a species already added to it and another species
    void (*run)( q3d::simulation &, q3d::species &, q3d::species & );
};

/**
 * @brief Calls in the wrong order, before / after simulation::init()
 *
 * @note util::fatal() aborts the parallel job, so each case needs a separate
 *       run (`./zpic_test -e name`), see the `test_errors` script
 */
#define ERROR_CASE( name, msg, ... ) { name, msg, \
    []( [[maybe_unused]] q3d::simulation & sim, [[maybe_unused]] q3d::species & s, \
        [[maybe_unused]] q3d::species & s2 ) { __VA_ARGS__; } }

using ebc = q3d::emf::bc;
using jbc = q3d::current::bc;
using sbc = q3d::species::bc;

error_case const error_cases[] = {
    ERROR_CASE( "advance", "init() must be called before the first iteration", sim.advance() ),
    ERROR_CASE( "init_twice", "can only be called once", sim.init(); sim.init() ),
    ERROR_CASE( "add_species", "must be added before calling simulation::init()",
        sim.init(); sim.add_species( s2 ) ),
    ERROR_CASE( "set_density", "set_density() called after",
        sim.init(); s.set_density( q3d::density::uniform( 2.0 ) ) ),
    ERROR_CASE( "set_udist", "set_udist() called after", sim.init(); s.set_udist( q3d::udist::none() ) ),
    ERROR_CASE( "set_bc_species", "set_bc() called after", sim.init(); s.set_bc( s.get_bc() ) ),
    ERROR_CASE( "set_bc_emf", "emf::set_bc() must be called before",
        sim.init(); sim.emf.set_bc( sim.emf.get_bc() ) ),
    ERROR_CASE( "set_bc_current", "current::set_bc() must be called before",
        sim.init(); sim.current.set_bc( sim.current.get_bc() ) ),
    // Boundary conditions that do not match, see simulation::validate_bc()
    ERROR_CASE( "bc_emf_z_lower", "emf (pec) and current (pmc) boundary types do not match on the z lower edge",
        set_edge( sim, s, "z lower", ebc::pec, jbc::pmc, sbc::reflecting ); sim.init() ),
    ERROR_CASE( "bc_emf_z_upper", "emf (none) and current (pec) boundary types do not match on the z upper edge",
        set_edge( sim, s, "z upper", ebc::none, jbc::pec, sbc::reflecting ); sim.init() ),
    ERROR_CASE( "bc_emf_r_upper", "emf (pmc) and current (none) boundary types do not match on the r upper edge",
        set_edge( sim, s, "r upper", ebc::pmc, jbc::none, sbc::open ); sim.init() ),
    ERROR_CASE( "bc_species_z_lower", "species electrons: the z lower edge is open, but the current boundary (pec) requires reflecting",
        set_edge( sim, s, "z lower", ebc::pec, jbc::pec, sbc::open ); sim.init() ),
    ERROR_CASE( "bc_species_z_upper", "species electrons: the z upper edge is open, but the current boundary (pmc) requires reflecting",
        set_edge( sim, s, "z upper", ebc::pmc, jbc::pmc, sbc::open ); sim.init() ),
    ERROR_CASE( "bc_species_r_upper", "species electrons: the r upper edge is reflecting, but the current boundary (none) requires open",
        set_edge( sim, s, "r upper", ebc::none, jbc::none, sbc::reflecting ); sim.init() ),
    ERROR_CASE( "bc_emf_absorbing", "emf (none) and current (pec_absorbing) boundary types do not match on the z lower edge",
        set_edge( sim, s, "z lower", ebc::none, jbc::pec_absorbing, sbc::open ); sim.init() ),
    ERROR_CASE( "bc_emf_absorbing_pmc", "emf (pmc) and current (pec_absorbing) boundary types do not match on the r upper edge",
        set_edge( sim, s, "r upper", ebc::pmc, jbc::pec_absorbing, sbc::open ); sim.init() ),
    ERROR_CASE( "bc_species_absorbing_z", "species electrons: the z upper edge is reflecting, but the current boundary (pec_absorbing) requires open",
        set_edge( sim, s, "z upper", ebc::pec, jbc::pec_absorbing, sbc::reflecting ); sim.init() ),
    ERROR_CASE( "bc_species_absorbing_r", "species electrons: the r upper edge is reflecting, but the current boundary (pec_absorbing) requires open",
        set_edge( sim, s, "r upper", ebc::pec, jbc::pec_absorbing, sbc::reflecting ); sim.init() ),
    ERROR_CASE( "bc_species_axial", "species electrons: the r upper edge is axial",
        set_edge( sim, s, "r upper", ebc::none, jbc::none, sbc::axial ); sim.init() ),
    // Only the second species is wrong, and the number of particles per cell of
    // the first one is also not valid: the boundaries must be checked before
    // initializing any species
    ERROR_CASE( "bc_species_2", "species other: the r upper edge is open",
        q3d::simulation sim2( 2, sim.global_ntiles, sim.tile_dims, sim.box, sim.dt, make_uint2( mpi::size(), 1 ) );
        q3d::species bad( "bad", -1.0f, make_uint3( 1, 1, 3 ) );
        set_edge( sim2, bad, "r upper", ebc::pec, jbc::pec, sbc::reflecting );
        sim2.add_species( bad );
        sim2.add_species( s2 );
        sim2.init() ),
    ERROR_CASE( "get_nmodes", "get_nmodes() called before", s.get_nmodes() ),
    ERROR_CASE( "get_q_max", "get_q_max() called before", s.get_q_max() ),
    ERROR_CASE( "global_np", "global_np() called before", s.global_np() ),
    ERROR_CASE( "local_np", "local_np() called before", s.local_np() ),
    ERROR_CASE( "tile_np_max", "tile_np_max() called before", s.tile_np_max() ),
    ERROR_CASE( "get_particles", "get_particles() called before", s.get_particles() ),
    ERROR_CASE( "get_energy", "get_energy() called before", s.get_energy() ),
    ERROR_CASE( "get_nmove", "get_nmove() called before", sim.get_nmove() ),
    ERROR_CASE( "info_np", "info_np() called before", s.info_np() ),
    ERROR_CASE( "validate", "validate() called before", s.validate( "" ) ),
    ERROR_CASE( "use_fused", "use_fused() called before",
        s.use_fused( * sim.emf.E, * sim.emf.B, * sim.current.J ) ),
    ERROR_CASE( "save", "save() called before", s.save() ),
    ERROR_CASE( "save_charge", "save_charge() called before", s.save_charge(0) ),
    ERROR_CASE( "save_phasespace_1d", "save_phasespace() called before",
        s.save_phasespace( q3d::phasespace::quantity::ux, make_float2( -1, 1 ), 16 ) ),
    ERROR_CASE( "save_phasespace_2d", "save_phasespace() called before",
        s.save_phasespace( q3d::phasespace::quantity::z, make_float2( 0, 1 ), 16,
            q3d::phasespace::quantity::ux, make_float2( -1, 1 ), 16 ) ),
    ERROR_CASE( "gather", "gather() called before", s.gather( cyl_part::quantity::ux, nullptr ) ),
    ERROR_CASE( "deposit_charge_0", "deposit_charge_0() called before",
        bounds_2d<unsigned int> gc;
        gc.x = {0,1}; gc.y = {0,1};
        grid::tiled2d<float> rho( sim.global_ntiles, sim.tile_dims, gc, sim.parallel );
        s.deposit_charge_0( rho ) ),
    ERROR_CASE( "deposit_charge_m", "deposit_charge_m() called before",
        bounds_2d<unsigned int> gc;
        gc.x = {0,1}; gc.y = {0,1};
        grid::tiled2d<util::complex64> rho( sim.global_ntiles, sim.tile_dims, gc, sim.parallel );
        s.deposit_charge_m( 1, rho ) ),
};
#undef ERROR_CASE

/**
 * @brief Runs an error test case, which should abort the code
 *
 * @param name  Test case name
 * @return      1 (failed), if the code was not aborted
 */
int run_error_case( std::string const & name ) {
    for( auto const & c : error_cases ) {
        if ( name != c.name ) continue;
        uint2 const n = make_uint2( 4, 4 );
        q3d::simulation sim( 2, n, n, make_float2( 3.2, 3.2 ), 0.02, make_uint2( mpi::size(), 1 ) );
        q3d::species s( "electrons", -1.0f, make_uint3( 1, 2, 3 ) ), s2( "other", -1.0f, make_uint3( 1, 2, 3 ) );
        sim.add_species( s );
        c.run( sim, s, s2 );
        if ( mpi::root() ) std::cout << "error case " << name << ": the code did not stop\n";
        return 1;
    }
    if ( mpi::root() ) std::cout << "unknown error case " << name << '\n';
    return 1;
}

int main( int argc, char *argv[] ) {

    // List of the error test cases (name|message), for the test_errors script
    if ( argc == 2 && std::string( argv[1] ) == "-l" ) {
        for( auto const & c : error_cases ) std::cout << c.name << '|' << c.msg << '\n';
        return 0;
    }

    // Initialize the MPI environment
    mpi::init( & argc, & argv );

    // Initialize the gpu device
    gpu::parallel_init( MPI_COMM_WORLD );

    // Single error test case
    if ( argc == 3 && std::string( argv[1] ) == "-e" ) {
        int const failed = run_error_case( argv[2] );
        mpi::finalize();
        return failed;
    }

    int errors = 0;
    errors += test_deposit();
    errors += test_q_max();
    errors += test_charge();
    errors += test_push();
    errors += test_push_move();
    errors += test_moving_window();
    errors += test_tile_exit();
    errors += test_current_walls();
    errors += test_absorption();
    errors += test_filter_z();
    errors += test_window_shift();
    errors += test_energy();
    errors += test_init();
    errors += test_validate_bc();

    if ( mpi::root() ) {
        std::cout << ansi::bold << ( errors ? ansi::red + "Some tests failed" : ansi::green + "All tests passed" )
                  << ansi::reset << std::endl;
    }

    // Finalize the MPI environment
    mpi::finalize();

    return errors != 0;
}
