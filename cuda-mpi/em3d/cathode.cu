#include "cathode.hpp"

#include <algorithm>
#include <cmath>

#include "core/gpu.cuh"
#include "util/math.hpp"
#include "util/random.cuh"
#include "util/hash.hpp"

namespace em3d {

/**
 * ## Cathode algorithm
 *
 * Port of the em2d cathode. To minimize differences from a free streaming
 * species with the same (fluid) velocity, the cathode is modeled as a uniform
 * stream of particles located behind the injection wall, `ppc.x` particles
 * per cell, moving with velocity `vel` into the box:
 *
 * 1. Stream particle k (k = 0, 1, 2, ...) sits at distance (k + 0.5)/ppc.x
 *    cells behind the wall when injection is turned on (at t_on = max(start,0))
 * 2. At time t the stream has moved D(t) = vel * (t - t_on) / dx cells, so
 *    the number of particles that have crossed the wall is
 *    N(t) = floor( D(t) * ppc.x + 0.5 )
 * 3. Particle k is at distance D(t) - (k + 0.5)/ppc.x from the wall, inside
 *    the box.
 *
 * At each time step the new particles are those with N(t_n) <= k < N(t_{n+1});
 * each of these is replicated `ppc.y * ppc.z` times (y / z lattice positions)
 * in every cell next to the wall. The injection counter is computed on the
 * host from the iteration number alone.
 *
 * Injection end times that fall inside a time step are handled exactly:
 * only particles that crossed the wall before `end` are injected.
 *
 * In parallel runs all ranks keep the (identical) injection counter, but only
 * ranks on the injection wall launch the injection kernels.
 *
 * ## Current of injected particles
 *
 * New particles have spent part of the time step inside the box, travelling
 * from the wall to their injection position (along x, at constant y and z).
 * If `inj_current` is set (default) the current of this segment is deposited
 * using the same charge conserving scheme as species::move() (only J_x, since
 * y and z do not change), so the continuity equation also holds for injected
 * particles. Otherwise the particles appear with no current, which leads to
 * a spurious (static) E_x field building up near the wall.
 *
 * Injected particles are not pushed in the step they are injected in.
 */

/**
 * @brief Construct a new cathode object
 *
 * @param name      Cathode name
 * @param m_q       Mass over charge ratio
 * @param ppc       Number of particles per cell
 * @param wall      Wall to inject particles from (edge::lower or edge::upper)
 * @param ufl       Fluid generalized velocity (sign is ignored)
 */
cathode::cathode( std::string const name, float const m_q, uint3 const ppc,
    edge::pos const wall, float const ufl ) :
    species( name, m_q, ppc ), vel( 0 ), inj_count( 0 ),
    ufl( std::fabs( ufl ) ), wall( wall )
{
    if ( this -> ufl == 0 ) {
        util::fatal( "cathodes cannot have ufl = 0" );
    }

    // Default values
    start = 0;
    end   = std::numeric_limits<double>::max();
    uth   = make_float3( 0, 0, 0 );
    n0    = 1.0;
    inj_current = true;
}

/**
 * @brief Initialize data structures and inject initial particles (if start < 0)
 *
 * @param box_              Global simulation box size
 * @param global_ntiles     Global number of tiles
 * @param tile_dims         Individual tile grid size
 * @param dt_               Time step
 * @param id_               Species unique identifier
 * @param parallel          Parallel configuration
 * @param moving_window     Must be false (cathodes cannot be used with a
 *                          moving window)
 */
void cathode::initialize( float3 const box_, uint3 const global_ntiles, uint3 const tile_dims,
    double const dt_, int const id_, mpi::cart3d & parallel, bool const moving_window ) {

    if ( moving_window ) {
        util::fatal( "cathodes cannot be used with moving windows" );
    }

    // species::initialize() would turn open x boundaries into periodic ones
    if ( parallel.periodic.x ) {
        util::fatal( "cathodes require a non-periodic x parallel partition" );
    }

    // Injection wall must be open (set_bc() also checks this)
    validate_wall_bc( get_bc() );

    // Cathode velocity (always > 0)
    vel = ufl / std::sqrt( 1.0 + static_cast<double>( ufl ) * ufl );

    // If start < 0, load the particles injected between start and min(end,0)
    double const t_stop = std::min( end, 0.0 );

    if ( start < t_stop ) {
        // Distance from wall of particles injected at t_stop and start
        float const d_near = vel * ( - t_stop );
        float const d_far  = vel * ( - start );

        float x0, x1, u;
        if ( wall == edge::lower ) {
            x0 = d_near;
            x1 = d_far;
            u  = ufl;
        } else {
            x0 = box_.x - d_far;
            x1 = box_.x - d_near;
            u  = -ufl;
        }

        species::set_density( density::slab( coord::cart3d::x, n0, x0, x1 ) );
        species::set_udist( udist::thermal( uth, make_float3( u, 0, 0 ) ) );
    } else {
        // No initial particles, but n0 sets the charge normalization
        species::set_density( density::none( n0 ) );
    }

    // Complete species initialization (will inject initial particles, if any)
    species::initialize( box_, global_ntiles, tile_dims, dt_, id_, parallel, false );

    // dx is only known after species::initialize()
    if ( vel * dt / dx.x >= 1.0 ) {
        util::fatal( "cathode flow moves 1 cell or more per time step, reduce dt" );
    }

    // Reset injection counter
    inj_count = 0;
}

namespace kernel {

/// @brief Random number tag for cathode injection
constexpr uint32_t cathode_rnd_tag = "cathode rnd tag"_hash;

/**
 * @brief Sets number of particles to inject per tile
 *
 * @param np_inj        (out) Number of particles to inject per tile
 * @param ntiles        Local number of tiles
 * @param wall_tile_x   x index of the tiles at the injection wall
 * @param np_tile       Number of particles to inject in each wall tile
 */
__global__
void cathode_np_inject(
    int * __restrict__ const np_inj, uint3 const ntiles,
    unsigned int const wall_tile_x, int const np_tile )
{
    unsigned int const tid = blockIdx.x * blockDim.x + threadIdx.x;
    if ( tid < ntiles.x * ntiles.y * ntiles.z ) {
        np_inj[ tid ] = ( tid % ntiles.x == wall_tile_x ) ? np_tile : 0;
    }
}

/**
 * @brief Injects new cathode particles
 *
 * @note Launch with grid( local_ntiles.y, local_ntiles.z ), one block per
 *       tile at the injection wall
 *
 * @note Contiguous particles are placed in different cells (same ordering as
 *       density::uniform), to minimize collisions when depositing current
 *
 * @tparam wall     Injection wall
 * @param part      Particle data
 * @param ppc       Number of particles per cell
 * @param n_new     Number of new stream particles (per ppc.y * ppc.z and
 *                  per wall cell)
 * @param d0        Distance from the wall (in cells) of the first new particle
 * @param ufl       Cathode flow generalized velocity (> 0)
 * @param uth       Temperature of injected particles
 * @param rnd_key   PRNG key
 * @param iter      Iteration number (used in the PRNG counter)
 */
template< edge::pos wall >
__global__
void cathode_inject(
    part3d::particles_view const part,
    uint3 const ppc, int const n_new, float const d0,
    float const ufl, float3 const uth, uint2 const rnd_key, uint32_t const iter )
{
    const uint3 ntiles     = part.local_ntiles;
    const int   tile_idx_x = ( wall == edge::lower ) ? 0 : ntiles.x - 1;
    const int   tile_idx_y = blockIdx.x;
    const int   tile_idx_z = blockIdx.y;
    const int   tid        = ( tile_idx_z * ntiles.y + tile_idx_y ) * ntiles.x + tile_idx_x;

    // Number of particles before injection
    const int np     = part.tile_np[ tid ];
    const int offset = part.tile_offset[ tid ];

    int3   * __restrict__ const ix = &part.ix[ offset ];
    float3 * __restrict__ const x  = &part.x [ offset ];
    float3 * __restrict__ const u  = &part.u [ offset ];

    // Global tile id, used in the PRNG counter
    const int global_tile_id =
        ( ( part.local_tile_start.z + tile_idx_z ) * part.global_ntiles.y +
          ( part.local_tile_start.y + tile_idx_y ) ) * part.global_ntiles.x +
          ( part.local_tile_start.x + tile_idx_x );

    const int   ny      = part.tile_dims.y;
    const int   ncell   = ny * part.tile_dims.z;
    const int   total   = ncell * ppc.y * ppc.z * n_new;
    const int   cell_x  = ( wall == edge::lower ) ? 0 : part.tile_dims.x - 1;
    const float ux      = ( wall == edge::lower ) ? ufl : -ufl;
    const float dpcx    = 1.0f / ppc.x;
    const float dpcy    = 1.0f / ppc.y;
    const float dpcz    = 1.0f / ppc.z;

    // Flat index n = ppc_idx * ncell + cell_idx, i.e. the cell is the fastest
    // index, and ppc_idx = ( i2 * ppc.y + i1 ) * n_new + j
    for( int n = gpu::block::thread_rank(); n < total; n += gpu::block::num_threads() ) {
        const int ppc_idx  = n / ncell;
        const int cell_idx = n - ppc_idx * ncell;
        const int cz       = cell_idx / ny;
        const int cy       = cell_idx - cz * ny;
        const int r        = ppc_idx / n_new;
        const int j        = ppc_idx - r * n_new;
        const int i2       = r / ppc.y;
        const int i1       = r - i2 * ppc.y;

        // Distance from wall, in [0, vel * dt / dx)
        const float d = d0 - j * dpcx;

        float px = ( wall == edge::lower ) ? d - 0.5f : 0.5f - d;
        px = fminf( fmaxf( px, -0.5f ), nextafterf( 0.5f, 0.f ) );

        // Counter is unique per particle, tile and iteration
        const uint4  rnd_ctr = make_uint4( n, global_tile_id, iter, cathode_rnd_tag );
        const float4 norm    = zrandom::rand_norm4_f( rnd_ctr, rnd_key );

        ix[ np + n ] = make_int3( cell_x, cy, cz );
        x [ np + n ] = make_float3( px, dpcy * ( i1 + 0.5f ) - 0.5f, dpcz * ( i2 + 0.5f ) - 0.5f );
        u [ np + n ] = make_float3(
            ux + uth.x * norm.x,
                 uth.y * norm.y,
                 uth.z * norm.z
        );
    }

    // All threads have read tile_np[ tid ] before it is updated
    gpu::block::sync();

    if ( gpu::block::thread_rank() == 0 )
        part.tile_np[ tid ] = np + total;
}

/**
 * @brief Deposits the current of newly injected cathode particles
 *
 * Each new particle is assumed to have entered the box through the wall
 * (at the same y, z position) during this time step, and moved along x to
 * its injection position. Only J_x is deposited (same weights as
 * dep::dep_current_seg() in species.cu for a segment with constant y and z),
 * adding directly to global memory (device atomics).
 *
 * @note Launch with grid( local_ntiles.y, local_ntiles.z ) after
 *       cathode_inject(); the new particles are the last `np_tile` particles
 *       in each wall tile
 *
 * @tparam wall     Injection wall
 * @param part      Particle data
 * @param current   Electric current density
 * @param np_tile   Number of particles injected in each wall tile
 * @param qnx       Normalization value for J_x deposition, q dx / dt
 */
template< edge::pos wall >
__global__
void cathode_deposit(
    part3d::particles_view const part,
    grid::tiled3d_view<float3> current,
    int const np_tile, float const qnx )
{
    const uint3 ntiles     = part.local_ntiles;
    const int   tile_idx_x = ( wall == edge::lower ) ? 0 : ntiles.x - 1;
    const int   tile_idx_y = blockIdx.x;
    const int   tile_idx_z = blockIdx.y;
    const int   tid        = ( tile_idx_z * ntiles.y + tile_idx_y ) * ntiles.x + tile_idx_x;

    const int np     = part.tile_np[ tid ];
    const int offset = part.tile_offset[ tid ];

    int3   const * __restrict__ const ix = &part.ix[ offset ];
    float3 const * __restrict__ const x  = &part.x [ offset ];

    float3 * __restrict__ const J = current.tile_data( tile_idx_x, tile_idx_y, tile_idx_z );
    const int ystride = current.tile_ystride();
    const int zstride = current.tile_zstride();
    const int sy = 3 * ystride;
    const int sz = 3 * zstride;

    for( int i = np - np_tile + gpu::block::thread_rank(); i < np; i += gpu::block::num_threads() ) {
        const int3   c  = ix[i];
        const float3 x1 = x[i];

        // Entry point on the wall
        const float x0 = ( wall == edge::lower ) ? -0.5f : 0.5f;
        const float jx = qnx * ( x1.x - x0 );

        const float wy0 = 0.5f - x1.y;
        const float wy1 = 0.5f + x1.y;
        const float wz0 = 0.5f - x1.z;
        const float wz1 = 0.5f + x1.z;

        float * __restrict__ const Js = reinterpret_cast< float * >( & J[ c.x + c.y * ystride + c.z * zstride ] );

        gpu::device::atomic_fetch_add( & Js[  0 +  0 ], jx * wy0 * wz0 );
        gpu::device::atomic_fetch_add( & Js[  0 + sy ], jx * wy1 * wz0 );
        gpu::device::atomic_fetch_add( & Js[ sz +  0 ], jx * wy0 * wz1 );
        gpu::device::atomic_fetch_add( & Js[ sz + sy ], jx * wy1 * wz1 );
    }
}

} // namespace kernel

/**
 * @brief Checks that the field / current boundaries at the injection wall
 *        are compatible with an open (absorbing) species boundary
 *
 * The injection wall may be either open (emf / current bc::none) or a
 * conducting cathode (emf::bc::pec / current::bc::pec_absorbing).
 *
 * @note Calls util::fatal() otherwise.
 *
 * @param fld   EM fields (may be nullptr)
 * @param J     Electric current density
 */
void cathode::validate_fld_bc( emf const * const fld, current const & J ) const {

    // Check current bc
    auto const current_bc  = ( wall == edge::lower ) ? J.get_bc().x.lower : J.get_bc().x.upper;

    if ( current_bc != current::bc::none && current_bc != current::bc::pec_absorbing ) {
        util::fatal( "cathode " + name + ": the injection wall (x " + edge::name( wall ) + ")"
                         " requires a current::bc::none or current::bc::pec_absorbing boundary" );
    }

    // Check emf bc - must match current bc
    if ( fld != nullptr ) {
        auto const emf_bc  = ( wall == edge::lower ) ? fld -> get_bc().x.lower : fld -> get_bc().x.upper;
        auto const emf_req = ( current_bc == current::bc::none ) ? emf::bc::none : emf::bc::pec;
        if ( emf_bc != emf_req ) {
            util::fatal( "cathode " + name + ": the injection wall (x " + edge::name( wall ) + ")"
                        ": emf boundary does not match the current boundary" );
        }
    }
}

/**
 * @brief Total number of stream particles that have crossed the wall
 *        up to time t
 *
 * @param t             Simulation time
 * @return uint64_t     Number of particles (per ppc.y * ppc.z and per wall cell)
 */
uint64_t cathode::n_crossed( double const t ) const {
    double const t_on = std::max( start, 0.0 );
    double const D = vel * ( std::min( t, end ) - t_on ) / dx.x;
    return ( D > 0 ) ? static_cast<uint64_t>( std::floor( D * ppc.x + 0.5 ) ) : 0;
}

/**
 * @brief Sort particles over tiles, injecting new cathode particles
 *        if required
 *
 * @note Calls particles -> tile_sort() exactly once on every rank
 *
 * @param J     Current density to deposit the current of the injected
 *              particles to. Use nullptr to skip deposition.
 * @param bnd_checked   The particles leaving their tiles were tracked by the
 *              advance kernel (see species::push_move()), passed to
 *              tile_sort()
 */
void cathode::sort_inject( grid::tiled3d_vec3<float> * const J, bool const bnd_checked ) {

    // Particles are being advanced to t = (iter+1) * dt
    double const t1 = ( iter + 1 ) * dt;

    uint64_t const n_total = n_crossed( t1 );
    int const n_new = n_total - inj_count;

    // Distance from the wall of the first new particle (computed in double
    // precision, D grows with time)
    float d0 = 0;
    if ( n_new > 0 ) {
        double const D = vel * ( t1 - std::max( start, 0.0 ) ) / dx.x;
        d0 = D - ( inj_count + 0.5 ) / ppc.x;
    }

    // Counter is updated on all ranks
    inj_count = n_total;

    if ( n_new > 0 && particles -> parallel.on_edge( coord::cart3d::x, wall ) ) {

        auto const ntiles    = particles -> get_local_ntiles();
        auto const tile_dims = particles -> get_tile_dims();

        // Number of particles to inject per tile
        unsigned int const wall_tile_x = ( wall == edge::lower ) ? 0 : ntiles.x - 1;
        int const np_tile = tile_dims.y * tile_dims.z * ppc.y * ppc.z * n_new;
        int const nt = ntiles.x * ntiles.y * ntiles.z;

        dim3 const np_grid( ( nt + 255 ) / 256 );
        dim3 const np_block( 256 );
        kernel::cathode_np_inject <<< np_grid, np_block >>> (
            np_inj, ntiles, wall_tile_x, np_tile
        );

        // Sort particles according to tile, leaving room for new particles
        // (grows the particle buffers if required)
        particles -> tile_sort( *tmp, *sort, np_inj, bnd_checked );

        // Inject new particles
        uint2 const rnd_key = make_uint2( 12345 + id, 67890 );
        dim3 const grid( ntiles.y, ntiles.z );
        unsigned int nthreads = roundup<gpu::warp_size>( np_tile );
        if ( nthreads > 256 ) nthreads = 256;
        dim3 const block( nthreads );

        switch( wall ) {
        case edge::lower:
            kernel::cathode_inject< edge::lower > <<< grid, block >>> (
                particles -> view(), ppc, n_new, d0, ufl, uth, rnd_key, iter
            );
            break;
        case edge::upper:
            kernel::cathode_inject< edge::upper > <<< grid, block >>> (
                particles -> view(), ppc, n_new, d0, ufl, uth, rnd_key, iter
            );
            break;
        }

        // Deposit current of injected particles
        if ( J != nullptr && inj_current ) {
            float const qnx = q * dx.x / dt;

            switch( wall ) {
            case edge::lower:
                kernel::cathode_deposit< edge::lower > <<< grid, block >>> (
                    particles -> view(), J -> view(), np_tile, qnx
                );
                break;
            case edge::upper:
                kernel::cathode_deposit< edge::upper > <<< grid, block >>> (
                    particles -> view(), J -> view(), np_tile, qnx
                );
                break;
            }
        }

    } else {
        // Nothing to inject on this rank, just sort particles over tiles
        particles -> tile_sort( *tmp, *sort, nullptr, bnd_checked );
    }
}

/**
 * @brief Free stream particles 1 timestep and inject new particles
 *
 */
void cathode::advance() {

    // Advance positions
    move();

    // Process physical boundary conditions
    process_bc();

    // Sort particles according to tile and inject new particles (no current)
    sort_inject( nullptr );

    // Increase internal iteration number
    iter++;
}

/**
 * @brief Advance positions 1 timestep (no momentum update), deposit current
 *        and inject new particles
 *
 * @param current   Electric current density
 */
void cathode::advance( current & current ) {

    // Check current boundaries at the injection wall
    validate_fld_bc( nullptr, current );

    // Advance positions and deposit current
    move( * current.J );

    // Process physical boundary conditions
    process_bc();

    // Sort particles according to tile and inject new particles
    sort_inject( current.J.get() );

    // Increase internal iteration number
    iter++;
}

/**
 * @brief Advance particles 1 iteration, deposit current and inject new
 *        particles
 *
 * @param emf       EM fields
 * @param current   Electric current density
 */
void cathode::advance( emf const & emf, current & current ) {

    // Check field / current boundaries at the injection wall
    validate_fld_bc( &emf, current );

    // Advance momenta, advance positions and deposit current
    bool const checked = push_move( * emf.E, * emf.B, * current.J );

    // Process physical boundary conditions
    process_bc();

    // Sort particles according to tile and inject new particles
    sort_inject( current.J.get(), checked );

    // Increase internal iteration number
    iter++;
}

} // namespace em3d
