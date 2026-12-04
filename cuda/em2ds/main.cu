#include <iostream>

#include "core/gpu.cuh"
#include "grid/tiled2d.cuh"
#include "grid/tiled2d_vec3.cuh"

#include "util/term.hpp"
#include "util/complex.hpp"

#include "core/bounds.hpp"
#include "core/vec_types.cuh"
#include "grid/grid.cuh"

#include "em2ds.hpp"

namespace kernel {

__global__
void test_tiled( 
    grid::tiled2d_view<float> tiles,
    uint2 const ntiles )
{
    const uint2  tile_idx = { blockIdx.x, blockIdx.y };
    auto * const __restrict__ tile_data = tiles.tile_data( tile_idx );

    const float tile_val = tile_idx.y * ntiles.x + tile_idx.x;

    for( auto idx = gpu::block::thread_rank(); 
        idx < tiles.tile_dims.y * tiles.tile_dims.x; 
        idx += gpu::block::num_threads() ) {
        const auto iy = idx / tiles.tile_dims.x; 
        const auto ix = idx % tiles.tile_dims.x;
        tile_data[iy * tiles.tile_ystride() + ix] = tile_val;
    }
}

} // namespace kernel

void test_tiled_grid( ) {
    
    std::cout << ansi::bold;
    std::cout << "Running " << __func__ << "()...";
    std::cout << ansi::reset << std::endl;

    // Number of tiles
    const uint2 ntiles = { 4, 4 };
    //const uint2 ntiles = { 3, 2 };

    const uint2 tile_dims     = { 12, 12 };

    bounds_2d<unsigned int> gc;
    gc.x = {1,2};
    gc.y = {1,2};

    int2 periodic{1,1};

    grid::tiled2d<float> data( ntiles, tile_dims, gc, periodic );
    data.name = "Test grid";

    std::cout << "Setting values...\n";

    data.zero( );
//    data.set( 123.0 );

    dim3 grid( ntiles.x, ntiles.y );
    dim3 block( 64 );
    kernel::test_tiled <<< grid, block >>>
        (data.view(), ntiles );

    data.add_from_gc();
    data.copy_to_gc();

    for( auto i = 0; i < 10; i++) {
        data.x_shift_left( 1 );
    }

    data.kernel3_x( 1., 2., 1. );
    data.kernel3_y( 1., 2., 1. );

    std::cout << "Saving data...\n";

    data.save( "cuda/cuda.zdf" );
    gpu::device::check();

    std::cout << ansi::bold;
    std::cout << "Done!\n";
    std::cout << ansi::reset;
}

namespace kernel {

__global__
void test_vec3( 
    grid::tiled2d_vec3_view<float> tiles,
    uint2 const ntiles )
{
    const uint2  tile_idx = { blockIdx.x, blockIdx.y };
    auto * const __restrict__ tile_data = tiles.tile_data( tile_idx );

    const float tile_val = tile_idx.y * ntiles.x + tile_idx.x;

    for( auto idx = gpu::block::thread_rank(); 
        idx < tiles.tile_dims.y * tiles.tile_dims.x; 
        idx += gpu::block::num_threads() ) {
        const auto iy = idx / tiles.tile_dims.x; 
        const auto ix = idx % tiles.tile_dims.x;
        tile_data[iy * tiles.tile_ystride() + ix] = make_float3( 1 + tile_val, 2 + tile_val, 3 + tile_val );;
    }
}

}

void test_tiled_vec3_grid( ) {

    std::cout << ansi::bold;
    std::cout << "Running test_grid()\n";
    std::cout << ansi::reset;
    std::cout << "Declaring test_vec3grid<float> data...\n";

    const uint2 ntiles = { 8, 8 };
    const uint2 tile_dims = { 16,16 };
    
    bounds_2d<unsigned int> gc;
    gc.x = {1,2};
    gc.y = {1,2};

    int2 periodic{1,1};

    grid::tiled2d_vec3< float > data( ntiles, tile_dims, gc, periodic );

    // Set zero
    data.zero( );

    // Set constant
    // data.set( float3{1.0, 2.0, 3.0} );

/*
    // Set different value per tile
    dim3 grid( ntiles.x, ntiles.y );
    dim3 block( 64 );
    kernel::test_vec3 <<< grid, block >>>
        (data.view(), ntiles );
*/
    data.copy_to_gc( );

    data.add_from_gc( );
    data.copy_to_gc( );

    for( int i = 0; i < 5; i++ ) {
        data.x_shift_left( 1 );
    }

    data.kernel3_x( 1., 2., 1. );
    data.kernel3_y( 1., 2., 1. );

    std::cout << "Saving data...\n";

    data.save( fcomp::x, "cuda/cuda-vec3-x.zdf" );
    data.save( fcomp::y, "cuda/cuda-vec3-y.zdf" );
    data.save( fcomp::z, "cuda/cuda-vec3-z.zdf" );

    std::cout << ansi::bold;
    std::cout << "Done!\n";
    std::cout << ansi::reset;
}

namespace kernel {

/**
 * @brief Fills grid values for test_flat
 *
 * @note Must be called with <<< dims.y, threads per block >>>
 * 
 * @param buffer    Grid data
 * @param dims      Grid dimensions
 */
__global__
void test_flat( float * __restrict__ buffer, const uint2 dims ) {

    // Kernel must be called with one block per line
    const int iy = blockIdx.x;
    const int stridey = dims.x;

    for( int ix = gpu::block::thread_rank(); ix < int( dims.x ); ix += gpu::block::num_threads()) {
        buffer[ iy * stridey + ix ] = iy + ix;
    }
}


} // namespace kernel


void test_flat( ) {
    
    std::cout << ansi::bold;
    std::cout << "Running " << __func__ << "()...";
    std::cout << ansi::reset << std::endl;

    // Grid dimensions
    const uint2 dims = { 1024, 512 };

    grid::flat2d<float> data( dims );

    std::cout << "Setting values...\n";

    // data.zero( );
    // data.set( 1.0 );

    kernel::test_flat <<< dims.y, 64 >>> (
        & data.data()[ 0 ], dims
    );

    std::cout << "Saving data...\n";

    data.save( "cuda/flat.zdf" );

    std::cout << ansi::bold;
    std::cout << "Done!\n";
    std::cout << ansi::reset;
}

#include "grid/fft2d.cuh"

namespace kernel {
__global__
void test_fft_tile( grid::tiled2d_view<float> tiles ) {

    auto tx = blockIdx.x;
    auto ty = blockIdx.y;

    float * const __restrict__ tile_data = tiles.tile_data( tx, ty );
    
    unsigned int ix0 = tx * tiles.tile_dims.x;
    unsigned int iy0 = ty * tiles.tile_dims.y;
    
    for( auto idx = gpu::block::thread_rank(); 
        idx < tiles.tile_dims.y * tiles.tile_dims.x; 
        idx += gpu::block::num_threads() ) {
        const auto iy = idx / tiles.tile_dims.x; 
        const auto ix = idx % tiles.tile_dims.x;

        float x = ( ix0 + ix - 512.0f ) / 512.f;
        float y = ( iy0 + iy - 256.0f ) / 256.f;
        tile_data[ iy * tiles.tile_ystride() + ix ] = 
            exp( - (x*x)/0.001 - (y*y)/0.006 );
    }
}

} // namespace kernel

void test_fft_tile( ) {

    std::cout << ansi::bold;
    std::cout << "Running " << __func__ << "()...";
    std::cout << ansi::reset << std::endl;

    const uint2 dims = { 1024, 512 };
    const uint2 tile_dims = {16, 16 };

    bounds_2d<unsigned int> gc;
    gc.x = { 1, 2 };
    gc.y = { 1, 2 };

    // Input grid
    grid::tiled2d<float> data( 
        dims / tile_dims, 
        tile_dims, 
        gc, 
        make_int2( 1, 1 ) 
    );
    data.name = "Data";

    auto ntiles = data.get_grid_ntiles();

    dim3 grid( ntiles.x, ntiles.y );
    dim3 block( 64 );
    kernel::test_fft_tile <<< grid, block >>>
        (data.view() );

    data.save( "cuda/data.zdf");

    // Create R2C plan
    auto r2c_plan = grid::fft::r2c_plan( data );

    // Output grid
    auto cdata = r2c_plan.kspace_grid( );
    cdata.name = "transform";

    // Transform data
    r2c_plan.transform( cdata, data );

    // Save output
    grid::fft::kspace_save( cdata, "cuda/transform.zdf");

    data.set( 0 );


    auto c2r_plan = grid::fft::c2r_plan( data );

    c2r_plan.transform( data, cdata );

    data.name = "test";
    data.save( "cuda/test.zdf");

    std::cout << ansi::bold;
    std::cout << "Done!\n";
    std::cout << ansi::reset;
}

namespace kernel {
__global__
void set_charge( grid::tiled2d_view<float> tiles,
    const float2 dx, const float2 center, const float r )
{
    auto tile_dims = tiles.tile_dims;
    int tile_ystride = tiles.tile_ystride();

    const uint2  tile_idx = { blockIdx.x, blockIdx.y };
    auto * const __restrict__ tile_data = tiles.tile_data( tile_idx );

    unsigned int ix0 = tile_idx.x * tile_dims.x;
    unsigned int iy0 = tile_idx.y * tile_dims.y;
    
    for( auto idx = gpu::block::thread_rank(); 
        idx < tiles.tile_dims.y * tiles.tile_dims.x; 
        idx += gpu::block::num_threads() ) {
        const auto iy = idx / tiles.tile_dims.x; 
        const auto ix = idx % tiles.tile_dims.x;

        float x = ( ix0 + ix ) * dx.x;
        float y = ( iy0 + iy ) * dx.y;
        tile_data[ iy * tile_ystride + ix ] = (x-center.x)*(x-center.x) + (y-center.y) * (y-center.y) <= r*r;
    }
}

/**
 * @brief Solve Poisson equation in k-space (divide by k^2)
 * 
 * @note Must be called with <<< dims.y, threads per block >>>
 * 
 * @param potential     k-space data
 * @param dims          k-space grid dimensions
 * @param dk            k-space cell size
 */
__global__
void poisson( util::complex64 * potential, 
    const uint2 dims,
    const float2 dk )
{

    const int iy = blockIdx.x;

    for( int ix = gpu::block::thread_rank();
         ix < int( dims.x ); 
         ix += gpu::block::num_threads() ) {

        const float2 k = grid::fft::k( make_int2( ix, iy ), dims, dk );
        const float k2 = k.x*k.x + k.y*k.y;

        potential[ iy * dims.x + ix ] *= ((k2 > 0)? 1.f / k2 : 0.);

    }
}

} // namespace kernel

void test_poisson(){
    std::cout << ansi::bold;
    std::cout << "Running " << __func__ << "()...";
    std::cout << ansi::reset << std::endl;

    const float2 box{1.0, 1.0};

    const uint2 dims = { 1024, 1024 };
    const uint2 tile_dims = {16, 16 };

    const float2 dx{ box.x / dims.x, box.y / dims.y };

    bounds_2d<unsigned int> gc;
    gc.x = { 1, 2 };
    gc.y = { 1, 2 };

    // Input grid
    grid::tiled2d<float> charge( 
        dims / tile_dims, 
        tile_dims, 
        gc, 
        make_int2( 1, 1 ) 
    );
    charge.name = "charge";

    grid::tiled2d<float> potential( 
        dims / tile_dims, 
        tile_dims, 
        gc, 
        make_int2( 1, 1 ) 
    );
    potential.name = "potential";

    auto ntiles = charge.get_grid_ntiles();
    dim3 grid( ntiles.x, ntiles.y );
    dim3 block( 64 );
    kernel::set_charge <<< grid, block >>>
        ( charge.view(), dx, float2{ 0.25, 0.25 }, 0.1 );

    charge.save( "cuda/charge.zdf");

    // Create FFT plan
    auto r2c_plan = grid::fft::r2c_plan( charge );

    // Output grid
    auto fpotential = r2c_plan.kspace_grid( );

    // Transform data
    r2c_plan.transform( fpotential, charge );

    // Save F(charge)
    fpotential.name = "F(charge)";
    grid::fft::kspace_save( fpotential, "cuda/charge_k.zdf");

    kernel::poisson<<< fpotential.get_grid_dims().y, 64 >>> ( 
        reinterpret_cast< util::complex64 * > (fpotential.data()), 
        fpotential.get_grid_dims(),
        grid::fft::dk( box ) );

    fpotential.name = "F(potential)";
    grid::fft::kspace_save( fpotential, "cuda/potential_k.zdf" );

    // Save output
    auto c2r_plan = grid::fft::c2r_plan( charge );

    c2r_plan.transform( potential, fpotential );

    potential.save( "cuda/potential.zdf");

    std::cout << ansi::bold;
    std::cout << "Done!\n";
    std::cout << ansi::reset;
}

#include "emf.hpp"
#include "laser.hpp"

#include "util/timer.hpp"

void test_laser( ) {

    std::cout << ansi::bold;
    std::cout << "Running " << __func__ << "()...";
    std::cout << ansi::reset << std::endl;

    int2 periodic{1,1};

    uint2 ntiles{ 64, 16 };
    uint2 nx{ 16, 16 };

    float2 box{ 20.48, 25.6 };
    double dt{ 0.014 };

    std::cout << "Creating EMF object...\n";

    em2ds::emf emf( ntiles, nx, box, dt, periodic );

    auto save_emf = [ & emf ]( ) {
        emf.save( em2ds::emf::quantity::e, fcomp::x );
        emf.save( em2ds::emf::quantity::e, fcomp::y );
        emf.save( em2ds::emf::quantity::e, fcomp::z );

        emf.save( em2ds::emf::quantity::b, fcomp::x );
        emf.save( em2ds::emf::quantity::b, fcomp::y );
        emf.save( em2ds::emf::quantity::b, fcomp::z );

        emf.save( em2ds::emf::quantity::fet, fcomp::x );
        emf.save( em2ds::emf::quantity::fet, fcomp::y );
        emf.save( em2ds::emf::quantity::fet, fcomp::z );

        emf.save( em2ds::emf::quantity::fb, fcomp::x );
        emf.save( em2ds::emf::quantity::fb, fcomp::y );
        emf.save( em2ds::emf::quantity::fb, fcomp::z );

    };

/*
    em2ds::laser::plane_wave laser;
    laser.start = 10.2;
    laser.fwhm = 4.0;
    laser.a0 = 1.0;
    laser.omega0 = 10.0;
*/

    em2ds::laser::gaussian laser;
    laser.start = 10.2;
    laser.fwhm = 4.0;
    laser.a0 = 1.0;
    laser.omega0 = 10.0;
    laser.W0 = 1.5;
    laser.focus = 20.48;
    laser.axis = 12.8;
    
    laser.sin_pol = 0;
    laser.cos_pol = 1;

    std::cout << "Adding laser...\n";
    laser.add( emf );

    std::cout << "Saving initial fields...\n";
    save_emf();

    int niter = 20.48 / dt / 2;
    // int niter{ 10 };

    std::cout << "Starting test - " << niter << " iterations...\n";

    timer::clock t0("test");

    t0.start();

    for( int i = 0; i < niter; i ++) {
        emf.advance( );
    }

    t0.stop();
    
    save_emf();

    std::cout << niter << " iterations completed in " << t0 << '\n';

    std::cout << ansi::bold;
    std::cout << "Done!\n";
    std::cout << ansi::reset;

}

void test_inj( ) {

    std::cout << ansi::bold;
    std::cout << "Running " << __func__ << "()...";
    std::cout << ansi::reset << std::endl;

    int2 periodic{1,1};

    uint2 ntiles{ 4, 4 };
    uint2 nx{ 32, 32 };

    float2 box{ 12.8, 12.8 };

    auto dt = 0.99 * em2ds::courant( ntiles, nx, box );

    uint2 ppc{ 8, 8 };
    em2ds::species electrons( "electrons", -1.0f, ppc );

    std::cout << "Created species\n";

    // electrons.set_density(em2ds::density::step(coord::cart2d::x, 1.0, 5.0));
    // electrons.set_density(em2ds::density::slab(coord::cart2d::y, 1.0, 5.0, 8.0));
    electrons.set_density( em2ds::density::sphere( 1.0, float2{5.0, 7.0}, 2.0 ) );

    electrons.set_udist( em2ds::udist::thermal( float3{ 0.1, 0.2, 0.3 }, float3{1,0,0} ) );

    std::cout << "Initializing species...\n";

    electrons.initialize( box, ntiles, nx, dt, 0, periodic );

    std::cout << "Species initialized.\n";

    electrons.save_charge();

    electrons.save();
    electrons.save_phasespace(
        em2ds::phasespace::quantity::ux, float2{-1, 3}, 256,
        em2ds::phasespace::quantity::uz, float2{-1, 1}, 128
    );

    std::cout << ansi::bold;
    std::cout << __func__ << "() complete!\n";
    std::cout << ansi::reset;
}

void test_mov( ) {

    std::cout << ansi::bold;
    std::cout << "Running " << __func__ << "()...";
    std::cout << ansi::reset << std::endl;

    int2 periodic{1,1};

    uint2 ntiles{ 4, 4 };
    uint2 nx{ 32, 32 };

    float2 box{ 12.8, 12.8 };

    auto dt = 0.99 * em2ds::courant( ntiles, nx, box );

    uint2 ppc{ 8, 8 };
    em2ds::species electrons( "electrons", -1.0f, ppc );

    electrons.set_density( em2ds::density::sphere( 1.0, float2{2.1, 2.1}, 2.0 ) );
    electrons.set_udist( em2ds::udist::cold( float3{ -1, -2, -3 } ) );
    electrons.initialize( box, ntiles, nx, dt, 0, periodic );

    electrons.save_charge();
    electrons.save();

    int niter = 200; //200
    for( auto i = 0; i < niter; i ++ ) {
        auto np = electrons.total_np();
        std::cout << "i = " << i << ", total particles: " << np << '\n';
        electrons.advance();
    }

    electrons.save_charge();
    electrons.save();

    std::cout << ansi::bold;
    std::cout << __func__ << "() complete!\n";
    std::cout << ansi::reset;
}

void test_current_charge( ) {

    std::cout << ansi::bold;
    std::cout << "Running " << __func__ << "()...";
    std::cout << ansi::reset << std::endl;

    int2 periodic{1,1};

    uint2 ntiles{ 4, 4 };
    uint2 nx{ 32, 32 };

    float2 box{ 12.8, 12.8 };

    auto dt = 0.99 * em2ds::courant( ntiles, nx, box );

    uint2 ppc{ 8, 8 };
    em2ds::species electrons( "electrons", -1.0f, ppc );

    electrons.set_density( em2ds::density::sphere( 1.0, float2{6.4, 6.4}, 5.0 ) );
    electrons.set_udist( em2ds::udist::cold( float3{ 1, 2, 3 } ) );

    electrons.initialize( box, ntiles, nx, dt, 0, periodic );

    em2ds::current current( ntiles, nx, box, dt, periodic );
    em2ds::charge charge( ntiles, nx, box, dt, periodic );

    electrons.advance( current, charge );

    current.advance( );
    current.save( em2ds::current::quantity::j, fcomp::x );
    current.save( em2ds::current::quantity::j, fcomp::y );
    current.save( em2ds::current::quantity::j, fcomp::z );
    current.save( em2ds::current::quantity::fj, fcomp::x );
    current.save( em2ds::current::quantity::fj, fcomp::y );
    current.save( em2ds::current::quantity::fj, fcomp::z );

    charge.advance();
    charge.save( em2ds::charge::quantity::rho );
    charge.save( em2ds::charge::quantity::frho );

    std::cout << ansi::bold;
    std::cout << __func__ << "() complete!\n";
    std::cout << ansi::reset;
}


void test_weibel( )
{
   
    std::cout << ansi::bold;
    std::cout << "Running " << __func__ << "()...";
    std::cout << ansi::reset << std::endl;

    // Create simulation box
    uint2 ntiles{16, 16};
    uint2 tile_dims{32, 32};                                                                                                                                                                     
    float2 box = {tile_dims.x * ntiles.x * 0.1f, tile_dims.y * ntiles.y * 0.1f};
    float dt = 0.07;
                                        
    em2ds::simulation sim( ntiles, tile_dims, box, dt );
                            
    uint2 ppc{4, 4};

    em2ds::species electrons("electrons", -1.0f, ppc);
    electrons.set_udist(
        em2ds::udist::thermal_corr( 
            float3{ 0.1, 0.1, 0.1 },
            float3{ 0, 0, 0.6 }
        )
    );
    // electrons.push_type = em2ds::species::pusher::euler;

    sim.add_species( electrons );

    em2ds::species positrons("positrons", +1.0f, ppc);
    positrons.set_udist(
        em2ds::udist::thermal_corr( 
            float3{ 0.1, 0.1, 0.1 },
            float3{ 0, 0, -0.6 }
        )
    );
    positrons.push_type = em2ds::species::pusher::euler;

    sim.add_species( positrons );

#if 1
    // Lambda function for diagnostic output
    auto diag = [ & ]( ) {
        sim.emf.save(em2ds::emf::quantity::b, fcomp::x);
        sim.emf.save(em2ds::emf::quantity::b, fcomp::y);
        sim.emf.save(em2ds::emf::quantity::b, fcomp::z);

        electrons.save_charge();
        positrons.save_charge();

        electrons.save_phasespace(
            em2ds::phasespace::quantity::ux, float2{-2, 2}, 256,
            em2ds::phasespace::quantity::uy, float2{-2, 2}, 256
        );

        sim.energy_info();
    };
#else
    // Disable diagnostic output
    auto diag = [] () {};
#endif

    // Run simulation    
    int const imax = 500;
        
    std::cout << "Running large Weibel test up to n = " << imax << "...\n";
                
    timer::clock timer;
                  
    timer.start();

    while (sim.get_iter() < imax)
    {     
        if ( sim.get_iter() % 50 == 0 ) {
            diag();
            std::cout << "i = " << sim.get_iter() << '\n';    
        }       
        sim.advance();
    }

    timer.stop();

    diag();

    auto nmove = sim.get_nmove();
    std::cout << "simulation complete at i = " << sim.get_iter() << '\n';
    auto time = timer.elapsed(timer::units::s);
    std::cout << "Elapsed time: " << time << " s\n";
    auto perf = nmove / time / 1.e9;
    std::cout << "Performance : " << perf << " GPart/s\n";
}

int main( int argc, char *argv[] ) {

    // Initialize FFT library
    grid::fft::init();

    em2ds::sys_info();

    // test_tiled_grid();
    // test_tiled_vec3_grid();
    // test_flat();

    // test_fft_tile();
    // test_poisson();
    // test_laser();

    // test_inj();
    // test_mov();
    // test_current_charge();

    test_weibel();

    grid::fft::cleanup();
}
