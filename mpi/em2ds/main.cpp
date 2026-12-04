#include <iostream>
#include <string>

#include "em2ds.hpp"
#include "util/term.hpp"

#include "core/bounds.hpp"
#include "grid/grid.hpp"

#include "util/complex.hpp"

using complex_t = util::complex<float>;

void test_tiled_grid( ) {
    
    if ( mpi::root() ) {
        std::cout << ansi::bold;
        std::cout << "Running " << __func__ << "()...";
        std::cout << ansi::reset << std::endl;
    }

    // Parallel partition
    uint2 partition = make_uint2( 2, 2 );

    // Global number of tiles
    // const uint2 global_ntiles = { 4, 4 };
    const uint2 global_ntiles = { 3, 2 };


    // const uint2 tile_dims     = { 12, 12 };
    const uint2 tile_dims     = { 11, 17 };

    bounds_2d<unsigned int> gc;
    gc.x = {1,2};
    gc.y = {1,2};

    mpi::cart2d parallel( partition );

    grid::tiled2d<float> data( global_ntiles, tile_dims, gc, parallel );

    // Get local number of tiles
    const auto ntiles   = data.get_local_ntiles();

    const uint2 local_tile_start = data.get_local_tile_start();

    if ( mpi::root() ) {
        std::cout << "Setting values...\n";
    }

    data.zero( );
    data.set( 1.0 );

    #pragma omp parallel for
    for( unsigned int tid = 0; tid < ntiles.y * ntiles.x; tid++ ) {
        const uint2 tile_idx = { tid % ntiles.x, tid / ntiles.x  };
        float * const __restrict__ tile_data = data.tile_data(tid);

        const auto   tile_val = ( local_tile_start.y + tile_idx.y ) * global_ntiles.x + ( local_tile_start.x + tile_idx.x );

        for( unsigned int idx = 0; idx < tile_dims.y * tile_dims.x; idx ++ ) {
            const auto ix = idx % tile_dims.x;
            const auto iy = idx / tile_dims.x; 
            tile_data[iy * data.tile_ext_dims.x + ix] = tile_val;
        }
    }
    
    data.add_from_gc();
    data.copy_to_gc();

    for( auto i = 0; i < 5; i++)
       data.x_shift_left( 1 );

    data.kernel3_x( 1., 2., 1. );
    data.kernel3_y( 1., 2., 1. );

    parallel.barrier();
    if ( mpi::root() )
        std::cout << "Saving data...\n";

    data.save( "mpi/mpi.zdf" );

    if ( mpi::root() ) {
        std::cout << ansi::bold;
        std::cout << "Done!\n";
        std::cout << ansi::reset;
    }      
}

void test_tiled_vec3_grid( ) {

    if ( mpi::root() ) {
        std::cout << ansi::bold;
        std::cout << "Running test_grid()\n";
        std::cout << ansi::reset;
        std::cout << "Declaring test_vec3grid<float> data...\n";
    }

    // Parallel partition
    uint2 partition = make_uint2( 2, 2 );

    const uint2 global_ntiles = { 8, 8 };
    const uint2 tile_dims = { 16,16 };
    
    bounds_2d<unsigned int> gc;
    gc.x = {1,2};
    gc.y = {1,2};

    mpi::cart2d parallel( partition );

    grid::tiled2d_vec3< float > data( global_ntiles, tile_dims, gc, parallel );

    // Get local number of tiles
    const auto local_ntiles = data.get_local_ntiles();

    uint2 const local_tile_start = data.get_local_tile_start();

    // Set zero
    // data.zero( );

    // Set constant
    // data.set( float3{1.0, 2.0, 3.0} );

    // Set different value per tile
    #pragma omp parallel for
    for( unsigned int tid = 0; tid < local_ntiles.y * local_ntiles.x; tid++ ) {
        const uint2 tile_idx = { tid % local_ntiles.x, tid / local_ntiles.x  };
        auto * const __restrict__ tile_data = data.tile_data( tid );

        const auto   tile_val = ( local_tile_start.y + tile_idx.y ) * global_ntiles.x + ( local_tile_start.x + tile_idx.x );

        for( unsigned int idx = 0; idx < tile_dims.y * tile_dims.x; idx += 1 ) {
            const auto iy = idx / tile_dims.x; 
            const auto ix = idx % tile_dims.x;
            tile_data[iy * data.tile_ext_dims.x + ix] = make_float3( 1 + tile_val, 2 + tile_val, 3 + tile_val );
        }
    }
    data.copy_to_gc( );

    data.add_from_gc( );
    data.copy_to_gc( );

    for( int i = 0; i < 5; i++ ) {
        data.x_shift_left( 1 );
    }

    data.kernel3_x( 1., 2., 1. );
    data.kernel3_y( 1., 2., 1. );

    if ( mpi::root() )
        std::cout << "Saving data...\n";

    data.save( fcomp::x, "mpi/mpi-vec3-x.zdf" );
    data.save( fcomp::y, "mpi/mpi-vec3-y.zdf" );
    data.save( fcomp::z, "mpi/mpi-vec3-z.zdf" );

    if ( mpi::root() ) {
        std::cout << ansi::bold;
        std::cout << "Done!\n";
        std::cout << ansi::reset;
    }
}

void test_halo( ) {
    
    if ( mpi::root() ) {
        std::cout << ansi::bold;
        std::cout << "Running " << __func__ << "()...";
        std::cout << ansi::reset << std::endl;
    }

    // Parallel partition
    uint2 partition = make_uint2( 2, 2 );

    // Global grid dimensions
    const uint2 global_dims = { 1024, 512 };

    // Guard cells
    bounds_2d<unsigned int> gc;
    gc.x = {1,2};
    gc.y = {3,4};

    mpi::cart2d parallel( partition );

    grid::halo2d<float> data( global_dims, gc, parallel );

    const auto local_dims = data.get_local_dims();
    mpi::cout << "local dims: " << local_dims << '\n';
    parallel.barrier();

    const auto local_start  = data.get_local_start();
    mpi::cout << "local start: " << local_start << '\n';

    if ( mpi::root() ) {
        std::cout << "Setting values...\n";
    }

    data.zero( );

    //    data.set( 1.0 );

    auto stridey = data.get_local_ext_dims().x;
    auto * __restrict__ buffer = & data.data()[ data.get_offset() ];
    for( int iy = 0; iy < static_cast<int>(local_dims.y); iy++ ) {
        for( int ix = 0; ix < static_cast<int>(local_dims.x); ix++ ) {
            buffer[ iy * stridey + ix ] = (local_start.y + iy ) + (local_start.x + ix );
        }
    }
    data.copy_to_gc();

    data.add_from_gc();
    data.copy_to_gc();

    for( auto i = 0; i < 5; i++)
       data.x_shift_left( 1 );

    // data.kernel3_x( 1., 2., 1. );
    data.kernel3_y( 1., 2., 1. );

    parallel.barrier();
    if ( mpi::root() )
        std::cout << "Saving data...\n";

    data.save( "mpi/mpi.zdf" );

    if ( mpi::root() ) {
        std::cout << ansi::bold;
        std::cout << "Done!\n";
        std::cout << ansi::reset;
    }      
}

void test_flat( ) {
    
    if ( mpi::root() ) {
        std::cout << ansi::bold;
        std::cout << "Running " << __func__ << "()...";
        std::cout << ansi::reset << std::endl;
    }

    // Parallel partition
    uint2 partition = make_uint2( 2, 2 );

    // Global grid dimensions
    const uint2 global_dims = { 1024, 512 };

    // Guard cells
    bounds_2d<unsigned int> gc;
    gc.x = {1,2};
    gc.y = {3,4};

    mpi::cart2d parallel( partition );

    grid::flat2d<float> data( global_dims, parallel );

    const auto local_dims = data.get_local_dims();
    mpi::cout << "local dims: " << local_dims << '\n';
    parallel.barrier();

    const auto local_start  = data.get_local_start();
    mpi::cout << "local pos: " << local_start << '\n';

    if ( mpi::root() ) {
        std::cout << "Setting values...\n";
    }

    data.zero( );

    //    data.set( 1.0 );

    auto stridey = data.get_local_dims().x;
    auto * __restrict__ buffer = & data.data()[ 0 ];
    for( int iy = 0; iy < static_cast<int>(local_dims.y); iy++ ) {
        for( int ix = 0; ix < static_cast<int>(local_dims.x); ix++ ) {
            buffer[ iy * stridey + ix ] = (local_start.y + iy ) + (local_start.x + ix );
        }
    }

    parallel.barrier();
    if ( mpi::root() )
        std::cout << "Saving data...\n";

    data.save( "mpi/mpi.zdf" );

    if ( mpi::root() ) {
        std::cout << ansi::bold;
        std::cout << "Done!\n";
        std::cout << ansi::reset;
    }      
}

void test_fft_tile( ) {

    if ( mpi::root() ) {
        std::cout << ansi::bold;
        std::cout << "Running " << __func__ << "()...";
        std::cout << ansi::reset << std::endl;
    }

    mpi::cart2d parallel( uint2 { 1, 4 } );
    const uint2 global_dims = { 1024, 512 };
    const uint2 tile_dims = {16, 16 };

    bounds_2d<unsigned int> gc;
    gc.x = { 1, 2 };
    gc.y = { 1, 2 };

    // Input grid
    grid::tiled2d<float> data( 
        global_dims / tile_dims, 
        tile_dims, 
        gc, 
        parallel 
    );
    data.name = "Data";

    auto local_ntiles = data.get_local_ntiles();
    auto stridey = data.tile_ext_dims.x;

    auto tile_start = data.get_local_tile_start();

    #pragma omp parallel for collapse(2)
    for( unsigned int ty = 0; ty < local_ntiles.y; ty++ ) {
        for( unsigned int tx = 0; tx < local_ntiles.x; tx++ ) {
            float * const __restrict__ tile_data = data.tile_data(tx,ty);

            unsigned int ix0 = ( tile_start.x + tx ) * tile_dims.x;
            unsigned int iy0 = ( tile_start.y + ty ) * tile_dims.y;
            
            for( int iy = 0; iy < static_cast<int>(tile_dims.y); iy++ ) {
                for( int ix = 0; ix < static_cast<int>(tile_dims.x); ix++ ) {
                    float x = ( ix0 + ix - 512.0f ) / 512.f;
                    float y = ( iy0 + iy - 256.0f ) / 256.f;
                    tile_data[ iy * stridey + ix ] = std::exp( - (x*x)/0.001 - (y*y)/0.006 );
                }
            }
        }
    }

    data.save( "mpi/data.zdf");

    // Create FFT plan
    auto r2c_plan = grid::fft::r2c_plan( data );

    // Output grid
    auto cdata = r2c_plan.kspace_grid();
    cdata.name = "transform";

    // Transform data
    r2c_plan.transform( cdata, data );

    // Save output
    cdata.save( "mpi/transform.zdf");

    data.set( 0 );

    auto c2r_plan = grid::fft::c2r_plan( data );

    c2r_plan.transform( data, cdata );

    data.name = "test";
    data.save( "mpi/test.zdf");

    if ( mpi::root() ) {
        std::cout << ansi::bold;
        std::cout << "Done!\n";
        std::cout << ansi::reset;
    }
}

void set_charge( grid::tiled2d<float> & charge, const float2 dx, const float2 center, const float r )
{
    auto local_ntiles = charge.get_local_ntiles();
    auto tile_start = charge.get_local_tile_start();
    auto tile_dims = charge.tile_dims;

    int stridey = charge.tile_ext_dims.x;
    
    #pragma omp parallel for collapse(2)
    for( unsigned int ty = 0; ty < local_ntiles.y; ty++ ) {
        for( unsigned int tx = 0; tx < local_ntiles.x; tx++ ) {
            float * const __restrict__ tile_data = charge.tile_data(tx,ty);

            unsigned int ix0 = ( tile_start.x + tx ) * tile_dims.x;
            unsigned int iy0 = ( tile_start.y + ty ) * tile_dims.y;
            
            for( int iy = 0; iy < static_cast<int>(tile_dims.y); iy++ ) {
                for( int ix = 0; ix < static_cast<int>(tile_dims.x); ix++ ) {
                    float x = ( ix0 + ix ) * dx.x;
                    float y = ( iy0 + iy ) * dx.y;
                    tile_data[ iy * stridey + ix ] = (x-center.x)*(x-center.x) + (y-center.y) * (y-center.y) <= r*r;
                }
            }
        }
    }
}

void poisson( grid::flat2d<complex_t> & potential, const float2 dk )
{
    auto start  = potential.get_local_start();
    auto dims   = potential.get_local_dims();
    auto global = potential.get_global_dims();

    #pragma omp parallel for
    for( unsigned idx = 0; idx < dims.y * dims.x; idx ++ ) {
        const int ix = start.x + idx % dims.x;
        const int iy = start.y + idx / dims.x;

        // Note that ky is along the x direction, and kx is along the y direction
        const float ky = (( 2 * ix < int(global.x) ) ? ix : ( ix - int(global.x) ) ) * dk.y;
        const float kx = iy * dk.x;

        const float k2 = kx*kx + ky*ky;

        potential.data()[ idx ] *= ((k2 > 0)? 1.f / k2 : 0.);
    }

}

void test_poisson(){
    if ( mpi::root() ) {
        std::cout << ansi::bold;
        std::cout << "Running " << __func__ << "()...";
        std::cout << ansi::reset << std::endl;
    }

    const float2 box{1.0, 1.0};

    mpi::cart2d parallel( uint2 { 1, 4 } );
    const uint2 global_dims = { 1024, 1024 };
    const uint2 tile_dims = {16, 16 };

    const float2 dx{ box.x / global_dims.x, box.y / global_dims.y };

    bounds_2d<unsigned int> gc;
    gc.x = { 1, 2 };
    gc.y = { 1, 2 };

    // Input grid
    grid::tiled2d<float> charge( 
        global_dims / tile_dims, 
        tile_dims, 
        gc, 
        parallel 
    );
    charge.name = "charge";

    grid::tiled2d<float> potential( 
        global_dims / tile_dims, 
        tile_dims, 
        gc, 
        parallel 
    );
    charge.name = "potential";

    set_charge ( charge, dx, float2{ 0.25, 0.25 }, 0.1 );

    charge.save( "mpi/charge.zdf");

    // Create FFT plan
    auto r2c_plan = grid::fft::r2c_plan( charge );

    // Output grid
    auto fpotential = r2c_plan.kspace_grid();
    
    // Transform data
    r2c_plan.transform( fpotential, charge );

    // Save F(charge)
    fpotential.name = "F(charge)";
    fpotential.save( "mpi/charge_k.zdf");

    poisson( fpotential, grid::fft::dk( box ) );

    fpotential.name = "F(potential)";
    fpotential.save( "mpi/potential_k.zdf" );

    // Save output
    auto c2r_plan = grid::fft::c2r_plan( charge );

    c2r_plan.transform( potential, fpotential );

    potential.save( "mpi/potential.zdf");

    if ( mpi::root() ) {
        std::cout << ansi::bold;
        std::cout << "Done!\n";
        std::cout << ansi::reset;
    }
}

#include "emf.hpp"
#include "laser.hpp"

#include "util/timer.hpp"

void test_laser( ) {

    if ( mpi::root() ) {
        std::cout << ansi::bold;
        std::cout << "Running " << __func__ << "()...";
        std::cout << ansi::reset << std::endl;
    }

    mpi::cart2d parallel( uint2 { 1, 4 } );

    uint2 ntiles{ 64, 16 };
    uint2 nx{ 16, 16 };

    float2 box{ 20.48, 25.6 };
    double dt{ 0.014 };

    if ( mpi::root() ) std::cout << "Creating EMF object...\n";

    em2ds::emf emf( ntiles, nx, box, dt, parallel );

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

    if ( mpi::root() ) std::cout << "Adding laser...\n";
    laser.add( emf );

    if ( mpi::root() ) std::cout << "Saving initial fields...\n";
    save_emf();

    int niter = 20.48 / dt / 2;
    // int niter{ 10 };

    if ( mpi::root() ) std::cout << "Starting test - " << niter << " iterations...\n";

    timer::clock t0("test");

    t0.start();

    for( int i = 0; i < niter; i ++) {
        emf.advance( );
    }

    t0.stop();
    
    save_emf();

    if ( mpi::root() ) {
        t0.report( std::to_string(niter) + " iterations.");
        std::cout << ansi::bold;
        std::cout << "Done!\n";
        std::cout << ansi::reset;
    }

}

void test_inj( ) {

    if ( mpi::root() ) {
        std::cout << ansi::bold;
        std::cout << "Running " << __func__ << "()...";
        std::cout << ansi::reset << std::endl;
    }

    // Parallel partition
    uint2 partition = make_uint2( 2, 2 );

    mpi::cart2d parallel( partition );

    uint2 ntiles{ 4, 4 };
    uint2 nx{ 32, 32 };

    float2 box{ 12.8, 12.8 };

    auto dt = 0.99 * em2ds::courant( ntiles, nx, box );

    uint2 ppc{ 8, 8 };
    em2ds::species electrons( "electrons", -1.0f, ppc );

    parallel.barrier();
    if ( mpi::root() ) std::cout << "Created species\n";

    //electrons.set_density(em2ds::density::step(coord::cart2d::x, 1.0, 5.0));
    // electrons.set_density(em2ds::density::slab(coord::cart2d::y, 1.0, 5.0, 8.0));
    electrons.set_density( em2ds::density::sphere( 1.0, float2{5.0, 7.0}, 2.0 ) );

    parallel.barrier();
    if ( mpi::root() ) std::cout << "Density set\n";

    electrons.set_udist( em2ds::udist::thermal( float3{ 0.1, 0.2, 0.3 }, float3{1,0,0} ) );

    electrons.initialize( box, ntiles, nx, dt, 0, parallel );

    electrons.save_charge();
    electrons.save();
    electrons.save_phasespace(
        em2ds::phasespace::quantity::ux, float2{-1, 3}, 256,
        em2ds::phasespace::quantity::uz, float2{-1, 1}, 128
    );

    parallel.barrier();
    if ( mpi::root() ) {
        std::cout << ansi::bold;
        std::cout << __func__ << "() complete!\n";
        std::cout << ansi::reset;
    }
}

void test_mov( ) {

    if ( mpi::root() ) {
        std::cout << ansi::bold;
        std::cout << "Running " << __func__ << "()...";
        std::cout << ansi::reset << std::endl;
    }

    // Parallel partition
    uint2 partition = make_uint2( 2, 2 );

    mpi::cart2d parallel( partition );

    uint2 ntiles{ 4, 4 };
    uint2 nx{ 32, 32 };

    float2 box{ 12.8, 12.8 };

    auto dt = 0.99 * em2ds::courant( ntiles, nx, box );

    uint2 ppc{ 8, 8 };
    em2ds::species electrons( "electrons", -1.0f, ppc );

    electrons.set_density( em2ds::density::sphere( 1.0, float2{2.1, 2.1}, 2.0 ) );
    electrons.set_udist( em2ds::udist::cold( float3{ -1, -2, -3 } ) );
    electrons.initialize( box, ntiles, nx, dt, 0, parallel );

    electrons.save_charge();
    electrons.save();

    int niter = 200; //200
    for( auto i = 0; i < niter; i ++ ) {
        auto global_np = electrons.global_np();
        if ( parallel.root() ) std::cout << "i = " << i << ", total particles: " << global_np << '\n';
        electrons.advance();
    }

    electrons.save_charge();
    electrons.save();

    parallel.barrier();
    if ( mpi::root() ) {
        std::cout << ansi::bold;
        std::cout << __func__ << "() complete!\n";
        std::cout << ansi::reset;
    }
}

void test_current_charge( ) {

    if ( mpi::root() ) {
        std::cout << ansi::bold;
        std::cout << "Running " << __func__ << "()...";
        std::cout << ansi::reset << std::endl;
    }

    // Parallel partition
    uint2 partition = make_uint2( 1, 4 );

    mpi::cart2d parallel( partition );

    uint2 ntiles{ 4, 4 };
    uint2 nx{ 32, 32 };

    float2 box{ 12.8, 12.8 };

    auto dt = 0.99 * em2ds::courant( ntiles, nx, box );

    uint2 ppc{ 8, 8 };
    em2ds::species electrons( "electrons", -1.0f, ppc );

    electrons.set_density( em2ds::density::sphere( 1.0, float2{6.4, 6.4}, 5.0 ) );
    electrons.set_udist( em2ds::udist::cold( float3{ 1, 2, 3 } ) );

    electrons.initialize( box, ntiles, nx, dt, 0, parallel );

    em2ds::current current( ntiles, nx, box, dt, parallel );
    em2ds::charge charge( ntiles, nx, box, dt, parallel );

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

    parallel.barrier();
    if ( mpi::root() ) {
        std::cout << ansi::bold;
        std::cout << __func__ << "() complete!\n";
        std::cout << ansi::reset;
    }
}

void test_weibel( )
{
   
    if ( mpi::root() ) {
        std::cout << ansi::bold;
        std::cout << "Running " << __func__ << "()...";
        std::cout << ansi::reset << std::endl;
    }

    // Parallel partition, must be 1 along x
    // uint2 partition = make_uint2( 1, 1 );
    uint2 partition = make_uint2( 1, 2 );

    // Create simulation box
    uint2 ntiles{16, 16};
    uint2 tile_dims{32, 32};
    float2 box = {tile_dims.x * ntiles.x * 0.1f, tile_dims.y * ntiles.y * 0.1f};
    float dt = 0.07;
                                        
    em2ds::simulation sim( ntiles, tile_dims, box, dt, partition );
                            
    uint2 ppc{4, 4};

    em2ds::species electrons("electrons", -1.0f, ppc);
    electrons.set_udist(
        em2ds::udist::thermal_corr( 
            float3{ 0.1, 0.1, 0.1 },
            float3{ 0, 0, 0.6 }
        )
    );
    electrons.push_type = em2ds::species::pusher::euler;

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

#if 0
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
    auto diag = [ ]( ) {};
#endif

    // Run simulation    
    int const imax = 500;
        
    if ( sim.parallel.root() )
        std::cout << "Running large Weibel test up to n = " << imax << "...\n";
                
    timer::clock timer;
                  
    timer.start();

    while (sim.get_iter() < imax)
    {     
        if ( sim.get_iter() % 50 == 0 ) {
            diag();
            if ( sim.parallel.root() ) 
                std::cout << "i = " << sim.get_iter() << '\n';    
        }       
        sim.advance();
    }

    timer.stop();

    diag();

    auto nmove = sim.get_nmove();
    if ( sim.parallel.root() ) {
        std::cout << "simulation complete at i = " << sim.get_iter() << '\n';
        auto time = timer.elapsed(timer::units::s);
        std::cout << "Elapsed time: " << time << " s\n";
        auto perf = nmove / time / 1.e9;
        std::cerr << "Performance : " << perf << " GPart/s\n";
    }                  
}

int main( int argc, char *argv[] ) {

    // Initialize the MPI environment
    mpi::init( & argc, & argv );

    // Initialize SIMD support
    simd::init();

    // Initialize FFT library
    grid::fft::init();

    em2ds::sys_info();

    // test_tiled_grid();
    // test_tiled_vec3_grid();
    // test_halo();
    // test_flat();

    // test_fft_tile();
    // test_poisson();
    //test_laser();

    // test_inj();
    // test_mov();
    // test_current_charge();
    test_weibel();

    grid::fft::cleanup();

    // Finalize the MPI environment
    mpi::finalize();

}