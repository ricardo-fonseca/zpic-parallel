/**
 * @file lwfa.cpp
 * @brief Laser wakefield acceleration in 3D, with a moving window
 *
 * A laser pulse propagates along x into a uniform plasma. The simulation uses
 * normalized units: densities are normalized to the plasma density n0, times
 * to 1/w_p, and lengths to c/w_p.
 *
 * Build and run (from any folder):
 *
 *      zpicc em3d lwfa.cpp
 *      ./lwfa -h                       # list the parameters
 *      ./lwfa a0=3 tmax=40
 *      mpirun -np 4 ./lwfa -p 1,2,2    # on 4 GPUs
 *
 * The output files are saved in the current folder.
 */

#include <iostream>

#include "em3d.hpp"
#include "laser.hpp"
#include "zpic.hpp"

int main( int argc, char * argv[] ) {

    // Simulation parameters: name, default value, description
    zpic::param.add( "a0",      2.0, "Laser normalized peak vector potential" );
    zpic::param.add( "omega0", 10.0, "Laser frequency [w_p]" );
    zpic::param.add( "fwhm",    2.0, "Laser pulse length, FWHM [c/w_p]" );
    zpic::param.add( "W0",      4.0, "Laser spot size at the focus [c/w_p]" );
    zpic::param.add( "nx",      512, "Number of cells along x, multiple of 16" );
    zpic::param.add( "ny",      128, "Number of cells along y, multiple of 8" );
    zpic::param.add( "nz",      128, "Number of cells along z, multiple of 8" );
    zpic::param.add( "tmax",  61.44, "Simulation time [1/w_p]" );
    zpic::param.add( "ndump",   200, "Iterations between diagnostics, 0 for none" );

    zpic::init( argc, argv );

    // Simulation box, divided in tiles
    uint3 const cells     = make_uint3( zpic::param.get( "nx" ), zpic::param.get( "ny" ), zpic::param.get( "nz" ) );
    uint3 const tile_dims = make_uint3( 16, 8, 8 );
    if ( cells.x % tile_dims.x || cells.y % tile_dims.y || cells.z % tile_dims.z ) {
        util::fatal( "the number of cells must be a multiple of the tile size (16,8,8)" );
    }
    uint3  const ntiles = make_uint3( cells.x / tile_dims.x, cells.y / tile_dims.y, cells.z / tile_dims.z );
    float3 const dx     = make_float3( 0.04, 0.2, 0.2 );
    float3 const box    = make_float3( cells.x * dx.x, cells.y * dx.y, cells.z * dx.z );
    double const dt     = 0.99 * em3d::simulation::courant( dx );

    // Moving window along x, periodic along y and z
    em3d::simulation sim( ntiles, tile_dims, box, dt, zpic::partition(),
        { .x = axis_type::moving_window, .y = axis_type::periodic, .z = axis_type::periodic } );

    // Current filter
    sim.current.set_filter( em3d::filter::compensated( em3d::filter::axis::x, 4 ) );

    // Background plasma, with 2 x 2 x 2 particles per cell, starting in front
    // of the laser
    float const x_plasma = box.x - 0.25;
    em3d::species electrons( "electrons", -1.0f, make_uint3( 2, 2, 2 ) );
    electrons.set_density( em3d::density::step( coord::cart3d::x, 1.0, x_plasma ) );
    sim.add_species( electrons );

    // Laser pulse
    em3d::laser::gaussian laser;
    laser.start   = x_plasma;
    laser.fwhm    = zpic::param.get( "fwhm" );
    laser.a0      = zpic::param.get( "a0" );
    laser.omega0  = zpic::param.get( "omega0" );
    laser.W0      = zpic::param.get( "W0" );
    laser.focus   = box.x;
    laser.axis    = make_float2( box.y / 2, box.z / 2 );
    laser.sin_pol = 1;
    laser.cos_pol = 0;
    laser.add( sim.emf );

    sim.init();

    // Diagnostics
    auto const diag = [ & ]() {
        sim.emf.save( em3d::emf::quantity::e, fcomp::x );
        sim.emf.save( em3d::emf::quantity::e, fcomp::z );
        sim.current.save( fcomp::x );
        electrons.save_charge();
        electrons.save_phasespace(
            em3d::phasespace::quantity::x,  make_float2( 0, box.x ), cells.x,
            em3d::phasespace::quantity::ux, make_float2( -2, 10 ), 256
        );
    };

    // Run the simulation
    int const nmax  = zpic::param.get<double>( "tmax" ) / dt;
    int const ndump = zpic::param.get( "ndump" );
    if ( mpi::root() ) std::cout << "Running " << nmax << " iterations, dt = " << dt << std::endl;

    for ( int n = 0; n < nmax; n++ ) {
        if ( ndump > 0 && n % ndump == 0 ) diag();
        // The energy is only calculated in the last iteration
        sim.advance( n == nmax - 1 );
    }

    if ( ndump > 0 ) diag();
    if ( nmax > 0 ) sim.energy_info();

    if ( mpi::root() ) std::cout << "Simulation complete at t = " << sim.get_t() << '\n';

    return 0;
}
