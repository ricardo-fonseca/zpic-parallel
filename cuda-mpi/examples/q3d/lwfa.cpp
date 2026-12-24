/**
 * @file lwfa.cpp
 * @brief Laser wakefield acceleration in quasi-3D geometry, with a moving
 *        window
 *
 * A laser pulse propagates along z into a uniform plasma. The fields are
 * expanded in azimuthal modes on a (z,r) grid: mode 0 is the axisymmetric
 * part, with most of the wake, and mode 1 has the linearly polarized laser.
 *
 * The simulation uses normalized units: densities are normalized to the plasma
 * density n0, times to 1/w_p, and lengths to c/w_p.
 *
 * Build and run (from any folder):
 *
 *      zpicc q3d lwfa.cpp
 *      ./lwfa -h                       # list the parameters
 *      ./lwfa a0=3 tmax=40
 *      mpirun -np 4 ./lwfa -p 2,2      # on 4 GPUs
 *
 * The output files are saved in the current folder.
 */

#include <cmath>
#include <iostream>

#include "q3d.hpp"
#include "zpic.hpp"

int main( int argc, char * argv[] ) {

    // Simulation parameters: name, default value, description
    zpic::param.add( "a0",      2.0, "Laser normalized peak vector potential" );
    zpic::param.add( "omega0", 10.0, "Laser frequency [w_p]" );
    zpic::param.add( "fwhm",    2.0, "Laser pulse length, FWHM [c/w_p]" );
    zpic::param.add( "W0",      4.0, "Laser spot size at the focus [c/w_p]" );
    zpic::param.add( "nz",     1024, "Number of cells along z, multiple of 16" );
    zpic::param.add( "nr",      128, "Number of cells along r, multiple of 16" );
    zpic::param.add( "tmax",  81.92, "Simulation time [1/w_p]" );
    zpic::param.add( "ndump",   200, "Iterations between diagnostics, 0 for none" );

    zpic::init( argc, argv );

    // Azimuthal modes, m = 0 and 1
    int const nmodes = 2;

    // Simulation box (z,r), divided in tiles
    uint2 const cells     = make_uint2( zpic::param.get( "nz" ), zpic::param.get( "nr" ) );
    uint2 const tile_dims = make_uint2( 16, 16 );
    if ( cells.x % tile_dims.x || cells.y % tile_dims.y ) {
        util::fatal( "the number of cells must be a multiple of the tile size (16,16)" );
    }
    uint2  const ntiles = make_uint2( cells.x / tile_dims.x, cells.y / tile_dims.y );
    float2 const dx     = make_float2( 0.02, 0.1 );
    float2 const box    = make_float2( cells.x * dx.x, cells.y * dx.y );
    float const dt      = 0.9f * q3d::simulation::courant( nmodes, cells, box );

    // Moving window along z
    q3d::simulation sim( nmodes, ntiles, tile_dims, box, dt, zpic::partition(),
        axis_type::moving_window );

    // Current filter
    sim.current.set_filter( q3d::filter::compensated( q3d::filter::axis::z, 4 ) );

    // Background plasma, with 2 x 2 x 8 particles per cell (z, r, theta),
    // starting at the edge of the initial box
    q3d::species electrons( "electrons", -1.0f, make_uint3( 2, 2, 8 ) );
    electrons.set_density( q3d::density::step( coord::cyl::z, 1.0, box.x ) );
    electrons.push_type = q3d::species::pusher::euler;
    sim.add_species( electrons );

    // Laser pulse, polarized at 45 degrees
    q3d::laser::gaussian laser;
    laser.start   = box.x - 0.48;
    laser.fwhm    = zpic::param.get( "fwhm" );
    laser.a0      = zpic::param.get( "a0" );
    laser.omega0  = zpic::param.get( "omega0" );
    laser.W0      = zpic::param.get( "W0" );
    laser.focus   = box.x;
    laser.sin_pol = std::sqrt( 0.5 );
    laser.cos_pol = std::sqrt( 0.5 );
    laser.add( sim.emf );

    sim.init();

    // Diagnostics
    auto const diag = [ & ]() {
        for ( int m = 0; m < nmodes; m++ ) {
            sim.emf.save( q3d::emf::quantity::e, fcomp::cyl::z, m );
            sim.emf.save( q3d::emf::quantity::e, fcomp::cyl::r, m );
            sim.current.save( fcomp::cyl::z, m );
            electrons.save_charge( m );
        }
        electrons.save_phasespace(
            q3d::phasespace::quantity::z,  make_float2( 0, box.x ), cells.x,
            q3d::phasespace::quantity::uz, make_float2( -2, 10 ), 256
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
