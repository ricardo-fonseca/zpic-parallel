/**
 * @file weibel.cpp
 * @brief Weibel instability in 2D, with the spectral field solver
 *
 * Two uniform electron and positron beams move in opposite directions along z,
 * perpendicular to the simulation plane. The Weibel (current filamentation)
 * instability breaks them into filaments, creating a magnetic field in the xy
 * plane. The simulation uses normalized units: densities are normalized to the
 * density n0 of each beam, times to 1/w_p, and lengths to c/w_p.
 *
 * Build and run (from any folder):
 *
 *      zpicc em2ds weibel.cpp
 *      ./weibel -h                     # list the parameters
 *      ./weibel ufl=0.8 tmax=50
 *      mpirun -np 4 ./weibel           # on 4 GPUs
 *
 * The box is divided along y between the MPI processes, so the number of tiles
 * along y (ny/32) must be a multiple of the number of processes. The output
 * files are saved in the current folder.
 */

#include <cmath>
#include <iostream>

#include "em2ds.hpp"
#include "zpic.hpp"

int main( int argc, char * argv[] ) {

    // Simulation parameters: name, default value, description
    zpic::param.add( "ufl",   0.6, "Fluid velocity of the beams, +/- ufl along z [c]" );
    zpic::param.add( "uth",   0.1, "Thermal velocity of the beams [c]" );
    zpic::param.add( "nx",    512, "Number of cells along x, multiple of 32" );
    zpic::param.add( "ny",    512, "Number of cells along y, multiple of 32" );
    zpic::param.add( "tmax", 35.0, "Simulation time [1/w_p]" );
    zpic::param.add( "ndump", 100, "Iterations between diagnostics, 0 for none" );

    zpic::init( argc, argv );

    // Simulation box, divided in tiles
    uint2 const cells     = make_uint2( zpic::param.get( "nx" ), zpic::param.get( "ny" ) );
    uint2 const tile_dims = make_uint2( 32, 32 );
    if ( cells.x % tile_dims.x || cells.y % tile_dims.y ) {
        util::fatal( "the number of cells must be a multiple of the tile size (32,32)" );
    }
    uint2  const ntiles = make_uint2( cells.x / tile_dims.x, cells.y / tile_dims.y );
    float2 const dx     = make_float2( 0.1, 0.1 );
    float2 const box    = make_float2( cells.x * dx.x, cells.y * dx.y );
    double const dt     = 0.07;
    if ( ntiles.y % mpi::size() ) {
        util::fatal( "the number of tiles along y (ny/32) must be a multiple of the number of MPI processes" );
    }

    // The boundaries are always periodic, and the parallel partition is set
    // automatically
    em2ds::simulation sim( ntiles, tile_dims, box, dt );

    // Electron and positron beams, with 8 x 8 particles per cell each
    float const  ufl = zpic::param.get( "ufl" );
    float const  uth = zpic::param.get( "uth" );
    float3 const uth3 = make_float3( uth, uth, uth );
    uint2 const  ppc  = make_uint2( 8, 8 );

    em2ds::species electrons( "electrons", -1.0f, ppc );
    electrons.set_udist( em2ds::udist::thermal_corr( uth3, make_float3( 0, 0, ufl ) ) );
    electrons.push_type = em2ds::species::pusher::euler;
    sim.add_species( electrons );

    em2ds::species positrons( "positrons", +1.0f, ppc );
    positrons.set_udist( em2ds::udist::thermal_corr( uth3, make_float3( 0, 0, -ufl ) ) );
    positrons.push_type = em2ds::species::pusher::euler;
    sim.add_species( positrons );

    sim.init();

    // Diagnostics
    float2 const urange = make_float2( -2.5 * ufl, 2.5 * ufl );
    auto const diag = [ & ]() {
        sim.emf.save( em2ds::emf::quantity::b, fcomp::x );
        sim.emf.save( em2ds::emf::quantity::b, fcomp::y );
        sim.emf.save( em2ds::emf::quantity::b, fcomp::z );
        electrons.save_charge();
        positrons.save_charge();
        electrons.save_phasespace(
            em2ds::phasespace::quantity::uy, urange, 256,
            em2ds::phasespace::quantity::uz, urange, 256
        );
    };

    // Run the simulation
    int const nmax  = std::lround( zpic::param.get<double>( "tmax" ) / dt );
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
