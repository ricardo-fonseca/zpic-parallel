/**
 * @file bindings.cpp
 * @brief Python bindings (nanobind) for the ZPIC q3d code (quasi-3D,
 *        cylindrical modes)
 * 
 * @note Grid x is the z (axial) direction and grid y is the r (radial)
 *       direction. Mode m = 0 grids are real, modes m > 0 complex.
 * 
 * @note The pure Python layer (python/zpic/q3d) adds string arguments,
 *       plotting routines and other conveniences on top of the classes
 *       defined here.
 *
 * @note Shared by all backends: built as a C++ source for openmp, and as a
 *       CUDA source (through a generated .cu file that includes this one)
 *       for cuda. Backend specific code goes in src/<backend>/nb_backend.hpp.
 */

#include "q3d.hpp"
#include "laser.hpp"
#include "filter.hpp"

#include "nb_backend.hpp"
#include "info.hpp"

using namespace zpic_nb;

namespace {

using complex_t = util::complex64;

/// @brief Throws if the mode is invalid
void check_mode( int m, int nmodes ) {
    if ( m < 0 || m >= nmodes )
        throw nb::index_error( ( "invalid mode " + std::to_string( m ) + ", must be in [0, " +
            std::to_string( nmodes ) + "[" ).c_str() );
}

/// @brief Gather field component of mode m (real array for m = 0, complex otherwise)
nb::object gather_mode( const cyl_modes::tiled_cyl3<float> & fld, fcomp::cyl fc, int m ) {
    check_mode( m, fld.get_nmodes() );
    if ( m == 0 ) return nb::cast( gather_component( &fld.mode0(), fc ) );
    return nb::cast( gather_component_c( &fld.mode( m ), fc ) );
}

} // anonymous namespace

NB_MODULE(_core, m) {
    m.doc() = "ZPIC q3d bindings (quasi-3D electromagnetic PIC code, " ZPIC_BACKEND " backend)";

    bind_info( m, []{ print_sys_info( q3d::sys_info ); }, print_build_info );

    m.def( "courant", []( int nmodes, pair_u ntiles, pair_u nx, pair_f box ) {
            return q3d::simulation::courant( nmodes, to_uint2(ntiles), to_uint2(nx), to_float2(box) );
        }, "nmodes"_a, "ntiles"_a, "nx"_a, "box"_a,
        "Courant (CFL) time step limit for the given number of modes and grid" );

    // =====================================================================
    // Enums
    // =====================================================================

    nb::enum_<coord::cyl>( m, "cyl", "Cylindrical axis selector." )
        .value( "z", coord::cyl::z )
        .value( "r", coord::cyl::r );

    nb::module_ fcomp_mod = m.def_submodule( "fcomp", "Field components." );
    nb::enum_<fcomp::cyl>( fcomp_mod, "cyl", "Field component selector." )
        .value( "z",  fcomp::cyl::z )
        .value( "r",  fcomp::cyl::r )
        .value( "th", fcomp::cyl::th );

    nb::module_ part_mod = m.def_submodule( "part", "Particle quantities." );
    nb::enum_<cyl_part::quantity>( part_mod, "quant", "Particle quantity selector." )
        .value( "z",      cyl_part::quantity::z )
        .value( "r",      cyl_part::quantity::r )
        .value( "cos_th", cyl_part::quantity::cos_th )
        .value( "sin_th", cyl_part::quantity::sin_th )
        .value( "q",      cyl_part::quantity::q )
        .value( "ux",     cyl_part::quantity::ux )
        .value( "uy",     cyl_part::quantity::uy )
        .value( "uz",     cyl_part::quantity::uz );

    nb::module_ pha_mod = m.def_submodule( "phasespace", "Phase-space quantities." );
    nb::enum_<q3d::phasespace::quantity>( pha_mod, "quant", "Phase-space quantity selector." )
        .value( "z",  q3d::phasespace::quantity::z )
        .value( "r",  q3d::phasespace::quantity::r )
        .value( "ux", q3d::phasespace::quantity::ux )
        .value( "uy", q3d::phasespace::quantity::uy )
        .value( "uz", q3d::phasespace::quantity::uz );

    // =====================================================================
    // Filters
    // =====================================================================

    nb::module_ filter_mod = m.def_submodule( "filter", "Digital filters for the current density." );

    nb::enum_<q3d::filter::axis>( filter_mod, "axis", "Filtering direction(s)." )
        .value( "z",  q3d::filter::axis::z )
        .value( "r",  q3d::filter::axis::r )
        .value( "zr", q3d::filter::axis::zr );

    nb::class_<q3d::filter::digital>( filter_mod, "Digital", "Base class for digital filters." );

    nb::class_<q3d::filter::none, q3d::filter::digital>( filter_mod, "None_" )
        .def( nb::init<>(), "No filtering." )
        .def( "__repr__", []( const q3d::filter::none & ) { return "<filter.None_>"; } );

    nb::class_<q3d::filter::binomial, q3d::filter::digital>( filter_mod, "Binomial" )
        .def( nb::init<q3d::filter::axis, unsigned int>(), "axis"_a, "order"_a = 1,
            "Binomial (1,2,1) filter applied `order` times along `axis`." )
        .def( "__repr__", []( const q3d::filter::binomial & ) { return "<filter.Binomial>"; } );

    nb::class_<q3d::filter::compensated, q3d::filter::binomial>( filter_mod, "Compensated" )
        .def( nb::init<q3d::filter::axis, unsigned int>(), "axis"_a, "order"_a = 1,
            "Binomial filter applied `order` times along `axis`, followed by a\n"
            "compensator pass." )
        .def( "__repr__", []( const q3d::filter::compensated & ) { return "<filter.Compensated>"; } );

    // =====================================================================
    // EMF
    // =====================================================================

    nb::class_<q3d::emf> emf_cls( m, "EMF", "Electromagnetic field (cylindrical modes)." );

    nb::enum_<q3d::emf::quantity>( emf_cls, "field", "Field selector." )
        .value( "e", q3d::emf::quantity::e )
        .value( "b", q3d::emf::quantity::b );

    nb::enum_<q3d::emf::bc::type>( emf_cls, "bc_type", "EMF boundary condition type." )
        .value( "none",     q3d::emf::bc::none )
        .value( "axial",    q3d::emf::bc::axial )
        .value( "periodic", q3d::emf::bc::periodic )
        .value( "pec",      q3d::emf::bc::pec )
        .value( "pmc",      q3d::emf::bc::pmc );

    emf_cls
        .def_ro( "nmodes", &q3d::emf::nmodes, "Number of cylindrical modes" )
        .def_prop_ro( "iter",   &q3d::emf::get_iter, "Completed iterations" )
        .def_prop_ro( "dt",     &q3d::emf::get_dt,   "Time step" )
        .def_prop_ro( "t",      []( const q3d::emf & e ) { return e.get_iter() * e.get_dt(); }, "Simulation time" )
        .def_prop_ro( "box",    []( const q3d::emf & e ) { return from_float2( e.box ); }, "Simulation box size (z, r)" )
        .def_prop_ro( "dx",     []( const q3d::emf & e ) { return from_float2( e.get_dx() ); }, "Cell size (z, r)" )
        .def_prop_ro( "dims",   []( const q3d::emf & e ) { return from_uint2( e.E -> get_grid_dims() ); }, "Grid size (cells)" )
        .def_prop_ro( "motion", &q3d::emf::get_motion, "Distance moved by the moving window" )
        .def( "__repr__", []( const q3d::emf & e ) {
            return "<q3d.EMF, modes: " + std::to_string( e.nmodes ) + ", iter: " + std::to_string( e.get_iter() ) + ">";
        } )
        .def_prop_rw( "bc",
            []( const q3d::emf & e ) { return from_bc( e.get_bc() ); },
            []( q3d::emf & e, bc_tuple<q3d::emf::bc::type> bc ) { e.set_bc( to_bc( bc ) ); },
            "Boundary conditions, ((z lower, z upper), (r lower, r upper))" )
        .def( "save", []( const q3d::emf & e, q3d::emf::quantity f, fcomp::cyl fc, int m ) {
                check_mode( m, e.nmodes );
                e.save( f, fc, m );
            }, "field"_a, "fc"_a, "m"_a = 0,
            "Save a field component of mode m to disk (EMF/ directory)." )
        .def( "get_energy", []( const q3d::emf & e, int m ) {
                check_mode( m, e.nmodes );
                cyl_double3 ene_E{}, ene_B{};
                e.get_energy( ene_E, ene_B, m );
                return std::make_pair(
                    std::make_tuple( ene_E.z, ene_E.r, ene_E.th ),
                    std::make_tuple( ene_B.z, ene_B.r, ene_B.th ) );
            }, "m"_a = 0,
            "Field energy of mode m, ((Ez, Er, Eθ), (Bz, Br, Bθ))." )
        .def( "gather", []( const q3d::emf & e, q3d::emf::quantity f, fcomp::cyl fc, int m ) {
                return gather_mode( ( f == q3d::emf::quantity::e ) ? *e.E : *e.B, fc, m );
            }, "field"_a, "fc"_a, "m"_a = 0,
            "Gather a field component of mode m into a new 2D array, shape\n"
            "(nr, nz). Mode 0 is real, modes m > 0 complex." )
    ;

    // =====================================================================
    // Current
    // =====================================================================

    nb::class_<q3d::current> cur_cls( m, "Current", "Electric current density (cylindrical modes)." );

    nb::enum_<q3d::current::bc::type>( cur_cls, "bc_type", "Current boundary condition type." )
        .value( "none",     q3d::current::bc::none )
        .value( "axial",    q3d::current::bc::axial )
        .value( "periodic", q3d::current::bc::periodic )
        .value( "pec",      q3d::current::bc::pec )
        .value( "pmc",      q3d::current::bc::pmc );

    cur_cls
        .def_prop_ro( "nmodes", &q3d::current::get_nmodes, "Number of cylindrical modes" )
        .def_prop_ro( "iter",   &q3d::current::get_iter, "Completed iterations" )
        .def_prop_ro( "dt",     &q3d::current::get_dt,   "Time step" )
        .def_prop_ro( "t",      []( const q3d::current & c ) { return c.get_iter() * c.get_dt(); }, "Simulation time" )
        .def_prop_ro( "box",    []( const q3d::current & c ) { return from_float2( c.get_box() ); }, "Simulation box size (z, r)" )
        .def_prop_ro( "dims",   []( const q3d::current & c ) { return from_uint2( c.J -> get_grid_dims() ); }, "Grid size (cells)" )
        .def_prop_ro( "motion", &q3d::current::get_motion, "Distance moved by the moving window" )
        .def( "__repr__", []( const q3d::current & c ) {
            return "<q3d.Current, iter: " + std::to_string( c.get_iter() ) + ">";
        } )
        .def_prop_rw( "bc",
            []( const q3d::current & c ) { return from_bc( c.get_bc() ); },
            []( q3d::current & c, bc_tuple<q3d::current::bc::type> bc ) { c.set_bc( to_bc( bc ) ); },
            "Boundary conditions, ((z lower, z upper), (r lower, r upper))" )
        .def( "set_filter", &q3d::current::set_filter, "filter"_a,
            "Set the digital filter applied to the current (a copy is stored)." )
        .def( "save", []( q3d::current & c, fcomp::cyl fc, int m ) {
                check_mode( m, c.get_nmodes() );
                c.save( fc, m );
            }, "fc"_a, "m"_a = 0,
            "Save a current density component of mode m to disk (CURRENT/ directory)." )
        .def( "gather", []( const q3d::current & c, fcomp::cyl fc, int m ) {
                return gather_mode( *c.J, fc, m );
            }, "fc"_a, "m"_a = 0,
            "Gather a current component of mode m into a new 2D array, shape (nr, nz)." )
    ;

    // =====================================================================
    // udist / density
    // =====================================================================

    bind_udist< q3d::udist::type, q3d::udist::none, q3d::udist::cold,
        q3d::udist::thermal, q3d::udist::thermal_corr >( m );

    bind_density< coord::cyl, q3d::density::profile, q3d::density::none,
        q3d::density::uniform, q3d::density::step, q3d::density::slab,
        q3d::density::sphere >( m );

    // =====================================================================
    // Species
    // =====================================================================

    nb::class_<q3d::species> sp_cls( m, "Species", "Particle species." );

    nb::enum_<q3d::species::bc::type>( sp_cls, "bc_type", "Species boundary condition type." )
        .value( "open",       q3d::species::bc::open )
        .value( "axial",      q3d::species::bc::axial )
        .value( "periodic",   q3d::species::bc::periodic )
        .value( "reflecting", q3d::species::bc::reflecting );

    nb::enum_<q3d::species::pusher>( sp_cls, "pusher", "Particle pusher." )
        .value( "boris", q3d::species::pusher::boris )
        .value( "euler", q3d::species::pusher::euler );

    sp_cls
        .def( "__init__", []( q3d::species * self, const std::string & name, float m_q, tuple_u3 ppc,
                const q3d::udist::type * udist, const q3d::density::profile * density ) {
                new (self) q3d::species( name, m_q, to_uint3( ppc ) );
                if ( udist )   self -> set_udist( *udist );
                if ( density ) self -> set_density( *density );
            },
            "name"_a, "m_q"_a, "ppc"_a, nb::kw_only(),
            "udist"_a.none() = nb::none(), "density"_a.none() = nb::none(),
            "Create a particle species, ppc = (z, r, θ) particles per cell." )
        .def_ro( "name", &q3d::species::name, "Species name" )
        .def_ro( "m_q",  &q3d::species::m_q,  "Mass over charge ratio" )
        .def_rw( "push_type", &q3d::species::push_type, "Particle pusher" )
        .def( "__repr__", []( const q3d::species & s ) {
            return "<q3d.Species, name: " + s.name + ", iter: " + std::to_string( s.get_iter() ) + ">";
        } )
        .def( "set_udist",   &q3d::species::set_udist,   "udist"_a,   "Set the velocity distribution (before initialization)" )
        .def( "set_density", &q3d::species::set_density, "density"_a, "Set the density profile (before initialization)" )
        .def_prop_rw( "bc",
            []( const q3d::species & s ) { return from_bc( s.get_bc() ); },
            []( q3d::species & s, bc_tuple<q3d::species::bc::type> bc ) { s.set_bc( to_bc( bc ) ); },
            "Boundary conditions, ((z lower, z upper), (r lower, r upper))" )

        .def_prop_ro( "initialized", []( const q3d::species & s ) { return s.get_iter() >= 0; },
            "True once the species has been added to a simulation" )
        .def_prop_ro( "nmodes", &q3d::species::get_nmodes, "Number of cylindrical modes" )
        .def_prop_ro( "iter",   []( const q3d::species & s ) { return s.get_iter(); }, "Completed iterations" )
        .def_prop_ro( "dt",     &q3d::species::get_dt, "Time step" )
        .def_prop_ro( "t",      []( const q3d::species & s ) { return s.get_iter() * s.get_dt(); }, "Simulation time" )
        .def_prop_ro( "box",    []( const q3d::species & s ) { return from_float2( s.get_box() ); }, "Simulation box size (z, r)" )
        .def_prop_ro( "dx",     []( const q3d::species & s ) { return from_float2( s.get_dx() ); }, "Cell size (z, r)" )
        .def_prop_ro( "motion", &q3d::species::get_motion, "Distance moved by the moving window" )
        .def_prop_ro( "ntiles", []( const q3d::species & s ) { return from_uint2( s.get_grid_ntiles() ); }, "Number of tiles" )
        .def_prop_ro( "nx",     []( const q3d::species & s ) { return from_uint2( s.get_tile_dims() ); }, "Tile size (cells)" )
        .def_prop_ro( "np",     []( const q3d::species & s ) { check_initialized( s ); return s.total_np(); }, "Number of particles" )
        .def_prop_ro( "energy", &q3d::species::get_energy, "Time centered kinetic energy" )
        .def_prop_ro( "nmove",  []( const q3d::species & s ) { return static_cast<uint64_t>( s.get_nmove() ); },
            "Total number of particles moved" )

        .def( "save", []( const q3d::species & s ) { check_initialized( s ); s.save(); },
            "Save particle data to disk (PARTICLES/ directory)" )
        .def( "save_charge", []( const q3d::species & s, int m ) {
                check_initialized( s ); check_mode( m, s.get_nmodes() ); s.save_charge( m );
            }, "m"_a = 0, "Save the charge density of mode m to disk (CHARGE/ directory)" )
        .def( "save_phasespace", []( const q3d::species & s,
                q3d::phasespace::quantity q, pair_f range, int size ) {
                check_initialized( s );
                if ( size <= 0 ) throw nb::value_error( "size must be > 0" );
                s.save_phasespace( q, to_float2( range ), size );
            }, "quant"_a, "range"_a, "size"_a, "Save a 1D phasespace density (PHASESPACE/ directory)" )
        .def( "save_phasespace", []( const q3d::species & s,
                q3d::phasespace::quantity q0, pair_f range0, int size0,
                q3d::phasespace::quantity q1, pair_f range1, int size1 ) {
                check_initialized( s );
                if ( size0 <= 0 || size1 <= 0 ) throw nb::value_error( "size0 and size1 must be > 0" );
                if ( q0 >= q1 ) throw nb::value_error( "quant1 must be indexed higher than quant0" );
                s.save_phasespace( q0, to_float2( range0 ), size0, q1, to_float2( range1 ), size1 );
            }, "quant0"_a, "range0"_a, "size0"_a, "quant1"_a, "range1"_a, "size1"_a,
            "Save a 2D phasespace density (PHASESPACE/ directory)" )

        .def( "gather", []( const q3d::species & s, cyl_part::quantity q ) {
                check_initialized( s );
                // Positions in simulation units, z in the lab frame
                float2 scale = make_float2( 1, 0 );
                if ( q == cyl_part::quantity::z ) scale = make_float2( s.get_dx().x, s.get_motion() );
                if ( q == cyl_part::quantity::r ) scale.x = s.get_dx().y;
                return fill_array1d( s.total_np(), [&]( float * d ) { s.gather( q, d, scale ); } );
            }, "quant"_a,
            "Gather a particle quantity into a new 1D array (positions in\n"
            "simulation units, z in the lab frame)." )

        .def( "get_charge", []( const q3d::species & s, int m ) -> nb::object {
                check_initialized( s );
                check_mode( m, s.get_nmodes() );
                bounds_2d<unsigned int> gc;
                gc.x = { 0, 1 };
                gc.y = { 0, 1 };
                const auto bc = s.get_bc();
                const int2 periodic = make_int2( bc.x.lower == q3d::species::bc::periodic, 0 );
                if ( m == 0 ) {
                    grid::tiled2d<float> charge( s.get_grid_ntiles(), s.get_tile_dims(), gc, periodic );
                    charge.zero();
                    s.deposit_charge_0( charge );
                    charge.add_from_gc();
                    return nb::cast( gather_scalar( charge ) );
                } else {
                    grid::tiled2d<complex_t> charge( s.get_grid_ntiles(), s.get_tile_dims(), gc, periodic );
                    charge.zero();
                    s.deposit_charge_m( m, charge );
                    charge.add_from_gc();
                    return nb::cast( gather_scalar_c( charge ) );
                }
            }, "m"_a = 0,
            "Deposit the charge density of mode m into a new 2D array, shape\n"
            "(nr, nz). Mode 0 is real, modes m > 0 complex." )

        .def( "get_phasespace", []( const q3d::species & s,
                q3d::phasespace::quantity q, pair_f range, int size ) {
                check_initialized( s );
                if ( size <= 0 ) throw nb::value_error( "size must be > 0" );
                return fill_array1d( size, [&]( float * d ) {
                    s.dep_phasespace( d, q, to_float2( range ), size ); } );
            }, "quant"_a, "range"_a, "size"_a, "Deposit a 1D phasespace density into a new array." )
        .def( "get_phasespace", []( const q3d::species & s,
                q3d::phasespace::quantity q0, pair_f range0, int size0,
                q3d::phasespace::quantity q1, pair_f range1, int size1 ) {
                check_initialized( s );
                if ( size0 <= 0 || size1 <= 0 ) throw nb::value_error( "size0 and size1 must be > 0" );
                if ( q0 >= q1 ) throw nb::value_error( "quant1 must be indexed higher than quant0" );
                // data[i1, i0]
                return fill_array2d( size1, size0, [&]( float * d ) {
                    s.dep_phasespace( d, q0, to_float2( range0 ), size0, q1, to_float2( range1 ), size1 ); } );
            }, "quant0"_a, "range0"_a, "size0"_a, "quant1"_a, "range1"_a, "size1"_a,
            "Deposit a 2D phasespace density into a new array, shape (size1, size0)." )
    ;

    // =====================================================================
    // Simulation
    // =====================================================================

    nb::class_<q3d::simulation>( m, "Simulation", "Q3D simulation." )
        .def( "__init__", []( q3d::simulation * self, int nmodes, pair_u ntiles, pair_u nx, pair_f box,
                float dt, bool periodic_z ) {
                new (self) q3d::simulation( nmodes, to_uint2( ntiles ), to_uint2( nx ), to_float2( box ), dt,
                    periodic_z ? 1 : 0 );
            },
            "nmodes"_a, "ntiles"_a, "nx"_a, "box"_a, "dt"_a, "periodic_z"_a = false,
            "Create a simulation (see zpic.q3d.Simulation for the documented interface)." )
        .def( "__repr__", []( const q3d::simulation & s ) {
            return "<q3d.Simulation, modes: " + std::to_string( s.nmodes ) + ", ntiles: " + str( s.grid_ntiles ) +
                ", nx: " + str( s.tile_dims ) + ", box: " + str( s.box ) + ", dt: " + str( s.dt ) + ">";
        } )
        .def( "add_species", &q3d::simulation::add_species, "species"_a,
            nb::keep_alive<1, 2>(), "Add a particle species (it is kept alive by the simulation)." )
        .def_prop_ro( "emf",     []( q3d::simulation & s ) -> q3d::emf & { return s.emf; },
            nb::rv_policy::reference_internal, "Electromagnetic field" )
        .def_prop_ro( "current", []( q3d::simulation & s ) -> q3d::current & { return s.current; },
            nb::rv_policy::reference_internal, "Electric current density" )
        .def_ro( "nmodes", &q3d::simulation::nmodes, "Number of cylindrical modes" )
        .def_prop_ro( "ntiles",   []( const q3d::simulation & s ) { return from_uint2( s.grid_ntiles ); }, "Number of tiles" )
        .def_prop_ro( "nx",       []( const q3d::simulation & s ) { return from_uint2( s.tile_dims ); }, "Tile size (cells)" )
        .def_prop_ro( "dims",     []( const q3d::simulation & s ) { return from_uint2( s.grid_ntiles * s.tile_dims ); }, "Grid size (cells)" )
        .def_prop_ro( "box",      []( const q3d::simulation & s ) { return from_float2( s.box ); }, "Simulation box size (z, r)" )
        .def_prop_ro( "dt",       []( const q3d::simulation & s ) { return s.dt; }, "Time step" )
        .def_prop_ro( "periodic_z", []( const q3d::simulation & s ) { return s.periodic.x != 0; }, "Periodic boundaries along z" )
        .def_prop_ro( "iter",  []( const q3d::simulation & s ) { return s.get_iter(); }, "Completed iterations" )
        .def_prop_ro( "t",     []( const q3d::simulation & s ) { return s.get_t(); },    "Simulation time" )
        .def_prop_ro( "nmove", &q3d::simulation::get_nmove, "Total number of particles moved" )
        .def( "set_moving_window", &q3d::simulation::set_moving_window,
            "Turn on the moving window (call after adding all species, before the first iteration)" )
        .def( "advance", &q3d::simulation::advance, nb::call_guard<nb::gil_scoped_release>(),
            "Advance the simulation 1 iteration" )
        .def( "advance_mov_window", &q3d::simulation::advance_mov_window, nb::call_guard<nb::gil_scoped_release>(),
            "Advance the simulation 1 iteration using a moving window" )
        .def( "energy_info", []( const q3d::simulation & s ) { return capture( [&]{ s.energy_info(); } ); },
            "Energy diagnostic, as a string" )
    ;

    // =====================================================================
    // laser submodule
    // =====================================================================

    nb::module_ laser = m.def_submodule( "laser", "Laser pulses (mode m = 1)." );

    bind_pulse< q3d::laser::pulse, q3d::emf >( laser )
        .def_rw( "filter", &q3d::laser::pulse::filter, "Number of filter passes" );

    nb::class_<q3d::laser::plane_wave, q3d::laser::pulse>( laser, "PlaneWave" )
        .def( nb::init<>(), "Plane wave laser pulse (set parameters as attributes)." )
        .def( "__repr__", []( const q3d::laser::plane_wave & l ) { return "<laser.PlaneWave, " + str( l ) + ">"; } );

    nb::class_<q3d::laser::gaussian, q3d::laser::pulse>( laser, "Gaussian" )
        .def( nb::init<>(), "Gaussian beam laser pulse (set parameters as attributes)." )
        .def_rw( "W0",    &q3d::laser::gaussian::W0,    "Beam waist" )
        .def_rw( "focus", &q3d::laser::gaussian::focus, "Focal plane position (z)" )
        .def( "__repr__", []( const q3d::laser::gaussian & l ) { return "<laser.Gaussian, " + str( l ) + ">"; } );
}
