/**
 * @file bindings.cpp
 * @brief Python bindings (nanobind) for the ZPIC em2d code
 * 
 * @note The pure Python layer (python/zpic/em2d) adds string
 *       arguments, plotting routines and other conveniences on top of the
 *       classes defined here.
 *
 * @note Shared by all backends: built as a C++ source for openmp, and as a
 *       CUDA source (through a generated .cu file that includes this one)
 *       for cuda. Backend specific code goes in src/<backend>/nb_backend.hpp.
 */

#include "em2d.hpp"
#include "laser.hpp"
#include "cathode.hpp"
#include "filter.hpp"

#include "nb_backend.hpp"
#include "info.hpp"

using namespace zpic_nb;

NB_MODULE(_core, m) {
    m.doc() = "ZPIC em2d bindings (2D electromagnetic PIC code, " ZPIC_BACKEND " backend)";

    bind_info( m, []{ print_sys_info( em2d::sys_info ); }, print_build_info );
    m.def( "courant", []( pair_u ntiles, pair_u nx, pair_f box ) {
            return em2d::simulation::courant( to_uint2(ntiles), to_uint2(nx), to_float2(box) );
        }, "ntiles"_a, "nx"_a, "box"_a,
        "Courant (CFL) time step limit for the given grid" );

    // =====================================================================
    // Enums
    // =====================================================================

    nb::enum_<coord::cart2d>( m, "cart", "Cartesian axis selector." )
        .value( "x", coord::cart2d::x )
        .value( "y", coord::cart2d::y );

    nb::enum_<edge::pos>( m, "edge", "Edge selector." )
        .value( "lower", edge::pos::lower )
        .value( "upper", edge::pos::upper );

    nb::module_ fcomp_mod = m.def_submodule( "fcomp", "Field components." );
    nb::enum_<fcomp::cart>( fcomp_mod, "cart", "Field component selector." )
        .value( "x", fcomp::cart::x )
        .value( "y", fcomp::cart::y )
        .value( "z", fcomp::cart::z );

    nb::module_ part_mod = m.def_submodule( "part", "Particle quantities." );
    nb::enum_<part2d::quantity>( part_mod, "quant", "Particle quantity selector." )
        .value( "x",  part2d::quantity::x )
        .value( "y",  part2d::quantity::y )
        .value( "ux", part2d::quantity::ux )
        .value( "uy", part2d::quantity::uy )
        .value( "uz", part2d::quantity::uz );

    nb::module_ pha_mod = m.def_submodule( "phasespace", "Phase-space quantities." );
    nb::enum_<em2d::phasespace::quantity>( pha_mod, "quant", "Phase-space quantity selector." )
        .value( "x",  em2d::phasespace::quantity::x,  "Position along x" )
        .value( "y",  em2d::phasespace::quantity::y,  "Position along y" )
        .value( "ux", em2d::phasespace::quantity::ux, "Generalized velocity along x" )
        .value( "uy", em2d::phasespace::quantity::uy, "Generalized velocity along y" )
        .value( "uz", em2d::phasespace::quantity::uz, "Generalized velocity along z" );

    // =====================================================================
    // Filters
    // =====================================================================

    nb::module_ filter_mod = m.def_submodule( "filter", "Digital filters for the current density." );

    nb::enum_<em2d::filter::axis>( filter_mod, "axis", "Filtering direction(s)." )
        .value( "x",  em2d::filter::axis::x )
        .value( "y",  em2d::filter::axis::y )
        .value( "xy", em2d::filter::axis::xy );

    nb::class_<em2d::filter::digital>( filter_mod, "Digital",
        "Abstract base class for digital filters." );

    nb::class_<em2d::filter::none, em2d::filter::digital>( filter_mod, "None_" )
        .def( nb::init<>(), "No filtering." )
        .def( "__repr__", []( const em2d::filter::none & ) { return "<em2d.filter.None_>"; } );

    nb::class_<em2d::filter::binomial, em2d::filter::digital>( filter_mod, "Binomial" )
        .def( nb::init<em2d::filter::axis, unsigned int>(), "axis"_a, "order"_a = 1,
            "Binomial (1,2,1) filter applied `order` times along `axis`." )
        .def( "__repr__", []( const em2d::filter::binomial & ) { return "<em2d.filter.Binomial>"; } );

    nb::class_<em2d::filter::compensated, em2d::filter::binomial>( filter_mod, "Compensated" )
        .def( nb::init<em2d::filter::axis, unsigned int>(), "axis"_a, "order"_a = 1,
            "Binomial filter applied `order` times along `axis`, followed by a\n"
            "compensator pass (flat response at long wavelengths)." )
        .def( "__repr__", []( const em2d::filter::compensated & ) { return "<em2d.filter.Compensated>"; } );

    // =====================================================================
    // EMF
    // =====================================================================

    nb::class_<em2d::emf> emf_cls( m, "EMF", "Electromagnetic field." );

    nb::enum_<em2d::emf::quantity>( emf_cls, "field", "Field selector." )
        .value( "e", em2d::emf::quantity::e )
        .value( "b", em2d::emf::quantity::b );

    nb::enum_<em2d::emf::bc::type>( emf_cls, "bc_type", "EMF boundary condition type." )
        .value( "none",     em2d::emf::bc::none )
        .value( "periodic", em2d::emf::bc::periodic )
        .value( "pec",      em2d::emf::bc::pec )
        .value( "pmc",      em2d::emf::bc::pmc );

    emf_cls
        .def_prop_ro( "iter", &em2d::emf::get_iter, "Completed iterations" )
        .def_prop_ro( "dt",   &em2d::emf::get_dt,   "Time step" )
        .def_prop_ro( "t",    []( const em2d::emf & e ) { return e.get_iter() * e.get_dt(); }, "Simulation time" )
        .def_prop_ro( "box",  []( const em2d::emf & e ) { return from_float2( e.box ); }, "Simulation box size" )
        .def_prop_ro( "dx",   []( const em2d::emf & e ) { return from_float2( e.get_dx() ); }, "Cell size" )
        .def_prop_ro( "dims", []( const em2d::emf & e ) { return from_uint2( e.E -> get_grid_dims() ); }, "Grid size (cells)" )
        .def_prop_ro( "motion", &em2d::emf::get_motion, "Distance moved by the moving window" )
        .def( "__repr__", []( const em2d::emf & e ) {
            return "<em2d.EMF, iter: " + std::to_string( e.get_iter() ) + ">";
        } )
        .def_prop_rw( "bc",
            []( const em2d::emf & e ) { return from_bc( e.get_bc() ); },
            []( em2d::emf & e, bc_tuple<em2d::emf::bc::type> bc ) { e.set_bc( to_bc( bc ) ); },
            "Boundary conditions, ((x lower, x upper), (y lower, y upper))" )
        .def( "save", &em2d::emf::save, "field"_a, "fc"_a,
            "Save a field component to disk (EMF/ directory)." )
        .def( "get_energy", []( const em2d::emf & e ) {
                double3 ene_E{}, ene_B{};
                e.get_energy( ene_E, ene_B );
                return std::make_pair(
                    std::make_tuple( ene_E.x, ene_E.y, ene_E.z ),
                    std::make_tuple( ene_B.x, ene_B.y, ene_B.z ) );
            },
            "Field energy, ((Ex, Ey, Ez), (Bx, By, Bz))." )
        .def( "gather", []( const em2d::emf & e, em2d::emf::quantity f, fcomp::cart fc ) {
                return gather_component( ( f == em2d::emf::quantity::e ) ? e.E : e.B, fc );
            }, "field"_a, "fc"_a,
            "Gather a field component into a new 2D array, shape (ny, nx)." )
    ;

    // =====================================================================
    // Current
    // =====================================================================

    nb::class_<em2d::current> cur_cls( m, "Current", "Electric current density." );

    nb::enum_<em2d::current::bc::type>( cur_cls, "bc_type", "Current boundary condition type." )
        .value( "none",          em2d::current::bc::none )
        .value( "periodic",      em2d::current::bc::periodic )
        .value( "pec",           em2d::current::bc::pec )
        .value( "pmc",           em2d::current::bc::pmc )
        .value( "pec_absorbing", em2d::current::bc::pec_absorbing );

    cur_cls
        .def_prop_ro( "iter", &em2d::current::get_iter, "Completed iterations" )
        .def_prop_ro( "dt",   &em2d::current::get_dt,   "Time step" )
        .def_prop_ro( "t",    []( const em2d::current & c ) { return c.get_iter() * c.get_dt(); }, "Simulation time" )
        .def_prop_ro( "box",  []( const em2d::current & c ) { return from_float2( c.get_box() ); }, "Simulation box size" )
        .def_prop_ro( "dims", []( const em2d::current & c ) { return from_uint2( c.J -> get_grid_dims() ); }, "Grid size (cells)" )
        .def_prop_ro( "motion", &em2d::current::get_motion, "Distance moved by the moving window" )
        .def( "__repr__", []( const em2d::current & c ) {
            return "<em2d.Current, iter: " + std::to_string( c.get_iter() ) + ">";
        } )
        .def_prop_rw( "bc",
            []( const em2d::current & c ) { return from_bc( c.get_bc() ); },
            []( em2d::current & c, bc_tuple<em2d::current::bc::type> bc ) { c.set_bc( to_bc( bc ) ); },
            "Boundary conditions, ((x lower, x upper), (y lower, y upper))" )
        .def( "set_filter", &em2d::current::set_filter, "filter"_a,
            "Set the digital filter applied to the current (a copy is stored)." )
        .def( "save", &em2d::current::save, "fc"_a,
            "Save a current density component to disk (CURRENT/ directory)." )
        .def( "gather", []( const em2d::current & c, fcomp::cart fc ) {
                return gather_component( c.J, fc );
            }, "fc"_a,
            "Gather a current component into a new 2D array, shape (ny, nx)." )
    ;

    bind_udist< em2d::udist::type, em2d::udist::none, em2d::udist::cold,
        em2d::udist::thermal, em2d::udist::thermal_corr >( m );

    bind_density< coord::cart2d, em2d::density::profile, em2d::density::none,
        em2d::density::uniform, em2d::density::step, em2d::density::slab,
        em2d::density::sphere >( m );

    // =====================================================================
    // Species
    // =====================================================================

    nb::class_<em2d::species> sp_cls( m, "Species", "Particle species." );

    nb::enum_<em2d::species::bc::type>( sp_cls, "bc_type", "Species boundary condition type." )
        .value( "open",       em2d::species::bc::open )
        .value( "periodic",   em2d::species::bc::periodic )
        .value( "reflecting", em2d::species::bc::reflecting );

    nb::enum_<em2d::species::pusher>( sp_cls, "pusher", "Particle pusher." )
        .value( "boris", em2d::species::pusher::boris )
        .value( "euler", em2d::species::pusher::euler );

    sp_cls
        .def( "__init__", []( em2d::species * self, const std::string & name, float m_q, pair_u ppc,
                const em2d::udist::type * udist, const em2d::density::profile * density ) {
                new (self) em2d::species( name, m_q, to_uint2( ppc ) );
                if ( udist )   self -> set_udist( *udist );
                if ( density ) self -> set_density( *density );
            },
            "name"_a, "m_q"_a, "ppc"_a, nb::kw_only(),
            "udist"_a.none() = nb::none(), "density"_a.none() = nb::none(),
            "Create a particle species.\n\n"
            "Parameters\n----------\n"
            "name : str\n    Species name (used for diagnostics)\n"
            "m_q : float\n    Mass over charge ratio\n"
            "ppc : (int, int)\n    Number of particles per cell\n"
            "udist : udist.Type, optional\n    Initial velocity distribution (default: at rest)\n"
            "density : density.Profile, optional\n    Density profile (default: uniform, n0 = 1)" )
        .def_ro( "name", &em2d::species::name, "Species name" )
        .def_ro( "m_q",  &em2d::species::m_q,  "Mass over charge ratio" )
        .def_rw( "push_type", &em2d::species::push_type, "Particle pusher" )
        .def( "__repr__", []( const em2d::species & s ) {
            return "<em2d.Species, name: " + s.name + ", iter: " + std::to_string( s.get_iter() ) + ">";
        } )
        .def( "set_udist",   &em2d::species::set_udist,   "udist"_a,   "Set the velocity distribution (before initialization)" )
        .def( "set_density", &em2d::species::set_density, "density"_a, "Set the density profile (before initialization)" )
        .def_prop_rw( "bc",
            []( const em2d::species & s ) { return from_bc( s.get_bc() ); },
            []( em2d::species & s, bc_tuple<em2d::species::bc::type> bc ) { s.set_bc( to_bc( bc ) ); },
            "Boundary conditions, ((x lower, x upper), (y lower, y upper))" )

        .def_prop_ro( "initialized", []( const em2d::species & s ) { return s.get_iter() >= 0; },
            "True once the species has been added to a simulation" )
        .def_prop_ro( "iter",   []( const em2d::species & s ) { return s.get_iter(); }, "Completed iterations" )
        .def_prop_ro( "dt",     &em2d::species::get_dt, "Time step" )
        .def_prop_ro( "t",      []( const em2d::species & s ) { return s.get_iter() * s.get_dt(); }, "Simulation time" )
        .def_prop_ro( "box",    []( const em2d::species & s ) { return from_float2( s.get_box() ); }, "Simulation box size" )
        .def_prop_ro( "dx",     []( const em2d::species & s ) { return from_float2( s.get_dx() ); }, "Cell size" )
        .def_prop_ro( "motion", &em2d::species::get_motion, "Distance moved by the moving window" )
        .def_prop_ro( "ntiles", []( const em2d::species & s ) { return from_uint2( s.get_grid_ntiles() ); }, "Number of tiles" )
        .def_prop_ro( "nx",     []( const em2d::species & s ) { return from_uint2( s.get_tile_dims() ); }, "Tile size (cells)" )
        .def_prop_ro( "np",     []( const em2d::species & s ) { check_initialized( s ); return s.total_np(); }, "Number of particles" )
        .def_prop_ro( "energy", &em2d::species::get_energy, "Time centered kinetic energy" )
        .def_prop_ro( "nmove",  &em2d::species::get_nmove,  "Total number of particles moved" )

        .def( "save", []( const em2d::species & s ) { check_initialized( s ); s.save(); },
            "Save particle data to disk (PARTICLES/ directory)" )
        .def( "save_charge", []( const em2d::species & s ) { check_initialized( s ); s.save_charge(); },
            "Save charge density to disk (CHARGE/ directory)" )
        .def( "save_phasespace", []( const em2d::species & s,
                em2d::phasespace::quantity q, pair_f range, int size ) {
                check_initialized( s );
                if ( size <= 0 ) throw nb::value_error( "size must be > 0" );
                s.save_phasespace( q, to_float2( range ), size );
            }, "quant"_a, "range"_a, "size"_a,
            "Save a 1D phasespace density (PHASESPACE/ directory)" )
        .def( "save_phasespace", []( const em2d::species & s,
                em2d::phasespace::quantity q0, pair_f range0, int size0,
                em2d::phasespace::quantity q1, pair_f range1, int size1 ) {
                check_initialized( s );
                if ( size0 <= 0 || size1 <= 0 ) throw nb::value_error( "size0 and size1 must be > 0" );
                if ( q0 >= q1 ) throw nb::value_error( "quant1 must be indexed higher than quant0" );
                s.save_phasespace( q0, to_float2( range0 ), size0, q1, to_float2( range1 ), size1 );
            }, "quant0"_a, "range0"_a, "size0"_a, "quant1"_a, "range1"_a, "size1"_a,
            "Save a 2D phasespace density (PHASESPACE/ directory)" )

        .def( "gather", []( const em2d::species & s, part2d::quantity q ) {
                check_initialized( s );
                // Positions are returned in simulation units, x in the lab
                // frame (includes the moving window motion)
                float2 scale = make_float2( 1, 0 );
                if ( q == part2d::quantity::x ) scale = make_float2( s.get_dx().x, s.get_motion() );
                if ( q == part2d::quantity::y ) scale.x = s.get_dx().y;
                return fill_array1d( s.total_np(), [&]( float * d ) { s.gather( q, d, scale ); } );
            }, "quant"_a,
            "Gather a particle quantity into a new 1D array (positions in\n"
            "simulation units, x in the lab frame)." )

        .def( "get_charge", []( const em2d::species & s ) {
                check_initialized( s );
                // Linear interpolation: 1 guard cell on the upper boundary
                bounds_2d<unsigned int> gc;
                gc.x = { 0, 1 };
                gc.y = { 0, 1 };
                const auto bc = s.get_bc();
                const int2 periodic = make_int2(
                    bc.x.lower == em2d::species::bc::periodic,
                    bc.y.lower == em2d::species::bc::periodic );
                grid::tiled2d<float> charge( s.get_grid_ntiles(), s.get_tile_dims(), gc, periodic );
                charge.zero();
                s.deposit_charge( charge );
                charge.add_from_gc();
                return gather_scalar( charge );
            },
            "Deposit the charge density into a new 2D array, shape (ny, nx)." )

        .def( "get_phasespace", []( const em2d::species & s,
                em2d::phasespace::quantity q, pair_f range, int size ) {
                check_initialized( s );
                if ( size <= 0 ) throw nb::value_error( "size must be > 0" );
                return fill_array1d( size, [&]( float * d ) {
                    s.dep_phasespace( d, q, to_float2( range ), size ); } );
            }, "quant"_a, "range"_a, "size"_a,
            "Deposit a 1D phasespace density into a new array." )
        .def( "get_phasespace", []( const em2d::species & s,
                em2d::phasespace::quantity q0, pair_f range0, int size0,
                em2d::phasespace::quantity q1, pair_f range1, int size1 ) {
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
    // Cathode
    // =====================================================================

    nb::class_<em2d::cathode, em2d::species>( m, "Cathode",
        "Particle species injected continuously from an x wall." )
        .def( "__init__", []( em2d::cathode * self, const std::string & name, float m_q, pair_u ppc,
                edge::pos wall, float ufl ) {
                new (self) em2d::cathode( name, m_q, to_uint2( ppc ), wall, ufl );
            },
            "name"_a, "m_q"_a, "ppc"_a, "wall"_a, "ufl"_a,
            "Create a cathode.\n\n"
            "Parameters\n----------\n"
            "name : str\n    Species name\n"
            "m_q : float\n    Mass over charge ratio\n"
            "ppc : (int, int)\n    Number of particles per cell\n"
            "wall : edge\n    Injection wall (edge.lower or edge.upper, along x)\n"
            "ufl : float\n    Fluid generalized velocity (sign is ignored)" )
        .def_ro( "ufl",  &em2d::cathode::ufl,  "Fluid generalized velocity" )
        .def_ro( "wall", &em2d::cathode::wall, "Injection wall" )
        .def_rw( "start", &em2d::cathode::start, "Injection start time" )
        .def_rw( "end",   &em2d::cathode::end,   "Injection end time" )
        .def_rw( "n0",    &em2d::cathode::n0,    "Reference density" )
        .def_rw( "inj_current", &em2d::cathode::inj_current, "Deposit the current of injected particles" )
        .def_prop_rw( "uth",
            []( const em2d::cathode & c ) { return from_float3( c.uth ); },
            []( em2d::cathode & c, tuple_f3 v ) { c.uth = to_float3( v ); },
            "Temperature of injected particles" )
    ;

    // =====================================================================
    // Simulation
    // =====================================================================

    nb::class_<em2d::simulation>( m, "Simulation", "EM2D simulation." )
        .def( "__init__", []( em2d::simulation * self, pair_u ntiles, pair_u nx, pair_f box,
                float dt, pair_b periodic ) {
                new (self) em2d::simulation( to_uint2( ntiles ), to_uint2( nx ), to_float2( box ), dt,
                    make_int2( periodic.first, periodic.second ) );
            },
            "ntiles"_a, "nx"_a, "box"_a, "dt"_a, "periodic"_a = pair_b{ true, true },
            "Create a simulation (see em2d.Simulation for the documented interface)." )
        .def( "__repr__", []( const em2d::simulation & s ) {
            std::ostringstream r;
            r << "<em2d.Simulation, ntiles: " << s.grid_ntiles << ", nx: " << s.tile_dims
              << ", box: " << s.box << ", dt: " << s.dt << ">";
            return r.str();
        } )
        .def( "add_species", &em2d::simulation::add_species, "species"_a,
            nb::keep_alive<1, 2>(),
            "Add a particle species (it is kept alive by the simulation)." )
        .def_prop_ro( "emf",     []( em2d::simulation & s ) -> em2d::emf & { return s.emf; },
            nb::rv_policy::reference_internal, "Electromagnetic field" )
        .def_prop_ro( "current", []( em2d::simulation & s ) -> em2d::current & { return s.current; },
            nb::rv_policy::reference_internal, "Electric current density" )
        .def_prop_ro( "ntiles",   []( const em2d::simulation & s ) { return from_uint2( s.grid_ntiles ); }, "Number of tiles" )
        .def_prop_ro( "nx",       []( const em2d::simulation & s ) { return from_uint2( s.tile_dims ); }, "Tile size (cells)" )
        .def_prop_ro( "dims",     []( const em2d::simulation & s ) { return from_uint2( s.grid_ntiles * s.tile_dims ); }, "Grid size (cells)" )
        .def_prop_ro( "box",      []( const em2d::simulation & s ) { return from_float2( s.box ); }, "Simulation box size" )
        .def_prop_ro( "dt",       []( const em2d::simulation & s ) { return s.dt; }, "Time step" )
        .def_prop_ro( "periodic", []( const em2d::simulation & s ) {
                return pair_b{ s.periodic.x != 0, s.periodic.y != 0 }; }, "Periodic boundaries (x, y)" )
        .def_prop_ro( "iter",  []( em2d::simulation & s ) { return s.get_iter(); }, "Completed iterations" )
        .def_prop_ro( "t",     []( em2d::simulation & s ) { return s.get_t(); },    "Simulation time" )
        .def_prop_ro( "nmove", &em2d::simulation::get_nmove, "Total number of particles moved" )
        .def( "set_moving_window", &em2d::simulation::set_moving_window,
            "Turn on the moving window (call after adding all species, before the first iteration)" )
        .def( "validate_bc", &em2d::simulation::validate_bc,
            "Check that the emf, current and species boundary conditions are consistent" )
        .def( "advance", &em2d::simulation::advance, nb::call_guard<nb::gil_scoped_release>(),
            "Advance the simulation 1 iteration" )
        .def( "advance_mov_window", &em2d::simulation::advance_mov_window, nb::call_guard<nb::gil_scoped_release>(),
            "Advance the simulation 1 iteration using a moving window" )
        .def( "energy_info", []( em2d::simulation & s ) { return capture( [&]{ s.energy_info(); } ); },
            "Energy diagnostic, as a string" )
    ;

    // =====================================================================
    // laser submodule
    // =====================================================================

    nb::module_ laser = m.def_submodule( "laser", "Laser pulses." );

    bind_pulse< em2d::laser::pulse, em2d::emf >( laser )
        .def_rw( "filter", &em2d::laser::pulse::filter, "Number of filter passes" );

    nb::class_<em2d::laser::plane_wave, em2d::laser::pulse>( laser, "PlaneWave" )
        .def( nb::init<>(), "Plane wave laser pulse (set parameters as attributes)." )
        .def( "__repr__", []( const em2d::laser::plane_wave & l ) {
            std::ostringstream s; s << "<em2d.laser.PlaneWave, " << l << ">"; return s.str();
        } );

    nb::class_<em2d::laser::gaussian, em2d::laser::pulse>( laser, "Gaussian" )
        .def( nb::init<>(), "Gaussian beam laser pulse (set parameters as attributes)." )
        .def_rw( "W0",    &em2d::laser::gaussian::W0,    "Beam waist" )
        .def_rw( "focus", &em2d::laser::gaussian::focus, "Focal plane position (x)" )
        .def_rw( "axis",  &em2d::laser::gaussian::axis,  "Beam axis position (y)" )
        .def( "__repr__", []( const em2d::laser::gaussian & l ) {
            std::ostringstream s; s << "<em2d.laser.Gaussian, " << l << ">"; return s.str();
        } );
}
