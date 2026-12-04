/**
 * @file bindings.cpp
 * @brief Python bindings (nanobind) for the ZPIC em2ds code (spectral solver)
 * 
 * @note The pure Python layer (python/zpic/em2ds) adds string arguments,
 *       plotting routines and other conveniences on top of the classes
 *       defined here.
 *
 * @note Shared by all backends: built as a C++ source for openmp, and as a
 *       CUDA source (through a generated .cu file that includes this one)
 *       for cuda. Backend specific code goes in src/<backend>/nb_backend.hpp.
 */

#include "em2ds.hpp"
#include "laser.hpp"

#include "nb_backend.hpp"
#include "info.hpp"

using namespace zpic_nb;

namespace {

using complex_t = em2ds::emf::complex_t;

/// @brief k-space component of a vector k-space grid, rotated so that ky is monotonic
carray2d gather_kspace( const grid::flat2d_xyz<complex_t> * fld, fcomp::cart fc ) {
    if ( fld == nullptr ) throw std::runtime_error( "k-space grid is not allocated" );
    const auto dims = fld -> get_grid_dims();
    return wrap_carray2d( grid::fft::kspace_to_host( grid::fft::kspace_component( *fld, fc ), dims ), dims.y, dims.x );
}

/// @brief k-space scalar grid, rotated so that ky is monotonic
carray2d gather_kspace( const grid::flat2d<complex_t> * fld ) {
    if ( fld == nullptr ) throw std::runtime_error( "k-space grid is not allocated" );
    const auto dims = fld -> get_grid_dims();
    return wrap_carray2d( grid::fft::kspace_to_host( fld -> data(), dims ), dims.y, dims.x );
}

} // anonymous namespace

NB_MODULE(_core, m) {
    m.doc() = "ZPIC em2ds bindings (2D electromagnetic PIC code, spectral solver, " ZPIC_BACKEND " backend)";

    bind_info( m, []{ print_sys_info( em2ds::sys_info ); }, print_build_info );

    m.def( "courant", []( pair_u ntiles, pair_u nx, pair_f box ) {
            return em2ds::courant( to_uint2(ntiles), to_uint2(nx), to_float2(box) );
        }, "ntiles"_a, "nx"_a, "box"_a,
        "Courant (CFL) time step limit for the given grid" );

    m.def( "dk", []( pair_f box ) { return from_float2( grid::fft::dk( to_float2( box ) ) ); },
        "box"_a, "Cell size in k-space" );

    // =====================================================================
    // Enums
    // =====================================================================

    nb::enum_<coord::cart2d>( m, "cart", "Cartesian axis selector." )
        .value( "x", coord::cart2d::x )
        .value( "y", coord::cart2d::y );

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
    nb::enum_<em2ds::phasespace::quantity>( pha_mod, "quant", "Phase-space quantity selector." )
        .value( "x",  em2ds::phasespace::quantity::x )
        .value( "y",  em2ds::phasespace::quantity::y )
        .value( "ux", em2ds::phasespace::quantity::ux )
        .value( "uy", em2ds::phasespace::quantity::uy )
        .value( "uz", em2ds::phasespace::quantity::uz );

    // =====================================================================
    // Filters (spectral)
    // =====================================================================

    nb::module_ filter_mod = m.def_submodule( "filter", "Spectral filters for the charge / current density." );

    nb::class_<em2ds::filter::digital>( filter_mod, "Digital", "Abstract base class for spectral filters." );

    nb::class_<em2ds::filter::none, em2ds::filter::digital>( filter_mod, "None_" )
        .def( nb::init<>(), "No filtering." )
        .def( "__repr__", []( const em2ds::filter::none & ) { return "<filter.None_>"; } );

    nb::class_<em2ds::filter::lowpass, em2ds::filter::digital>( filter_mod, "Lowpass" )
        .def( "__init__", []( em2ds::filter::lowpass * self, pair_f cutoff ) {
                new (self) em2ds::filter::lowpass( to_float2( cutoff ) );
            }, "cutoff"_a = pair_f{ 0.5f, 0.5f },
            "Sharp spectral lowpass filter, cutoff (x, y) as a fraction of the\n"
            "Nyquist mode, in [0, 1]" )
        .def( "__repr__", []( const em2ds::filter::lowpass & ) { return "<filter.Lowpass>"; } );

    // =====================================================================
    // EMF
    // =====================================================================

    nb::class_<em2ds::emf> emf_cls( m, "EMF", "Electromagnetic field (spectral solver)." );

    nb::enum_<em2ds::emf::quantity>( emf_cls, "field", "Field selector." )
        .value( "e",   em2ds::emf::quantity::e,   "Electric field" )
        .value( "b",   em2ds::emf::quantity::b,   "Magnetic field" )
        .value( "fe",  em2ds::emf::quantity::fe,  "Electric field (k-space)" )
        .value( "fet", em2ds::emf::quantity::fet, "Transverse electric field (k-space)" )
        .value( "fb",  em2ds::emf::quantity::fb,  "Magnetic field (k-space)" );

    nb::enum_<em2ds::emf::bc::type>( emf_cls, "bc_type", "EMF boundary condition type." )
        .value( "none",     em2ds::emf::bc::none )
        .value( "periodic", em2ds::emf::bc::periodic )
        .value( "pec",      em2ds::emf::bc::pec )
        .value( "pmc",      em2ds::emf::bc::pmc );

    emf_cls
        .def_prop_ro( "iter", &em2ds::emf::get_iter, "Completed iterations" )
        .def_prop_ro( "dt",   &em2ds::emf::get_dt,   "Time step" )
        .def_prop_ro( "t",    []( const em2ds::emf & e ) { return e.get_iter() * e.get_dt(); }, "Simulation time" )
        .def_prop_ro( "box",  []( const em2ds::emf & e ) { return from_float2( e.box ); }, "Simulation box size" )
        .def_prop_ro( "dx",   []( const em2ds::emf & e ) { return from_float2( e.get_dx() ); }, "Cell size" )
        .def_prop_ro( "dims", []( const em2ds::emf & e ) { return from_uint2( e.E -> get_grid_dims() ); }, "Grid size (cells)" )
        .def_prop_ro( "bc",   []( const em2ds::emf & e ) { return from_bc( e.get_bc() ); },
            "Boundary conditions (always periodic)" )
        .def( "__repr__", []( const em2ds::emf & e ) {
            return "<em2ds.EMF, iter: " + std::to_string( e.get_iter() ) + ">";
        } )
        .def( "save", &em2ds::emf::save, "field"_a, "fc"_a,
            "Save a field component to disk (EMF/ directory)." )
        .def( "get_energy", []( const em2ds::emf & e ) {
                double3 ene_E{}, ene_B{};
                e.get_energy( ene_E, ene_B );
                return std::make_pair(
                    std::make_tuple( ene_E.x, ene_E.y, ene_E.z ),
                    std::make_tuple( ene_B.x, ene_B.y, ene_B.z ) );
            },
            "Field energy, ((Ex, Ey, Ez), (Bx, By, Bz))." )
        .def( "gather", []( const em2ds::emf & e, em2ds::emf::quantity f, fcomp::cart fc ) {
                if ( f == em2ds::emf::quantity::e ) return gather_component( e.E, fc );
                if ( f == em2ds::emf::quantity::b ) return gather_component( e.B, fc );
                throw nb::value_error( "use gather_k() for k-space fields" );
            }, "field"_a, "fc"_a,
            "Gather a (real space) field component into a new 2D array, shape (ny, nx)." )
        .def( "gather_k", []( const em2ds::emf & e, em2ds::emf::quantity f, fcomp::cart fc ) {
                switch( f ) {
                case em2ds::emf::quantity::fe:  return gather_kspace( e.fE,  fc );
                case em2ds::emf::quantity::fet: return gather_kspace( e.fEt, fc );
                case em2ds::emf::quantity::fb:  return gather_kspace( e.fB,  fc );
                default: throw nb::value_error( "use gather() for real space fields" );
                }
            }, "field"_a, "fc"_a,
            "Gather a k-space field component into a new complex 2D array,\n"
            "shape (nky, nkx), with ky running from -floor(ny/2) dk.y to\n"
            "floor((ny-1)/2) dk.y and kx from 0 to (nx/2) dk.x" )
    ;

    // =====================================================================
    // Current
    // =====================================================================

    nb::class_<em2ds::current> cur_cls( m, "Current", "Electric current density." );

    nb::enum_<em2ds::current::quantity>( cur_cls, "quantity", "Current quantity selector." )
        .value( "j",  em2ds::current::quantity::j,  "Current density" )
        .value( "fj", em2ds::current::quantity::fj, "Current density (k-space)" );

    nb::enum_<em2ds::current::bc::type>( cur_cls, "bc_type", "Current boundary condition type." )
        .value( "none",       em2ds::current::bc::none )
        .value( "periodic",   em2ds::current::bc::periodic )
        .value( "reflecting", em2ds::current::bc::reflecting );

    cur_cls
        .def_prop_ro( "iter", &em2ds::current::get_iter, "Completed iterations" )
        .def_prop_ro( "dt",   &em2ds::current::get_dt,   "Time step" )
        .def_prop_ro( "t",    []( const em2ds::current & c ) { return c.get_iter() * c.get_dt(); }, "Simulation time" )
        .def_prop_ro( "box",  []( const em2ds::current & c ) { return from_float2( c.get_box() ); }, "Simulation box size" )
        .def_prop_ro( "dims", []( const em2ds::current & c ) { return from_uint2( c.J -> get_grid_dims() ); }, "Grid size (cells)" )
        .def( "__repr__", []( const em2ds::current & c ) {
            return "<em2ds.Current, iter: " + std::to_string( c.get_iter() ) + ">";
        } )
        .def_prop_rw( "bc",
            []( const em2ds::current & c ) { return from_bc( c.get_bc() ); },
            []( em2ds::current & c, bc_tuple<em2ds::current::bc::type> bc ) { c.set_bc( to_bc( bc ) ); },
            "Boundary conditions, ((x lower, x upper), (y lower, y upper))" )
        .def( "set_filter", &em2ds::current::set_filter, "filter"_a,
            "Set the spectral filter (a copy is stored)." )
        .def( "save", &em2ds::current::save, "quant"_a, "fc"_a,
            "Save a current density component to disk (CURRENT/ directory)." )
        .def( "gather", []( const em2ds::current & c, fcomp::cart fc ) {
                return gather_component( c.J, fc );
            }, "fc"_a, "Gather a current component into a new 2D array, shape (ny, nx)." )
        .def( "gather_k", []( const em2ds::current & c, fcomp::cart fc ) {
                return gather_kspace( c.fJ, fc );
            }, "fc"_a, "Gather a k-space current component into a new complex 2D array, see EMF.gather_k()" )
    ;

    // =====================================================================
    // Charge
    // =====================================================================

    nb::class_<em2ds::charge> chg_cls( m, "Charge", "Electric charge density." );

    nb::enum_<em2ds::charge::quantity>( chg_cls, "quantity", "Charge quantity selector." )
        .value( "rho",  em2ds::charge::quantity::rho,  "Charge density" )
        .value( "frho", em2ds::charge::quantity::frho, "Charge density (k-space)" );

    nb::enum_<em2ds::charge::bc::type>( chg_cls, "bc_type", "Charge boundary condition type." )
        .value( "none",       em2ds::charge::bc::none )
        .value( "periodic",   em2ds::charge::bc::periodic )
        .value( "reflecting", em2ds::charge::bc::reflecting );

    chg_cls
        .def_prop_ro( "iter", &em2ds::charge::get_iter, "Completed iterations" )
        .def_prop_ro( "dt",   &em2ds::charge::get_dt,   "Time step" )
        .def_prop_ro( "t",    []( const em2ds::charge & c ) { return c.get_iter() * c.get_dt(); }, "Simulation time" )
        .def_prop_ro( "box",  []( const em2ds::charge & c ) { return from_float2( c.get_box() ); }, "Simulation box size" )
        .def_prop_ro( "dims", []( const em2ds::charge & c ) { return from_uint2( c.rho -> get_grid_dims() ); }, "Grid size (cells)" )
        .def( "__repr__", []( const em2ds::charge & c ) {
            return "<em2ds.Charge, iter: " + std::to_string( c.get_iter() ) + ">";
        } )
        .def_prop_rw( "bc",
            []( em2ds::charge & c ) { return from_bc( c.get_bc() ); },
            []( em2ds::charge & c, bc_tuple<em2ds::charge::bc::type> bc ) { c.set_bc( to_bc( bc ) ); },
            "Boundary conditions, ((x lower, x upper), (y lower, y upper))" )
        .def( "set_filter", &em2ds::charge::set_filter, "filter"_a,
            "Set the spectral filter (a copy is stored)." )
        .def( "save", &em2ds::charge::save, "quant"_a,
            "Save the charge density to disk (CHARGE/ directory)." )
        .def( "gather", []( const em2ds::charge & c ) { return gather_scalar( *c.rho ); },
            "Gather the charge density into a new 2D array, shape (ny, nx)." )
        .def( "gather_k", []( const em2ds::charge & c ) { return gather_kspace( c.frho ); },
            "Gather the k-space charge density into a new complex 2D array, see EMF.gather_k()" )
    ;

    // =====================================================================
    // udist / density
    // =====================================================================

    bind_udist< em2ds::udist::type, em2ds::udist::none, em2ds::udist::cold,
        em2ds::udist::thermal, em2ds::udist::thermal_corr >( m );

    bind_density< coord::cart2d, em2ds::density::profile, em2ds::density::none,
        em2ds::density::uniform, em2ds::density::step, em2ds::density::slab,
        em2ds::density::sphere >( m );

    // =====================================================================
    // Species
    // =====================================================================

    nb::class_<em2ds::species> sp_cls( m, "Species", "Particle species." );

    nb::enum_<em2ds::species::bc::type>( sp_cls, "bc_type", "Species boundary condition type." )
        .value( "open",       em2ds::species::bc::open )
        .value( "periodic",   em2ds::species::bc::periodic )
        .value( "reflecting", em2ds::species::bc::reflecting );

    nb::enum_<em2ds::species::pusher>( sp_cls, "pusher", "Particle pusher." )
        .value( "boris", em2ds::species::pusher::boris )
        .value( "euler", em2ds::species::pusher::euler );

    sp_cls
        .def( "__init__", []( em2ds::species * self, const std::string & name, float m_q, pair_u ppc,
                const em2ds::udist::type * udist, const em2ds::density::profile * density ) {
                new (self) em2ds::species( name, m_q, to_uint2( ppc ) );
                if ( udist )   self -> set_udist( *udist );
                if ( density ) self -> set_density( *density );
            },
            "name"_a, "m_q"_a, "ppc"_a, nb::kw_only(),
            "udist"_a.none() = nb::none(), "density"_a.none() = nb::none(),
            "Create a particle species." )
        .def_ro( "name", &em2ds::species::name, "Species name" )
        .def_ro( "m_q",  &em2ds::species::m_q,  "Mass over charge ratio" )
        .def_rw( "push_type", &em2ds::species::push_type, "Particle pusher" )
        .def( "__repr__", []( const em2ds::species & s ) {
            return "<em2ds.Species, name: " + s.name + ", iter: " + std::to_string( s.get_iter() ) + ">";
        } )
        .def( "set_udist",   &em2ds::species::set_udist,   "udist"_a,   "Set the velocity distribution (before initialization)" )
        .def( "set_density", &em2ds::species::set_density, "density"_a, "Set the density profile (before initialization)" )
        .def_prop_rw( "bc",
            []( em2ds::species & s ) { return from_bc( s.get_bc() ); },
            []( em2ds::species & s, bc_tuple<em2ds::species::bc::type> bc ) { s.set_bc( to_bc( bc ) ); },
            "Boundary conditions, ((x lower, x upper), (y lower, y upper))" )

        .def_prop_ro( "initialized", []( const em2ds::species & s ) { return s.get_iter() >= 0; },
            "True once the species has been added to a simulation" )
        .def_prop_ro( "iter",   []( const em2ds::species & s ) { return s.get_iter(); }, "Completed iterations" )
        .def_prop_ro( "dt",     &em2ds::species::get_dt, "Time step" )
        .def_prop_ro( "t",      []( const em2ds::species & s ) { return s.get_iter() * s.get_dt(); }, "Simulation time" )
        .def_prop_ro( "box",    []( const em2ds::species & s ) { return from_float2( s.get_box() ); }, "Simulation box size" )
        .def_prop_ro( "dx",     []( const em2ds::species & s ) { return from_float2( s.get_dx() ); }, "Cell size" )
        .def_prop_ro( "ntiles", []( const em2ds::species & s ) { return from_uint2( s.get_grid_ntiles() ); }, "Number of tiles" )
        .def_prop_ro( "nx",     []( const em2ds::species & s ) { return from_uint2( s.get_tile_dims() ); }, "Tile size (cells)" )
        .def_prop_ro( "np",     []( const em2ds::species & s ) { check_initialized( s ); return s.total_np(); }, "Number of particles" )
        .def_prop_ro( "energy", &em2ds::species::get_energy, "Time centered kinetic energy" )
        .def_prop_ro( "nmove",  &em2ds::species::get_nmove,  "Total number of particles moved" )

        .def( "save", []( const em2ds::species & s ) { check_initialized( s ); s.save(); },
            "Save particle data to disk (PARTICLES/ directory)" )
        .def( "save_charge", []( const em2ds::species & s ) { check_initialized( s ); s.save_charge(); },
            "Save charge density to disk (CHARGE/ directory)" )
        .def( "save_phasespace", []( const em2ds::species & s,
                em2ds::phasespace::quantity q, pair_f range, int size ) {
                check_initialized( s );
                if ( size <= 0 ) throw nb::value_error( "size must be > 0" );
                s.save_phasespace( q, to_float2( range ), size );
            }, "quant"_a, "range"_a, "size"_a, "Save a 1D phasespace density (PHASESPACE/ directory)" )
        .def( "save_phasespace", []( const em2ds::species & s,
                em2ds::phasespace::quantity q0, pair_f range0, int size0,
                em2ds::phasespace::quantity q1, pair_f range1, int size1 ) {
                check_initialized( s );
                if ( size0 <= 0 || size1 <= 0 ) throw nb::value_error( "size0 and size1 must be > 0" );
                if ( q0 >= q1 ) throw nb::value_error( "quant1 must be indexed higher than quant0" );
                s.save_phasespace( q0, to_float2( range0 ), size0, q1, to_float2( range1 ), size1 );
            }, "quant0"_a, "range0"_a, "size0"_a, "quant1"_a, "range1"_a, "size1"_a,
            "Save a 2D phasespace density (PHASESPACE/ directory)" )

        .def( "gather", []( const em2ds::species & s, part2d::quantity q ) {
                check_initialized( s );
                float2 scale = make_float2( 1, 0 );
                if ( q == part2d::quantity::x ) scale.x = s.get_dx().x;
                if ( q == part2d::quantity::y ) scale.x = s.get_dx().y;
                return fill_array1d( s.total_np(), [&]( float * d ) { s.gather( q, d, scale ); } );
            }, "quant"_a,
            "Gather a particle quantity into a new 1D array (positions in simulation units)." )

        .def( "get_charge", []( em2ds::species & s ) {
                check_initialized( s );
                bounds_2d<unsigned int> gc;
                gc.x = { 0, 1 };
                gc.y = { 0, 1 };
                const auto bc = s.get_bc();
                const int2 periodic = make_int2(
                    bc.x.lower == em2ds::species::bc::periodic,
                    bc.y.lower == em2ds::species::bc::periodic );
                grid::tiled2d<float> charge( s.get_grid_ntiles(), s.get_tile_dims(), gc, periodic );
                charge.zero();
                s.deposit_charge( charge );
                charge.add_from_gc();
                return gather_scalar( charge );
            }, "Deposit the charge density into a new 2D array, shape (ny, nx)." )

        .def( "get_phasespace", []( const em2ds::species & s,
                em2ds::phasespace::quantity q, pair_f range, int size ) {
                check_initialized( s );
                if ( size <= 0 ) throw nb::value_error( "size must be > 0" );
                return fill_array1d( size, [&]( float * d ) {
                    s.dep_phasespace( d, q, to_float2( range ), size ); } );
            }, "quant"_a, "range"_a, "size"_a, "Deposit a 1D phasespace density into a new array." )
        .def( "get_phasespace", []( const em2ds::species & s,
                em2ds::phasespace::quantity q0, pair_f range0, int size0,
                em2ds::phasespace::quantity q1, pair_f range1, int size1 ) {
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

    nb::class_<em2ds::simulation>( m, "Simulation", "EM2DS simulation." )
        .def( "__init__", []( em2ds::simulation * self, pair_u ntiles, pair_u nx, pair_f box,
                float dt, pair_b periodic ) {
                new (self) em2ds::simulation( to_uint2( ntiles ), to_uint2( nx ), to_float2( box ), dt,
                    make_int2( periodic.first, periodic.second ) );
            },
            "ntiles"_a, "nx"_a, "box"_a, "dt"_a, "periodic"_a = pair_b{ true, true },
            "Create a simulation (see zpic.em2ds.Simulation for the documented interface)." )
        .def( "__repr__", []( const em2ds::simulation & s ) {
            return "<em2ds.Simulation, ntiles: " + str( s.grid_ntiles ) + ", nx: " + str( s.tile_dims ) +
                ", box: " + str( s.box ) + ", dt: " + str( s.dt ) + ">";
        } )
        .def( "add_species", &em2ds::simulation::add_species, "species"_a,
            nb::keep_alive<1, 2>(), "Add a particle species (it is kept alive by the simulation)." )
        .def_prop_ro( "emf",     []( em2ds::simulation & s ) -> em2ds::emf & { return s.emf; },
            nb::rv_policy::reference_internal, "Electromagnetic field" )
        .def_prop_ro( "current", []( em2ds::simulation & s ) -> em2ds::current & { return s.current; },
            nb::rv_policy::reference_internal, "Electric current density" )
        .def_prop_ro( "charge",  []( em2ds::simulation & s ) -> em2ds::charge & { return s.charge; },
            nb::rv_policy::reference_internal, "Electric charge density" )
        .def_prop_ro( "ntiles",   []( const em2ds::simulation & s ) { return from_uint2( s.grid_ntiles ); }, "Number of tiles" )
        .def_prop_ro( "nx",       []( const em2ds::simulation & s ) { return from_uint2( s.tile_dims ); }, "Tile size (cells)" )
        .def_prop_ro( "dims",     []( const em2ds::simulation & s ) { return from_uint2( s.grid_ntiles * s.tile_dims ); }, "Grid size (cells)" )
        .def_prop_ro( "box",      []( const em2ds::simulation & s ) { return from_float2( s.box ); }, "Simulation box size" )
        .def_prop_ro( "dt",       []( const em2ds::simulation & s ) { return s.dt; }, "Time step" )
        .def_prop_ro( "periodic", []( const em2ds::simulation & s ) {
                return pair_b{ s.periodic.x != 0, s.periodic.y != 0 }; }, "Periodic boundaries (x, y)" )
        .def_prop_ro( "iter",  []( const em2ds::simulation & s ) { return s.get_iter(); }, "Completed iterations" )
        .def_prop_ro( "t",     []( const em2ds::simulation & s ) { return s.get_t(); },    "Simulation time" )
        .def_prop_ro( "nmove", &em2ds::simulation::get_nmove, "Total number of particles moved" )
        .def( "advance", &em2ds::simulation::advance, nb::call_guard<nb::gil_scoped_release>(),
            "Advance the simulation 1 iteration" )
        .def( "energy_info", []( em2ds::simulation & s ) { return capture( [&]{ s.energy_info(); } ); },
            "Energy diagnostic, as a string" )
    ;

    // =====================================================================
    // laser submodule
    // =====================================================================

    nb::module_ laser = m.def_submodule( "laser", "Laser pulses." );

    bind_pulse< em2ds::laser::pulse, em2ds::emf >( laser )
        .def_prop_rw( "filter",
            []( const em2ds::laser::pulse & p ) { return from_float2( p.filter ); },
            []( em2ds::laser::pulse & p, pair_f f ) { p.filter = to_float2( f ); },
            "Spectral lowpass filter cutoff (x, y), fraction of the Nyquist mode" );

    nb::class_<em2ds::laser::plane_wave, em2ds::laser::pulse>( laser, "PlaneWave" )
        .def( nb::init<>(), "Plane wave laser pulse (set parameters as attributes)." )
        .def( "__repr__", []( const em2ds::laser::plane_wave & l ) { return "<laser.PlaneWave, " + str( l ) + ">"; } );

    nb::class_<em2ds::laser::gaussian, em2ds::laser::pulse>( laser, "Gaussian" )
        .def( nb::init<>(), "Gaussian beam laser pulse (set parameters as attributes)." )
        .def_rw( "W0",    &em2ds::laser::gaussian::W0,    "Beam waist" )
        .def_rw( "focus", &em2ds::laser::gaussian::focus, "Focal plane position (x)" )
        .def_rw( "axis",  &em2ds::laser::gaussian::axis,  "Beam axis position (y)" )
        .def( "__repr__", []( const em2ds::laser::gaussian & l ) { return "<laser.Gaussian, " + str( l ) + ">"; } );
}
