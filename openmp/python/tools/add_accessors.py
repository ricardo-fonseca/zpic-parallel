#!/usr/bin/env python3
"""Add the read-only accessors used by the Python wrapper (openmp/python) to
the openmp codes. Usage: python3 add_accessors.py <path to zpic-parallel/openmp>

Accessors that already exist are left untouched; species::dep_phasespace()
is moved to the public section."""
import os, re, sys

root = sys.argv[1]

def accessor( type_, name, expr, doc ):
    return f'''
    /**
     * @brief {doc}
     * 
     * @return {type_} 
     */
    {type_} {name}() const noexcept {{ return {expr}; }}
'''

def add( path, accessors, anchor_re ):
    p = os.path.join( root, path )
    s = open( p ).read()
    text = ''.join( accessor( *a ) for a in accessors
                    if not re.search( r'\b' + a[1] + r'\s*\(\s*\)\s*const', s ) )
    if not text:
        return
    m = list( re.finditer( anchor_re, s, re.M ) )
    if len( m ) != 1:
        raise SystemExit( f"{path}: expected 1 match for {anchor_re!r}, found {len(m)}" )
    end = m[0].end()
    s = s[:end] + text + s[end:]
    open( p, 'w' ).write( s )
    print( f"{path}: added", ", ".join( a[1] for a in accessors if a[1] in text ) )

def make_public( path ):
    """Move the dep_phasespace() declarations to the following public: section"""
    p = os.path.join( root, path )
    s = open( p ).read()
    i = s.index( '@brief Deposit 1D phasespace density' )
    a = s.rindex( '    /**', 0, i )
    # Is it already public?
    prev = max( s.rfind( 'public:', 0, a ), s.rfind( 'private:', 0, a ), s.rfind( 'protected:', 0, a ) )
    if s.startswith( 'public:', prev ):
        return
    b = s.index( 'public:\n', a )
    block = s[a:b]
    s = s[:a] + s[b:]
    c = s.index( 'public:\n', a ) + len( 'public:\n' )
    s = s[:c] + '\n' + block.rstrip() + '\n' + s[c:]
    open( p, 'w' ).write( s )
    print( f"{path}: dep_phasespace() made public" )

get_bc  = r'^\s*\w+::bc_type get_bc\( \).*\n'
get_iter = r'^    auto get_iter\(\) const \{\n\s*return iter;\n\s*\}\n'

dt     = ( 'double', 'get_dt', 'dt', 'Get the time step' )
dx     = ( 'float2', 'get_dx', 'dx', 'Get the cell size' )
box    = ( 'float2', 'get_box', 'box', 'Get the simulation box size' )
it     = ( 'int',    'get_iter', 'iter', 'Get the iteration number' )
motion = ( 'double', 'get_motion', 'mov_window.motion()', 'Get the distance moved by the moving window (0 if not active)' )
sp = [ dt, box, dx,
    ( 'uint2', 'get_grid_ntiles', 'particles ? particles -> get_grid_ntiles() : make_uint2( 0, 0 )',
      'Get the number of tiles (0 before initialize())' ),
    ( 'uint2', 'get_tile_dims', 'particles ? particles -> get_tile_dims() : make_uint2( 0, 0 )',
      'Get the tile dimensions (0 before initialize())' ) ]

for code, mw in ( ('em2d', True), ('em2ds', False), ('q3d', True) ):
    add( f'{code}/emf.hpp',     [ dt, dx ] + ( [ motion ] if mw else [] ), get_bc )
    add( f'{code}/current.hpp', [ it, dt, box ] + ( [ motion ] if mw else [] ), get_bc )
    if code == 'em2ds':
        add( f'{code}/charge.hpp', [ it, dt, box ], get_bc )
    add( f'{code}/species.hpp', sp + ( [ motion ] if mw else [] ), get_iter )
    make_public( f'{code}/species.hpp' )
