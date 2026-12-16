#!/usr/bin/env python3
"""
Checks the files written by the em2d unit tests (run from the directory
where the tests were run):

    ./mpgrun 4 ./zpic_test && ./check_save.py

test_save():

    test2d.zdf          - grid::tiled2d<float>
    vec2d-y-000000.zdf  - y component of grid::tiled2d_vec3<float>

    Both hold 1 + i + nx * j, the vec3 file with a minus sign.

test_diag_save() (diag_setup: 16 x 8 cells of 0.5 x 0.4, dt = 0.24, thermal
electrons with 2 x 2 particles per cell, n = 1, moving window, 10
iterations):

    CHARGE/electrons/electrons-charge-000010.zdf
    PARTICLES/electrons/particles-electrons-000010.zdf
    PHASESPACE/electrons/electrons-{x,xux,xy}-000010.zdf

    The charge density and the phasespaces are rebuilt from the particle
    file (linear weighting, as in species::deposit_charge() and
    species::dep_phasespace()) and must match the saved values. Positions
    and the x axes are in the lab frame, i.e. they include the window motion
    (4 moves of 1 cell after 10 iterations).
"""

import sys
import os
import numpy as np

sys.path.insert( 0, os.path.join( os.path.dirname( os.path.abspath(__file__) ), "../../zdf/python" ) )
import zdf

nerr = 0
def check( cond, msg ):
    global nerr
    print( f"  {'OK    ' if cond else 'FAILED'} {msg}" )
    if not cond: nerr += 1

def section( name, f ):
    """Runs a group of checks; an exception (e.g. a file that cannot be read) is a failure"""
    try:
        f()
    except Exception as e:
        check( False, f"{name}: {type( e ).__name__}: {e}" )

# -----------------------------------------------------------------------------
# test_save()
# -----------------------------------------------------------------------------

print( "Grids (test_save)" )

def expected_grid( shape ):
    ny, nx = shape
    j, i = np.meshgrid( np.arange( ny ), np.arange( nx ), indexing = "ij" )
    return 1 + i + nx * j

def check_test2d():
    data, info = zdf.read( "test2d.zdf" )
    check( np.array_equal( data, expected_grid( data.shape ) ), f"test2d.zdf: grid (y,x) = {data.shape}" )

def check_vec2d():
    vdata, vinfo = zdf.read( "vec2d-y-000000.zdf" )
    ny, nx = vdata.shape
    check( np.array_equal( vdata, -expected_grid( vdata.shape ).astype( np.float32 ) ), f"vec2d-y-000000.zdf: grid (y,x) = {vdata.shape}" )
    check( [ ( a.min, a.max ) for a in vinfo.grid.axis ] == [ ( 0, nx ), ( 0, ny ) ], "vec2d-y-000000.zdf: axis ranges" )

section( "test2d.zdf", check_test2d )
section( "vec2d-y-000000.zdf", check_vec2d )

# -----------------------------------------------------------------------------
# test_diag_save()
# -----------------------------------------------------------------------------

gdims = np.array( [ 16, 8 ] )
dx    = np.array( [ 0.5, 0.4 ], dtype = np.float32 ).astype( np.float64 )
box   = ( gdims * np.array( [ 0.5, 0.4 ], dtype = np.float32 ) ).astype( np.float32 ).astype( np.float64 )
ppc   = 4
dt    = 0.24
niter = 10
q     = -1.0 / ppc          # charge per particle (n = 1)

# Window moves (see moving_window::needs_move())
n_move = 0
for it in range( 1, niter + 1 ):
    if it * dt > dx[0] * ( n_move + 1 ): n_move += 1
motion = n_move * dx[0]

it = f"{niter:06d}"

def check_axis( fname, info, ranges ):
    ax = [ ( float( a.min ), float( a.max ) ) for a in info.grid.axis ]
    ex = [ ( float( r[0] ), float( r[1] ) ) for r in ranges ]
    fmt = lambda v: ", ".join( f"[{x:g}, {y:g}]" for x, y in v )
    check( np.allclose( ax, ex, rtol = 1e-6 ), f"{fname}: axis ranges {fmt( ax )}, expected {fmt( ex )}" )
    check( info.iteration.n == niter and np.isclose( info.iteration.t, niter * dt, rtol = 1e-6 ),
        f"{fname}: iteration {info.iteration.n}, t = {info.iteration.t:g}" )

print( f"Species diagnostics (test_diag_save, window motion {motion:g})" )

# Particles
fname = f"PARTICLES/electrons/particles-electrons-{it}.zdf"
try:
    part, pinfo = zdf.read( fname )
except Exception as e:
    check( False, f"{fname}: {type( e ).__name__}: {e}" )
    print( f"{nerr} checks FAILED" )
    sys.exit( 1 )
np_ = len( part['x'] )
check( np_ > 0.9 * gdims.prod() * ppc and np_ <= gdims.prod() * ppc,
    f"{fname}: {np_} particles ({gdims.prod() * ppc} initially)" )
inside = np.all( ( part['x'] >= motion ) & ( part['x'] < motion + box[0] ) ) and \
         np.all( ( part['y'] >= 0 ) & ( part['y'] < box[1] ) )
check( inside, f"{fname}: positions inside the window" )
check( all( np.all( np.isfinite( part[k] ) ) for k in part ), f"{fname}: finite values" )

# Positions in cell units, relative to the window
X = ( part['x'].astype( np.float64 ) - motion ) / dx[0]
Y = part['y'].astype( np.float64 ) / dx[1]

# Charge density: linear weights on the nodes (node i at x = i dx), periodic
# along y; values deposited on the upper x guard node are not saved
def check_charge():
    fname = f"CHARGE/electrons/electrons-charge-{it}.zdf"
    rho, cinfo = zdf.read( fname )
    check( rho.shape == ( gdims[1], gdims[0] ), f"{fname}: shape {rho.shape}" )
    check_axis( fname, cinfo, [ ( motion, motion + box[0] ), ( 0, box[1] ) ] )
    host = np.zeros( ( gdims[1], gdims[0] + 1 ) )
    i0 = np.floor( X ).astype( int ); wx = X - i0
    j0 = np.floor( Y ).astype( int ); wy = Y - j0
    for di in ( 0, 1 ):
        for dj in ( 0, 1 ):
            w = ( wx if di else 1 - wx ) * ( wy if dj else 1 - wy )
            np.add.at( host, ( ( j0 + dj ) % gdims[1], i0 + di ), q * w )
    host = host[:, :gdims[0]]
    err = np.max( np.abs( rho - host ) ) if rho.shape == host.shape else np.inf
    check( err < 1e-5, f"{fname}: max. difference from the particle deposit {err:.2e}" )

section( "charge", check_charge )

# Phasespaces
def pha_axis( qn ):
    """Particle values (cell units for x / y, relative to the window) and cell size"""
    if qn == 'x': return X, dx[0]
    if qn == 'y': return Y, dx[1]
    return part[qn].astype( np.float64 ), 1.0

def pha_dep( qn, r, n ):
    """1D linear weights / indices of all particles"""
    v, d = pha_axis( qn )
    s = ( v - r[0] / d ) * n / ( ( r[1] - r[0] ) / d ) - 0.5
    k = np.floor( s ).astype( int )
    return k, s - k

def check_pha( fname, quants ):
    data, info = zdf.read( fname )
    shape = tuple( n for _, _, n in reversed( quants ) )
    check( data.shape == shape, f"{fname}: shape {data.shape}" )
    ranges = [ ( r[0] + ( motion if qn == 'x' else 0 ), r[1] + ( motion if qn == 'x' else 0 ) ) for qn, r, _ in quants ]
    check_axis( fname, info, ranges )

    norm = abs( q ) * dx[0] * dx[1]
    for _, r, n in quants: norm *= n / ( r[1] - r[0] )
    host = np.zeros( shape )
    dep = [ pha_dep( qn, r, n ) for qn, r, n in quants ]
    if len( quants ) == 1:
        k, w = dep[0]
        for d in ( 0, 1 ):
            kk = k + d
            m = ( kk >= 0 ) & ( kk < shape[0] )
            np.add.at( host, kk[m], ( w if d else 1 - w )[m] * norm )
    else:
        ( k0, w0 ), ( k1, w1 ) = dep
        for d0 in ( 0, 1 ):
            for d1 in ( 0, 1 ):
                a, b = k0 + d0, k1 + d1
                m = ( a >= 0 ) & ( a < shape[1] ) & ( b >= 0 ) & ( b < shape[0] )
                np.add.at( host, ( b[m], a[m] ), ( ( w0 if d0 else 1 - w0 ) * ( w1 if d1 else 1 - w1 ) )[m] * norm )
    err = np.max( np.abs( data - host ) ) / np.max( np.abs( host ) ) if data.shape == host.shape else np.inf
    check( err < 1e-4, f"{fname}: max. rel. difference from the particle deposit {err:.2e}" )

for name, quants in [
        ( "x",   [ ( 'x', ( 0, box[0] ), 32 ) ] ),
        ( "xux", [ ( 'x', ( 0, box[0] ), 32 ), ( 'ux', ( -0.5, 0.5 ), 24 ) ] ),
        ( "xy",  [ ( 'x', ( 0, box[0] ), 32 ), ( 'y', ( 0, box[1] ), 16 ) ] ) ]:
    fname = f"PHASESPACE/electrons/electrons-{name}-{it}.zdf"
    section( fname, lambda: check_pha( fname, quants ) )

print( "All files OK" if nerr == 0 else f"{nerr} checks FAILED" )
sys.exit( 0 if nerr == 0 else 1 )
