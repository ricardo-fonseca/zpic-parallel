#!/usr/bin/env python3
"""
Checks the files written by test_save() in test.cu (run from the directory
where the test was run):

    ./mpgrun 4 ./zpic_test && ./check_save.py

Grid 16 x 12 x 36, cells (0.1, 0.2, 0.15), dt = 0.05, with

    rho = cos( phi ), phi = 2 pi ( 2 i / nx - 3 j / ny - 5 k / nz )
    J   = ( 0, rho / 2, 0 )

so that the r2c transforms only hold the k = (2, -3, -5) mode, which must be
found at the rotated position ky' = -3 + ny/2, kz' = -5 + nz/2 with the
matching axis values. The EM fields are the PSATD result after 1 iteration
from zero fields, and the species files hold a uniform cold species
(2^3 particles per cell, n = 1, q < 0, u = (0.1, 0.2, 0.3)), "test", and
the same species with individual particle charges (species_q) and the
density profile f = 0.25 + 0.75 x / Lx, "test_q".
"""

import sys
import os
import numpy as np

sys.path.insert( 0, os.path.join( os.path.dirname( os.path.abspath(__file__) ), "../../zdf/python" ) )
import zdf

nx, ny, nz = 16, 12, 36
dx = np.array( [ 0.1, 0.2, 0.15 ], dtype = np.float32 ).astype( np.float64 )
box = np.array( [ nx, ny, nz ] ) * dx
dt = 0.05
N = nx * ny * nz
mode = np.array( [ 2, -3, -5 ] )
dk = 2 * np.pi / box
kvec = mode * dk

nerr = 0
def check( cond, msg ):
    global nerr
    print( f"  {'OK    ' if cond else 'FAILED'} {msg}" )
    if not cond: nerr += 1

def axis_values( info, i ):
    a = info.grid.axis[i]
    n = info.grid.nx[i]
    return np.linspace( a.min, a.max, n )

k, j, i = np.meshgrid( np.arange( nz ), np.arange( ny ), np.arange( nx ), indexing = "ij" )
phi = 2 * np.pi * ( mode[0] * i / nx + mode[1] * j / ny + mode[2] * k / nz )
rho = np.cos( phi )

def check_kspace( fname, peak, tol = 1e-3 ):
    """k-space file: single mode at the rotated (kx, ky, kz) position"""
    data, info = zdf.read( fname )
    check( data.shape == ( nz, ny, nx // 2 + 1 ), f"{fname}: shape {data.shape}" )
    pos = ( mode[2] + nz // 2, mode[1] + ny // 2, mode[0] )
    kx, ky, kz = axis_values( info, 0 ), axis_values( info, 1 ), axis_values( info, 2 )
    check( np.allclose( [ kx[pos[2]], ky[pos[1]], kz[pos[0]] ], kvec, rtol = 1e-5 ),
        f"{fname}: axis values at the mode ({kx[pos[2]]:.4f}, {ky[pos[1]]:.4f}, {kz[pos[0]]:.4f}), expected {kvec}" )
    check( np.isclose( ky[1] - ky[0], dk[1], rtol = 1e-5 ) and np.isclose( kz[1] - kz[0], dk[2], rtol = 1e-5 ),
        f"{fname}: ky, kz axis spacing" )
    ref = max( abs( peak ), 1.0 )
    check( abs( data[pos] - peak ) < tol * ref, f"{fname}: value at mode {data[pos]:.6g}, expected {peak:.6g}" )
    other = data.copy(); other[pos] = 0
    check( np.max( np.abs( other ) ) < tol * ref, f"{fname}: max. value outside mode {np.max( np.abs( other ) ):.3g}" )

def check_real( fname, expected, tol = 1e-5 ):
    data, info = zdf.read( fname )
    check( data.shape == ( nz, ny, nx ), f"{fname}: shape {data.shape}" )
    ax = [ info.grid.axis[a] for a in range( 3 ) ]
    check( all( abs( ax[a].max - box[a] ) < 1e-5 for a in range( 3 ) ), f"{fname}: axis range" )
    err = np.max( np.abs( data - expected ) )
    check( err < tol * max( np.max( np.abs( expected ) ), 1e-30 ), f"{fname}: max. error {err:.3g}" )

print( "Charge / current" )
check_real( "CHARGE/rho-000001.zdf", rho )
check_kspace( "CHARGE/frho-000001.zdf", N / 2 )
check_real( "CURRENT/Jy-000001.zdf", 0.5 * rho )
check_kspace( "CURRENT/fJy-000001.zdf", N / 4 )

print( "EM fields (PSATD, 1 iteration)" )
J  = np.array( [ 0, N / 4, 0 ], dtype = complex )
rh = N / 2
kk = np.linalg.norm( kvec )
C, S_k = np.cos( kk * dt ), np.sin( kk * dt ) / kk
Jt = J - kvec * np.dot( kvec, J ) / kk**2
fEt = - S_k * Jt
fE  = fEt - 1j * kvec * rh / kk**2
fB  = 1j * ( 1 - C ) / kk**2 * np.cross( kvec, J )
check_kspace( "EMF/fEty-000001.zdf", fEt[1] )
check_kspace( "EMF/fEy-000001.zdf",  fE[1] )
check_kspace( "EMF/fBx-000001.zdf",  fB[0] )
check_real( "EMF/Ey-000001.zdf", 2 / N * np.real( fE[1] * np.exp( 1j * phi ) ), 1e-4 )
check_real( "EMF/Bx-000001.zdf", 2 / N * np.real( fB[0] * np.exp( 1j * phi ) ), 1e-4 )

print( "Species" )
data, info = zdf.read( "PARTICLES/test/particles-test-000000.zdf" )
np_exp = 8 * N
check( len( data['x'] ) == np_exp, f"particles: number {len( data['x'] )}, expected {np_exp}" )
inside = all( np.all( ( data[q] >= 0 ) & ( data[q] < box[a] ) ) for a, q in enumerate( [ 'x', 'y', 'z' ] ) )
check( inside, "particles: positions inside the box" )
check( np.allclose( data['ux'], 0.1 ) and np.allclose( data['uy'], 0.2 ) and np.allclose( data['uz'], 0.3 ),
    "particles: velocities" )
# Positions are at 1/4, 3/4 of each cell
for a, q in enumerate( [ 'x', 'y', 'z' ] ):
    c = data[q] / dx[a]
    check( np.allclose( c - np.floor( c ), 0.5, atol = 0.2501 ) and np.allclose( np.abs( c - np.floor( c ) - 0.5 ), 0.25, atol = 1e-4 ),
        f"particles: {q} positions at 1/4, 3/4 of the cells" )

data, info = zdf.read( "CHARGE/test/test-charge-000000.zdf" )
check( data.shape == ( nz, ny, nx ) and np.allclose( data, -1, atol = 1e-5 ), f"species charge: shape {data.shape}, range [{data.min():.6g}, {data.max():.6g}]" )

data, info = zdf.read( "PHASESPACE/test/test-x-000000.zdf" )
check( data.shape == ( 32, ) and np.allclose( data[1:-1], box[1] * box[2], rtol = 1e-5 ),
    f"x phasespace: interior bins {data[1]:.6g}, expected {box[1] * box[2]:.6g}" )

data, info = zdf.read( "PHASESPACE/test/test-uxuz-000000.zdf" )
du = [ 2 / 64, 2 / 32 ]
total = np.sum( data ) * du[0] * du[1]
# All particles have the same momentum, so they all add the same (float32)
# value to the same 4 bins: with ~1e4 additions per bin the rounding errors
# do not average out, and the error (up to a few 1e-3, depending on the
# order of the atomic additions, i.e. on the partition) grows linearly
check( data.shape == ( 32, 64 ) and np.isclose( total, np.prod( box ), rtol = 1e-2 ),
    f"ux-uz phasespace: shape {data.shape}, integral {total:.6g}, expected {np.prod( box ):.6g}" )
kz_, kx_ = np.unravel_index( np.argmax( data ), data.shape )
check( kx_ in ( 34, 35 ) and kz_ in ( 20, 21 ), f"ux-uz phasespace: peak at ({kx_}, {kz_})" )

print( "Species with individual particle charges (species_q)" )
def fq( x ):
    """Density profile of test_q"""
    return 0.25 + 0.75 * x / box[0]

data, info = zdf.read( "PARTICLES/test/particles-test-000000.zdf" )
check( 'q' not in data, "particles (species): no q quantity" )

data, info = zdf.read( "PARTICLES/test_q/particles-test_q-000000.zdf" )
check( 'q' in data, "particles (species_q): q quantity present" )
if 'q' in data:
    q_ref = -1.0 / 8
    x = np.asarray( data['x'], dtype = np.float64 )
    err = np.max( np.abs( np.asarray( data['q'] ) / q_ref - fq( x ) ) )
    check( len( data['q'] ) == np_exp and err < 1e-5,
        f"particles (species_q): number {len( data['q'] )}, max. |q / q_ref - f( x )| {err:.3g}" )

data, info = zdf.read( "CHARGE/test_q/test_q-charge-000000.zdf" )
# Nodes 1 .. nx-1 (node 0 gets the particles of the last cell, periodic)
expected = - fq( np.arange( 1, nx ) * dx[0] )[ np.newaxis, np.newaxis, : ]
err = np.max( np.abs( data[ :, :, 1: ] - expected ) )
check( data.shape == ( nz, ny, nx ) and err < 1e-5, f"species_q charge: max. error {err:.3g}" )

data, info = zdf.read( "PHASESPACE/test_q/test_q-x-000000.zdf" )
# The bin centers are at the particle x positions (1/4, 3/4 of the cells).
# Each bin adds ~1700 different float32 values (atomics, partition dependent
# order), so the rounding error is a few 1e-5
xc = ( np.arange( 32 ) + 0.5 ) * box[0] / 32
check( data.shape == ( 32, ) and np.allclose( data[1:-1], box[1] * box[2] * fq( xc[1:-1] ), rtol = 1e-4 ),
    f"species_q x phasespace: max. rel. error {np.max( np.abs( data[1:-1] / ( box[1] * box[2] * fq( xc[1:-1] ) ) - 1 ) ):.3g}" )

print( "All files OK" if nerr == 0 else f"{nerr} checks FAILED" )
sys.exit( 0 if nerr == 0 else 1 )
