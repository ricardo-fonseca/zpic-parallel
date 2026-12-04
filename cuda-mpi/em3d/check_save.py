#!/usr/bin/env python3
"""
Checks the files written by test_save() in main.cu (run from the directory
where the test was run):

    test3d.zdf          - grid::tiled3d<float>
    vec3d-z-000000.zdf  - z component of grid::tiled3d_vec3<float>

Both hold 1 + i + nx * ( j + ny * k ), the vec3 file with a minus sign.
"""

import sys
import os
import numpy as np

sys.path.insert( 0, os.path.join( os.path.dirname( os.path.abspath(__file__) ), "../../zdf/python" ) )
import zdf

data, info = zdf.read( "test3d.zdf" )
nz, ny, nx = data.shape
k, j, i = np.meshgrid( np.arange(nz), np.arange(ny), np.arange(nx), indexing = "ij" )
expected = 1 + i + nx * ( j + ny * k )

vdata, vinfo = zdf.read( "vec3d-z-000000.zdf" )

ok = np.array_equal( data, expected ) and np.array_equal( vdata, -expected.astype( np.float32 ) )
print( f"grid (z,y,x) = {data.shape}: {'OK' if ok else 'MISMATCH'}" )
sys.exit( 0 if ok else 1 )
