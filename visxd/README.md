# visxd

Quick-look visualization of ZDF simulation output.

```python
import visxd as vis          # Cartesian (1D / 2D / 3D) simulations
import visxd.cyl as vis      # quasi-3D (cylindrical modes) simulations
```

`visxd.cyl` re-exports the full `visxd` API. Particle plots default to (z, r),
and the derived quantities `x = r cos θ` and `y = r sin θ` can be used wherever a
particle quantity is accepted.

## 3D grid files

3D grids are shown as 2D slices: the plane normal to `axis`, with the
remaining axes (in x, y, z order) as the horizontal and vertical axes.

```python
vis.grid3d( "EMF/Ex-000100.zdf" )                 # z slice through the center
vis.grid3d( "EMF/Ex-000100.zdf", axis = 'y', index = 12 )   # cell index
vis.grid3d( "EMF/Ex-000100.zdf", axis = 'x', pos = 4.5 )    # position
vis.grid( "EMF/Ex-000100.zdf", axis = 'x' )       # grid() / plot_data() also accept 3D files
```
