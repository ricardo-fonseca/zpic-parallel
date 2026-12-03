"""Basic tests for q3d, run for every built backend (see conftest.py)"""

import gc
import numpy as np
import pytest


def test_run_and_gather(q3d):
    nmodes, ntiles, nx, box = 2, (4, 2), (16, 16), (6.4, 3.2)
    dt = 0.5 * q3d.courant(nmodes, ntiles, nx, box)
    e = q3d.Species("e", -1, (2, 2, 4), udist = q3d.udist.Thermal((0.05, 0.05, 0.05)))
    sim = q3d.Simulation(nmodes, ntiles, nx, box, dt, species = [e])
    gc.collect()
    sim.run(0.5, energy_every = 5)
    assert sim.nmodes == 2 and e.np > 0
    e0 = sim.emf.gather('E', 'z', 0)
    e1 = sim.emf.gather('E', 'r', 1)
    assert e0.shape == (32, 64) and not np.iscomplexobj(e0)
    assert e1.shape == (32, 64) and np.iscomplexobj(e1)
    assert np.iscomplexobj(e.get_charge(1))
    assert sim.emf.at_angle('E', 'x', 0.3).shape == (32, 64)
    assert len(sim.energy_history) > 2
    with pytest.raises(IndexError):
        sim.emf.gather('E', 'z', 2)

def test_laser_moving_window(q3d):
    nmodes, ntiles, nx, box = 2, (8, 2), (16, 16), (12.8, 3.2)
    dt = 0.9 * q3d.courant(nmodes, ntiles, nx, box)
    el = q3d.Species("e", -1, (2, 2, 4), density = q3d.density.Step('z', 1.0, 10.0))
    sim = q3d.Simulation(nmodes, ntiles, nx, box, dt, species = [el], moving_window = True)
    q3d.laser.Gaussian(start = 9.0, fwhm = 2.0, a0 = 1.0, omega0 = 10.0, W0 = 2.0, focus = 10.0).add(sim.emf)
    sim.run(4.0)
    assert sim.emf.motion > 0
    # Laser is in mode 1, polarized along x (theta = 0)
    ex = sim.emf.at_angle('E', 'x', 0.0)
    assert np.max(np.abs(ex)) > 0.5
    assert np.max(np.abs(sim.emf.gather('E', 'z', 0))) < np.max(np.abs(ex))
    z = el.gather('z')
    assert z.min() >= sim.emf.motion

def test_invalid(q3d):
    with pytest.raises(RuntimeError):
        q3d.Simulation(2, (4,2), (16,16), (6.4,3.2), 0.01, species = [q3d.Species("e", -1, (2, 1, 4))])
