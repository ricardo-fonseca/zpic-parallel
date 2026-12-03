"""Basic tests for em2d, run for every built backend (see conftest.py)"""

import gc
import numpy as np
import pytest


def small_sim(em2d, **kwargs):
    kwargs.setdefault("species", [ em2d.Species("e", -1, (2,2), udist = em2d.udist.Thermal((0.1,0.1,0.1))) ])
    return em2d.Simulation((4,4), (8,8), (3.2,3.2), 0.07, **kwargs)

def test_info(em2d):
    em2d.build_info()
    em2d.sys_info()

def test_fatal_errors_raise(em2d):
    with pytest.raises(RuntimeError, match = "courant"):
        em2d.Simulation((4,4), (8,8), (3.2,3.2), 1.0)

def test_invalid_arguments(em2d):
    with pytest.raises(ValueError):
        em2d.density.Step('z', 1.0, 0.0)
    with pytest.raises(ValueError):
        em2d.Species("e", -1, (2,2)).np

def test_species_lifetime(em2d):
    sim = small_sim(em2d)
    gc.collect()
    sim.run(1.0)
    assert sim.species[0].np == 4*4 * 8*8 * 2*2
    assert sim.t >= 1.0

def test_gather_shapes(em2d):
    sim = small_sim(em2d)
    sim.run(0.5)
    assert sim.emf.gather('E', 'x').shape == (32, 32)
    assert sim.current.gather('z').shape == (32, 32)
    e = sim.species[0]
    assert e.gather('x').shape == (e.np,)
    assert e.get_charge().shape == (32, 32)
    assert np.isclose(e.get_charge().mean(), -1.0, atol = 1e-4)
    assert e.get_phasespace('x', (0, 3.2), 16, 'ux', (-1, 1), 8).shape == (8, 16)

def test_energy_history(em2d):
    sim = small_sim(em2d)
    sim.run(1.0, energy_every = 5)
    assert len(sim.energy_history) > 2
    h = sim.energy_history[-1]
    assert np.isclose(h["total"], h["e"] + h["E"] + h["B"])

def test_boundary_conditions(em2d):
    e = em2d.Species("e", -1, (2,2), udist = em2d.udist.Thermal((0.2,0.2,0.2)))
    sim = em2d.Simulation((4,4), (8,8), (3.2,3.2), 0.07, periodic = (False, True), species = [e])
    sim.set_bc(x = 'pec')
    np0 = e.np
    sim.run(5.0)
    assert e.np == np0
    sim.set_bc(x = 'absorbing')
    sim.run(15.0)
    assert e.np < np0
    with pytest.raises(RuntimeError):
        sim.emf.set_bc(x = 'periodic')

def test_moving_window_laser(em2d):
    ntiles, nx, box = (8, 2), (16, 16), (12.8, 3.2)
    dt = 0.99 * em2d.courant(ntiles, nx, box)
    el = em2d.Species("e", -1, (2,2), density = em2d.density.Step('x', 1.0, 10.0))
    sim = em2d.Simulation(ntiles, nx, box, dt, periodic = (False, True), species = [el],
        moving_window = True)
    sim.current.set_filter(em2d.filter.Compensated('x', 2))
    em2d.laser.PlaneWave(start = 9.0, fwhm = 2.0, a0 = 1.0, omega0 = 10.0).add(sim.emf)
    sim.run(4.0)
    assert np.max(np.abs(sim.emf.gather('E', 'y'))) > 0.5
    assert el.np > 0

def test_cathode(em2d):
    c = em2d.Cathode("c", -1, (2,2), 'lower', 1.0, start = 0.0)
    sim = em2d.Simulation((4,4), (8,8), (3.2,3.2), 0.07, periodic = (False, True), species = [c])
    sim.run(1.0)
    assert c.np > 0

def test_moving_window_lab_frame(em2d):
    ntiles, nx, box = (8, 2), (16, 16), (12.8, 3.2)
    dt = 0.99 * em2d.courant(ntiles, nx, box)
    el = em2d.Species("e", -1, (2,2), density = em2d.density.Step('x', 1.0, 10.0))
    sim = em2d.Simulation(ntiles, nx, box, dt, periodic = (False, True), species = [el],
        moving_window = True)
    sim.run(4.0)
    assert sim.emf.motion > 0 and np.isclose(sim.emf.motion, el.motion)
    x = el.gather('x')
    assert x.min() >= el.motion and x.max() <= el.motion + box[0]

def test_moving_window_phasespace(em2d):
    ntiles, nx, box = (8, 2), (16, 16), (12.8, 3.2)
    dt = 0.99 * em2d.courant(ntiles, nx, box)
    el = em2d.Species("e", -1, (2,2), density = em2d.density.Step('x', 1.0, 10.0))
    sim = em2d.Simulation(ntiles, nx, box, dt, periodic = (False, True), species = [el],
        moving_window = True)
    sim.run(6.0)
    m = el.motion
    # x ranges are in the lab frame, for 1D and 2D phasespaces
    d = el.get_phasespace('x', (m, m + box[0]), 64)
    h, _ = np.histogram(el.gather('x'), bins = 64, range = (m, m + box[0]))
    assert m > 0 and np.corrcoef(d, h)[0, 1] > 0.99
    d2 = el.get_phasespace('x', (m, m + box[0]), 64, 'ux', (-1, 1), 8)
    assert d2.shape == (8, 64) and np.corrcoef(d2.sum(axis = 0), h)[0, 1] > 0.99
