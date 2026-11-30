"""Basic tests for zpic.em2ds"""

import gc
import numpy as np
import pytest

em2ds = pytest.importorskip("zpic.em2ds")

def small_sim(**kwargs):
    kwargs.setdefault("species", [ em2ds.Species("e", -1, (2,2), udist = em2ds.udist.Thermal((0.1,0.1,0.1))) ])
    return em2ds.Simulation((4,4), (8,8), (3.2,3.2), 0.07, **kwargs)

def test_run_and_gather():
    sim = small_sim()
    gc.collect()
    sim.run(1.0, energy_every = 5)
    e = sim.species[0]
    assert e.np == 4*4 * 8*8 * 2*2
    assert sim.emf.gather('E', 'x').shape == (32, 32)
    assert sim.current.gather('z').shape == (32, 32)
    assert sim.charge.gather().shape == (32, 32)
    assert np.isclose(e.get_charge().mean(), -1.0, atol = 1e-4)
    assert len(sim.energy_history) > 2

def test_kspace():
    sim = small_sim()
    sim.run(0.5)
    fe = sim.emf.gather_k('E', 'x')
    assert fe.shape == (32, 17) and np.iscomplexobj(fe)
    # The k-space charge DC mode matches the total (filtered) charge
    frho = sim.charge.gather_k()
    assert frho.shape == (32, 17)
    rho = sim.charge.gather()
    assert np.isclose(frho[16, 0].real, rho.sum(), rtol = 1e-3)

def test_fatal_errors_raise():
    with pytest.raises(RuntimeError):
        em2ds.Simulation((4,4), (8,8), (3.2,3.2), 1.0)
    with pytest.raises(RuntimeError):
        em2ds.filter.Lowpass((2.0, 0.5))

def test_laser():
    ntiles, nx, box = (8, 2), (16, 16), (12.8, 3.2)
    dt = 0.99 * em2ds.courant(ntiles, nx, box)
    sim = em2ds.Simulation(ntiles, nx, box, dt)
    em2ds.laser.PlaneWave(start = 9.0, fwhm = 2.0, a0 = 1.0, omega0 = 10.0).add(sim.emf)
    sim.run(2.0)
    assert np.max(np.abs(sim.emf.gather('E', 'y'))) > 0.5
