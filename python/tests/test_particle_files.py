"""Particle files (species.save()) must hold the same values as species.gather()

Positions are saved in simulation units, measured from the lower box edge, and
along the moving window direction in the lab frame (including the window
motion), the same convention as gather() and the grid diagnostics.
"""

import glob
import importlib

import numpy as np
import pytest

import zpic

zdf = pytest.importorskip("zdf")

def _cases():
    for backend, codes in zpic.available().items():
        for code in codes:
            yield pytest.param(backend, code, id = f"{backend}-{code}")

def _setup(mod, code):
    """Small simulation; em2d and q3d use a moving window, so that positions
    include its motion"""
    if code == "em2d":
        ntiles, nx, box = (8, 2), (16, 16), (12.8, 3.2)
        dt = 0.99 * mod.courant(ntiles, nx, box)
        sp = mod.Species("e", -1, (2, 2), density = mod.density.Step('x', 1.0, 10.0),
            udist = mod.udist.Thermal((0.05, 0.05, 0.05)))
        sim = mod.Simulation(ntiles, nx, box, dt, periodic = (False, True), species = [sp],
            moving_window = True)
        return sim, sp, ("x", "y"), box[0]
    if code == "em2ds":
        ntiles, nx, box = (4, 4), (16, 16), (6.4, 6.4)
        sp = mod.Species("e", -1, (2, 2), udist = mod.udist.Thermal((0.1, 0.1, 0.1)))
        sim = mod.Simulation(ntiles, nx, box, 0.07, species = [sp])
        return sim, sp, ("x", "y"), None
    if code == "q3d":
        nmodes, ntiles, nx, box = 2, (8, 2), (16, 16), (12.8, 3.2)
        dt = 0.5 * mod.courant(nmodes, ntiles, nx, box)
        sp = mod.Species("e", -1, (2, 2, 4), density = mod.density.Step('z', 1.0, 10.0),
            udist = mod.udist.Thermal((0.05, 0.05, 0.05)))
        sim = mod.Simulation(nmodes, ntiles, nx, box, dt, species = [sp], moving_window = True)
        return sim, sp, ("z", "r"), box[0]
    raise ValueError(code)

@pytest.mark.parametrize("backend, code", list(_cases()))
def test_particle_file_matches_gather(backend, code, tmp_path, monkeypatch):
    if backend == "cuda" and zpic.cuda.device_count() == 0:
        pytest.skip("no GPU visible")
    mod = importlib.import_module(f"zpic.{backend}.{code}")

    monkeypatch.chdir(tmp_path)
    sim, sp, (q0, q1), window = _setup(mod, code)
    sim.run(4.0)
    assert sp.np > 0
    sp.save()

    files = glob.glob(str(tmp_path / "PARTICLES" / "**" / "*.zdf"), recursive = True)
    assert len(files) == 1, files
    data, info = zdf.read(files[0])

    for q in (q0, q1, "ux", "uy", "uz"):
        assert q in data, f"{q} missing from particle file ({list(data)})"
        np.testing.assert_array_equal(data[q], sp.gather(q), err_msg = f"quantity {q}")

    if window is not None:
        # The window has moved: lab frame positions extend past the box
        assert data[q0].max() > window
