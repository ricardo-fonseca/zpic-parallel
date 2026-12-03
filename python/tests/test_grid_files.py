"""Grid files (fields, current, charge, phasespaces) written with a moving
window must have their x (z) axis in the lab frame: [motion, motion + box]

Phasespace ranges are given in the lab frame in Python, and relative to the
moving window ([0, box.x]) in the C++ code; both are checked."""

import glob
import importlib

import numpy as np
import pytest

zdf = pytest.importorskip("zdf")

def _assert_close(actual, desired, err_msg):
    """Equal to round-off: deposits (charge, phasespaces) use atomic adds in
    the cuda backend, so two deposits of the same particles may sum in a
    different order (observed differences ~6e-7 relative). A wrong window
    range would instead shift the data by the window motion (O(1) error)."""
    scale = float(np.max(np.abs(desired))) if np.size(desired) else 0.0
    np.testing.assert_allclose(actual, desired, rtol = 0, atol = 1e-5 * max(scale, 1e-30),
        err_msg = err_msg)

def test_grid_file_axes(backend_code, tmp_path, monkeypatch):
    # backend_code: every built (backend, code) pair, see conftest.py
    backend, code = backend_code
    if code == "em2ds":
        pytest.skip("em2ds has no moving window")
    mod = importlib.import_module(f"zpic.{backend}.{code}")
    monkeypatch.chdir(tmp_path)

    if code == "q3d":
        nmodes, ntiles, nx, box = 2, (8, 2), (16, 16), (12.8, 3.2)
        dt = 0.9 * mod.courant(nmodes, ntiles, nx, box)
        sp = mod.Species("e", -1, (2, 2, 4), density = mod.density.Step('z', 1.0, 10.0))
        sim = mod.Simulation(nmodes, ntiles, nx, box, dt, species = [sp], moving_window = True)
        sim.run(4.0)
        sim.emf.save('E', 'z', 0)
        sim.current.save('z', 0)
        sp.save_charge(0)
        charge = sp.get_charge(0)
        q0 = 'z'
    else:
        ntiles, nx, box = (8, 2), (16, 16), (12.8, 3.2)
        dt = 0.99 * mod.courant(ntiles, nx, box)
        sp = mod.Species("e", -1, (2, 2), density = mod.density.Step('x', 1.0, 10.0))
        sim = mod.Simulation(ntiles, nx, box, dt, periodic = (False, True), species = [sp],
            moving_window = True)
        sim.run(4.0)
        sim.emf.save('E', 'x')
        sim.current.save('x')
        sp.save_charge()
        charge = sp.get_charge()
        q0 = 'x'

    m = sim.emf.motion
    assert m > 0

    # Phasespaces: lab frame ranges in Python, for the whole window
    lab = (m, m + box[0])
    sp.save_phasespace(q0, lab, 64)
    sp.save_phasespace(q0, lab, 64, 'ux', (-1, 1), 16)
    pha = { 1: sp.get_phasespace(q0, lab, 64),
            2: sp.get_phasespace(q0, lab, 64, 'ux', (-1, 1), 16) }

    # The C++ deposit takes ranges relative to the moving window
    raw = mod._sp_getpha(sp, mod._phquant(q0), (0.0, box[0]), 64)
    _assert_close(raw, pha[1], "C++ window relative range")

    files = sorted(glob.glob(str(tmp_path / "**" / "*.zdf"), recursive = True))
    assert len(files) == 5, files
    for f in files:
        data, info = zdf.read(f)
        x = info.grid.axis[0]
        name = f[len(str(tmp_path)) + 1:]
        assert np.isclose(x.min, m) and np.isclose(x.max, m + box[0]), \
            f"{name}: x axis [{x.min}, {x.max}], expected [{m}, {m + box[0]}]"
        if "charge" in name.lower():
            _assert_close(data, charge, name)
        if name.startswith("PHASESPACE"):
            _assert_close(data, pha[info.grid.ndims], name)
