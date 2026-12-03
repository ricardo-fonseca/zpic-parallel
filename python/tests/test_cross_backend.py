"""Cross-check the openmp and cuda backends (requires both built and a GPU)

Both backends inject particles in the same order (particle index in cell,
then cell, per tile) and draw thermal velocities from the same counter based
Philox streams, keyed by (particle index in tile, tile id). Right after
initialization they must therefore hold the same particles, in the same order.

After that the results can only agree to round-off: the cuda deposits, the
particle sort and the fluid velocity correction of the thermal distribution
use atomics (summation order varies), and compilers contract operations
differently (FMA). The run checks use short simulations and tolerances
relative to the field amplitude (see TOLERANCES).

The tolerances were calibrated without a GPU, from the difference between two
openmp builds with different round-off (AVX2 with FMA vs scalar): the largest
differences were 3e-8 for the initial momenta (thermal correction), 4.5e-5
relative for the fields (q3d mode 1 current), 7e-7 for the charge, 5e-7 for
the sorted particle data (2e-6 with the moving window) and 3e-6 relative for
the phasespaces, i.e. margins of 22x to 200x. The openmp backend is
itself only reproducible to round-off when running on more than one thread
(about 5e-7 relative in the fields; single threaded runs are bitwise
reproducible), which test_openmp_reproducible checks with the same
tolerances; it also runs the cases without a GPU.

The cases and `compare()` are also used to calibrate the tolerances:

    python3 test_cross_backend.py run <backend> <code> <out.npz>
    python3 test_cross_backend.py compare <ref.npz> <other.npz>
"""

import importlib

import numpy as np

# --------------------------------------------------------------------------- #
# Cases: each returns a dict of named arrays (or scalars) to compare
# --------------------------------------------------------------------------- #

def _thermal_em2d(mod, code):
    sp = mod.Species("e", -1, (2, 2), udist = mod.udist.Thermal((0.1, 0.1, 0.1), (0.0, 0.0, 0.05)))
    sim = mod.Simulation((4, 4), (16, 16), (6.4, 6.4), 0.07, species = [sp])
    return sim, sp, "xy"

def _thermal_q3d(mod, code):
    nmodes, ntiles, nx, box = 2, (4, 2), (16, 16), (6.4, 3.2)
    dt = 0.5 * mod.courant(nmodes, ntiles, nx, box)
    sp = mod.Species("e", -1, (2, 2, 4), udist = mod.udist.Thermal((0.05, 0.05, 0.05)))
    sim = mod.Simulation(nmodes, ntiles, nx, box, dt, species = [sp])
    return sim, sp, "zr"

def thermal(mod, code, steps = 30):
    """Thermal plasma: initial particles, then fields, charge and particles
    after `steps` iterations"""
    sim, sp, (q0, q1) = (_thermal_q3d if code == "q3d" else _thermal_em2d)(mod, code)
    out = {}
    # Initial particles, in buffer order (must match exactly / to round-off)
    for q in (q0, q1):
        out[f"init.pos.{q}"] = sp.gather(q)
    for q in ("ux", "uy", "uz"):
        out[f"init.u.{q}"] = sp.gather(q)

    sim.run(steps * sim.dt * 0.999, energy_every = steps)
    out["run.np"] = np.array(sp.np)
    h = sim.energy_history[-1]
    for k in ("e", "E", "B"):
        out[f"run.energy.{k}"] = np.array(h[k])

    if code == "q3d":
        for m in range(sim.nmodes):
            for f in "EB":
                for fc in ("z", "r", "th"):
                    out[f"run.field.{f}{fc}.m{m}"] = sim.emf.gather(f, fc, m)
            for fc in ("z", "r", "th"):
                out[f"run.field.J{fc}.m{m}"] = sim.current.gather(fc, m)
            out[f"run.charge.m{m}"] = sp.get_charge(m)
    else:
        for f in "EB":
            for fc in "xyz":
                out[f"run.field.{f}{fc}"] = sim.emf.gather(f, fc)
        for fc in "xyz":
            out[f"run.field.J{fc}"] = sim.current.gather(fc)
        out["run.charge"] = sp.get_charge()

    # Particle order differs after the sort: compare distributions
    for q in (q0, q1, "ux", "uy", "uz"):
        out[f"run.sorted.{q}"] = np.sort(sp.gather(q))
    return out

def laser(mod, code):
    """Laser pulse in vacuum (no particles)"""
    if code == "q3d":
        nmodes, ntiles, nx, box = 2, (8, 2), (16, 16), (12.8, 3.2)
        dt = 0.9 * mod.courant(nmodes, ntiles, nx, box)
        sim = mod.Simulation(nmodes, ntiles, nx, box, dt)
        mod.laser.Gaussian(start = 9.0, fwhm = 2.0, a0 = 1.0, omega0 = 10.0,
            W0 = 2.0, focus = 10.0).add(sim.emf)
        sim.run(2.0)
        return { f"run.field.{f}{fc}.m{m}": sim.emf.gather(f, fc, m)
                 for m in range(nmodes) for f in "EB" for fc in ("z", "r", "th") }
    ntiles, nx, box = (8, 2), (16, 16), (12.8, 3.2)
    dt = 0.99 * mod.courant(ntiles, nx, box)
    periodic = {} if code == "em2ds" else { "periodic": (False, True) }
    sim = mod.Simulation(ntiles, nx, box, dt, **periodic)
    mod.laser.PlaneWave(start = 9.0, fwhm = 2.0, a0 = 1.0, omega0 = 10.0).add(sim.emf)
    sim.run(2.0)
    return { f"run.field.{f}{fc}": sim.emf.gather(f, fc) for f in "EB" for fc in "xyz" }

def window(mod, code):
    """Laser driven plasma with a moving window: window motion, particle
    count, fields, and phasespaces with lab frame x (z) ranges. Returns None
    for codes without a moving window (em2ds)"""
    if code == "em2ds":
        return None
    if code == "q3d":
        nmodes, ntiles, nx, box = 2, (8, 2), (16, 16), (12.8, 3.2)
        dt = 0.9 * mod.courant(nmodes, ntiles, nx, box)
        sp = mod.Species("e", -1, (2, 2, 4), density = mod.density.Step('z', 1.0, 10.0))
        sim = mod.Simulation(nmodes, ntiles, nx, box, dt, species = [sp], moving_window = True)
        mod.laser.Gaussian(start = 9.0, fwhm = 2.0, a0 = 1.0, omega0 = 10.0,
            W0 = 2.0, focus = 10.0).add(sim.emf)
        q0, fields = "z", { f"{f}{fc}.m{m}": ( f, fc, m ) for m in range(nmodes)
                            for f in "EB" for fc in ("z", "r", "th") }
    else:
        ntiles, nx, box = (8, 2), (16, 16), (12.8, 3.2)
        dt = 0.99 * mod.courant(ntiles, nx, box)
        sp = mod.Species("e", -1, (2, 2), density = mod.density.Step('x', 1.0, 10.0))
        sim = mod.Simulation(ntiles, nx, box, dt, periodic = (False, True), species = [sp],
            moving_window = True)
        mod.laser.PlaneWave(start = 9.0, fwhm = 2.0, a0 = 1.0, omega0 = 10.0).add(sim.emf)
        q0, fields = "x", { f"{f}{fc}": ( f, fc ) for f in "EB" for fc in "xyz" }
    sim.run(4.0)

    m = sim.emf.motion
    lab = (m, m + box[0])
    out = { "run.motion": np.array(m), "run.np": np.array(sp.np) }
    for k, args in fields.items():
        out[f"run.field.{k}"] = sim.emf.gather(*args)
    out[f"run.pha.{q0}"]    = sp.get_phasespace(q0, lab, 64)
    out[f"run.pha.{q0}-ux"] = sp.get_phasespace(q0, lab, 64, "ux", (-1, 1), 16)
    out[f"run.sorted.{q0}"] = np.sort(sp.gather(q0))
    return out

CASES = { "thermal": thermal, "laser": laser, "window": window }

# --------------------------------------------------------------------------- #
# Comparison
# --------------------------------------------------------------------------- #

# Tolerances, by key prefix (first match). "abs" is absolute; "rel" is relative
# to the largest reference amplitude of the same quantity: for fields the same
# field (E, B or J) over all components and modes, so that a component or mode
# holding only noise (e.g. q3d mode 1 of a thermal plasma) is measured against
# the field scale, not against its own (tiny) amplitude.
TOLERANCES = [
    ( "init.pos.",      ( "exact", 0 ) ),       # deterministic loading
    ( "init.u.",        ( "abs", 1e-6 ) ),      # fluid correction summation order
    ( "run.np",         ( "exact", 0 ) ),
    ( "run.motion",     ( "exact", 0 ) ),
    ( "run.energy.",    ( "rel", 1e-3 ) ),
    ( "run.field.",     ( "rel", 1e-3 ) ),
    ( "run.charge",     ( "abs", 1e-4 ) ),      # density ~ 1
    ( "run.sorted.",    ( "abs", 1e-4 ) ),      # positions / momenta, sorted
    ( "run.pha.",       ( "rel", 1e-3 ) ),      # phasespace densities
]

def tolerance(key):
    for prefix, tol in TOLERANCES:
        if key.startswith(prefix):
            return tol
    raise KeyError(key)

def _group(key):
    """Quantity a "rel" key is normalized with: run.field.E*, run.field.B*,
    run.field.J*, or the key itself"""
    if key.startswith("run.field."):
        return key[:len("run.field.") + 1]
    return key

def compare(ref, other):
    """Compare two case results: list of (key, kind, error, tolerance, ok)"""
    assert set(ref) == set(other), set(ref) ^ set(other)
    scales = {}
    for key, a in ref.items():
        a = np.asarray(a)
        if a.size:
            g = _group(key)
            scales[g] = max(scales.get(g, 0.0), float(np.max(np.abs(a))))
    rows = []
    for key in sorted(ref):
        a, b = np.asarray(ref[key]), np.asarray(other[key])
        kind, tol = tolerance(key)
        if a.shape != b.shape:
            rows.append((key, kind, np.inf, tol, False))
            continue
        err = float(np.max(np.abs(a - b))) if a.size else 0.0
        if kind == "rel":
            scale = scales.get(_group(key), 0.0)
            err = err / scale if scale > 0 else err
        rows.append((key, kind, err, tol, err <= tol))
    return rows

def report(rows):
    return "\n".join(f"  {'ok  ' if ok else 'FAIL'} {key:28s} {kind:5s} {err:10.3e}  (tol {tol:.0e})"
                     for key, kind, err, tol, ok in rows)

# --------------------------------------------------------------------------- #
# Tests (only collected by pytest)
# --------------------------------------------------------------------------- #

try:
    import pytest
    import zpic
except ImportError:                     # calibration runs need neither
    pytest = None

if pytest is not None:

    def _codes():
        av = zpic.available()
        both = [ c for c in zpic._backend.CODES if c in av["openmp"] and c in av["cuda"] ]
        return both or [ pytest.param(None, marks = pytest.mark.skip(
            reason = "needs a code built for both openmp and cuda")) ]

    @pytest.mark.parametrize("case", sorted(CASES))
    @pytest.mark.parametrize("code", [ c for c in zpic._backend.CODES
                                       if c in zpic.available()["openmp"] ])
    def test_openmp_reproducible(code, case, request):
        selected = request.config.getoption("--backend")
        if selected and "openmp" not in selected:
            pytest.skip("openmp not selected (--backend)")
        mod = importlib.import_module(f"zpic.openmp.{code}")
        ref = CASES[case](mod, code)
        if ref is None:
            pytest.skip(f"{case} does not apply to {code}")
        rows = compare(ref, CASES[case](mod, code))
        assert all(ok for *_, ok in rows), f"openmp run vs run, {code} {case}:\n" + report(rows)

    @pytest.mark.parametrize("case", sorted(CASES))
    @pytest.mark.parametrize("code", _codes())
    def test_openmp_vs_cuda(code, case, request):
        selected = request.config.getoption("--backend")
        if selected and not { "openmp", "cuda" } <= set(selected):
            pytest.skip("needs both backends selected (--backend)")
        if zpic.cuda.device_count() == 0:
            pytest.skip("no GPU visible")
        ref   = CASES[case](importlib.import_module(f"zpic.openmp.{code}"), code)
        if ref is None:
            pytest.skip(f"{case} does not apply to {code}")
        other = CASES[case](importlib.import_module(f"zpic.cuda.{code}"), code)
        rows = compare(ref, other)
        assert all(ok for *_, ok in rows), f"openmp vs cuda, {code} {case}:\n" + report(rows)

# --------------------------------------------------------------------------- #
# Calibration
# --------------------------------------------------------------------------- #

if __name__ == "__main__":
    import sys
    if sys.argv[1] == "run":
        backend, code, out = sys.argv[2:5]
        mod = importlib.import_module(f"zpic.{backend}.{code}")
        res = {}
        for name, case in CASES.items():
            r = case(mod, code)
            if r is not None:
                res.update({ f"{name}/{k}": v for k, v in r.items() })
        np.savez(out, **res)
    elif sys.argv[1] == "compare":
        ref, other = np.load(sys.argv[2]), np.load(sys.argv[3])
        for name in CASES:
            r = { k.split("/", 1)[1]: ref[k] for k in ref.files if k.startswith(name + "/") }
            o = { k.split("/", 1)[1]: other[k] for k in other.files if k.startswith(name + "/") }
            if r:
                print(f"{name}:\n" + report(compare(r, o)))
