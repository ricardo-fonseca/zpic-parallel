"""Tests for the cuda backend that do not need a GPU: runtime queries, and CUDA
errors raised as Python exceptions instead of terminating the interpreter"""

import subprocess
import sys

import pytest

import zpic

cuda_codes = zpic.available()["cuda"]
pytestmark = pytest.mark.skipif(not cuda_codes, reason = "cuda backend not built")

def test_runtime_queries():
    import zpic.cuda as zc
    n = zc.device_count()
    assert isinstance(n, int) and n >= 0
    devs = zc.devices()
    assert len(devs) == n
    for name, (major, minor), mem, sms in devs:
        assert isinstance(name, str) and major > 0 and mem > 0 and sms > 0
    assert (zc.status() == "") == (n > 0)
    from zpic.cuda import _runtime
    assert _runtime.runtime_version()[0] >= 11

def test_auto_backend():
    # 'auto' picks cuda only when a GPU is visible
    expected = "cuda" if zpic.cuda.device_count() > 0 else "openmp"
    assert zpic._backend._auto() == expected

def test_build_info():
    from zpic.cuda.em2d import _core
    s = _core.build_info()
    assert "Backend         : cuda" in s
    assert "GPU arch        : " in s

# Minimal simulation of each code, used to trigger CUDA calls
_SIMULATION = {
    "em2d":  "mod.Simulation((2, 2), (16, 16), (3.2, 3.2), 0.07)",
    "em2ds": "mod.Simulation((2, 2), (16, 16), (3.2, 3.2), 0.07)",
    "q3d":   "mod.Simulation(2, (2, 2), (16, 16), (3.2, 3.2), 0.05)",
}

@pytest.mark.skipif(zpic.available()["cuda"] and zpic.cuda.device_count() > 0,
                    reason = "a GPU is visible")
@pytest.mark.parametrize("code", [ c for c in cuda_codes if c in _SIMULATION ])
def test_no_gpu_errors_are_exceptions(code):
    # Without a usable GPU every CUDA call fails: these must raise, not exit.
    # Run in a subprocess so that a regression (std::exit) does not take the
    # test session down with it.
    script = f"""
import importlib
mod = importlib.import_module("zpic.cuda.{code}")
for f in (mod._core.sys_info, lambda: {_SIMULATION[code]}):
    try:
        f()
        print("NO EXCEPTION")
    except RuntimeError as e:
        print("RuntimeError:", str(e)[:60])
print("alive")
"""
    r = subprocess.run([sys.executable, "-c", script], capture_output = True, text = True)
    assert r.returncode == 0, r.stderr
    lines = r.stdout.splitlines()
    assert lines[-1] == "alive"
    assert all(l.startswith("RuntimeError:") for l in lines[:-1]), r.stdout
