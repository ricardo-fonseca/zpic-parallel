"""Tests for the backend selection (zpic.available, set_backend, backend)"""

import importlib
import os
import subprocess
import sys

import pytest

import zpic
from zpic import _backend

def built():
    """(backend, code) pairs available in this build"""
    return [ (b, c) for b, codes in zpic.available().items() for c in codes ]

def test_available():
    av = zpic.available()
    assert set(av) == set(_backend.BACKENDS)
    for codes in av.values():
        assert set(codes) <= set(_backend.CODES)
    assert built(), "no codes were built"

def test_invalid_backend():
    with pytest.raises(ValueError, match = "Invalid backend"):
        zpic.set_backend("bogus")

def test_alias_is_backend_module():
    b = zpic.backend()
    code = zpic.available()[b][0]
    mod = importlib.import_module(f"zpic.{code}")
    assert mod is importlib.import_module(f"zpic.{b}.{code}")
    assert getattr(zpic, code) is mod
    assert zpic.backend() == b

def test_backend_locked(monkeypatch):
    b = zpic.backend()
    importlib.import_module(f"zpic.{zpic.available()[b][0]}")
    other = "cuda" if b == "openmp" else "openmp"
    # Pretend the other backend is built, so that set_backend() gets to the lock check
    av = zpic.available()
    av[other] = av[other] or ("em2d",)
    monkeypatch.setattr(_backend, "available", lambda: av)
    with pytest.raises(RuntimeError, match = "already using"):
        zpic.set_backend(other)
    zpic.set_backend(b)

def test_backend_env():
    env = dict(os.environ, ZPIC_BACKEND = "bogus")
    r = subprocess.run([sys.executable, "-c", "import zpic.em2d"],
        env = env, capture_output = True, text = True)
    assert r.returncode != 0 and "Invalid backend 'bogus'" in r.stderr
