"""Shared pytest configuration: run the code tests for every built backend

The fixtures em2d, em2ds and q3d are the code modules of each backend
(zpic.openmp.em2d, zpic.cuda.em2d, ...), so every test using them runs once
per backend. cuda runs are skipped when no GPU is visible.

    pytest                          all built backends
    pytest --backend openmp         openmp only (also --backend cuda)
"""

import importlib

import pytest

import zpic

def pytest_addoption(parser):
    parser.addoption("--backend", action = "append", choices = zpic._backend.BACKENDS,
        help = "Run the code tests only for this backend (may be repeated)")

def _selected(config):
    return config.getoption("--backend") or list(zpic._backend.BACKENDS)

def _gpu():
    return zpic.cuda.device_count() > 0

def backend_params(config, code):
    """pytest.param per backend with `code` built, cuda skipped without a GPU"""
    params = []
    for b in _selected(config):
        if code not in zpic.available()[b]:
            continue
        marks = []
        if b == "cuda" and not _gpu():
            marks.append(pytest.mark.skip(reason = "no GPU visible"))
        params.append(pytest.param(b, id = b, marks = marks))
    if not params:
        params.append(pytest.param(None, id = "none",
            marks = pytest.mark.skip(reason = f"{code} not built for {_selected(config)}")))
    return params

def pytest_generate_tests(metafunc):
    for code in zpic._backend.CODES:
        if code in metafunc.fixturenames:
            metafunc.parametrize(code, backend_params(metafunc.config, code), indirect = True)
    if "backend_code" in metafunc.fixturenames:
        params = []
        for code in zpic._backend.CODES:
            for p in backend_params(metafunc.config, code):
                b = p.values[0]
                params.append(pytest.param((b, code), id = f"{p.id}-{code}", marks = p.marks))
        metafunc.parametrize("backend_code", params)

def _module(request, code):
    return importlib.import_module(f"zpic.{request.param}.{code}")

@pytest.fixture
def em2d(request):
    return _module(request, "em2d")

@pytest.fixture
def em2ds(request):
    return _module(request, "em2ds")

@pytest.fixture
def q3d(request):
    return _module(request, "q3d")
