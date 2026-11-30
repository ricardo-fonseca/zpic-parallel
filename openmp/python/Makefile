.PHONY: dev deps build test clean

# Editable install, sources are recompiled on import when changed
dev:
	pip install --no-build-isolation -Ceditable.rebuild=true -ve .

# Install the visualization dependencies (zdf, visxd) from this repository
deps:
	pip install -e ../../zdf/python -e ../../visxd

build:
	pip wheel . -w dist/

test:
	python -m pytest -q tests

clean:
	rm -rf build dist *.egg-info
	find python -name __pycache__ -exec rm -rf {} +
