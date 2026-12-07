.PHONY: test bench wheel install smoke docker clean

PYTHON ?= python3

test:
	PYTHONPATH=src $(PYTHON) -m unittest discover -s tests -v

install:
	$(PYTHON) -m pip install -e .

bench:
	$(PYTHON) benchmarks/issue_bench.py --mode auto --json-out benchmarks/results/issue_final.json

wheel:
	rm -rf dist build src/*.egg-info
	$(PYTHON) -m pip wheel --no-deps -w dist .

smoke:
	$(PYTHON) -m localize.cli --version
	$(PYTHON) -m localize.cli rank --root . "rank symbols against an issue" | head -5

docker: wheel
	docker build -t localize:0.1.0 -f docker/Dockerfile .

clean:
	rm -rf build dist src/*.egg-info __pycache__ src/localize/__pycache__ tests/__pycache__
