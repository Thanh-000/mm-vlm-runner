PYTHON ?= python

.PHONY: install test anonymity-check figures

install:
	$(PYTHON) -m pip install --no-build-isolation --no-deps -e .

test:
	$(PYTHON) -m pytest -v

anonymity-check:
	$(PYTHON) -m pytest -v tests/test_anonymity_and_clean_code.py

figures:
	$(PYTHON) scripts/generate_iccv_paper_figures.py --pdf-dir figures
