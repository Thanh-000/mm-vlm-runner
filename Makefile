PYTHON ?= python

.PHONY: install test anonymity-check build-colab figures

install:
	$(PYTHON) -m pip install --no-build-isolation --no-deps -e .

test:
	$(PYTHON) -m pytest -v

anonymity-check:
	$(PYTHON) -m pytest -v tests/test_anonymity_and_clean_code.py

build-colab:
	$(PYTHON) scripts/build_iccv_supplementary_colab.py
	$(PYTHON) scripts/build_v6_fast_pilot_colab.py

figures:
	$(PYTHON) scripts/generate_iccv_paper_figures.py --pdf-dir paper_iccv/figures
