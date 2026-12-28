.PHONY: help ci test-fast test-all reproduce-paper-fast reproduce-paper numbers supplementary slides docs sync-docs check-docs

PYTHON ?= python

help:
	@echo "SpermTriage publication targets:"
	@echo "  make reproduce-paper-fast  Regenerate numbers/tables/figures, verify docs, build & check paper (< 5 min)"
	@echo "  make reproduce-paper       Full artifact build: paper + supplementary + slides + experiment registry"
	@echo "  make supplementary         Build paper/supplementary.pdf from results/**"
	@echo "  make slides                Build presentation/slides.pdf and graphical_abstract.pdf"
	@echo "  make sync-docs             Regenerate README.md, REPRODUCE.md, docs/results/index.md, experiment registry"
	@echo "  make check-docs            Verify generated docs are up to date"
	@echo "  make ci                    Run ruff, mypy, and fast + coverage pytest suite"
	@echo "  make docs                  Build MkDocs site into site/"

numbers:
	$(PYTHON) scripts/results_numbers.py --latex paper/generated

sync-docs: numbers
	$(PYTHON) scripts/sync_pub_docs.py --write
	$(PYTHON) scripts/build_experiment_registry.py --write

check-docs:
	$(PYTHON) scripts/sync_pub_docs.py --check
	$(PYTHON) scripts/build_experiment_registry.py --check

reproduce-paper-fast: numbers check-docs
	$(MAKE) -C paper check
	$(PYTHON) -m pytest -q tests/unit/test_paper_numbers.py tests/unit/test_docs_freshness.py

supplementary: numbers
	$(MAKE) -C paper supplementary

slides: numbers
	$(MAKE) -C presentation all

reproduce-paper: reproduce-paper-fast supplementary slides

ci:
	ruff check src tests scripts
	ruff format --check src tests scripts
	mypy
	QT_QPA_PLATFORM=offscreen $(PYTHON) -m pytest --cov --cov-fail-under=80

test-fast:
	QT_QPA_PLATFORM=offscreen $(PYTHON) -m pytest -m "not slow"

test-all:
	QT_QPA_PLATFORM=offscreen $(PYTHON) -m pytest --cov --cov-fail-under=80

docs:
	mkdocs build --strict
