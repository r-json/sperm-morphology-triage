# Contributing to SpermTriage

All contributors are expected to follow the [Code of Conduct](CODE_OF_CONDUCT.md) and our
reproducibility standards.

## Development setup

Use Python 3.11--3.13 with CPU PyTorch wheels and the pinned lockfile:

```bash
git clone https://github.com/r-json/sperm-morphology-triage.git
cd sperm-morphology-triage
python3.13 -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements-lock.txt
pip install -e ".[gui,data,dev]" --no-deps
pre-commit install
```

## Before opening a pull request

```bash
make ci
python scripts/sync_pub_docs.py --check
make -C paper check   # if any paper source, number, or figure changed
```

CI runs lint, formatting, mypy, unit + headless Qt GUI tests (`pytest-qt`), docs/numbers
freshness, link checking, and the LaTeX paper build. Unit tests use tiny synthetic fixtures
only: they need neither the datasets nor network access.

## Rules for research changes

* **No hand-written numbers.** Every number in `README.md`, `REPRODUCE.md`, `docs/results/`,
  `paper/`, or `presentation/` must be generated from committed files under `results/` via
  `scripts/results_numbers.py` and `scripts/sync_pub_docs.py`. Never type a result by hand.
* **Append-only provenance.** Do not edit or delete files under `results/runs/` or
  `results/method/v1/`. New runs write to new versioned directories (e.g., `results/main-v2/`).
* **Protocol changes need a new ADR** in `docs/adr/` and a new split version (`v2`).
* **New experiments go in a new YAML** under `configs/experiments/`, never as edits to
  `main.yaml` after its results are published.
* **Commit before training.** Runs record the checked-out git commit; dirty trees are flagged.
* Use conventional commit messages (`feat:`, `fix:`, `docs:`, `test:`, `chore:`).
