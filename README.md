# SpermTriage

**Certified expert referral for sperm morphology classification: finite-sample risk guarantees on SMIDS, quantified calibration-size limits on HuSHeM, and a benchmark integrity audit.**

[![CI](https://github.com/r-json/sperm-morphology-triage/actions/workflows/ci.yml/badge.svg)](https://github.com/r-json/sperm-morphology-triage/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
![Python](https://img.shields.io/badge/python-3.11%E2%80%933.13-blue)
[![DOI](https://img.shields.io/badge/DOI-pending%20Zenodo%20release-lightgrey)](CITATION.cff)
[![Paper](https://img.shields.io/badge/paper-PDF%20(LaTeX%20source)-b31b1b)](paper/main.tex)

> **Research decision support only. Not a medical device.** Not for clinical diagnosis or
> treatment decisions. Every **Refer to expert** output must be reviewed by a qualified person.

SpermTriage studies when an automated sperm morphology classifier can safely auto-classify a
single-cell microscopy image and when it must **refer the cell to an expert** with a
finite-sample statistical guarantee (Learn-then-Test / Selection with Guaranteed Risk). Every
number reported in this repository and in the accompanying paper is generated from committed
result files (`results/**`) via SHA-256-pinned scripts—never typed by hand.

![SpermTriage desktop prototype](docs/img/gui_hushem.png)

## Quickstart (5 commands)

```bash
git clone https://github.com/r-json/sperm-morphology-triage.git && cd sperm-morphology-triage
python3.13 -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements-lock.txt && pip install -e ".[gui]" --no-deps
spermtriage fetch-weights && spermtriage gui              # or: make reproduce-paper-fast
```

## Key paper results (Certified Expert Referral)

<!-- BEGIN:AUTO:PAPER_D_RESULTS -->
<!-- END:AUTO:PAPER_D_RESULTS -->

## Benchmark integrity findings

<!-- BEGIN:AUTO:INTEGRITY_RESULTS -->
<!-- END:AUTO:INTEGRITY_RESULTS -->

## Desktop prototype & main reliability study (CPU-feasible MobileNetV3)

<!-- BEGIN:AUTO:MAIN_STUDY_RESULTS -->
<!-- END:AUTO:MAIN_STUDY_RESULTS -->

## Honest limitations

1. **Statistical, not regulatory, certification.** Finite-sample risk control holds per image
   under exchangeability with the calibration split; it is not a clinical validation.
2. **No patient identifiers.** Neither HuSHeM nor SMIDS releases donor IDs, so patient-level
   splitting is impossible on public data.
3. **Class-conditional gap.** Overall risk control does not protect the minority-error
   `Abnormal` class uniformly; class-conditional certification requires larger calibration sets.
4. **Demo model vs. paper system.** The desktop GUI (`spermtriage gui`) and web demo
   (`demo/app.py`) ship CPU-feasible `MobileNetV3-Large` fold-0 weights (`models/registry.yaml`),
   not the multi-member GPU ensemble `T*` evaluated in the paper.

## Reproducing the paper

See [`REPRODUCE.md`](REPRODUCE.md) for the complete table-, figure-, and macro-level map.

```bash
# Fast path: regenerate every paper number, table, figure, PDF & freshness check (< 5 min, CPU)
make reproduce-paper-fast

# Build supplementary material and Beamer presentation slides from the same generated files
make supplementary
make slides

# Run the offline CI suite (lint, type-check, unit + GUI tests)
make ci
```

## Interactive demo & desktop app

- **Desktop app (PySide6):** `spermtriage fetch-weights && spermtriage gui` (or download a
  pre-built binary from the [GitHub Releases](https://github.com/r-json/sperm-morphology-triage/releases)
  page). Includes calibrated probabilities, certified Auto-classify / Refer to expert triage,
  conformal prediction sets, Grad-CAM heat maps, batch folder analysis, and CSV/HTML report
  export.
- **Web demo (Gradio / Hugging Face Spaces):** see [`demo/README.md`](demo/README.md). Runs
  `spermtriage.inference` directly on CPU with zero re-implemented preprocessing and no image
  storage.

## Datasets (CC BY 4.0; not redistributed)

| Dataset | Images | Classes | Official source |
| --- | --- | --- | --- |
| **HuSHeM** | 216 (131 x 131 px heads) | Normal 54, Tapered 53, Pyriform 57, Amorphous 52 | Shaker et al. (2017), [doi:10.17632/tt3yj2pf38.3](https://doi.org/10.17632/tt3yj2pf38.3), CC BY 4.0 |
| **SMIDS** | 3,000 raw -> 2,947 deduplicated | Normal 1,002, Abnormal 972, Non-sperm 973 | Ilhan et al. (2020), [doi:10.17632/6xvdhc9fyb.1](https://doi.org/10.17632/6xvdhc9fyb.1), CC BY 4.0 |

Run `spermtriage data` to download and SHA-256-verify both datasets directly from Mendeley Data.
See [`docs/data_card.md`](docs/data_card.md) and [`docs/model_card.md`](docs/model_card.md).

## Repository map

| Path | Role |
| --- | --- |
| [`src/spermtriage/`](src/spermtriage/) | Core package: data, models, training, calibration/SGR/LTT/conformal evaluation, AniFA method, inference, PySide6 GUI, reporting |
| [`paper/`](paper/) | LaTeX manuscript (`main.tex`), supplementary material (`supplementary.tex`), SHA-256-pinned `generated/` macros & tables, vector `figures/` |
| [`presentation/`](presentation/) | Beamer slide deck (`slides.tex`) and graphical abstract built from `paper/generated/` |
| [`demo/`](demo/) | CPU Gradio web demo reusing `spermtriage.inference` |
| [`results/`](results/) | Append-only experiment outputs and [`results/INDEX.md`](results/INDEX.md) |
| [`docs/`](docs/) | Documentation index ([`docs/README.md`](docs/README.md)), experiment registry ([`docs/experiments/INDEX.md`](docs/experiments/INDEX.md)), model/data cards, ADRs, venue guides |
| [`scripts/`](scripts/) | Analysis, post-hoc, figure, and freshness scripts ([`scripts/README.md`](scripts/README.md)) |
| [`notebooks/`](notebooks/) | Kaggle T4 GPU notebooks for pipeline replications and Session E |
| [`models/`](models/) | Versioned model registry (`registry.yaml`) and release checksum manifest (`release_manifest.json`) |

## Citation

See [`CITATION.cff`](CITATION.cff) (and `.zenodo.json`).

```bibtex
@software{rosel2026spermtriage,
  author  = {Rosel, Arjay N. and Agarin, Lawrence Ivan P. and Sanchez, Aaliyah Reign T.},
  title   = {SpermTriage: Certified Expert Referral for Sperm Morphology Classification},
  year    = {2026},
  url     = {https://github.com/r-json/sperm-morphology-triage},
  version = {1.0.0-paper},
  note    = {[VERIFY: DOI after Zenodo release]}
}
```

## Team, supervision & license

- **Authors:** Arjay N. Rosel, Lawrence Ivan P. Agarin, Aaliyah Reign T. Sanchez — College of
  Computer and Information Sciences, Polytechnic University of the Philippines (PUP).
- **Supervisor:** Regine Criseno.
- **License:** MIT for original code, configs, scripts, and documentation (see
  [`LICENSE`](LICENSE) and [`NOTICE.md`](NOTICE.md)). Datasets are CC BY 4.0.
