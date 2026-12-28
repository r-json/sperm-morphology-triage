# SpermTriage Documentation

> **Research decision support only. Not a medical device.** Not for clinical diagnosis or
> treatment decisions. Every **Refer to expert** result must be reviewed by a qualified person.

SpermTriage is the reproducible codebase, benchmark audit, and interactive prototype behind
**Certified Expert Referral for Sperm Morphology Classification: Guarantees on SMIDS, Limits on
HuSHeM**.

## What is in this site

- **[Results (auto-generated)](results/index.md)** — Every headline table and negative finding,
  generated directly from `results/**` and `paper/generated/MANIFEST.csv`.
- **[Figure gallery](results/figures.md)** — Vector figures for the paper and supplementary
  material, with data provenance and interpretation notes.
- **[Experiment registry](experiments/INDEX.md)** — Complete chronological registry covering
  the main reliability study, AniFA, rounds x92 / x95 / x95b, and pre-registered post-hoc
  analyses P1--P9.
- **[Model card](model_card.md)** & **[Data card](data_card.md)** — Structured intended-use,
  dataset licensing (CC BY 4.0), exact-duplicate and near-duplicate audit, and known limitations.
- **[API reference](api.md)** — Auto-generated docstrings for `spermtriage.evaluation`,
  `spermtriage.inference`, and `spermtriage.reporting`.
- **[Reviewer FAQ](faq.md)** — Direct answers to the most common methodological and
  reproducibility questions.

## Quick reproduction

```bash
git clone https://github.com/r-json/sperm-morphology-triage.git
cd sperm-morphology-triage
python3.13 -m venv .venv && source .venv/bin/activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements-lock.txt && pip install -e ".[gui]" --no-deps
make reproduce-paper-fast
```
