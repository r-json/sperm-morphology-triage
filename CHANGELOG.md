# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project uses
[Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased] - research-grade rewrite (`spermtriage`)

### Changed (desktop app, 2026-12-29)
- The desktop window is rebuilt in the style of a SwiftUI macOS app, still in PySide6 so it
  runs on Linux, Windows and macOS: review queues, a cell list with thumbnails, the cell image
  and an inspector. Marking a referred cell as reviewed is the one primary action.
- New triage line: every analysed cell on the confidence axis, cut by the certified threshold.
  Small batches show cell images, larger ones dots and the largest a histogram. It replaces
  the confidence gauge (`widgets/confidence_gauge.py` is removed).
- New: an "Awaiting review" queue, search by file name, drag and drop, zoom and pan, Grad-CAM
  strength, and Stop for long batches.
- The intended-use notice stays visible when the sidebar or the inspector is hidden. The
  warning above the image now appears only when a model has no certified threshold or its
  weights are missing.
- New `desktopLight` and `desktopDark` themes in `design/tokens.json`; a test checks that text
  meets the WCAG AA contrast ratio. The web demo's themes are unchanged.

### Fixed (desktop app, 2026-12-29)
- Switching models left the previous model's results on screen beside the new model's
  threshold. Results are now cleared, and the app asks first if review marks or notes would
  be lost (also when opening new images).

### Added (paper review, 2026-11-08)
- `spermtriage report --out <name>` writes a new results version without touching a
  published one. `results/main-v2/`: same runs as `results/main/`, every existing value
  unchanged, plus columns for review findings C1 (direction of the temperature-scaling
  tests: median, share of images improved, rank-biserial r, paired t on the mean), C2
  (folds each mean is over; SGR coverage over certified folds only) and M1 (corrected t with
  n_train = images fitted on, as a sensitivity). See `docs/review/CODE_REVIEW.md`.
- `evaluation.stats.signed_rank_summary`.
- Paper D (`docs/paper/DECISION.md`): `scripts/paper_posthoc_d.py` (pre-registered post-hoc
  analyses P1-P5 into `results/paper-v1/`), `scripts/export_scores_d.py`,
  `reporting/numbers.py` and `reporting/paper_figures.py` behind
  `scripts/results_numbers.py --latex/--check`, `tests/unit/test_paper_numbers.py`, the LaTeX
  paper in `paper/` (IEEEtran, five chapters) and `scripts/check_paper.sh`.
- `scripts/results_numbers.py` default output now counts folds that accept nothing
  separately instead of as "not below 95%", and uses the real fold count.

### Added (paper review, Phases 7-8, 2026-11-09/10)
- `scripts/paper_revision_d.py`: pre-registered post-hoc analyses P6-P9 for the reviewer
  panel (sperm-only and per-sample results, test-image twins, model-based label shift) and
  `results/paper-v1/smidsB_member_probs.csv.gz`, the per-image calibration and test
  probabilities of every T\* member, from which all 30 Session E certificates refit exactly.
- Reviews and the response: `docs/paper/reviews/R1-R4.md`, `docs/paper/REVIEW_RESPONSE.md`.
- `paper/.gitignore` for LaTeX build outputs.

### Fixed (paper)
- `scripts/check_paper.sh` now finds IEEEtran's references heading (`R EFERENCES` in
  pdftotext) and no longer fails the pipeline on SIGPIPE under `pipefail`.
- The paper described HuSHeM's certificates as using a 25% calibration split; they use the
  15% early-stopping split and are approximate. It also called a non-member T\*'s "best
  member". Both corrected (`docs/paper/REVIEW_RESPONSE.md`).

### Added
- `spermtriage` Python package (src layout) replacing the notebook and the legacy GUI.
- Official-dataset download with SHA-256 verification, hashed manifests, a pixel-level
  duplicate policy and leakage-free stratified 5-fold splits with separate validation and
  calibration subsets.
- PyTorch + timm backbones, two-stage fine-tuning and frozen-feature linear probes.
- Post-hoc temperature scaling, certified selective prediction (SGR), and split conformal
  prediction (LAC, APS, randomised APS, class-conditional LAC).
- Statistics: pooled bootstrap CIs, corrected resampled t-tests, Wilcoxon tests and Holm
  correction.
- `spermtriage report`: `results/main/summary.csv`, `aggregate.csv`, `statistical_tests.csv`,
  `tables.md` and 300-dpi figures.
- Model registry with weights hashing; one `Predictor` shared by the CLI and the GUI.
- PySide6 desktop app with a certified "Refer to expert" state, batch analysis, Grad-CAM
  and CSV export.
- Tests (unit, integration, GUI), CI, ruff, mypy, pre-commit, lockfile, ADRs, data card,
  model card, CITATION.cff.

### Fixed
- Dataset sizes and class names: HuSHeM has 216 images, not 1,540. SMIDS has 3,000 images
  in the classes Normal, Abnormal and Non-sperm.
- Transfer learning stacked a new head on the old softmax; heads are now rebuilt from
  features.
- Backbone-specific input normalisation was never applied.
- The GUI applied SMIDS labels to the HuSHeM model and ignored the model selector.

### Removed
- Committed dataset copies (about 14,000 images); data are now downloaded and hash-verified.
- The legacy notebook and PyQt5 GUI, partly adapted from an unlicensed third-party project
  (see NOTICE.md); they remain in git history at `fa4ada5`.
- Superseded helper docs and scripts (were in `docs/legacy/`; removed 2026-11-08, still in git history at `fa4ada5`).
- Results with no producing run: MobileNet/GoogleNet results and precision/recall/F1 values.
- Claims of features that were not implemented: grid search, ablation, significance tests
  and ensembling.

## [0.1.0-legacy] - 2025-07-03

Initial commit (`87431a0`): TensorFlow notebook, PyQt5 GUI and committed datasets. An earlier
version of this file listed it as "1.0.0 (2024-12-30)" with accuracy and feature claims that
the audit (`docs/research/01_audit.md`) found unsupported, so it is renumbered here. The
notebook, GUI and dataset copies were removed from the default branch and remain in git
history at `fa4ada5`.
