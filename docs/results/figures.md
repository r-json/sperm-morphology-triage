# Figure Gallery

All publication figures are generated as vector PDFs using a single colour-blind-safe
Okabe--Ito palette (`T*` = `#0072B2`, `AniFA` = `#D55E00`, `Ilhan-8` = `#009E73`, reference =
`#999999`), embedded TrueType fonts (`pdf.fonttype = 42`), and metadata-free deterministic
output.

## Main Paper Figures (`paper/figures/`)

| Paper Fig. | File | Generator | Description |
| --- | --- | --- | --- |
| Fig. 1 | `paper/figures/fig_accuracy_coverage.pdf` | `src/spermtriage/reporting/paper_figures.py` (`fig_accuracy_coverage`) | Accepted-image accuracy vs. coverage on pooled SMIDS confirmatory folds (`n = 15`), with certified LTT operating points for `T*`, `Ilhan-8`, and `AniFA` against the 95% target. |
| Fig. 2 | `paper/figures/fig_min_n.pdf` | `src/spermtriage/reporting/paper_figures.py` (`fig_min_n`) | Certified LTT coverage and fraction of non-empty draws as SMIDS calibration size is subsampled from 25 to 583 images (200 draws; 10th--90th percentile band), overlaid with the LTT floor (`n_0 = 59`) and HuSHeM's fold size (`24--26`). |
| Fig. 3 | `paper/figures/fig_per_class.pdf` | `src/spermtriage/reporting/paper_figures.py` (`fig_per_class`) | Per-true-class referral rate and accepted-image accuracy with fold-mean 95% CIs on SMIDS (`Normal`, `Abnormal`, `Non-sperm`), highlighting the `Abnormal` shortfall below 95%. |

## Supplementary Vector Figures (`paper/figures/`)

| Supp. Fig. | File | Generator | Description |
| --- | --- | --- | --- |
| Fig. S1 | `paper/figures/supp_per_fold_cov.pdf` | `scripts/build_supplementary_artifacts.py` (`fig_supp_per_fold_cov`) | Per-fold certified LTT coverage across all 15 SMIDS Session E folds (`r0f0`--`r2f4`) comparing `T*`, `Ilhan-8`, and `AniFA`. |
| Fig. S2 | `paper/figures/supp_leakage_hist.pdf` | `scripts/build_supplementary_artifacts.py` (`fig_supp_leakage_hist`) | Histogram of pixel-identical training copies leaking into naive 5-fold SMIDS test splits across 1,000 random seeds (`n = 5,000` simulated folds). |
| Fig. S3 | `paper/figures/supp_reliability.pdf` | `scripts/build_supplementary_artifacts.py` (`fig_supp_reliability`) | Pooled reliability diagrams (raw softmax vs. temperature-scaled) for the CPU prototype (`mobilenetv3-ft`) on HuSHeM (`n = 216`) and SMIDS (`n = 2,947`). |

## Desktop Prototype Screenshots (`docs/img/`)

Regenerated headlessly via `QT_QPA_PLATFORM=offscreen python scripts/capture_gui_screenshots.py`:

- **SMIDS (certified fold-0 demo model):** `docs/img/gui_smids.png`
- **HuSHeM (uncertified — refers all images):** `docs/img/gui_hushem.png`
