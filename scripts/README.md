# Scripts index

Every script under `scripts/` is classified below by role. Historical queue launchers are kept
at their original paths because `docs/method/06`, `07`, and `11` cite those exact commands
(`docs/review/REORG_PLAN.md` §7).

## Paper-supporting (Paper D: Certified Expert Referral)

| Script | Role | Outputs |
| --- | --- | --- |
| `results_numbers.py` | SHA-256-pinned generator and freshness checker for every LaTeX macro, table, and paper figure | `paper/generated/{numbers.tex,tab_*.tex,MANIFEST.csv}`, `paper/figures/*.pdf` |
| `sync_pub_docs.py` | Regenerates and checks auto-synced result tables in `README.md`, `REPRODUCE.md`, and `docs/results/index.md` | `README.md`, `REPRODUCE.md`, `docs/results/index.md` |
| `build_experiment_registry.py` | Builds and checks the structured experiment registry from `EXPERIMENTS.md`, `results/INDEX.md`, and result JSONs | `docs/experiments/INDEX.md` |
| `check_paper.sh` | Verifies compiled PDF: 0 undefined refs, 0 overfull boxes, embedded fonts (no Type 3), page budget | stdout / exit code |
| `confirm_95b.py` | Confirmatory evaluation of SMIDS and HuSHeM Session E / Set B certified referral rules | `results/method/x95b/{smidsB,setB}_confirmatory.json` |
| `paper_posthoc_d.py` | Pre-registered post-hoc analyses P1--P5 (min-n curve, sensitivities, near-dup checks, exploratory member check) | `results/paper-v1/paper_d_posthoc.json`, `p1_*.csv*`, `p2_p5_per_fold_coverage.csv` |
| `paper_revision_d.py` | Pre-registered revision analyses P6--P9 (sperm-only, per-sample referral, prevalence shift, test twin checks, member probability export) | `results/paper-v1/paper_d_revision.json`, `smidsB_member_probs.csv.gz` |
| `export_scores_d.py` | Exports per-image test scores for Paper D figures | `results/paper-v1/smidsB_test_scores.csv.gz` |
| `leakage_simulation.py` | Simulates 1,000 naive 5-fold splits on raw SMIDS to quantify duplicate leakage | `results/main/leakage_simulation.csv` |
| `audit_near_duplicates.py` | Perceptual dHash near-duplicate audit on HuSHeM and SMIDS | `results/method/v1/*/near_duplicates.csv` |
| `classcond_95b.py`, `classcond_power_95b.py` | Exploratory class-conditional LTT coverage and power analysis | `results/method/x95b/classcond/` |
| `members_95b.py` | Per-member SMIDS certified coverage breakdown | `results/method/x95b/` |
| `capture_gui_screenshots.py` | Headless Qt script that regenerates `docs/img/gui_*.png` screenshots | `docs/img/gui_*.png` |

## Companion method study (AniFA & rounds x92 / x95 / x95b)

| Script | Role | Status |
| --- | --- | --- |
| `run_pipeline.sh` | Resumable AniFA v1 study pipeline | Method study (frozen v1) |
| `kilic_protocol_emulation.py` | Nested vs naive protocol comparison for Kilic (2025) | Method study / replication |
| `latency_anifa.py`, `latency_95.py` | CPU inference latency measurements | Method study |
| `fusion_92.py`, `gscreen_92.py`, `g2_setA_92.py`, `smids_final_92.py`, `confirm_92.py`, `report_92.py`, `figure_coverage_92.py` | Round x92 screening, confirmation, and figures | Method study (round x92) |
| `report_95.py`, `figure_coverage_95.py` | Round x95 reporting and coverage figures | Method study (round x95) |
| `screen_95b.py`, `nscreen_95b.py`, `mask_qa_95b.py` | Round x95b pre-confirmatory screening and head-mask QA | Method study (round x95b) |

## Historical / archived launchers (retained for cited provenance)

| Script | Role | Status |
| --- | --- | --- |
| `x95_queue_1.sh` .. `x95_queue_6.sh` | Detached CPU run queues for round x95 (cited in `docs/method/06_experiments_95.md`) | Historical (do not run) |
| `run_detached.sh`, `progress.sh` | Helper wrappers for long CPU runs | Utility / historical |
| `annotate_provenance_2026_10_05.py` | One-time provenance metadata backfill on `results/runs/main/` | Historical (completed) |
