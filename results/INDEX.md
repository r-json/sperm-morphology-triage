# Results index

Every results directory, the command that writes it, the document that reports it, and its
status. "Published" means a number from it is already quoted in README.md,
`docs/manuscript/` or `docs/method/04_results.md`. Directories are never edited by hand:
a new analysis writes a new version (`docs/review/REORG_PLAN.md`; CLAUDE.md rule 4).
Generators were traced on 2026-11-08 by grepping `src/` and `scripts/` for each path.

## Reliability study (stratified 5-fold, one seed, separate val and calib subsets)

| Path | Written by | Reported in | Status |
| --- | --- | --- | --- |
| `results/runs/main/<ds>/<model>/fold<k>/` | `spermtriage train` (training/runner.py), then `spermtriage evaluate` (evaluation/posthoc.py) | - | Append-only provenance; 40 runs (2 datasets x 4 models x 5 folds) |
| `results/main/{summary,aggregate,statistical_tests}.csv`, `tables.md`, `figures/*.png` | `spermtriage report` (reporting/report.py) | README key results, `docs/manuscript/04_results.md` | Published; regenerates byte-identically |
| `results/main/leakage_simulation.csv` | `scripts/leakage_simulation.py` | README, manuscript RQ1 | Published |
| `results/main/efficiency.csv` | `spermtriage benchmark` (reporting/efficiency.py) | manuscript Table F | Published |
| `results/main-v2/` | `spermtriage report --experiment main --out main-v2` | `docs/review/CODE_REVIEW.md` section 8 | Current for the paper: same runs as `results/main/`, every existing value unchanged, plus columns for review findings C1, C2 and M1 |
| `models/registry.yaml` | `spermtriage register` (inference/model_registry.py), fold 0 of `results/runs/main` | `docs/model_card.md` | Deployed model (MobileNetV3, SGR); not the x95b system |

## AniFA method study and later rounds (group-aware 5-fold x repeats; `docs/method/`)

| Path | Written by | Reported in | Status |
| --- | --- | --- | --- |
| `results/method/folds/` (+ `HASHES.json`) | method/folds.py (pinned) | `docs/method/02` | Pinned, hash-checked fold tables |
| `results/method/heldout/` (+ `HASHES.json`) | method/heldout95b.py (`pin`) | `docs/method/12` | Pinned F/C/test partitions |
| `results/method/v1/` | `scripts/run_pipeline.sh` -> method/run_study.py; also `scripts/latency_anifa.py` (`latency.csv`), `scripts/kilic_protocol_emulation.py`, `scripts/audit_near_duplicates.py` (`*/near_duplicates.csv`) | `docs/method/04`, README AniFA table | Published, frozen. Unpurged (CODE_REVIEW M3). `data_efficiency.csv` and `hushem/invariance_ablations.csv` have no entry point (m23) |
| `results/method/v1-inner/`, `results/method/dev-smoke/` | method/experiment.py, inner mode | EXPERIMENTS.md run log | Exploratory (no outer folds) |
| `results/method/v1-kaggle/` | GPU session (method/gpu92.py) | `docs/method/09` | Inputs to x92 and x95b screening |
| `gpu_baseline_predictions/results/method/v1/` | GPU session (method/gpu_baselines.py), Kaggle | `docs/method/04` baseline rows | Read by method/fusion92.py at this path |
| `results/method/x92/` | `scripts/fusion_92.py`, `gscreen_92.py` (`gscreen/`), `report_92.py` (`report/`), `smids_final_92.py` (`smids/`), `g2_setA_92.py` (`g2_setA/`), `figure_coverage_92.py` (`figures/`) | `docs/method/08` (log), `09` (results) | Round x92 |
| `results/method/x92-origA/`, `x92-confirmA/` | GPU session (method/gpu92.py); `scripts/confirm_92.py` | `docs/method/09` | Round x92 inputs and confirmation |
| `results/method/x95/` | method/run_95.py; `scripts/report_95.py` (`final_table.csv`, `final_comparisons.csv`, `certified_coverage.csv`), `figure_coverage_95.py`, `latency_95.py`; `*/near_duplicate_pairs.csv` (frozen near-duplicate lists, read by 6 modules) | `docs/method/06` (log), `07` (results), `11` (audit) | Round x95 (purged AniFA) |
| `results/method/x95-screen/`, `x95-ablations/`, `x95-confirm/`, `x95-selective/` | method/run_95.py stages; selective95.py | `docs/method/06`, `07` | Round x95: screening (exploratory), ablations, confirmation, selective |
| `results/method/x95b/` | `scripts/screen_95b.py` (`screen/`), `nscreen_95b.py` (`nscreen/`), `mask_qa_95b.py` (`mask_qa.json` by hand, `figures/`), `members_95b.py`, `classcond_95b.py` and `classcond_power_95b.py` (`classcond/`), `confirm_95b.py` (`smidsB_confirmatory.json`, `setB_confirmatory.json`) | `docs/method/12` (pre-registration and log), `13` (results), `14` (adviser update) | Round x95b; holds the confirmatory SMIDS certified-triage result |
| `results/method/x95b-origA/`, `x95b-setB/`, `x95b-smidsB/` | GPU session (method/gpu95b.py) plus `scripts/confirm_95b.py` (CPU refits) | `docs/method/13` | Round x95b member predictions; `x95b-smidsB` = SMIDS confirmation (Session E) |

## Paper D (certified expert referral)

| Path | Written by | Reported in | Status |
| --- | --- | --- | --- |
| `results/paper-v1/` | `scripts/paper_posthoc_d.py` (post-hoc, pre-registered P1-P5 in EXPERIMENTS.md); `scripts/export_scores_d.py` (`smidsB_test_scores.csv.gz`, per-image test scores for the figures); `scripts/paper_revision_d.py` (post-hoc, pre-registered P6-P9: `paper_d_revision.json`, `smidsB_member_probs.csv.gz`) | paper D, `docs/paper/DECISION.md`, `docs/paper/REVIEW_RESPONSE.md` | Current for the paper: minimum calibration size, convention sensitivities, near-duplicate checks (calibration and test), x95b intervals from code, T\* vs strongest single system (exploratory), sperm-only and per-sample analyses, and per-image member probabilities from which every Session E certificate can be refitted |

| `paper/generated/`, `paper/figures/` | `python scripts/results_numbers.py --latex paper/generated` (`reporting/numbers.py`, `reporting/paper_figures.py`); `make -C paper numbers` | `paper/` | Never edited by hand; `tests/unit/test_paper_numbers.py` fails if stale |

## Logs and caches (not results)

`results/logs/` (run logs, including crashed runs), `results/cache/` (feature caches; not
tracked). Historical launchers `scripts/x95_queue_1-6.sh`, `scripts/progress.sh` and
`scripts/annotate_provenance_2026_10_05.py` are kept at their paths because
`docs/method/` cites them; they are not part of any current build.
