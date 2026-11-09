# EXPERIMENTS - lab notebook for the AniFA method study

Every evaluation of the method study is appended here automatically by
`spermtriage.method.experiment.run` (one row per dataset x method x mode), failures and
superseded versions included. **inner** rows touch no outer test fold. **outer** rows are
the only test-fold evaluations, one per frozen method version (`tag`).

Protocol: group-aware stratified 5-fold CV (perceptual-hash groups), repeated with 5 seeds
(20251005 + r); all selection by inner 5-fold log-loss inside each outer training fold.

## Post-hoc reanalysis for the paper review (2026-11-08, branch paper/conference-2026)

Not an experiment: no model was trained and no threshold refitted. `spermtriage report
--experiment main --out main-v2` re-aggregated the unchanged `results/runs/main` into a new
version `results/main-v2/` with columns added for review findings C1, C2 and M1
(`docs/review/CODE_REVIEW.md`). Every column already in `results/main/` is identical
(checked with `DataFrame.equals`); `tables.md` is byte-identical. No reported number changed.

| Finding | Added columns | What they show |
| --- | --- | --- |
| C1 temperature-scaling direction | `median_diff`, `frac_positive`, `rank_biserial`, `p_mean`, `p_mean_holm` | SMIDS MobileNetV3-FT NLL: mean raw - TS = +0.0097 (TS lower on average; paired t Holm p = 0.0007), but TS raised NLL on 88.3% of images (rank-biserial -0.63). The Wilcoxon p = 4e-193 is evidence for the per-image increase, not the mean decrease. HuSHeM DINOv2 NLL: the ranks favour TS and the mean does not. |
| C2 fold denominators | `<metric>_n`, `sgr_test_coverage_certified_mean/_sd` | SMIDS MobileNetV3-FT SGR coverage: 42.7% over 5 folds (one uncertified fold counted as 0); 53.4 +- 13.5% over the 4 certified folds; selective accuracy is over 4 folds. |
| M1 corrected-t training size | `n_train_outer`, `n_train_fit`, `p_fitset`, `p_fitset_holm` | With n_train = images fitted on (SMIDS 1532, HuSHeM 112) instead of the outer training fold (2357, 173), two Holm decisions cross 0.05: SMIDS Brier FT - ResNet50-LP 0.032 -> 0.051; SMIDS NLL FT - MNv3-LP 0.043 -> 0.066. Which convention is primary is decided in docs/paper/DECISION.md. |

## Pre-registration: post-hoc analyses for paper D (2026-11-08, before any of them is run)

Paper D (`docs/paper/DECISION.md`). All five analyses re-use saved x95b predictions (Session
E, SMIDS repeats 0-2, folds `seeds20251030-20251034`; HuSHeM set B). No model is trained or
refitted, and no test fold is used to choose anything. The confirmatory result
(`results/method/x95b/smidsB_confirmatory.json`) is not changed. The exact LTT rule is
`evaluation.selective.ltt_fixed_sequence` (alpha = delta = 0.05, grid 0.95 -> 0.50).
Script: `scripts/paper_posthoc_d.py`. Output: `results/paper-v1/`. Seed 20261108. Expected
runtime: under 15 min on the 4-core CPU in total. Stopping rule: each analysis runs once
with the settings below; any rerun after a bug fix is logged here with the reason.

| ID | Question | Settings | Metric | Expectation written before running | Status in paper |
| --- | --- | --- | --- | --- | --- |
| P1 | How many calibration images does certification need, and why does HuSHeM get 0%? | (a) Analytic: the smallest number m of error-free accepted images that certifies, for target accuracy {0.90, 0.95, 0.975, 0.99} x delta {0.01, 0.05, 0.10}, for LTT (first grid step at level delta) and SGR (level delta / ceil(log2 n), n in {25, 35, 100, 580}). (b) Subsampling: for each of the 15 SMIDS folds and n_cal in {25, 35, 50, 75, 100, 150, 200, 300, 400, all}, 200 class-stratified subsamples of C; T\*'s LTT applied once to the fold's test set | (a) m. (b) Mean test coverage, share of subsamples certifying anything, pooled accepted accuracy | (a) 59 at 0.95 / 0.05 (LTT); 94 for SGR at n = 35. (b) Coverage near 0 at n_cal = 25-35 and rising steeply between 75 and 200 | Descriptive (Fig. 3, RQ3) |
| P2 | How robust is the primary claim to its conventions? | (a) Corrected repeated-CV t-test on the per-fold LTT coverage difference T\* - AniFA with n_test / n_train = 1/4 (pre-registered), 1/3, and the actual mean \|test\| / \|F\|. (b) T\* certificate at delta / 2 and delta / 3 (allowing for the forms considered). (c) Grid starting at 0.99 instead of 0.95, for T\* and AniFA | p; coverage, folds certifying nothing, pooled accepted accuracy | (a) p is about 0.033 / 0.054. (b) About 75% coverage, 1 of 15 folds empty. (c) The direction can reverse (Phase 1, X-02) | Sensitivity, reported beside the primary result |
| P3 | Do near-duplicate twins between C and F that the frozen list misses inflate the certificate? | Twins by dHash Hamming distance <= 8 and <= 10 (looser than the frozen list). Drop the C images with a twin in F, rerun T\*'s LTT on the reduced C, apply it to the same test fold | Coverage and pooled accepted accuracy vs the confirmatory values | A change under 1 pt in coverage | Sensitivity |
| P4 | Emit, from code, the x95b intervals quoted by hand in `docs/method/13`/`14` | `confirm95b.interval` on per-fold coverage differences and on T\* coverage; per-class fold-mean accepted accuracy intervals; binomial tail for the worst fold | Values | They equal the hand values (+2.8 to +56; 77.6-85.7; 94.1-98.6 / 91.8-96.7 / 97.5-99.6; P = 0.41) | Provenance (CODE_REVIEW m3) |
| P5 | Is T\* ahead of its best single member? | Per-fold LTT coverage, T\* minus Ilhan & Serbes 8-view, same folds and rule, corrected t (1/4) | Difference, p | Small (81.7 vs 80.1%) and not significant | **Exploratory** (the data were already seen in `smidsB_members.csv`); no superiority claim |

### Results of P1-P5 (run 2026-11-08, once, 81 s; `results/paper-v1/paper_d_posthoc.json`)

Before computing, the script checked that the recomputed T\* and AniFA LTT coverage equals
`smidsB_certificates.csv` on all 15 folds. It did.

| ID | Result | Against the expectation |
| --- | --- | --- |
| P1a | At target 0.95, delta 0.05: LTT needs >= 59 error-free accepted calibration images; SGR needs 90 / 94 / 97 / 104 at n_cal = 25 / 35 / 100 / 580. HuSHeM set B has 24-26 calibration images per fold; SMIDS Session E has 581-585 | As expected |
| P1b | Subsampled SMIDS calibration (T\*, 200 draws x 15 folds per size): no draw certifies anything at n_cal <= 100. At 150, 41% of draws certify (mean coverage 26.0%); at 200, 59% (39.1%); at 300, 85% (60.9%); at 400, 93% (72.3%); all (581-585): 15/15 (81.7%). Pooled accepted accuracy 96.5-97.7% wherever something is accepted. (Corrected 2026-11-08 before commit: a first draft of this row typed 23.7% and 96.8% by hand; the values here are read from `p1_subsample_curve.csv`.) | **Partly wrong:** the rise starts later (100-400), not 75-200 |
| P2a | Corrected t on T\* - AniFA (+29.4 pt): p = 0.033 (ratio 1/4, pre-registered), 0.054 (1/3), 0.056 (actual \|test\|/\|F\| = 0.342) | As expected |
| P2b | delta/2: 75.4% coverage, 1 of 15 folds certifies nothing; delta/3: 74.2%, 1 of 15. Pooled accepted accuracy 96.6-96.8% | As expected |
| P2c | Grid from 0.99: T\* 16.5% (12 of 15 folds empty), AniFA 56.9% (0 empty); T\* - AniFA = -40.4 pt (p = 0.056). The primary contrast depends on the grid start | As expected (direction reverses) |
| P3 | dHash <= 8: 7.5 calibration images per fold have a twin in F; removing them gives 81.5% coverage (vs 81.7), 0 folds empty, accepted accuracy 96.5%. dHash <= 10: 39.7 per fold; 76.7%, 1 fold empty, accepted accuracy 96.4% | **Held at <= 8, not at <= 10.** At <= 10, removing about 7% of C costs 5 pt of coverage through one fold that no longer certifies; accepted accuracy is unchanged |
| P4 | Diff +29.4 pt, 95% CI [2.75, 56.0]; T\* coverage 81.7%, CI [77.6, 85.7]; accepted accuracy by true class 96.4 [94.1, 98.6] / 94.2 [91.8, 96.7] / 98.5 [97.5, 99.6]; worst fold r1f1 466/492, P(errors >= 26 at risk 0.05) = 0.414 | Equal to the hand values in docs/method/13-14 |
| P5 (exploratory) | T\* 81.7% vs Ilhan & Serbes 8-view alone 80.1%: +1.6 pt, p = 0.42, T\* ahead in 11 of 15 folds | As expected: no evidence the pool beats its best member |

## Pre-registration: revision analyses for paper D (2026-11-10, before any of them is run)

Prompted by the Phase 8 reviewer panel (R1-R3, `docs/paper/REVIEW_RESPONSE.md`). Registered
**after** the confirmatory result and P1-P5 were known, so all four are post-hoc. Some values
were already glimpsed in the reviewers' own recounts (R1 W8, R3 W1-W3); the expectations below
say so. Same inputs and rule as P1-P5 (Session E, SMIDS repeats 0-2, T\* = AniFA +
Kılıç-SVM-8 + Ilhan-plain, LTT alpha = delta = 0.05, grid 0.95 -> 0.50). Nothing is trained or
refitted, no threshold is changed, and no test fold chooses anything. Script:
`scripts/paper_revision_d.py`. Output: `results/paper-v1/` (new files only; existing files
are not touched). Expected runtime under 5 min. Each analysis runs once; a rerun after a bug
fix is logged here with the reason.

| ID | Question | Settings | Metric | Expectation written before running | Status in paper |
| --- | --- | --- | --- | --- | --- |
| P6 | What does the certificate mean for sperm cells, and which errors are accepted? | T\* confirmed thresholds, pooled over 15 test folds (`smidsB_test_scores.csv.gz`). (a) Coverage and accepted accuracy for true Normal + Abnormal only. (b) Accepted errors by direction. (c) Precision of accepted predictions per predicted class, pooled, and folds below 0.95. (d) Referred sperm cells per 200 sperm cells (pooled rate x 200; fold range) | Shares, counts | (a) About 78% / 95.3% (R3 recount). (b) Normal -> Abnormal 87, Abnormal -> Normal 110 (R1 recount). (c) Predicted Abnormal about 94.4%, below 0.95 in about 10 folds (R1 recount). (d) About 44 | Descriptive |
| P7 | How do accepted accuracy and a per-sample normal-forms share move under a different class mix? | **Model-based, exploratory.** Assume T\*'s pooled class-conditional acceptance and confusion rates (true Normal, true Abnormal) transfer unchanged. Sperm-only samples with true Normal share pi in {0.05, 0.10, 0.25, 0.50}, no Non-sperm. (a) Accepted accuracy. (b) Normal-forms share estimated from accepted cells only = accepted predicted Normal / accepted predicted Normal or Abnormal. (c) Hybrid estimate where referred cells are read correctly by an expert. Expected values, no sampling | Accuracy, estimated share vs pi | (a) Below 0.95 at pi <= 0.25 (Abnormal accepted accuracy 94.2%). (b) Overestimates pi by several points at pi <= 0.10. (c) Closer to pi than (b) | Exploratory; depends on the transfer assumption; no certificate claim |
| P8 | Do test images with a near-duplicate twin in F inflate the test coverage or accuracy? | Drop test images with a dHash Hamming distance <= 8 and <= 10 twin in their fold's F (as P3 did for C). Confirmed thresholds unchanged | Coverage, pooled accepted accuracy, images dropped per fold | Change under 1 pt in both | Sensitivity |
| P9 | Can the 15 thresholds be refitted from released files? | Data export, not an analysis: per-image calibration and test probabilities of every T\* member and of Ilhan-8. The script refits LTT from the exported values and asserts the committed certificates | Equality | Exact | Reproducibility |

### Results of P6-P9 (run 2026-11-10, once, 16 s; `results/paper-v1/paper_d_revision.json`)

Before computing, the script checked that the recomputed T\* and AniFA LTT coverage equals
`smidsB_certificates.csv` on all 15 folds. It did. **Reruns:** twice after the first run,
for type annotations (mypy) and to write the gzip export with a fixed header time (`mtime=0`)
so that its SHA-256 is stable. Every value in the JSON was identical to the first run, and
the decompressed export did not change.

| ID | Result | Against the expectation |
| --- | --- | --- |
| P6a | Sperm cells only (true Normal + Abnormal, n = 5,922 over 3 repeats): coverage 77.9%, pooled accepted accuracy 95.3% | As expected (seen in R3's recount) |
| P6b | 253 accepted errors: Abnormal -> Normal 110, Normal -> Abnormal 87, Non-sperm -> Abnormal 35, Abnormal -> Non-sperm 16, Non-sperm -> Normal 3, Normal -> Non-sperm 2 | As expected (seen in R1's recount) |
| P6c | Precision of accepted predictions: predicted Normal 95.4% (below 0.95 in 5 of 15 folds), predicted Abnormal 94.4% (10 of 15), predicted Non-sperm 99.3% (0 of 15) | As expected for Abnormal (seen in R1's recount) |
| P6d | Referred sperm cells per 200: 44.2 pooled (fold range 26.4-57.2) | As expected |
| P7 (model-based) | True Normal share 5% / 10% / 25% / 50%: accepted accuracy 94.3 / 94.4 / 94.8 / 95.3%; normal-forms share from accepted cells only 10.1 / 15.1 / 29.7 / 53.1%; hybrid (expert reads referrals correctly) 8.5 / 13.2 / 27.2 / 50.6% | As expected: below 0.95 at pi <= 0.25; overestimate of about 5 pt at pi <= 0.10, reduced but not removed by expert review of referrals |
| P8 | Test images with a twin in F: 7.3 per fold (dHash <= 8), 39.3 (<= 10). Removing them: coverage 81.7% / 81.6%, pooled accepted accuracy 96.5% / 96.4%, 0 folds empty | As expected (change under 1 pt) |
| P9 | `smidsB_member_probs.csv.gz` (17,586 rows: calibration and test probabilities of AniFA, Kılıç-SVM-8, Ilhan-plain, Ilhan-8). LTT refitted from the export alone reproduced all 30 committed certificates (T\* and AniFA, 15 folds) | Exact |

## Run log (appended automatically by `method.experiment.run`)

| UTC time | tag | dataset | method | mode | train frac | commit | result |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 2026-10-05 23:43 | dev-smoke | hushem | anifa | inner | 1 | 69822d2 | inner acc 85.3 ± 3.1 |
| 2026-10-05 23:45 | dev-smoke | hushem | frozen_raw_lr | inner | 1 | 69822d2 | inner acc 73.6 ± 2.0 |
| 2026-10-06 19:13 | v1-inner | hushem | anifa | inner | 1 | ac81d0f | inner acc 83.1 ± 2.4 |
| 2026-10-06 19:13 | v1-inner | hushem | frozen_raw_lr | inner | 1 | ac81d0f | inner acc 74.1 ± 4.2 |
| 2026-10-06 19:19 | v1-inner | smids | anifa | inner | 1 | ac81d0f | inner acc 87.8 ± 0.6 |
| 2026-10-06 19:21 | v1-inner | smids | frozen_raw_lr | inner | 1 | ac81d0f | inner acc 85.0 ± 0.4 |
| 2026-10-06 19:22 | v1 | hushem | anifa | outer | 1 | ac81d0f | inner acc 84.4 ± 2.0; OUTER acc 86.0 ± 4.8 (n folds 25) |
| 2026-10-06 19:22 | v1 | hushem | frozen_raw_lr | outer | 1 | ac81d0f | inner acc 74.9 ± 2.6; OUTER acc 77.2 ± 5.0 (n folds 25) |
| 2026-10-06 19:28 | v1 | hushem | kilic_lite | outer | 1 | ac81d0f | inner acc 57.2 ± 2.7; OUTER acc 54.8 ± 7.0 (n folds 25) |
| 2026-10-06 19:57 | v1 | smids | anifa | outer | 1 | ac81d0f | inner acc 87.5 ± 0.5; OUTER acc 88.0 ± 1.5 (n folds 25) |
| 2026-10-06 20:03 | v1 | smids | frozen_raw_lr | outer | 1 | ac81d0f | inner acc 84.8 ± 0.5; OUTER acc 85.3 ± 1.4 (n folds 25) |
| 2026-10-06 20:15 | v1 | smids | kilic_lite | outer | 1 | ac81d0f | inner acc 82.7 ± 0.6; OUTER acc 83.2 ± 1.3 (n folds 25) |
| 2026-10-06 20:16 | v1 | hushem | anifa_hard_frame | outer | 1 | ac81d0f | inner acc 83.4 ± 2.6; OUTER acc 86.6 ± 3.1 (n folds 5) |
| 2026-10-06 20:16 | v1 | hushem | anifa_uniform_frame | outer | 1 | ac81d0f | inner acc 84.3 ± 1.5; OUTER acc 88.4 ± 4.7 (n folds 5) |
| 2026-10-06 20:16 | v1 | hushem | anifa_single_view | outer | 1 | ac81d0f | inner acc 83.8 ± 3.9; OUTER acc 83.3 ± 4.5 (n folds 5) |
| 2026-10-06 20:16 | v1 | hushem | anifa_no_shape | outer | 1 | ac81d0f | inner acc 80.0 ± 2.7; OUTER acc 81.0 ± 7.1 (n folds 5) |
| 2026-10-06 20:16 | v1 | hushem | anifa_unanchored_d4 | outer | 1 | ac81d0f | inner acc 85.1 ± 2.2; OUTER acc 87.5 ± 6.2 (n folds 5) |
| 2026-10-06 20:16 | v1 | hushem | shape_only | outer | 1 | ac81d0f | inner acc 83.4 ± 1.7; OUTER acc 83.3 ± 5.1 (n folds 5) |
| 2026-10-06 20:18 | v1 | smids | anifa_hard_frame | outer | 1 | ac81d0f | inner acc 87.8 ± 0.6; OUTER acc 88.5 ± 2.6 (n folds 5) |
| 2026-10-06 20:20 | v1 | smids | anifa_uniform_frame | outer | 1 | ac81d0f | inner acc 87.6 ± 0.5; OUTER acc 88.1 ± 2.5 (n folds 5) |
| 2026-10-06 20:21 | v1 | smids | anifa_single_view | outer | 1 | ac81d0f | inner acc 87.5 ± 0.5; OUTER acc 88.3 ± 2.3 (n folds 5) |
| 2026-10-06 20:27 | v1 | smids | anifa_no_shape | outer | 1 | ac81d0f | inner acc 85.1 ± 0.4; OUTER acc 86.1 ± 0.9 (n folds 5) |
| 2026-10-06 20:27 | v1 | smids | shape_only | outer | 1 | ac81d0f | inner acc 84.8 ± 0.7; OUTER acc 85.2 ± 2.3 (n folds 5) |
| 2026-10-06 20:52 | v1 | hushem | anifa | outer | 0.25 | ac81d0f | inner acc 73.1 ± 5.4; OUTER acc 78.2 ± 5.4 (n folds 5) |
| 2026-10-06 20:52 | v1 | hushem | frozen_raw_lr | outer | 0.25 | ac81d0f | inner acc 57.3 ± 13.2; OUTER acc 59.7 ± 4.6 (n folds 5) |
| 2026-10-07 02:45 | v1 | hushem | kilic_lite | outer | 0.25 | ac81d0f | FAILED: PCA n_components=64 > 34 inner-fold samples at 25% data. Fixed by CappedPCA (binds only when n_samples-1 < n_pca, so all full-data v1 results are unchanged); efficiency stage re-run |
| 2026-10-07 02:45 | v1 | hushem | kilic_lite | outer | 0.25 | 8dfebfe | inner acc 42.7 ± 10.9; OUTER acc 38.9 ± 7.5 (n folds 5) |
| 2026-10-07 02:46 | v1 | hushem | anifa | outer | 0.5 | 8dfebfe | inner acc 78.3 ± 3.3; OUTER acc 85.2 ± 2.6 (n folds 5) |
| 2026-10-07 02:46 | v1 | hushem | frozen_raw_lr | outer | 0.5 | 8dfebfe | inner acc 70.0 ± 2.9; OUTER acc 70.9 ± 7.9 (n folds 5) |
| 2026-10-07 02:48 | v1 | hushem | kilic_lite | outer | 0.5 | 8dfebfe | inner acc 48.7 ± 3.7; OUTER acc 55.2 ± 13.1 (n folds 5) |
| 2026-10-07 02:49 | v1 | hushem | anifa | outer | 0.75 | 8dfebfe | inner acc 82.0 ± 2.4; OUTER acc 87.5 ± 5.1 (n folds 5) |
| 2026-10-07 02:49 | v1 | hushem | frozen_raw_lr | outer | 0.75 | 8dfebfe | inner acc 72.1 ± 3.7; OUTER acc 76.9 ± 7.1 (n folds 5) |
| 2026-10-07 02:50 | v1 | hushem | kilic_lite | outer | 0.75 | 8dfebfe | inner acc 55.2 ± 6.1; OUTER acc 54.2 ± 10.4 (n folds 5) |
| 2026-10-07 02:51 | v1 | smids | anifa | outer | 0.25 | 8dfebfe | inner acc 85.2 ± 1.6; OUTER acc 86.7 ± 1.5 (n folds 5) |
| 2026-10-07 02:51 | v1 | smids | frozen_raw_lr | outer | 0.25 | 8dfebfe | inner acc 81.7 ± 1.3; OUTER acc 82.1 ± 1.4 (n folds 5) |
| 2026-10-07 02:53 | v1 | smids | kilic_lite | outer | 0.25 | 8dfebfe | inner acc 79.1 ± 0.6; OUTER acc 79.4 ± 2.4 (n folds 5) |
| 2026-10-07 02:55 | v1 | smids | anifa | outer | 0.5 | 8dfebfe | inner acc 87.0 ± 1.1; OUTER acc 86.8 ± 1.8 (n folds 5) |
| 2026-10-07 02:56 | v1 | smids | frozen_raw_lr | outer | 0.5 | 8dfebfe | inner acc 83.9 ± 0.3; OUTER acc 84.0 ± 1.6 (n folds 5) |
| 2026-10-07 02:58 | v1 | smids | kilic_lite | outer | 0.5 | 8dfebfe | inner acc 81.5 ± 0.6; OUTER acc 81.2 ± 1.9 (n folds 5) |
| 2026-10-07 03:03 | v1 | smids | anifa | outer | 0.75 | 8dfebfe | inner acc 87.2 ± 0.6; OUTER acc 87.8 ± 2.2 (n folds 5) |
| 2026-10-07 03:04 | v1 | smids | frozen_raw_lr | outer | 0.75 | 8dfebfe | inner acc 84.1 ± 1.0; OUTER acc 84.6 ± 1.4 (n folds 5) |
| 2026-10-07 03:06 | v1 | smids | kilic_lite | outer | 0.75 | 8dfebfe | inner acc 81.5 ± 0.9; OUTER acc 82.5 ± 1.2 (n folds 5) |
| 2026-10-07 04:56 | v1 | hushem | anifa_unanchored_d4, anifa_single_view | invariance | 1 | 2000bd9 | rotated+mirrored test images, 5 folds: changed predictions 20/216 (unanchored D4) and 21/216 (single canonical view) vs 14/216 for anifa (results/method/v1/hushem/invariance_ablations.csv) |
| 2026-10-07 06:04 | x95-screen | hushem | anifa [purged] | inner | 1 | b8da0d8 | inner acc 82.4 ± 3.0 |
| 2026-10-07 06:07 | x95-screen | hushem | anifa_shape2 [purged] | inner | 1 | b8da0d8 | inner acc 81.3 ± 2.7 |
| 2026-10-07 06:11 | x95-screen | hushem | anifa_plus_shape2lr [purged] | inner | 1 | b8da0d8 | inner acc 83.8 ± 2.6 |
| 2026-10-07 06:12 | x95-screen | hushem | shape2_only [purged] | inner | 1 | b8da0d8 | inner acc 81.6 ± 2.9 |
| 2026-10-07 06:13 | x95-screen | hushem | shape_only [purged] | inner | 1 | b8da0d8 | inner acc 83.0 ± 1.7 |
| 2026-10-07 08:18 | x95-screen | hushem | anifa_viewpool [purged] | inner | 1 | 59fa641 | inner acc 82.4 ± 3.3 |
| 2026-10-07 08:20 | x95-screen | hushem | concat_svm [purged] | inner | 1 | 59fa641 | inner acc 90.1 ± 2.2 |
| 2026-10-07 08:21 | x95-screen | hushem | anifa_plus_concat [purged] | inner | 1 | 59fa641 | inner acc 85.5 ± 3.6 |
| 2026-10-07 08:41 | x95-screen | hushem | anifa_vitb [purged] | inner | 1 | e05fac8 | inner acc 83.4 ± 1.7 |
| 2026-10-07 08:43 | x95 | hushem | anifa [purged] | outer | 1 | e05fac8 | inner acc 84.4 ± 2.3; OUTER acc 85.9 ± 4.6 (n folds 25) |
| 2026-10-07 08:43 | x95 | hushem | frozen_raw_lr [purged] | outer | 1 | e05fac8 | inner acc 74.6 ± 2.4; OUTER acc 76.8 ± 5.1 (n folds 25) |
| 2026-10-07 08:49 | x95 | hushem | kilic_lite [purged] | outer | 1 | e05fac8 | inner acc 56.6 ± 3.5; OUTER acc 54.5 ± 8.5 (n folds 25) |
| 2026-10-07 10:06 | x95-screen | hushem | anifa_vitl [purged] | inner | 1 | c1287af | inner acc 83.5 ± 2.2 |
| 2026-10-07 10:08 | x95-screen | hushem | stack_sbl [purged] | inner | 1 | c1287af | inner acc 83.4 ± 2.5 |
| 2026-10-07 10:11 | x95-screen | hushem | stack_bl [purged] | inner | 1 | c1287af | inner acc 83.7 ± 1.7 |
| 2026-10-07 11:03 | x95 | smids | anifa [purged] | outer | 1 | c1287af | inner acc 87.5 ± 0.4; OUTER acc 87.8 ± 1.4 (n folds 25) |
| 2026-10-07 11:14 | x95 | smids | frozen_raw_lr [purged] | outer | 1 | c1287af | inner acc 84.5 ± 0.4; OUTER acc 85.2 ± 1.3 (n folds 25) |
| 2026-10-07 11:30 | x95 | smids | kilic_lite [purged] | outer | 1 | c1287af | inner acc 82.6 ± 0.5; OUTER acc 82.6 ± 1.3 (n folds 25) |
| 2026-10-07 11:34 | x95-screen | hushem | concat_svm_vitb [purged] | inner | 1 | 9f0ad8a | inner acc 87.9 ± 1.4 |
| 2026-10-07 11:38 | x95-screen | hushem | concat_svm_vitl [purged] | inner | 1 | 9f0ad8a | inner acc 88.8 ± 1.5 |
| 2026-10-07 11:47 | x95-screen | smids | anifa [purged] | inner | 1 | 7914112 | inner acc 87.4 ± 0.6 |
| 2026-10-07 11:53 | x95-screen | smids | concat_svm [purged] | inner | 1 | 7914112 | inner acc 88.2 ± 0.4 |
| 2026-10-07 12:10 | x95-screen | smids | concat_svm_cl [purged] | inner | 1 | 7914112 | inner acc 87.7 ± 0.6 |
| 2026-10-07 13:53 | x95-screen | smids | concat_svm_mask [purged] | inner | 1 | 5c04a88 | inner acc 87.2 ± 1.0 |
| 2026-10-07 14:21 | x95-screen | hushem | concat_svm_tuned [purged] | inner | 1 | 60ffc2f | inner acc 91.2 ± 2.0 |
| 2026-10-07 15:03 | x95-screen | smids | concat_svm_tuned [purged] | inner | 1 | 60ffc2f | inner acc 88.2 ± 0.3 |
| 2026-10-07 15:12 | x95 | hushem | concat_svm [purged] | outer | 1 | 8759c00 | inner acc 89.7 ± 1.7; OUTER acc 88.5 ± 4.0 (n folds 25) |
| 2026-10-07 15:44 | x95 | hushem | concat_svm_tuned [purged] | outer | 1 | 8759c00 | inner acc 90.2 ± 1.9; OUTER acc 89.9 ± 4.2 (n folds 25) |
| 2026-10-07 15:50 | x95 | hushem | anifa_plus_concat [purged] | outer | 1 | 8759c00 | inner acc 86.8 ± 2.4; OUTER acc 87.9 ± 4.4 (n folds 25) |
| 2026-10-07 15:53 | x95-confirm | hushem | anifa [purged] [seed 20251010] | outer | 1 | 1f3dd60 | inner acc 85.2 ± 1.6; OUTER acc 86.6 ± 4.2 (n folds 25) |
| 2026-10-07 16:36 | x95-confirm | hushem | concat_svm_tuned [purged] [seed 20251010] | outer | 1 | 1f3dd60 | inner acc 89.7 ± 2.0; OUTER acc 87.1 ± 4.9 (n folds 25) |
| 2026-10-07 16:37 | x95-ablations | hushem | concat_no_shape [purged] | outer | 1 | 474d3a0 | inner acc 76.9 ± 2.8; OUTER acc 77.3 ± 8.6 (n folds 5) |
| 2026-10-07 16:38 | x95-ablations | hushem | concat_single_view [purged] | outer | 1 | 474d3a0 | inner acc 88.0 ± 1.2; OUTER acc 87.0 ± 2.7 (n folds 5) |
| 2026-10-07 16:38 | x95-ablations | hushem | concat_unanchored_d4 [purged] | outer | 1 | 474d3a0 | inner acc 88.6 ± 1.3; OUTER acc 89.3 ± 2.1 (n folds 5) |
| 2026-10-07 16:39 | x95-ablations | hushem | concat_raw [purged] | outer | 1 | 474d3a0 | inner acc 88.3 ± 0.5; OUTER acc 86.6 ± 5.8 (n folds 5) |
| 2026-10-07 16:39 | x95-ablations | hushem | shape_only [purged] | outer | 1 | 474d3a0 | inner acc 83.0 ± 1.7; OUTER acc 82.8 ± 5.4 (n folds 5) |
| 2026-10-07 17:07 | x95 | smids | concat_svm [purged] | outer | 1 | 276526d | inner acc 88.1 ± 0.4; OUTER acc 88.1 ± 1.3 (n folds 25) |
| 2026-10-07 18:08 | x95 | smids | anifa_plus_concat [purged] | outer | 1 | 276526d | inner acc 88.2 ± 0.3; OUTER acc 88.1 ± 1.2 (n folds 25) |
| 2026-10-07 21:56 | x95 | smids | concat_svm_tuned [purged] | outer | 1 | 276526d | inner acc 88.2 ± 0.4; OUTER acc 88.1 ± 1.3 (n folds 25) |
| 2026-10-09 01:00 | x92-confirmA | hushem | anifa [purged] [seed 20251020] | outer | 1 | 04b95c5 | inner acc 85.0 ± 2.1; OUTER acc 85.9 ± 5.2 (n folds 25) |
| 2026-10-13 19:41 | x95b-setB | hushem | anifa [purged] [seed 20251030] | outer | 1 | fb54104 | inner acc 84.2 ± 2.3; OUTER acc 87.1 ± 4.8 (n folds 25) |
