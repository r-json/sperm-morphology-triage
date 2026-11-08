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
