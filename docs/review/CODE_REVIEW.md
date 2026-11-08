# Code review before the conference paper (Phase 1)

Date: 2026-11-08. Branch `paper/conference-2026` at `b7bf1a2` (cut from `exp/95-push`).
Method: seven read-only auditors in parallel (skill `research-code-audit`), one per area:
data and splits (D), models and training (T), evaluation and statistics (E), AniFA v1
core (A), rounds x92/x95/x95b (X), inference and GUI (I), reporting, CLI, CI and provenance
(R). Their findings were consolidated and de-duplicated here; the original IDs are kept in
the Source column. Every finding cites `file:line` and a check that was actually run;
anything without that evidence is listed under Suspicions.

## 1. Summary

- **3 Critical findings, all about how numbers are worded; no number is computed
  wrongly.** C1: the temperature-scaling Wilcoxon result is read in the wrong direction.
  C2: SGR coverage over 5 folds is described as coverage "on the certified folds". C3: the
  "leakage-free" protocol leaves same-cell near-duplicates across test and train.
- **6 Major findings:** the training-set size used by every corrected t-test
  (convention-dependent p-values, including the x95b primary p = 0.033); the temperature
  fitted on the early-stopping split; AniFA v1 unpurged; an AniFA claim attributed to
  canonicalization that also includes shape features; cross-fitted HuSHeM calibration
  scores that are selection-optimistic; and a deployed model that is not the paper's
  system.
- **Reproducibility is strong.** `spermtriage report` regenerates `results/main/`
  byte-identically. All 40 `posthoc.json` files and all 64 statistical tests recompute
  from the saved predictions. The x95b headline numbers (81.7%, 52.3%, p 0.033, Holm
  3.3e-6, HuSHeM 93.98%) recompute independently. The deployed fold-0 model matches its
  evaluated predictions exactly (0 mismatches on 634 images).
- **Verdict:** the statistical machinery is sound (Section 4). The claims need rewording,
  three reporting additions (C1, C2, M1) and declared sensitivities before any paper text
  is written. No retraining is needed.

## 2. System map

```
configs/datasets/*.yaml (archive SHA-256)
  -> data/download.py -> data/integrity.py -> data/manifests + INTEGRITY.md (pixel dedup, label conflicts)
  -> data/splits.py -> data/splits/*_splits_v1.csv (5 folds; roles train/val/calib/test; unhashed)
     -> training/runner.py (finetune.py | probe.py; early stop / C on val)
        -> results/runs/main/<ds>/<model>/fold<k>/{predictions.csv, provenance.json, model.pt}
     -> evaluation/posthoc.py (T on val; plug-in, SGR, conformal on calib; test is scored only)
        -> posthoc.json, test_scored.csv
     -> reporting/report.py -> results/main/{summary,aggregate,statistical_tests}.csv, tables.md, figures/*.png
     -> inference/model_registry.py (fold 0, SGR) -> models/registry.yaml -> predictor.py -> CLI predict / PySide6 GUI

AniFA v1:  method/folds.py (pinned, hashed group-aware folds, 5x5)
  -> features.py / canonical.py / shape.py (feature caches) -> classify.py (nested inner CV)
  -> experiment.py -> results/method/v1/*  -> analysis.py (McNemar, corrected t, Holm) -> docs/method/04

x92/x95/x95b:  gpu92 / gpu95b / mask_member / gpu_baselines (GPU members, Kaggle)
  -> heldout95b.calib_split (F / C / test, near-duplicate purge)
  -> screen95b / confirm95b / classcond95b + evaluation/selective.py (LTT fixed sequence)
  -> results/method/x95b-*/ -> docs/method/13, 14

scripts/results_numbers.py: prints results/main numbers only (no x92/x95/x95b, no LaTeX yet)
```

## 3. Findings

Severity: **Critical**, a reported number or claim is false. **Major**, biases an
experiment or voids a guarantee. **Minor**, wrong but low impact. **Nit**, style.

### Critical

| ID | Area | file:line | Finding | Evidence | Fix | Paper impact | Source |
| --- | --- | --- | --- | --- | --- | --- | --- |
| C1 | Stats reporting | reporting/report.py:323-338; evaluation/stats.py:55-56; docs/manuscript/04_results.md:101-102 | The raw-vs-TS row reports the **mean** difference next to a Wilcoxon p, which tests a **rank** shift, and the statistic carries no sign. In 6 of 16 rows the two disagree in direction. SMIDS MobileNetV3-FT NLL: the mean says TS is better (+0.0097), but TS raised NLL on 2,601 of 2,947 images (median -0.0048). The manuscript reads p = 1e-193 as "TS lowered NLL". | Recomputed from `results/runs/main`; rows that disagree: SMIDS FT NLL/Brier, SMIDS MNv3-LP NLL/Brier, HuSHeM DINOv2 NLL/Brier. A paired t on the mean for SMIDS FT NLL gives p = 1.8e-4. | Report the direction (R+ - R-, Hodges-Lehmann shift, rank-biserial r) and a test of the mean (paired t). Rewrite RQ2. | Table C tests; RQ2; 04_results 4.3. The abstract's \|d_z\| <= 0.12 still holds. | E-01 |
| C2 | Aggregation | reporting/report.py:242-243; 04_results.md:111; 00_abstract.md:26-27; README.md:36 | SGR coverage is a 5-fold mean in which the uncertified fold counts as 0%, but selective accuracy is a NaN-skipping mean over defined folds only. The text says "on those [4 certified] folds it auto-classified 42.7 +- 26.6%". 42.7 is the 5-fold mean; on the 4 certified folds it is **53.4 +- 13.5%**. Same pattern for SMIDS DINOv2 SGR and the HuSHeM ResNet50-LP plug-in (94.9 over 3 folds). | `summary.csv` sgr_test_coverage = [.4915, .3610, .6435, 0, .6401]; sgr_test_sel_acc = [.990, 1.0, .971, NaN, .963] | Report both denominators and add `n_folds_defined` to `aggregate()`. | Abstract, README headline, Table D, 04_results 4.4 | E-02, R-11 |
| C3 | Leakage claim | data/splits.py:36-59 (no grouping), :62-80 (checks only `pixel_sha256`) | The reliability study is "leakage-free" only for pixel-identical copies. Same-cell near-duplicates from the frozen 89-pair list straddle the splits: **18.4 SMIDS test images per fold have a twin in train** (about 24 including val), more than the 15.7 pixel-identical leak the paper presents as its finding. HuSHeM: 0.8 per fold. Accuracy barely moves when twinned test images are removed (MobileNetV3-FT 87.82 -> 87.62; at most +0.23 pt SMIDS, +0.86 pt HuSHeM). | Read-only scan of `data/splits/*_v1.csv` against `results/method/x95/smids/near_duplicate_pairs.csv`; existing predictions re-scored without twinned images. | Reword to "free of pixel-identical duplicates". Report the near-duplicate count and the re-scored sensitivity (no retraining). | Abstract l.9 and l.49, README l.22, 01_statement, 03_methodology 3.3, RQ1 table | D-01, D-02 |

### Major

| ID | Area | file:line | Finding | Evidence | Fix | Paper impact | Source |
| --- | --- | --- | --- | --- | --- | --- | --- |
| M1 | Corrected t-test | report.py:275-276, 289; method/analysis.py:79; report95.py:74; fusion92.py:234; screen95b.py:125; confirm95b.py:80 | Every corrected resampled t-test sets n_train = N - n_test (ratio 0.25). In the reliability study the models were fitted on train only (ratio 0.385). In x95b the members trained on F (ratio about 0.34). The smaller term makes p anti-conservative. | Recomputed: reliability study, two Holm decisions flip (SMIDS Brier FT-ResNet50-LP 0.032 -> 0.052; SMIDS NLL FT-MNv3-LP 0.043 -> 0.066). x95b primary T* vs AniFA: p 0.033 -> 0.054 at ratio 1/3. AniFA v1: ratio 0.25 is exact, so no change. | Decide the convention (images used to fit vs the outer training fold), pass sizes explicitly, report both. The x95b ratio 1/4 was pre-registered: keep it as primary and add the sensitivity. | 04_results 61-66 (2 of 7 "significant"); x95b primary p | E-03, R-01, X-01 |
| M2 | Temperature (reviewer 1.3) | training/finetune.py:101, 136-138; training/probe.py:69-76; evaluation/posthoc.py:64-68 | The same `val` split chooses the epoch (FT) or C (LP) and then fits T. The bias is not "toward 1", as the reviewer response states. It sharpens: HuSHeM FT mean T = 0.955 (per fold 0.51-1.21), which is why TS raised NLL (0.632 -> 0.685). A T fitted on calib gives a mean of 1.55 and NLL 0.583 (n = 34, noisy). SMIDS: negligible (0.3018 vs 0.3012). SGR and conformal guarantees are unaffected, because T depends only on train+val. | Read-only refit from saved `predictions.csv` | Add a sensitivity row (T fitted on calib or cross-fitted, Table C only). Rewrite the 1.3 response and limitation L3. Do not refit T on calib for the guaranteed pipeline. | Table C HuSHeM FT row; RQ2; README:42; 04_reviewer_simulation L3 | T-01 |
| M3 | Leakage (AniFA) | method/experiment.py:180-181, 191 (`purge=False` default); run_study.py:74 | AniFA v1 does not purge near-duplicates: 89 SMIDS pairs straddle train/test in 327 pair-repeats (HuSHeM 3 pairs, 9). 03_method_section:101 calls it "leakage-free". The docstring (experiment.py:4-5) claims near-duplicates never straddle folds; grouping is on identical dHash only. | v1 folds vs the frozen pair lists; v1 meta has no purge key; 06_experiments_95:492 estimates +0.21 pt inflation | Drop "leakage-free", state that v1 is unpurged with the bias estimate, or use the purged x95 `anifa` as the headline. Fix the docstring. | AniFA headline 86.0/88.0; contribution 2 | A-01, D-06 |
| M4 | Claim attribution | method/experiment.py:57 vs :66; docs/method/03_method_section.md:100-104 | "Invariance by construction improves the same frozen features" compares full AniFA (canonical LR + shape SVM + stacking) with raw LR alone. The gain is confounded with the shape features, which the ablations rank highest. | Repeat 0 `anifa_no_shape` vs raw: HuSHeM 81.0% vs 76.9%; SMIDS 86.1% vs 84.9%. No paired test was run. | Run `analysis.compare` on the existing `anifa_no_shape` vs `frozen_raw_lr` predictions (no training), or reword. | AniFA contribution 2; baseline row label | A-02 |
| M5 | Calibration scores | method/classify.py:443-451, 486, 503; used at selective95.py:240-246 | `FoldResult.oof` is used as calibration scores for cross-fitted SGR (HuSHeM). It is (a) the OOF prediction of the configuration chosen by argmin log-loss on the same OOF predictions; (b) from models fitted on (K-1)/K of the fold; (c) from inner folds that are not grouped by near-duplicate. The docstring discloses only (b). | Code reading | Disclose (a) and (c). Treat the cross-fitted SGR result as descriptive, or calibrate on a held-out purged split. | Any HuSHeM certified-coverage claim from `crossfit_run` (x95) | A-07, A-06, D-07 |
| M6 | Deployment vs paper | inference/model_registry.py:151; docs/model_card.md:13 | The registry, CLI and GUI ship the main-study MobileNetV3 fold 0 with SGR. They cannot represent the x95b system (T*, LTT), because the registry hard-codes `posthoc["selective"]["msp"]["sgr"]`. The model card does not say this. Adviser decision 3 (docs/method/14) is open. | `models/registry.yaml`: 2 entries, both `mobilenetv3_large`, `method: sgr` | Add one sentence to the paper and the model card, or generalise `SelectivePolicy` to `sgr\|ltt`. | Any sentence implying that the released tool implements the certified rule | I-1 |

### Minor

| ID | Area | file:line | Finding | Fix | Source |
| --- | --- | --- | --- | --- | --- |
| m1 | x95b grid | evaluation/selective.py:28 (LTT_GRID) | The grid start (0.95) was tuned on pooled scores. It was committed before Session E (655bdda), so the test is valid. With a 0.99 start the T* vs AniFA direction reverses (16.5% vs 56.9%). | State that the comparison is conditional on the grid; rely more on the grid-free SGR secondary (+37.6 pt, Holm p 0.017). | X-02 |
| m2 | x95b form choice | docs/method/13 section 5; 14 section 2 | T*'s form was chosen on other partitions of the same images. Splitting delta over the 2 forms gives 75.4% coverage, and 14 of 15 folds certify. Pooled accepted accuracy stays >= 96.5%. | Report "15/15 at delta = 0.05; 14/15 if delta is split over the forms considered". | X-03 |
| m3 | Provenance of x95b numbers | method/confirm95b.py:359-371 | Several quoted numbers have no committed generator: CI +2.8 to +56, coverage interval 77.6-85.7, per-class intervals, P = 0.41. The JSONs lack the commit and input hashes. All were recomputed correctly. | Emit them from `confirm_smids`; add the commit and hashes. | X-04 |
| m4 | Holm families | report.py:283-306 vs 01_statement H0_1b; x92 CSVs | Holm runs per metric, while H0_1b covers Brier and NLL jointly; under the joint family 3 decisions lose significance. One x92 comparison has two Holm values from two families (0.0030 / 0.0070). | Declare one family per claim in one place. | E-04, R-03 |
| m5 | APS wording | evaluation/conformal.py:68-81 | Deterministic APS includes the crossing class, so it is +1 class per image by construction (coverage 0.992 vs 0.901 in simulation). "APS is strongly conservative" is a property of this set rule. | Say so, or report the exact {s <= q} variant. | E-06 |
| m6 | Bootstrap scope | report.py:171-229; stats.py:59-70 | The pooled image bootstrap is conditional on the 5 trained fold models; `nanpercentile` silently drops NaN resamples. | State "conditional on the fold models"; count NaN resamples. | E-07 |
| m7 | Duplicate t-tests | stats.py:23-24 vs method/analysis.py:53-54 | Two corrected t implementations disagree at zero variance: (inf, 0) vs (0, 1). Not triggered by any reported number. | One implementation, explicit sizes, one degenerate-case policy. | E-05, X-05, A-10 |
| m8 | Seeds wording | training/finetune.py:93 vs runner.py:154 | The DataLoader shuffle uses seed 20251005 in every fold, while the head init and augmentation use seed+fold. 03_methodology:157 says seed+fold for everything. | Fix the wording; record the effective seeds. No number changes. | T-02 |
| m9 | Provenance gaps | runner.py:128-141; repro.py:36-41, 47-67; method modules (finetune_canon.py:315, mask_member.py:262, selective95.py:185, heldout95b.py:319, gpu92.py:158) | Missing: manifest/split hashes, effective seed, determinism flags, CPU model ("x86_64" only), weights hash. The x9x modules capture the commit at write time, not at process start. `run_id` in 30 of 40 runs names the write-time commit. The dirty check ignores untracked files and scripts/. | One provenance writer used by every run. | T-03, T-04, T-07, R-07, R-08, D-04, I-6 |
| m10 | Environment | requirements-lock.txt; pyproject.toml:23-24; .github/workflows/ci.yml:12 | The lock cannot be installed as written (+cpu wheels, no index URL, `filelock` missing). CI tests 3.11-3.13 unpinned; results were produced on 3.14.7. The comment "lower bounds = published versions" is false. The GPU environment (torch 2.11+cu128) is unlocked. | Add a lock header, a 3.14 CI job installing from the lock, and document the Kaggle environment. | T-06, R-05, R-06 |
| m11 | Split tables | data/splits.py:83-87; cli.py:39-50 | Reliability splits are unhashed and `spermtriage data` overwrites them silently. The tables are identical today (sklearn 1.9.1). The data card says "CI checks no pixel content appears in two roles", but CI checks only the synthetic dataset. | Reuse the `folds.HASHES.json` mechanism; test the committed tables. | D-03, D-04, R-09 |
| m12 | Integrity check unused | data/integrity.py:112; download.py:285-288 | `verify_against_manifest` is never called in production (verified manually today: all files match). | Call it in `spermtriage data` / the cache. | D-05 |
| m13 | Feature caches | method/experiment.py:139-141; training/runner.py:191-201 | Caches align to manifest rows by position and length only. Recomputed today: bit-exact. | Store image_ids and a manifest hash beside each cache. | D-08, T-05 |
| m14 | Label noise | data/integrity.py:83-91 | 3 of the 89 same-cell SMIDS pairs have different labels, and both images stay in. | Inspect, then exclude or disclose. | D-09 |
| m15 | Invariance details | method/features.py:202; canonical.py:95-96, 112-113, 162-164; shape.py:47-48, 79 | SMIDS images are non-square, so views pad. beta = inf is not invariant when anisotropy is about 0 (unused by the main runs: beta = 1 in 49/50 folds). `width_peak_pos` breaks ties with argmax. | Fix the spec wording; name padding as a cause of changed predictions. | A-03, A-04, A-05 |
| m16 | Resume guard | method/experiment.py:199-207 | A missing meta key counts as a match, so `run(tag="v1", purge=True)` would silently reuse unpurged predictions. | Require the keys to be present. | A-08 |
| m17 | Untraceable or stale numbers | README.md:44, 70; scripts/results_numbers.py:58-66 | "94 error-free images" cites REPORT.md, which does not contain it (the value is correct). Ilhan & Serbes on SMIDS is shown "pending" but committed (90.5 +- 1.0%). `results_numbers.py` counts NaN folds as "not below". | Compute from code in the exporter. | R-02, R-04, R-12 |
| m18 | GUI race | app/presenter.py:101, 145-149; explain/gradcam.py:32-35 | Grad-CAM during a batch registers `retain_grad` on the model the worker runs under `no_grad`, so valid images can become "Error" rows. They are never mislabelled. | Compute the CAM in the worker or lock the model. | I-2 |
| m19 | GUI state | app/presenter.py:54-73 | Switching the model after an analysis keeps the old results, recomputes the CAM with the new model, and the CSV uses the new class list. A failed load leaves a stale `model_id`. | Clear results on model change. | I-3, I-4 |
| m20 | Referred label | inference/predictor.py:130 | Referred images still carry `label` = top class in the table and CSV (the `decision` column is present). | Rename to `top_class`, or blank the label when referred. | I-5 |
| m21 | Model card wording | docs/model_card.md:63 | "Holds on average over calibration draws" describes SGR's guarantee wrongly; it holds with probability >= 1-delta. | Fix the wording. | I-7 |
| m22 | Report hard-coding | report.py:219-222, 383-386, 443-448 | Folds, resamples, target and ECE bins are hard-coded in prose. The note "100% referral means no fold certified" is wrong. | Read from the config. | R-11, E-09 |
| m23 | Provenance of AniFA outputs | analysis.py:295; run_study.py:83-85 | `data_efficiency.csv` and `invariance_ablations.csv` have no entry point. Post-v1 outputs were written into the frozen v1 directory. | Add stages; move the later files to x95. | A-09, A-14 |

### Nit (grouped)

I-9, I-10, I-11, I-12, I-13 (glyphs in view.py), I-14, D-10, T-08, T-09, E-08, E-10, E-11,
X-06, X-07, A-11, A-12, A-13, R-10, R-13, R-14 (bold without a test), R-15 (PNG
figures), R-16 (190 MB `sperm-triage-weights-2026-10-12.tar.gz` untracked and not ignored),
R-17. Details are in the auditors' reports; none affects a number.

## 4. Verified correct

| Procedure | Check that proves it |
| --- | --- |
| Accuracy, macro-F1, Cohen's kappa, MCC (metrics.py:25-45) | Match hand formulas from the confusion matrix to 1e-6; `labels=range(K)` fixes the class order; no class is absent from any test fold (40 runs) |
| ECE (calibration.py:53-82) | 15 equal-width, right-closed, top-label bins, count-weighted; matches a hand loop to 1e-16 on 200 sets. Pooled point estimate only; no inference on ECE |
| Temperature scaling (calibration.py:31-42) | NLL over log T in [log 0.05, log 20], so T > 0; applied to logits; matches a 20,001-point grid. Fitted on `val` (see M2) |
| SGR (selective.py:121-148) | ceil(log2 n) steps at delta/ceil(log2 n); certified only if the CP upper bound < r*; ties accepted together. Independent re-implementation: 0 mismatches over 400 sets. Simulation (n = 471, R = 3000): P(risk > 5%) = 0.002 |
| Clopper-Pearson upper (selective.py:85-91) | Root of Binom.cdf(k; n, p) = delta, to 5e-13 |
| SGR infeasible on HuSHeM | >= 94 error-free accepted images needed at n_cal = 35; best bound 0.128; 0/5 folds certified as expected |
| LTT fixed sequence (selective.py:151-192) | p = BinomCDF(errors; m, alpha), 1 when nothing is accepted; strictly decreasing grid checked; stops at the first non-rejection. Simulations: P(violation) = 0.0065 (n = 580) and 0.0235 (R = 2000), both <= 0.05. No score falls on a grid value |
| Split conformal (conformal.py) | Quantile = ceil((n+1)(1-alpha))-th smallest, +inf beyond n; equals `np.quantile(method="inverted_cdf")` exactly for n < 3000. LAC, APS and randomized-APS scores correct; class-conditional uses each class's n; coverage simulated at 0.90/0.90/0.91 |
| Corrected resampled t (stats.py:18-27; analysis.py:46-56) | Matches the hand formula; repeated-CV J = r*k, df = J-1 (t 2.297349, p 0.030624). The n_train argument is M1 |
| Exact McNemar (analysis.py:37-43) | Equals `scipy.stats.binomtest(b, b+c, 0.5)` to 4e-16 over 300 pairs; pairing by (image_id, repeat) |
| Wilcoxon (stats.py:50-56) | `zero_method="wilcox"`; equals scipy; no zero differences in the data. The direction is C1 |
| Holm (stats.py:37-47) | Matches a reference step-down over 500 random families |
| Bootstrap | Image unit, 2000 resamples, seed 12345, percentile; SMIDS FT accuracy CI [0.8663, 0.8897] reproduced |
| Reliability results regenerate | `build_report('main')` in a scratch root: tables.md, the CSVs and 8 figures byte-identical; 40 posthoc.json bit-identical; 64 test rows within 5e-7 |
| Leakage simulation | 1000 seeds x 5 folds, mean 15.676 (SD 3.228); analytic 98 x 0.2 x 480/599 = 15.7 |
| Integrity | Archive SHA-256 match the configs; all 216/3000 files match the manifest; INTEGRITY.md regenerates exactly (49 groups, 4 conflicting, 2,947 kept) |
| Role isolation (reliability) | Epoch, C and T on val; plug-in, SGR and conformal on calib; test scored only; no train rows in predictions.csv |
| Training | Per-backbone timm normalization; heads rebuilt; stage-1 freezing verified empirically (0 tensors and BN statistics changed); best checkpoint restored; probe refits reproduce logits to 5e-7; training code equivalent across the 5 run commits |
| AniFA v1 | Every number in docs/method/04 traces to a file. Refit of 2 HuSHeM folds reproduces predictions to 5e-7. Outer-test labels have 0.0 effect on test probabilities. Exact D4 invariance of anchored views verified |
| x95b protocol | F, C and test pairwise disjoint on all 15 folds; C purged of test twins; selection and early stopping on F only; equal fusion weights; confirmation seeds unused before; per-class confusion and per-fold thresholds recomputed exactly |
| Deployment parity | Registry weights SHA = the run's `model.pt`; T, threshold, delta and q equal posthoc.json; 0 mismatches on all fold-0 test images (SMIDS 590, HuSHeM 44) |

## 5. Test gaps (by risk)

1. `report.statistical_tests` and `report.aggregate`: no numeric tests (n_train, direction, NaN denominators). These are C1, C2 and M1.
2. `posthoc.analyse_predictions`: 0% unit coverage; no role-isolation test (permuting test labels leaves T and the thresholds unchanged).
3. `method/analysis.py` (36%): `compare`, `corrected_repeated_cv_ttest`, `summary_table` and `ceiling` produce every AniFA number and are untested.
4. No Monte Carlo validity test for `ltt_fixed_sequence` or the class-conditional union bound. No regression test pins the headline numbers to the committed results.
5. No test on the committed real split tables (leakage, hashes).
6. `confirm95b` (60%), `fusion92` (50%), `screen95b` (73%); `scripts/*.py` have no tests.
7. No registry-to-evaluation parity test; GUI tests use a fake predictor (m18, m19).
8. Training: no tests for early-stopping restore, stage-1 freezing, or same-seed determinism.

## 6. Refactor candidates (input to REORG_PLAN.md)

- One paired-comparison module in `evaluation/stats.py`: corrected t with explicit sizes,
  McNemar, a Wilcoxon that carries direction, one declared Holm family per claim. It
  replaces 6 copies (`analysis.compare`, `fusion92.compare`, `report95.paired`,
  `screen95b.paired`, `stats.corrected_resampled_ttest`, `analysis.corrected_repeated_cv_ttest`).
- One certificate and threshold module (SGR/LTT apply, summarise, accepted confusion).
- One provenance writer and one commit capture at process start.
- Unify the two split systems on pinned, hashed CSVs with roles; one calibration carve-out function.
- `scripts/results_numbers.py` -> `reporting/numbers.py` with a declarative registry,
  `--latex` and `--check` (design in the R auditor notes, carried into Phase 5).
- Shared figure style (Okabe-Ito, PDF, fonttype 42); one table model rendering both
  `tables.md` and booktabs.
- Archive historical scripts (`x95_queue_*.sh`, `annotate_provenance_2026_10_05.py`); `docs/legacy/`.

## 7. Suspicions (not yet evidenced)

| Suspicion | How to check |
| --- | --- |
| SGR and LTT guarantees are per fold, not simultaneous (P(any violation) up to about 23% over 5 folds) | Check that every sentence says "per fold" |
| Near-duplicate clusters inside calib reduce the effective n of the certificates | Count frozen pairs with both members in calib, per fold |
| HuSHeM epoch and T chosen on 26 val images are noisy | Leave-one-out T; extra seeds (budget) |
| GPU runs set no cudnn determinism flags; provenance lacks CUDA versions | Read the gpu_baseline_predictions metas |
| Unsupervised preprocessing fitted on all of SMIDS would be shared by C and test | grep features.py / `load_inputs` for global fits |
| 3 cross-label same-cell pairs may be true label errors | View the 3 pairs |
| The HF hub `main` revision of the backbones may have changed since the runs | Compare cache snapshot hashes with the run dates |
| `published_results.yaml` citations unverified (e.g. arXiv 2606.20438) | citation-verifier, Phase 6 |
| The manuscript's "worst class" column may be a mean of per-fold minima | Compare with aggregate.csv `worstcls_*` |

## 8. Actions taken in Phase 1

| ID | Action | Commit | Number changed? |
| --- | --- | --- | --- |
| C1 | `evaluation.stats.signed_rank_summary`; the temperature-scaling rows carry median, share improved, rank-biserial r and a paired t on the mean (+ Holm). Test: `tests/unit/test_report_stats.py` | 6ad6a81 | No. New columns in `results/main-v2/statistical_tests.csv`. The manuscript's "-0.0097 NLL on average, p < 0.001" is supported by the paired t (Holm p = 0.0007), not by the Wilcoxon it cites; TS raised NLL on 88.3% of images |
| C2 | `aggregate()` records the folds each mean is over and SGR coverage over certified folds only | 6ad6a81 | No. 42.7% (5 folds) stays; 53.4 +- 13.5% (4 certified folds) added |
| M1 | `statistical_tests()` adds n_train = fitted-on images as a sensitivity (`p_fitset`, `p_fitset_holm`); the primary column is unchanged. `spermtriage report --out` writes a new version | 6ad6a81 | No. Two Holm decisions cross 0.05 under the sensitivity; the choice of primary convention goes to DECISION.md |
| C3, M2-M6, m1-m3 | Claim wording, disclosures and post-hoc sensitivities. Scheduled for Phases 3-5, scoped by the chosen paper (`docs/paper/PLAN.md`) | - | - |
