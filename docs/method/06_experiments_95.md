# Experiments toward 95% (branch `exp/95-push`) - running log

Rules of the game are fixed in the brief: identical folds and seeds; all selection inside
training folds; no test filtering; mean ± SD over 25 folds; Holm across comparisons; final
confirmation on fresh 5×5 seeds; near-duplicate check before trusting > 92%.

Every experiment below states its hypothesis and expected gain **before** it is run, then
the result, failures included.

---

## Step 0 - Audit (no test folds touched; existing predictions only)

### 0.1 Leakage audit: near-duplicates beyond pixel-identical images

`scripts/audit_near_duplicates.py` scores every image pair two ways: 64-bit dHash Hamming
distance and cosine similarity of frozen DINOv2 features. It lists pairs that sit on
opposite sides of train/test in the AniFA group-aware folds (`results/method/v1/*/near_duplicates.csv`).

**HuSHeM.** No pair is closer than cosine 0.961 or dHash 6, so there is no near-duplicate
leakage.

**SMIDS.** Visual inspection (`smids/figures/near_duplicate_pairs.png`,
`near_duplicate_band.png`) shows the same cell re-cropped or re-encoded:

* **Definition used:** dHash ≤ 6 **or** cosine ≥ 0.97. This gives 76 pairs forming 75 groups
  (151 images); 3 of the pairs carry conflicting labels.
* **Pixel-identical grouping misses them.** About 22 test images per fold have a
  near-duplicate twin in that fold's training set.
* **Inflation of existing numbers** (twin-leaked images vs the rest):

  | Method | Accuracy on twin-leaked images | Accuracy on the rest | Inflation |
  | --- | --- | --- | --- |
  | AniFA | 94.4% | 87.7% | **+0.25 pts** (88.0 → 87.7) |
  | Frozen raw | | | +0.22 pts |
  | Kılıç-lite | | | +0.15 pts |

* **Proposed fix (needs approval).** Keep the identical splits and seeds, but **purge**
  each training fold of every near-duplicate of that fold's test images. Training loses
  < 1% of its images, no test sample is touched, and HuSHeM is unaffected. AniFA would be
  re-run under purging, so comparisons stay paired.

**Other leakage checks** (code review of `method/`): no test leakage found.

* Scalers, PCA and SVMs are fitted inside training folds.
* Frames, shape descriptors and frozen features are per-image, with no fitted state.
* Inner CV selects all hyperparameters.
* One frozen version was evaluated on the outer folds.

**Remaining optimistic biases.**

* The design of AniFA was informed by an inner-only smoke test.
* The ablations were run on outer repeat 0 for analysis, not for selection. This is
  acceptable, but it is a reason the final 95%-push winner must be confirmed on fresh seeds.

### 0.2 Why does Kılıç (2025) report mid-90s while our "lite" re-implementation gets 54.8% / 83.2%?

**What the released code does.** We read the code linked from the paper:
`github.com/safaktotales/Sperm-Classification-with-CBAM-and-Deep-Feature-Engineering`,
`enhanced_cbam_model.py` (no licence; we read it, we did not copy it). The DFE accuracy is
computed as follows:

1. The CNN is trained on an 80% split. Its training set is class-balanced by **oversampling
   with replacement** up to 1.2 × the median class size (`balance_dataset`).
2. `run_dfe_analysis` extracts features **from `train_loader`**, i.e. from the images the CNN
   was trained on, oversampled duplicates included.
3. PCA, `SelectKBest(f_classif)` and chi² are `fit_transform`-ed on **all** of these
   features, with labels, before splitting.
4. A fresh `train_test_split(test_size=0.3)` of those features is the "test" set.
5. Results over 4 layers × 4 selectors × 4 classifiers are sorted, and the **best** one is
   reported.

**How this differs from the paper.** The paper describes 5-fold CV with 70/15/15. The
released code contains no k-fold loop, and its README reports 96.3% on SMIDS. We cannot
verify that the paper's numbers came from this code, but the code is the only evidence
available.

**Emulation on our frozen ResNet-50 features** (`scripts/kilic_protocol_emulation.py`,
`results/method/v1/kilic_protocol_emulation.csv`). This isolates leaks 1, 3, 4 and 5; leak 2
needs GPU fine-tuning.

| | Honest nested 5×5 | Their protocol, no oversampling (best of 12) | + oversampling before split (best of 12) |
| --- | --- | --- | --- |
| HuSHeM | 54.8% | 65.4% | **77.4%** (15% of test rows have an exact copy in train) |
| SMIDS | 83.2% | 83.6% | **86.5%** (23% have a copy) |

**Conclusion.**

* The evaluation protocol alone adds about **+23 points on HuSHeM and +3 on SMIDS**, before
  the largest leak (testing on features of images the CNN was fine-tuned on for 60 epochs),
  which plausibly closes most of the remaining gap to about 96%.
* Kılıç's mid-90s are therefore **not a valid bar**, and they are not evidence that 95% on
  SMIDS is honestly reachable.
* The cleanest fully automated HuSHeM results that report fold-based CV are Aktas et al.
  (2025), 93.52% (BEiT-Base fine-tuned), and Asghari Varzaneh et al. (2026), 93.9% (protocol
  not verified). The other mid-90s HuSHeM numbers rely on manual rotation or cropping
  (Riordon 94.0%, Spencer 98.2%) or have unverified protocols (Zhang/Chen 96.5%, Applied
  Sciences 2024 97.5%, Mahali 97.6% with augmented test images, per Aktas et al.).
  **HuSHeM ≥ 95% is ambitious, not established.**

### 0.3 Confusion matrices and error correlation (AniFA repeat 0 vs fine-tuned MobileNetV3)

Both models have one out-of-fold prediction per image. Their split schemes differ (AniFA v2
group-aware; MobileNetV3 main-study v1), so the comparison is per image and descriptive
(`results/method/v1/error_correlation_anifa_vs_ft.csv`).

| | HuSHeM (216) | SMIDS (2,947) |
| --- | --- | --- |
| Errors, AniFA / fine-tuned | 26 / 45 | 340 / 359 |
| Both wrong | 12 | 184 |
| φ of error indicators (Yule Q) | **0.23** (0.61) | **0.46** (0.89) |
| Oracle (either right) | 94.4% | 93.8% |
| Fixed 50/50 probability average | 88.4% | 89.4% |

**Dominant confusions.**

* **HuSHeM (AniFA):** Tapered → Pyriform (5) and Pyriform → Tapered (4); fine-tuned: Tapered
  → Pyriform (10).
* **SMIDS (AniFA):** Normal ↔ Abnormal (209 of 340 errors, 61%) and Abnormal ↔ Non-sperm
  (102, 30%).

**Reading.**

* Errors are only weakly correlated on HuSHeM, but the fine-tuned model is much weaker, so a
  plain average gains just +0.4 pts.
* On SMIDS an average gains about +0.9 pts.
* Even an oracle selector would reach only about 94%.
* Ensembling is a cheap but small win; it is not the route to 95%.

---

## Plan (awaiting approval before any long run)

### Screening protocol

1. **Screen by inner-CV scores only**, on the existing folds, repeat 0. Inner 5-fold for
   HuSHeM and 3-fold for SMIDS, inside each outer training fold. No outer test fold is
   touched while screening.
2. **Promote** the top configurations: each gets one evaluation on the existing 5×5 outer
   folds, paired against AniFA v1. Holm correction over all promoted comparisons.
3. **Confirm** the single winner once on **fresh 5×5 seeds** (seeds 20251010-20251014),
   never used for anything before.
4. **SMIDS** uses near-duplicate purging of training folds (§0.1), if approved.

### Ranked hypotheses

Expected gains are prior guesses, written before running. CPU estimates are for this laptop.

| Rank | ID | Hypothesis | Expected gain HuSHeM / SMIDS | Cost (CPU unless noted) | Est. inference |
| --- | --- | --- | --- | --- | --- |
| 1 | H1 | **Stronger frozen backbones inside AniFA** (DINOv2 ViT-B/14 and ViT-L/14; EVA-02; SigLIP2). Larger self-supervised models encode fine contour and texture better; HuSHeM classes are subtle shape differences | +2-5 / +1-2 | HuSHeM: ViT-B 8 views ≈ 15 min, ViT-L ≈ 70 min. SMIDS: ViT-B ≈ 4.5 h, ViT-L ≈ 20 h (CPU) or about 20 min on a Colab GPU | 8 × ViT-B ≈ 6 s; ViT-L ≈ 20 s on this CPU |
| 2 | H2 | **Richer shape mathematics:** normalised elliptic Fourier descriptors (Kuhl-Giardina), Zernike and Hu moments, Procrustes tangent-space PCA of the resampled contour, curvature-scale-space summary, acrosome/nucleus intensity regions. Shape-only already reaches 83% on HuSHeM, and Tapered ↔ Pyriform is a contour question | +1-3 / +0-1 | minutes | +10-30 ms |
| 3 | H3 | **Nested stacking** of several backbones plus shape (out-of-fold, logistic meta-learner, temperature-scaled inputs) | +1-2 over the best single | minutes once features exist | sum of members |
| 4 | H4 | **Fine-tune a strong backbone on canonical views** (layer-wise LR decay, freeze-then-unfreeze, dihedral augmentation). Aktas et al. reached 93.5% with BEiT fine-tuning on raw HuSHeM | +3-7 / +1-3 | **GPU** (Colab runbook); implemented with a CPU smoke test | 1 view: 40-200 ms |
| 5 | H5 | **Segmentation-first views**: blank everything outside the dilated head mask before the backbone, targeting SMIDS debris and multi-head errors (35% of sampled errors) | ±0 / +0.5-2 | SMIDS re-extraction ≈ 65 min (ViT-S) | ≈ AniFA |
| 6 | H6 | **SMIDS → HuSHeM transfer**: a projection or fine-tune learned on SMIDS (a different dataset, so no HuSHeM leakage) | +1-3 / - | GPU for fine-tuning; CPU for a linear-projection variant | - |
| 7 | H7 | **Label noise on SMIDS**: confident-learning pruning *inside training folds*; GCE / label smoothing for fine-tuning. Test labels stay noisy, so the measured gain is bounded | - / +0.3-1 | minutes (frozen) / GPU (fine-tuning) | 0 |
| 8 | H8 | **Ensemble AniFA + a fine-tuned CNN on identical folds**, weights chosen in inner CV (§0.3 predicts +0.4 / +0.9) | +0.5 / +1 | fine-tuning on the AniFA folds: HuSHeM ≈ 6 h CPU, SMIDS GPU | 1.6 s + 42 ms |
| 9 | H9 | **Built-in symmetry** (escnn D8-equivariant CNN or learned canonicaliser) to cut AniFA's 8 forward passes to 1; mainly an efficiency gain | ±1 / ±1 | GPU | 1 pass |
| 10 | H10 | **Reynolds averaging of calibrated logits** instead of features (per-view classifier, logits averaged over the anchored frame) | ±0.5 | minutes | as AniFA |

**Secondary target** (certified ≥ 95% coverage):

* For the final method, carve a calibration split inside each outer training fold, fit the
  SGR threshold there, and report coverage and realised accuracy on the test folds.
* The pooled accuracy-coverage curve shows what coverage reaches ≥ 95%.

**Proposed order** (fits about one night of CPU):

1. H2 (minutes).
2. H1 on HuSHeM: ViT-B, then ViT-L (about 1.5 h).
3. H3 (minutes).
4. Promote the best 2-3 HuSHeM configurations to 5×5.
5. In parallel, write the GPU runbook for H1-SMIDS, H4, H6 and H8.
6. Run H5 + H7 on SMIDS with ViT-S on CPU (about 1.5 h).

**What I need from you.**

1. Approval of this order.
2. Approval of the SMIDS near-duplicate purge.
3. Whether you can run the Colab runbook (GPU) for H1-SMIDS and H4.

---

## Experiment entries

Approved on 2026-10-07: the order above, the near-duplicate purge, and Colab for GPU work.

**Common conditions for every entry below** (unless the entry says otherwise):

* Training folds are purged of near-duplicates of their test images (`method/leakage.py`).
* **Screen** = HuSHeM outer repeat 0 (5 training folds), inner 5-fold CV only. No outer test
  prediction is recorded (`run_95 screen`, tag `x95-screen`).
* **Screening metric:** mean over the 5 training folds of the inner log-loss of the stacked
  model (selection) and its inner accuracy (reported). AniFA is re-screened under the same
  conditions as the paired reference.
* **Promotion rule** (fixed before any screen): a configuration is promoted to the 5×5 outer
  folds if its inner log-loss is lower than AniFA's **and** its inner accuracy is at least
  1.0 pt higher. At most 3 HuSHeM configurations are promoted, the best by inner log-loss.

### E0 - Correction to §0.1: HuSHeM *does* contain same-cell pairs (2026-10-07)

**Finding.** While implementing the purge, I rendered the closest HuSHeM pairs (scratch
figure; reproduced by `leakage.near_duplicate_pairs`). Three pairs are the **same cell
photographed twice**, with identical background debris and tail and a slightly different
focus or position:

* `02_Tapered/032-033`;
* `03_Pyriform/031-032`;
* `04_Amorphous/042-043`.

All three pairs carry the same label. The §0.1 thresholds (dHash ≤ 6 or raw cosine ≥ 0.97)
catch only the first one (dHash exactly 6; §0.1 had said "no pair closer than dHash 6").

**Fix.** The near-duplicate definition gains a third, rotation-invariant signal: cosine of
the mean canonical-view features ≥ 0.975.

* **HuSHeM.** The three pairs sit at 0.977-0.981, and the next pair is at 0.959 (a different
  cell on inspection). A D4-invariant 32×32 pixel NCC isolates the same three pairs.
* **SMIDS.** The signal adds 13 pairs. On inspection about 10 are the same cell re-cropped;
  the rest are visually near-identical. All 13 carry the same label.

**Final definition** (`leakage.py`): dHash ≤ 6 **or** raw cosine ≥ 0.97 **or** canonical
cosine ≥ 0.975.

| Dataset | Pairs | Images | Cross-label pairs | Training images purged per fold (mean, range) |
| --- | --- | --- | --- | --- |
| HuSHeM | 3 | 6 | 0 | 0.72 (0-2) |
| SMIDS | 89 | 173 | 3 | 26.0 (18-33) |

**Consequence.** The v1 HuSHeM numbers may carry a small leak: at most 3 same-cell pairs,
each straddling train/test in some repeats. All 95%-push runs use the purge, and AniFA is
re-run under it as the paired baseline. The v1 result documents are not edited; any change
will be proposed as a diff.

### H2 - Extended invariant shape mathematics (pre-registered 2026-10-07, before running)

**Hypothesis.** Most HuSHeM errors are Tapered ↔ Pyriform, which is a contour question. The
39 v1 descriptors summarise the contour coarsely, so richer invariant contour mathematics
should separate these classes better. `method/shape2.py` adds 132 descriptors (171 in all):

* elliptic Fourier amplitudes (Kuhl-Giardina; 12 harmonics, normalised semi-axes);
* Zernike magnitudes |Z_nm| (n ≤ 8);
* log Hu moments;
* curvature statistics at 3 scales;
* a 64-point canonical radial signature, reduced by a PCA fitted inside the training fold
  (whitened; dimension 8 or 16 chosen by inner CV).

Checks: invariance tests pass (median relative change under rotation and mirroring 0.03); the
EFD coefficients reconstruct a contour to within 0.001 px.

**Configurations screened** (fixed now):

| Method | Learners | Grid |
| --- | --- | --- |
| `anifa` (reference) | ViT-S canon LR + 39-d shape SVM | as v1 |
| `anifa_shape2` | ViT-S canon LR + 171-d shape SVM | C {1, 10, 100} × n_sig {8, 16} |
| `anifa_plus_shape2lr` | ViT-S canon LR + 39-d shape SVM + 171-d shape LR (3-way stack) | LR C {0.01, 0.1, 1} × n_sig {8, 16} |
| `shape2_only` | 171-d shape SVM (diagnostic; not promotable) | as above |

**Expected gain** (prior): +1 to +3 pts inner accuracy for `anifa_shape2` over `anifa`;
+1 to +2 for `anifa_plus_shape2lr`. `shape2_only` should beat the v1 shape-only result
(83.3%) by 2 to 5 pts. Added inference cost: about 10 ms per image (extended descriptors
19 ms in total vs 8.9 ms for mask + v1 shape).

**Result (2026-10-07, `results/method/x95-screen/hushem/`): negative. Nothing promoted.**

| Method | Inner acc. (mean ± SD, 5 folds) | Inner log-loss | Meets rule? |
| --- | --- | --- | --- |
| `anifa` (reference) | 82.4 ± 3.0 | **0.454** | - |
| `anifa_plus_shape2lr` | **83.8** ± 2.6 | 0.479 | No: log-loss worse |
| `anifa_shape2` | 81.3 ± 2.7 | 0.493 | No |
| `shape_only` (39-d, diagnostic) | 83.0 ± 1.7 | 0.522 | - |
| `shape2_only` (171-d, diagnostic) | 81.6 ± 2.9 | 0.591 | - |

**Reading.**

* **The extended descriptors hurt the RBF-SVM.** 171-d is 1.4 pts worse and has a clearly
  higher log-loss than 39-d. With about 140 training images per inner fold, 132 more
  standardised dimensions dilute the RBF distance more than they add signal.
* **As a separate linear learner in the stack,** they add 1.4 pts of accuracy but worsen the
  log-loss, i.e. the stack becomes over-confident.
* **The stack does not beat its best member here.** Inner stacked accuracy (82.4) is slightly
  below the shape SVM alone (83.0). The inner meta-learner sees only about 140 OOF rows, so
  the combination step itself is a candidate for improvement (H3/H10).
* **Expected gain (+1 to +3) was not realised.** Contour detail beyond the 39 v1 descriptors
  is not the bottleneck, at least not with an RBF-SVM or LR on 140 images.

### H1 - Larger frozen DINOv2 backbones inside AniFA (pre-registered 2026-10-07, before running)

**Hypothesis.** Larger self-supervised ViTs encode finer contour and texture. The frame
averaging and stacking stay unchanged; only the backbone producing the 8 anchored views
changes. Weights are public (timm `vit_base_patch14_dinov2.lvd142m`,
`vit_large_patch14_dinov2.lvd142m`), and no fine-tuning is done.

| Method | Learners | Expected gain (inner acc. vs `anifa`) | Est. inference / image (this CPU, 8 views) |
| --- | --- | --- | --- |
| `anifa_vitb` | ViT-B/14 canon LR + 39-d shape SVM | +2 to +4 pts | ≈ 7 s (892 ms/view) |
| `anifa_vitl` | ViT-L/14 canon LR + 39-d shape SVM | +2 to +5 pts | ≈ 22 s (2.7 s/view) |

**Cost.** HuSHeM view extraction ≈ 26 min (ViT-B) and ≈ 80 min (ViT-L) on CPU. SMIDS is
deferred to the Colab runbook.

*Result:* pending.

### E1 - Crash and repository repair (2026-10-07, 14:15)

The laptop froze under load, with no kernel message, about 12 minutes into the ViT-B
extraction and 11 s after a second CPU job started.

* **Lost:** the extraction progress (it checkpointed only every 200 images) and the git
  objects of the last commit (34 empty object files).
* **Repair.** `.git` was backed up, the empty objects were quarantined, and the branch was
  reset to the intact pre-registration commit `b8da0d8`. `git fsck` is clean. The lost
  commit's content was still in the working tree (every file checked: non-empty, no NUL
  bytes) and was recommitted as `af22383`.
* **No result was lost or altered.** The H2 screen outputs predate the crash and are
  unchanged.
* **Precautions from now on:** one CPU job at a time, view checkpoints every 24 images, and
  `sync` after every commit.

### H10, H11 - How deep and shape evidence are combined (pre-registered 2026-10-07, before running)

**Motivation (from H2).** The inner stacked accuracy (82.4%) does not beat its best member
(the shape SVM, 83.0%). The combination step is therefore a candidate bottleneck. Both ideas
use ViT-S features only, so they cost minutes.

| Method | Idea | Grid | Expected gain (inner acc. vs `anifa`) |
| --- | --- | --- | --- |
| `anifa_viewpool` (H10) | LR fitted on every anchored view as a separate sample (8× rows); test log-probabilities averaged over the views. Stacked with the shape SVM | C {0.01, 0.03, 0.1} × β {0, ∞} | -0.5 to +0.5 |
| `concat_svm` (H11) | One RBF-SVM on [whitened PCA of the frame-averaged deep features ‖ standardised shape]; PCA fitted inside the fold | n_pca {16, 32, 64} × C {1, 10, 100} × β {0, ∞} | 0 to +2 |
| `anifa_plus_concat` (H11) | AniFA's two members plus `concat_svm`, 3-way stack | as above | +0.5 to +2 |

Inference cost: as AniFA (1.6 s per image; the classifiers add < 1 ms).

### H3 - Several frozen backbones, stacked (pre-registered 2026-10-07, before running)

| Method | Learners | Expected gain |
| --- | --- | --- |
| `stack_sbl` | ViT-S, ViT-B and ViT-L canonical LRs + shape SVM | +1 to +2 over the best single-backbone AniFA |
| `stack_bl` | ViT-B and ViT-L canonical LRs + shape SVM | as above |

Inference cost: the sum of the backbones (≈ 1.6 + 7 + 22 s per image on this CPU).

**Promotion rule:** as above. The rule is applied to the whole screened set at once, after the
H1, H3, H10 and H11 screens have all finished. At most 3 HuSHeM configurations are promoted.

### Queue 1 (CPU, sequential, detached; `scripts/x95_queue_1.sh`)

1. H10/H11 screen.
2. ViT-B views, then the H1 `anifa_vitb` screen.
3. Purged 5×5 outer baselines on HuSHeM (`anifa`, `frozen_raw_lr`, `kilic_lite`). These are
   the paired references for every later comparison; each is a fixed configuration run once.
4. ViT-L views, then the `anifa_vitl`, `stack_sbl` and `stack_bl` screens.
5. Purged 5×5 outer baselines on SMIDS.

Estimated total: about 3 h.

### H10/H11 screen result (2026-10-07 16:21; `results/method/x95-screen/hushem/`)

| Method | Inner acc. (5 folds) | Per fold | Inner log-loss |
| --- | --- | --- | --- |
| `anifa` (reference) | 82.4 ± 3.0 | 82.1 / 79.5 / 79.7 / 86.1 / 84.8 | 0.454 |
| **`concat_svm` (H11)** | **90.1 ± 2.2** | 91.3 / 87.7 / 87.8 / 92.5 / 91.2 | **0.419** |
| `anifa_plus_concat` (H11) | 85.5 ± 3.6 | 89.6 / 81.9 / 82.6 / 89.0 / 84.2 | 0.429 |
| `anifa_viewpool` (H10) | 82.4 ± 3.3 | 81.5 / 78.9 / 80.2 / 87.3 / 84.2 | 0.458 |

**Reading (screen only; promotion is decided once all screens finish).**

* **H10 is level with AniFA,** within its expected range. Averaging the classifier's outputs
  over views gives what averaging the features gives.
* **H11 (`concat_svm`) beats AniFA in all 5 folds,** by +7.7 pts inner accuracy, with lower
  log-loss. It meets the promotion rule, and its gain far exceeds the expected 0-2 pts.
* **Interpretation.** In AniFA, deep and shape evidence meet only in a logistic meta-learner
  over two sets of class probabilities, fitted on about 140 OOF rows. A single RBF kernel over
  both lets them interact. For example, a shape-ambiguous Tapered/Pyriform head can be
  resolved by its texture neighbourhood.
* **Adding AniFA's members back into a stack** (`anifa_plus_concat`) is worse than
  `concat_svm` alone, consistent with the weak meta-learner seen in H2.
* **Caveat.** The inner accuracy of a single learner is the OOF accuracy of the
  hyperparameters chosen on the same inner folds (18 combinations), so it is optimistic by
  perhaps 1-2 pts. AniFA's stack estimate carries a similar selection over 15 combinations.
  The outer folds will settle it.

### H11b - The joint SVM on larger backbones (pre-registered 2026-10-07 16:30, before running)

| Method | Learner | Expected gain (inner acc. vs `concat_svm`) |
| --- | --- | --- |
| `concat_svm_vitb` | H11 on ViT-B/14 frame-averaged features | 0 to +2 |
| `concat_svm_vitl` | H11 on ViT-L/14 frame-averaged features | 0 to +2 |

Same grid as H11. Screened in queue 2 (`scripts/x95_queue_2.sh`), which starts after queue 1.

### SMIDS screen: H11, H7, H5 (pre-registered 2026-10-07 16:50, before running)

**Conditions.** SMIDS outer repeat 0, inner 3-fold, purged training folds, inner scores only.
The promotion rule is the same as for HuSHeM, applied separately per dataset.

| Method | Idea | Expected gain (inner acc. vs `anifa`) |
| --- | --- | --- |
| `anifa` (reference) | v1 method, purged | - |
| `concat_svm` (H11) | joint RBF-SVM on [deep PCA ‖ shape] | +0.5 to +2 (SMIDS has 14× more training data, so the stack's meta-learner is less starved than on HuSHeM) |
| `concat_svm_cl` (H7) | as H11, but each fit first drops the training images that confident learning flags. The OOF probabilities come from a 3-fold CV of the same model *inside that training set*. Test labels are never touched | +0.3 to +1 (bounded: test labels stay noisy) |
| `concat_svm_mask` (H5) | as H11, but on ViT-S views of the head with everything outside the dilated head mask replaced by the image's background colour, aimed at debris and multi-head errors (35% of sampled errors) | +0.5 to +2 |

**Costs.** H5 needs SMIDS ViT-S view re-extraction (about 65 min CPU); the others take
minutes. **Inference.** H7 as H11 (1.6 s per image); H5 adds the masking (< 5 ms).

**Purged HuSHeM baselines (queue 1, outer 5×5).** AniFA 85.9 ± 4.6% (30.4 errors per
repeat; v1 86.0 ± 4.8%, 30.2), frozen raw LR 76.8 ± 5.1% (v1 77.2), Kılıç-lite 54.5 ± 8.5%
(v1 54.8). The three same-cell HuSHeM pairs did not measurably inflate v1.

**H1 (ViT-B) screen.** `anifa_vitb`: 83.4 ± 1.7% inner accuracy, log-loss 0.478 (`anifa`
82.4, 0.454). It is not promoted, because its log-loss is worse. The ViT-B deep LR alone
(78.6-80.1% per fold) is no better than ViT-S, so a larger frozen backbone adds nothing under
AniFA's combiner.

**H5 masking check (before the run).** Masked views of 12 random SMIDS images (4 per class)
were inspected (scratch figure). Heads are kept; tails, debris and neighbouring cells are
replaced by background. This also removes the midpiece and tail, which may carry Abnormal
evidence, so H5 could plausibly come out negative.

### Ablations of H11 (pre-registered 2026-10-07 17:10; run only after the winner is fixed)

If `concat_svm` is the final method, these run on outer repeat 0, as the v1 ablations did,
to explain it; they are not used for selection.

| Ablation | What changes |
| --- | --- |
| `concat_no_shape` | drop the 39 shape descriptors (SVM on deep PCA only) |
| `concat_single_view` | one canonical view instead of the frame average |
| `concat_unanchored_d4` | plain D4 average about the image centre (no moment frame) |
| `concat_raw` | un-canonicalised single image |
| `shape_only` (v1) | drop the deep features (shape SVM) |
| `anifa` (purged) | same members, combined by stacking instead of one kernel |

Refactoring `concat_svm` for these variants left it unchanged. Fold 0 of the HuSHeM screen,
recomputed after the change, gives the same inner accuracy (0.91329) and the same selected
hyperparameters.

### H11c - Kernel weighting inside the joint SVM (pre-registered 2026-10-07 17:00, before running)

**Hypothesis.** `concat_svm` concatenates n_pca whitened deep components with 39 standardised
shape descriptors. Its RBF kernel is therefore a product of a deep kernel and a shape kernel,
with a relative weight fixed implicitly by the block sizes and a bandwidth fixed at
γ = 1 / (d · Var X). Choosing the shape-block weight λ and a bandwidth multiplier m inside
the nested CV should fit the deep/shape balance to the dataset.

* **Kernel.** k(x, x') = exp(-m γ₀ (‖d - d'‖² + λ² ‖s - s'‖²)).
* **Grid.** n_pca {16, 32, 64} × C {1, 10, 100} × β {0, ∞} × λ {0.5, 1, 2} × m {0.5, 1, 2}
  (162 settings, all selected by inner log-loss).
* **Expected gain** (inner acc. vs `concat_svm`): 0 to +1.5 pts. The risk is more selection
  noise from a 9× larger grid on about 140 inner-training images.
* **Inference cost:** as H11.

| Method | Learner |
| --- | --- |
| `concat_svm_tuned` | ViT-S joint SVM with λ and m in the grid (HuSHeM and SMIDS screens) |

### H1 (ViT-L) and H3 screen results (2026-10-07 18:11)

| Method | Inner acc. | Per fold | Inner log-loss | Deep member alone |
| --- | --- | --- | --- | --- |
| `anifa` (reference) | 82.4 ± 3.0 | 82.1 / 79.5 / 79.7 / 86.1 / 84.8 | **0.454** | 79.6 (ViT-S) |
| `anifa_vitb` (H1) | 83.4 ± 1.7 | | 0.478 | 79.2 (ViT-B) |
| `anifa_vitl` (H1) | 83.5 ± 2.2 | 82.1 / 81.3 / 82.6 / 85.0 / 86.5 | 0.460 | 80.6 (ViT-L) |
| `stack_sbl` (H3) | 83.4 ± 2.5 | | 0.505 | - |
| `stack_bl` (H3) | 83.7 ± 1.7 | | 0.538 | - |

**None is promoted:** each has a worse log-loss than AniFA. **Expected gains not realised:**
H1 was expected to add +2 to +5 pts and adds about +1; H3 was expected to add +1 to +2 over
the best single backbone and adds nothing.

**Reading.**

* **A larger frozen backbone barely helps.** It moves the deep learner by at most +1 pt
  (ViT-S 79.6 → ViT-L 80.6), at 14× the inference cost.
* **Adding members makes the stack worse calibrated.** Log-loss rises from 0.454 to
  0.505-0.538. The logistic meta-learner over concatenated log-probabilities, fitted on
  about 140 OOF rows, overfits as members are added.
* **This is the same diagnosis as H2.** The combiner, not the representation, is the
  bottleneck on HuSHeM, which is what H11 removes.

**Purged SMIDS baselines (queue 1, outer 5×5, finished 19:30).**

| Method | v1 | Purged |
| --- | --- | --- |
| AniFA | 88.0 ± 1.5% (354.4 errors per repeat) | 87.8 ± 1.4% (360.6) |
| Frozen raw LR | 85.3% | 85.2 ± 1.3% (435.0) |
| Kılıç-lite | 83.2% | 82.6 ± 1.3% (513.0) |

* **The purge costs AniFA 0.21 pts** (corrected t = -0.69, p = 0.49). This matches the §0.1
  estimate of +0.25 pts inflation from near-duplicate twins.
* **The purged AniFA is the paired reference** for every later SMIDS comparison.

### H11b screen result (2026-10-07 19:38)

| Method | Inner acc. | Per fold | Inner log-loss |
| --- | --- | --- | --- |
| `concat_svm` (ViT-S) | **90.1 ± 2.2** | 91.3 / 87.7 / 87.8 / 92.5 / 91.2 | **0.419** |
| `concat_svm_vitl` | 88.8 ± 1.5 | 90.8 / 87.7 / 87.8 / 90.2 / 87.7 | 0.430 |
| `concat_svm_vitb` | 87.9 ± 1.4 | 87.9 / 88.9 / 85.5 / 88.4 / 88.9 | 0.460 |

**Reading.**

* **The expected 0 to +2 over ViT-S was not realised:** both larger backbones are worse than
  ViT-S inside the joint SVM.
* **This matches H1.** On 216 images the frozen ViT-S/14 representation, frame-averaged, is
  as good as the 7× and 22× costlier ones.
* **Promotion status.** `concat_svm_vitl` also meets the rule against AniFA. The HuSHeM
  promotion decision waits for the H11c screen (queue 3), as fixed above.

### SMIDS screen: H11 and H7 results (2026-10-07 20:10)

| Method | Inner acc. (3-fold inner, 5 folds) | Per fold | Inner log-loss | Meets rule? |
| --- | --- | --- | --- | --- |
| `anifa` (purged, reference) | 87.4 ± 0.6 | 88.3 / 87.5 / 87.1 / 86.9 / 87.1 | **0.321** | - |
| `concat_svm` (H11) | **88.2** ± 0.4 | 88.6 / 88.2 / 87.8 / 87.7 / 88.5 | 0.402 | No: log-loss worse |
| `concat_svm_cl` (H7) | 87.7 ± 0.6 | 88.6 / 87.7 / 87.4 / 87.2 / 87.7 | 0.453 | No |

**Reading.**

* **H11 on SMIDS.** It gains +0.8 pts of accuracy (within its expected +0.5 to +2), but its
  Platt-scaled SVM probabilities are clearly worse calibrated than AniFA's logistic stack
  (log-loss 0.402 vs 0.321). By the pre-registered rule it is not promoted on SMIDS.
* **Grid edge.** Inner CV picked the smallest PCA dimension (16) and the smallest C (1) in
  every fold. This hints that the grid is not centred for SMIDS; H11c widens the bandwidth
  dimension only.
* **H7 is negative** (expected +0.3 to +1). Pruning confident-learning suspects inside the
  training folds lowers accuracy slightly and harms calibration. Test labels stay noisy, so
  a model that agrees with the cleaned labels is not rewarded.

### Decision rules for after the screens (fixed 2026-10-07 20:15, before any promotion)

1. **Promotion** (per dataset): as defined above, applied once all screens of that dataset
   have finished (HuSHeM: H1, H2, H3, H10, H11, H11b, H11c; SMIDS: H5, H7, H11, H11c).
2. **The winner** is the promoted configuration with the lowest inner log-loss in the screen.
   It is fixed before any promoted configuration touches the outer test folds. Outer results
   are reported, with Holm, but never used to choose. If nothing is promoted on a dataset,
   AniFA (purged) stays its best method.
3. **Outer 5×5** runs each promoted configuration once. The paired references are AniFA
   purged and AniFA v1.
4. **Both datasets in the table.** Every configuration promoted on one dataset is also run
   once on the other dataset's outer folds, for reporting only.
5. **Confirmation.** Only the winner is re-run on fresh seeds 20251010-20251014, together
   with AniFA (purged) as its paired reference on those same folds.
6. **After the winner is fixed:** its ablations (repeat 0) and the certified-coverage run
   (`selective95`).

### SMIDS H5 result (2026-10-07 21:53)

| Method | Inner acc. | Per fold | Inner log-loss |
| --- | --- | --- | --- |
| `concat_svm` (unmasked) | 88.2 ± 0.4 | 88.6 / 88.2 / 87.8 / 87.7 / 88.5 | 0.402 |
| `concat_svm_mask` (H5) | 87.2 ± 1.0 | 88.5 / 87.5 / 85.9 / 86.8 / 87.5 | 0.443 |

**H5 is negative** (expected +0.5 to +2): -1.0 pt against the unmasked joint SVM and below
AniFA. Painting out everything but the dilated head removes the midpiece and tail and,
for Non-sperm patches, the debris texture around the selected blob. As anticipated in the
masking check, that context is evidence, not just clutter. Not promoted.

### E2 - Second crash (2026-10-07, about 22:00)

The laptop froze again, about 5 minutes into the H11c HuSHeM screen. No result had been
written for H11c; the repository and every file were intact (`git fsck` clean, no
empty/NUL files), since commits are now followed by `sync`.

* **Fix.** `experiment.run` now checkpoints every finished outer fold (`_parts/`, atomic
  writes) and resumes from them. A test checks that a resumed run gives identical
  predictions and recomputes only the missing folds.
* **Queue 3 restarted.**
* **Observation for the hardware.** Temperatures read 73 °C (CPU and GPU) right after the
  reboot and 60 °C at idle a few minutes later. Both freezes happened under sustained CPU
  load with no kernel message. A thermal or amdgpu-driver cause is plausible but unconfirmed.

### H11c HuSHeM result and the HuSHeM promotion decision (2026-10-07 22:21)

| Method | Inner acc. | Per fold | Inner log-loss | Selected (λ, m) |
| --- | --- | --- | --- | --- |
| `concat_svm_tuned` (H11c) | **91.2 ± 2.0** | 91.3 / 91.8 / 87.8 / 93.1 / 91.8 | **0.393** | λ = 1 in 5/5 folds; m = 0.5 in 4/5 |
| `concat_svm` (H11) | 90.1 ± 2.2 | 91.3 / 87.7 / 87.8 / 92.5 / 91.2 | 0.419 | (λ = 1, m = 1 fixed) |

The H11c gain (+1.1 pts, within its expected 0 to +1.5) comes from a wider RBF bandwidth;
the shape-block weight stayed at 1.

**Rule applied to every HuSHeM screen** (log-loss < 0.454 and accuracy ≥ 83.4%; at most 3,
best by inner log-loss):

| Rank | Method | Inner acc. | Inner log-loss | Meets rule | Decision |
| --- | --- | --- | --- | --- | --- |
| 1 | `concat_svm_tuned` | 91.2 | 0.393 | yes | **promoted - winner** |
| 2 | `concat_svm` | 90.1 | 0.419 | yes | promoted |
| 3 | `anifa_plus_concat` | 85.5 | 0.429 | yes | promoted |
| 4 | `concat_svm_vitl` | 88.8 | 0.430 | yes | not promoted (4th; cap of 3) |
| - | all others | ≤ 83.8 | ≥ 0.454 | no | - |

**Fixed now, before any outer run:**

* **Winner:** `concat_svm_tuned`. Fresh-seed confirmation, certified coverage and the
  ablations below refer to it.
* **Ablation reference.** The pre-registered ablations are variants of `concat_svm` (λ = 1,
  m = 1). The winner differs from that reference only by H11c's two grid dimensions, so
  `concat_svm` vs `concat_svm_tuned` is itself the H11c ablation.

**Queue 4** (`scripts/x95_queue_4.sh`, starts after queue 3):

1. HuSHeM outer 5×5 for the 3 promoted configurations.
2. Fresh-seed confirmation on HuSHeM: winner + AniFA (purged), seeds 20251010-14.
3. HuSHeM ablations on repeat 0 (tag `x95-ablations`): `concat_no_shape`,
   `concat_single_view`, `concat_unanchored_d4`, `concat_raw`, `shape_only` (purged).
4. SMIDS outer 5×5 for the 3 configurations, reported only (rule 4).

**Change to step 4 of the plan (no HuSHeM certified-coverage run).** Before running it I
noticed that it cannot succeed. A 20% calibration split of a HuSHeM training fold has 34
images. SGR at 95% with δ = 0.05, union-bounded over ⌈log₂ 34⌉ = 6 steps, needs at least 35
error-free accepted calibration samples (`selective95.min_certifiable_n`). So every fold
would defer everything, whatever the model. HuSHeM therefore gets:

* the analytical floor;
* the descriptive pooled accuracy-coverage curve;
* optionally, a cross-fitted variant on the full training fold's OOF predictions
  (n ≈ 172 ≥ 104), labelled as approximate.

The SMIDS certified-coverage run (n_calib ≈ 470) follows once the SMIDS winner is known.

### H11c SMIDS result and the SMIDS promotion decision (2026-10-07 23:03)

| Method | Inner acc. | Per fold | Inner log-loss | Meets rule (acc. ≥ 88.4, log-loss < 0.321)? |
| --- | --- | --- | --- | --- |
| `anifa` (purged, reference) | 87.4 ± 0.6 | 88.3 / 87.5 / 87.1 / 86.9 / 87.1 | **0.321** | - |
| `concat_svm_tuned` (H11c) | **88.2** ± 0.3 | 88.5 / 88.2 / 87.8 / 87.8 / 88.5 | 0.394 | no (+0.8 pts; log-loss worse) |
| `concat_svm` (H11) | 88.2 ± 0.4 | | 0.402 | no |
| `concat_svm_mask` (H5) | 87.2 ± 1.0 | | 0.443 | no |
| `concat_svm_cl` (H7) | 87.7 ± 0.6 | | 0.453 | no |

**Nothing is promoted on SMIDS.** AniFA (purged, 87.8 ± 1.4% outer) remains the best SMIDS
method under the rules. On SMIDS, H11c picked a wider bandwidth (m = 0.5) in 4 of 5 folds
and λ = 2 in 2 folds. The joint SVM is consistently about 0.8 pts more accurate in inner CV
but worse calibrated.

**Queue 5** (`scripts/x95_queue_5.sh`, after queue 4): SMIDS certified coverage
(`selective95`, 5×5, 20% calibration split) for `anifa`, the SMIDS best method, and for
`concat_svm` as H11's representative (`concat_svm_tuned` would cost about 4 h more). Both are
reported; neither is chosen by test results.

**Queue 6 (after queue 5): approximate certified coverage on HuSHeM.** SGR (95%, δ = 0.05)
is fitted on the inner out-of-fold probabilities of the whole purged training fold (≈ 172
images, above the floor of about 104) and applied to that fold's test predictions, for
`anifa` and the winner. The OOF models are trained on 4/5 of the fold, so the guarantee is
approximate, and it is reported as such. The refit's test predictions are asserted equal to
the outer run's (a determinism check), so the test folds are not looked at again.

### HuSHeM outer 5×5 of the promoted configurations (2026-10-07 23:12-23:44)

| Method | Outer acc. (25 folds) | Errors per repeat | vs AniFA purged: diff, corrected t, p | McNemar b/c per repeat | Pooled coverage at 95% acc. |
| --- | --- | --- | --- | --- | --- |
| AniFA (purged) | 85.9 ± 4.6 | 30.4 | - | - | 69.4% |
| `concat_svm` | 88.5 ± 4.0 | 24.8 | +2.6, t = 1.02, p = 0.32 | 13/7, 17/6, 16/8, 12/12, 11/8 | 37.7% |
| **`concat_svm_tuned` (winner)** | **89.9 ± 4.2** | **21.8** | +4.0, t = 1.76, p = 0.092 | 17/9, 20/6, 17/9, 13/7, 14/7 | 41.5% |

(`anifa_plus_concat` follows; Holm is applied over the final family.)

**Reading.**

* **The joint SVM is more accurate.** The winner removes about 9 of 30 errors per repeat,
  and in every repeat more images are fixed than broken. The corrected repeated-CV t-test,
  which is conservative with 25 correlated folds, does not reach 0.05.
* **The screen over-estimated the gain** (inner +8.8 pts; outer +4.0). AniFA's inner
  stacked estimate (82.4%) understates its outer accuracy (85.9%): its meta-learner is
  cross-validated on about 140 OOF rows. The single-learner SVMs' inner estimates are close
  to their outer accuracy (winner 90.2 inner, 89.9 outer). **Lesson for the protocol:**
  inner scores of stacked and single learners are not on the same footing. A future screen
  should compare them with the same nested estimator.
* **There is a calibration trade-off.** The joint SVM's Platt-scaled confidences rank
  errors much worse than AniFA's logistic stack. The pooled coverage at which accuracy
  reaches 95% drops from 69% to 41%. For the "refer to expert" target, AniFA's probabilities
  are the better triage score, even though its top-1 accuracy is lower.

**`anifa_plus_concat` (HuSHeM outer).** 87.9 ± 4.4%, 26.2 errors per repeat; +1.9 pts vs
AniFA purged, t = 0.81, p = 0.42. Pooled coverage at 95% is 60.8%: between AniFA (69.4%) and
the winner (41.5%) on both accuracy and triage quality.

### H12 - Agreement deferral for the certified "refer to expert" rule (pre-registered 2026-10-08 00:00, before running)

**Motivation.** The winner is the most accurate model, but its confidence ranks errors
poorly. AniFA ranks errors well, and the two make partly different errors.

**Rule.**

* **Prediction:** the winner's class ŷ.
* **Score:** s = min(p_winner(ŷ), p_AniFA(ŷ)) if both predict ŷ, else -1 (disagreements
  are referred first).
* **Threshold:** SGR (95%, δ = 0.05) picks it on the same calibration data as the
  single-model runs.
  * SMIDS: the 20% calibration split of `selective95` (`concat_svm` stands in for the
    winner there, see queue 5).
  * HuSHeM: the cross-fitted training-fold OOF (approximate).
* **No refitting.** Both members' calibration and test predictions are saved by the
  selective runs, and the agreement rule is evaluated once from them
  (`selective95.agreement_sgr`).

**Expected:** coverage at certified ≥ 95% higher than the better single model's by 5 to 15
pts, on both datasets.

**Descriptive companion.** The same score on the main outer predictions gives the pooled
accuracy-coverage curve.

### Fresh-seed confirmation on HuSHeM - the winner's advantage does NOT replicate (2026-10-08 00:36)

The winner and AniFA (purged), on 5×5 folds from seeds 20251010-20251014, which were never
used for anything before (`results/method/x95-confirm/hushem/`):

| HuSHeM | Original seeds (outer) | **Fresh seeds (confirmation)** |
| --- | --- | --- |
| AniFA (purged) | 85.9 ± 4.6 (30.4 errors per repeat) | **86.6 ± 4.2** (29.0) |
| `concat_svm_tuned` | 89.9 ± 4.2 (21.8) | **87.1 ± 4.9** (27.8) |
| Difference, corrected t, p | +4.0, 1.76, 0.092 | **+0.5, 0.16, 0.87** |
| McNemar b/c per repeat | 17/9, 20/6, 17/9, 13/7, 14/7 (b - c = +43) | 14/12, 14/12, 20/12, 10/11, 7/12 (b - c = +6) |
| Pooled coverage at 95% accuracy | 41.5% vs 69.4% | 29.2% vs 68.9% |

**Conclusion.**

* **The +4.0-point gain of the original folds is not confirmed.** On untouched folds the
  winner and AniFA are statistically indistinguishable (+0.5 pts).
* **Why.** The winner was the best of about 15 HuSHeM configurations screened on the
  original repeat-0 folds, then evaluated on that same seed set. Its advantage there was
  partly specific to those partitions: a winner's curse that the pre-registered
  confirmation step was designed to catch, and did.
* **The winner's inner estimates were optimistic** (inner 89.7% vs outer 87.1% on the fresh
  seeds), while AniFA's stacked inner estimate is pessimistic (85.2 vs 86.6).
* **Honest HuSHeM estimate:** about 86.5-87% for both. AniFA remains the better triage model
  by a wide margin (pooled coverage at 95%: 69% vs 29%).
* **Consequences for reporting.**
  * The fresh-seed numbers are the unbiased ones for the winner; the original-seed 89.9% is
    reported, labelled as selection-biased.
  * No HuSHeM method in this push beats AniFA after confirmation.
  * The remaining queued runs (ablations, SMIDS reporting runs, certified coverage, H12) go
    ahead as pre-registered. They describe the methods but cannot change this conclusion.
  * GPU fine-tuning (H4/H6) is the remaining untested lever.

### Ceiling estimates for the frozen-feature family (2026-10-08 00:45; from saved predictions)

| Evidence | HuSHeM | SMIDS |
| --- | --- | --- |
| Best confirmed single method (outer) | ≈ 86.5-87% (AniFA / winner, fresh seeds) | 87.8% (AniFA purged) |
| Oracle: correct if *any* of the methods is correct, same folds | 94.0% (AniFA, winner, `anifa_plus_concat`) | 92.6% (AniFA, frozen raw LR) |
| Persistent errors: images wrong in ≥ 80% of repeats by *every* method | 12 / 216 (5.6%), so ≤ 94.4% | 177 / 2,947 (6.0%), so ≤ 94.0% |
| Confident learning (AniFA purged, repeat 0): accuracy if every flagged error were a label error | 91.2% (10 flags) | 92.2% (117 flags) |
| Learning curve (v1, repeat 0), 75% → 100% of each training fold | 87.5 → 88.0 (+0.5) | 87.8 → 88.5 (+0.7) |

**Defensible ceiling for this family.**

* **HuSHeM: about 91-94%.** Above it sit a dozen images that every method misclassifies
  in almost every repeat. The learning curve is flat, so more data of the same kind would not
  close the gap.
* **SMIDS: about 92-94%,** consistent with the v1 error taxonomy: 85% of sampled errors are
  borderline morphology or cluttered patches.
* **95% lies above every estimate on both datasets.** Reaching it needs a different
  representation (GPU fine-tuning, H4/H6; not yet run) and, on SMIDS, cleaner labels or
  patches.
* **These are not Bayes-error bounds.** The oracle needs a perfect selector, and the
  confident-learning bound assumes every flagged error is a label error. They bound what
  combining or relabelling the present models could achieve.

### Ablations of the joint SVM (HuSHeM, outer repeat 0, original seeds; 2026-10-08 00:39)

| Variant | Accuracy | Errors / 216 | Δ errors vs reference |
| --- | --- | --- | --- |
| `concat_svm` (λ = 1, m = 1; reference) | 89.4 | 23 | - |
| `concat_svm_tuned` (winner; λ, m in grid) | 90.3 | 21 | -2 |
| drop shape descriptors (`concat_no_shape`) | 77.3 | 49 | **+26** |
| drop deep features (`shape_only`) | 82.9 | 37 | **+14** |
| single canonical view (`concat_single_view`) | 87.0 | 28 | +5 |
| un-canonicalised raw image (`concat_raw`) | 86.6 | 29 | +6 |
| plain D4 average about the image centre (`concat_unanchored_d4`) | 89.4 | 23 | 0 |
| same members, stacked instead of one kernel (AniFA purged) | 86.6 | 29 | +6 |

**What the joint SVM's accuracy rests on.**

* **Shape descriptors and deep features are complementary.** Each alone loses 14-26 images.
* **Averaging over views is worth about 5-6 images,** whether against one view or the raw
  image.
* **Anchoring to the moment frame adds nothing** over a plain D4 average, as in v1.
* **One kernel instead of a stack is worth 6 images on this repeat.**

**Caveat.** This is repeat 0 of the original seeds, where the joint SVM looked best. On
fresh seeds its total advantage over AniFA shrank to +0.5 pts, so the "+6 for one kernel"
row is the least stable entry in the table.

**SMIDS reporting runs (rule 4).** `concat_svm`: 88.1 ± 1.3% (351.6 errors per repeat) vs
AniFA purged 87.8 ± 1.4% (360.6). That is +0.3 pts, t = 0.60, p = 0.55; McNemar b/c 108/98,
112/89, 104/95, 119/105, 107/118. Its pooled coverage at 95% is 56.3% vs AniFA's 76.6%.
`anifa_plus_concat` and `concat_svm_tuned` follow.

**Figure.** `results/method/x95/figures/accuracy_coverage.png`
(`scripts/figure_coverage_95.py`) shows the pooled accuracy-coverage curves for AniFA, the
joint SVM and H12. The certified points are added once queues 5 and 6 finish.

**SMIDS `anifa_plus_concat` (reporting run).** 88.1 ± 1.2% (349.4 errors per repeat) vs
AniFA purged 87.8 ± 1.4%: +0.4 pts, t = 0.99, p = 0.33; McNemar b/c 48/44, 56/38, 52/49,
63/46, 58/44. It is the only configuration whose pooled coverage at 95% (78.1%) is at least
AniFA's (76.6%). On SMIDS the logistic stack keeps AniFA's good confidence ranking while
absorbing a little of the joint SVM's accuracy.

**SMIDS `concat_svm_tuned` (reporting run, finished 05:56).** 88.1 ± 1.3% (351.4 errors per
repeat) vs AniFA purged 87.8 ± 1.4%: +0.3 pts, Holm p = 1.0; pooled coverage at 95%: 53.0%.
Every joint-SVM variant sits within 0.4 pts of AniFA on SMIDS. Queue 4 is complete; queue 5
(SMIDS certified coverage) started at 05:56.

### Certified coverage on SMIDS: AniFA (queue 5, finished 06:31)

SGR at 95%, δ = 0.05, on a 20% calibration split of each purged training fold (about 467
images; floor about 102 error-free accepted images). The threshold is applied once to the
test fold. Results are in `results/method/x95-selective/smids/`.

| | AniFA (purged; fitted on 80% of each training fold) |
| --- | --- |
| Certified coverage, mean ± SD over 25 folds | **34.5 ± 24.2%** |
| Folds certifying anything | 18 / 25 |
| Realised accuracy on accepted test images, pooled | **97.4%** (fold range 95.9-99.2%; no fold below 95%) |
| Overall test accuracy of the 80%-trained model | 87.6% |

**Reading.**

* **The guarantee held in every fold.**
* **The coverage is limited by the certificate, not by the model.** The descriptive pooled
  curve reaches 95% at 77% coverage. But SGR's union bound over ⌈log₂ 467⌉ = 9 binary-search
  steps cannot certify a threshold unless about 102 accepted calibration images carry almost
  no errors. Folds whose top quarter of the calibration split contains two or more errors
  certify nothing.
* **Context (not paired).** The main study's fine-tuned MobileNetV3 certified 42.7% at 98.1%
  on its own splits.

### Certified coverage: SMIDS joint SVM, H12, and HuSHeM cross-fitted (queues 5-6, finished 07:15)

| Dataset | Rule | Certified coverage (25 folds) | Folds certifying | Realised accuracy | Folds < 95% |
| --- | --- | --- | --- | --- | --- |
| SMIDS | AniFA | 34.5 ± 24.2% | 18 | 97.4% | 0 |
| SMIDS | `concat_svm` | 3.0 ± 10.8% | 2 | 95.5% | 1 |
| SMIDS | **H12** (joint SVM's class; refer unless AniFA agrees) | 16.1 ± 27.0% | 7 | 97.0% | 0 |
| HuSHeM | AniFA / `concat_svm_tuned` / H12, cross-fitted | 0% | 0 | - | - |

**H12 is negative** (expected +5 to +15 pts over the better single model; observed 16.1% vs
34.5%). On the descriptive curves it is also level with AniFA:

* HuSHeM: 72.9% vs 69.4% on the original seeds, 67.0% vs 68.9% on fresh seeds;
* SMIDS: 77.7% vs 76.6%.

Requiring agreement discards many correct, confident AniFA predictions, and the joint SVM's
confidence adds no useful ranking.

**HuSHeM certifies nothing, even cross-fitted (checked; not a search artefact).**

* SGR needs about 99 accepted calibration images with essentially no errors (δ split over
  8 steps).
* Among the 100 most confident training-fold OOF predictions there are a median of 4 errors
  (range 1-6) for AniFA and 6 (range 1-10) for the joint SVM.
* An exhaustive threshold search (no binary search) certifies nothing in any fold either.
* The cross-fitted refits' test predictions equalled the outer runs' in every fold (the
  built-in determinism assertion passed).

### Latency (idle machine, `scripts/latency_95.py`, 2026-10-08 07:30)

| Stage | Median ms per image |
| --- | --- |
| features: mask + shape + 8 ViT-S/14 views (AniFA, joint SVM) | 1,611 |
| features: mask + shape + 8 ViT-B/14 views | 5,256 |
| features: mask + shape + 8 ViT-L/14 views | 18,152 |
| mask + extended shape descriptors (H2) | 17.0 |
| classifier: joint SVM | 4.0 |
| classifier: AniFA stack | 2.6 |

**Bug fixed before this run.** The first latency run failed: the H2 timing reused the first
image's mask for every image, which raised a shape mismatch. No number came from the faulty
run.

**All pre-registered CPU runs are complete.** The final report is in
`docs/method/07_results_95.md`. The GPU experiments (H4, H6, H8, and H1 on SMIDS) wait for
the Colab runbook.
