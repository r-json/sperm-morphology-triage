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

*(none yet; filled as experiments run)*
