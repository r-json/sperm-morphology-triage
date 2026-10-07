# The 95% push - results (branch `exp/95-push`)

This document answers the 95% brief. The running log, with every hypothesis written before
its run, failures included, is `docs/method/06_experiments_95.md`.

* **Code:**
  * `src/spermtriage/method/` - `experiment.py`, `classify.py`, `leakage.py`,
    `selective95.py`, `report95.py`, `finetune_canon.py`, `ensemble95.py`;
  * `scripts/report_95.py`, `figure_coverage_95.py`, `latency_95.py`.
* **Results:** `results/method/x95*/`.

## 1. Answer

| | HuSHeM (216 images) | SMIDS (2,947 images) |
| --- | --- | --- |
| 95% mean accuracy reached? | **No** | **No** |
| Best confirmed accuracy (25 folds) | **≈ 87%**: the joint SVM (87.1 ± 4.9%) and AniFA (86.6 ± 4.2%) on fresh seeds, statistically tied (p = 0.87) | **88.1%**: the AniFA + joint-SVM stack (88.1 ± 1.2%), not significantly above AniFA (87.8 ± 1.4%) |
| Ceiling of the frozen-feature family | about 91-94% | about 92-94% |
| Coverage at which pooled accuracy reaches 95% (descriptive) | AniFA 69% | AniFA 77%; stack 78% |
| Certified ≥ 95% coverage (SGR, δ = 0.05) | *see §5* | *see §5* |

**Why 95% was not reached.** Every honest estimate is 6-8 points short, and 95% lies above
the ceiling estimates of the frozen-feature family on both datasets (§4). The only lever not
yet tested is GPU fine-tuning on canonical views (H4) and SMIDS → HuSHeM transfer (H6). Both
are implemented and CPU-smoke-tested, and the Colab runbook is ready
(`notebooks/gpu_95_runbook.md`).

**What the push did find.**

* A near-duplicate leak that pixel-identical grouping misses; now purged on both datasets.
* A joint-kernel classifier that is the most accurate model on the original folds, but
  whose advantage did not replicate on fresh folds.
* A clear calibration trade-off: AniFA is the better triage model.
* Ceiling estimates showing that the remaining errors sit on about 6% of images that every
  method gets wrong.

## 2. Every method on both datasets (deliverable 1)

**Setup.**

* Group-aware 5-fold CV × 5 repeats with the original seeds (20251005-09); every method on
  identical folds.
* Training folds are purged of near-duplicates of their test images (§6); test folds are
  never changed.
* Accuracy is mean ± SD over the 25 folds.
* Significance: corrected repeated-CV t-test (Bouckaert & Frank, 2004), Holm-adjusted within
  each comparison family (`results/method/x95/final_comparisons.csv`).
* Exact McNemar per repeat is in the same file.

### HuSHeM

| Method | Accuracy | Errors per repeat | Pooled coverage at 95% | vs AniFA (purged): Δ pts, Holm p | vs AniFA v1: Δ pts, Holm p |
| --- | --- | --- | --- | --- | --- |
| AniFA v1 (published) | 86.0 ± 4.8 | 30.2 | 69.7% | +0.1, 1.00 | - |
| AniFA (purged) | 85.9 ± 4.6 | 30.4 | 69.4% | - | -0.1, 1.00 |
| **Joint SVM, tuned (winner)** | **89.9 ± 4.2** | **21.8** | 41.5% | +4.0, 0.64 | +3.9, 0.56 |
| Joint SVM (λ = 1, m = 1) | 88.5 ± 4.0 | 24.8 | 37.7% | +2.6, 1.00 | +2.5, 1.00 |
| AniFA + joint-SVM stack | 87.9 ± 4.4 | 26.2 | 60.8% | +1.9, 1.00 | +1.8, 1.00 |
| Frozen DINOv2 raw, LR | 76.8 ± 5.1 | 50.2 | 16.1% | -9.2, 0.054 | -9.3, 0.072 |
| Kılıç-lite | 54.5 ± 8.5 | 98.4 | 0.9% | -31.5, < 10⁻⁴ | -31.6, < 10⁻⁴ |

**Fresh-seed confirmation** (seeds 20251010-14, never used before; winner and AniFA only):

| Method | Accuracy | Errors per repeat | Pooled coverage at 95% |
| --- | --- | --- | --- |
| AniFA (purged) | 86.6 ± 4.2 | 29.0 | 68.9% |
| Joint SVM, tuned | 87.1 ± 4.9 | 27.8 | 29.2% |
| Difference | +0.5 pts, t = 0.16, p = 0.87 | | |

### SMIDS

SMIDS_TABLE_PLACEHOLDER

**Reading.**

* **No method is significantly more accurate than AniFA after correction, on either
  dataset.**
* **HuSHeM.** The winner's +4.0 points on the original folds (9 fewer errors per repeat;
  more images fixed than broken in all 5 repeats) is the largest effect. It shrank to +0.5 on
  fresh folds: a winner's curse after selecting among about 15 screened configurations,
  which the confirmation step exists to catch.
* **SMIDS.** All variants of the joint SVM are within 0.4 points of AniFA.
* **Frozen raw features and Kılıç-lite stay clearly behind,** as in v1.

## 3. The best method and why it works (deliverable 2)

### 3.1 Which method is "best"

* **Pre-registered winner:** the tuned joint SVM (`concat_svm_tuned`), the promoted
  configuration with the lowest inner log-loss (decision fixed before any outer run).
  * Most accurate model on the original folds.
  * **Not confirmed** better than AniFA on fresh folds.
  * Worse at ranking its own errors.
* **Recommendation for the triage use case:** keep AniFA. It is statistically as accurate,
  and its probabilities support much higher coverage at 95% (69% vs 29-41% on HuSHeM). The
  joint SVM is reported as the strongest accuracy-only variant.

### 3.2 The joint SVM, written out

**Per image x, computed without training (as in AniFA).**

* Head mask, moment frame (centroid c, orientation φ₀, anisotropy a) and the 8 anchored
  views V_k(x): the dihedral orbit of the moment frame.
* **Frame-averaged deep descriptor:**
  f(x) = Σ_k w_k(a; β) · φ(V_k(x)) ∈ ℝ³⁸⁴,
  where φ is the frozen DINOv2 ViT-S/14 embedding,
  w_k ∝ exp(κ cos 2δ_k) and κ = β·a / (1 - a).
  * β = 0 is the uniform orbit average.
  * β = ∞ uses the 4 major-axis views.
* **Invariant shape and stain descriptors** s(x) ∈ ℝ³⁹.

**Fitted inside each training fold T** (purged; about 172 images on HuSHeM):

1. Standardise f on T. Keep the top-p principal components, whitened:
   d(x) = Λ_p^(-1/2) U_pᵀ (f(x) - μ_f) / σ_f.
2. Standardise s on T: z(x) = (s(x) - μ_s) / σ_s.
3. Concatenate: u(x) = [d(x) ; λ·z(x)] ∈ ℝ^(p+39).
4. RBF kernel: k(u, u') = exp(-γ‖u - u'‖²) = exp(-γ‖d - d'‖²) · exp(-γλ²‖z - z'‖²),
   with γ = m / ((p + 39) · Var_T(u)).
5. One-vs-one C-SVM. Platt-sigmoid probabilities fitted by 3-fold CV inside T.
   Prediction: ŷ(x) = argmax_c π_c(x).

**Nested selection.** (p, C, β, λ, m) ∈ {16, 32, 64} × {1, 10, 100} × {0, ∞} × {0.5, 1, 2}
× {0.5, 1, 2}, by inner 5-fold log-loss on T (162 settings). On HuSHeM the inner CV chose
λ = 1 in every fold and m = 0.5 (a wider kernel) in 4 of 5.

**Invariance.** d and z are rotation- and reflection-invariant up to resampling, because f
is a frame average and s consists of invariant descriptors. ŷ therefore inherits AniFA's
invariance.

**How it differs from AniFA.**

* **AniFA** trains a deep LR and a shape SVM separately. It combines them by a learned
  log-linear pool: π ∝ exp(Σ_j W_j log p_j + b), fitted on about 140 out-of-fold rows.
* **The joint SVM** measures similarity in the product space. The product kernel makes two
  heads similar only if both their appearance and their shape are similar, so the decision
  boundary in shape space can differ between regions of appearance space.

### 3.3 Ablations (HuSHeM, outer repeat 0; errors out of 216)

| Variant | Errors | Δ vs joint SVM |
| --- | --- | --- |
| Joint SVM, λ = 1, m = 1 (reference) | 23 | - |
| + tuned λ, m (winner) | 21 | -2 |
| without shape descriptors | 49 | **+26** |
| without deep features (shape SVM) | 37 | **+14** |
| one canonical view instead of the orbit average | 28 | +5 |
| raw image, no canonicalisation | 29 | +6 |
| plain D4 average about the image centre (no moment frame) | 23 | 0 |
| same members, stacked instead of one kernel (AniFA) | 29 | +6 |

**What carries the accuracy.**

* Shape and deep evidence are complementary; each alone loses 14-26 images.
* Averaging over the dihedral orbit adds about 5-6 images.
* The moment-frame anchoring adds nothing over a plain D4 average, as in v1.
* The single-kernel combination is worth about 6 images on this repeat. That is the least
  stable entry: on fresh seeds the whole advantage over AniFA was +0.5 points.

## 4. Ceiling (deliverable 3)

| Evidence (frozen-feature family) | HuSHeM | SMIDS |
| --- | --- | --- |
| Oracle: correct if *any* method is correct (same folds) | 94.0% | 92.6% |
| Images wrong in ≥ 80% of repeats by *every* method | 12 (5.6%), so ≤ 94.4% | 177 (6.0%), so ≤ 94.0% |
| Confident learning: accuracy if every flagged error were a label error | 91.2% | 92.2% |
| Learning curve, 75% → 100% of each training fold | +0.5 pts (flat) | +0.7 pts (flat) |

**Defensible ceilings.** About 91-94% on HuSHeM and about 92-94% on SMIDS for this family.
95% lies above both.

* **SMIDS.** The v1 error taxonomy attributes 85% of sampled errors to borderline
  morphology or cluttered patches, so expert relabelling is a prerequisite.
* **HuSHeM.** The flat learning curve says more data of the same kind would not help; a
  different representation (fine-tuning) is the remaining lever.

## 5. Accuracy-coverage and the certified "refer to expert" rule (deliverable 3, secondary target)

![Accuracy-coverage](../../results/method/x95/figures/accuracy_coverage.png)

COVERAGE_PLACEHOLDER

## 6. Leakage fixes (Step 0 and E0)

* **Near-duplicate definition:** dHash ≤ 6, or raw-feature cosine ≥ 0.97, or
  canonical-view cosine ≥ 0.975.
* **SMIDS:** 89 pairs (173 images).
* **HuSHeM:** 3 pairs, all the same cell photographed twice. Step 0 had first reported
  HuSHeM as clean; this was corrected in E0.
* **The purge** removes each test image's near-duplicates from that fold's training set.
  Test folds are never changed.
* **Effect on AniFA:** HuSHeM 86.0 → 85.9; SMIDS 88.0 → 87.8, as predicted in Step 0.
* **Frozen pair lists** are committed (`results/method/x95/*/near_duplicate_pairs.csv`), so
  GPU runs purge the same images.

## 7. Everything tried

Screen = inner CV on outer repeat 0, no test fold touched.

**Promotion rule (pre-registered):** inner log-loss below AniFA's **and** inner accuracy at
least 1 point higher.

| ID | Idea | HuSHeM screen (inner acc., log-loss) | SMIDS screen | Outcome |
| --- | --- | --- | --- | --- |
| - | AniFA (reference) | 82.4, 0.454 | 87.4, 0.321 | - |
| H1 | ViT-B/14, ViT-L/14 instead of ViT-S | 83.4, 0.478 / 83.5, 0.460 | (GPU) | not promoted; deep member +≤ 1 pt |
| H2 | 132 extra invariant contour descriptors (EFD, Zernike, Hu, curvature, signature PCA) | 81.3-83.8, ≥ 0.479 | - | negative |
| H3 | stack of ViT-S + B + L + shape | 83.4-83.7, ≥ 0.505 | - | negative (stack over-confident) |
| H10 | per-view classifier, log-probabilities averaged | 82.4, 0.458 | - | level |
| **H11** | **one RBF-SVM on [deep PCA ‖ shape]** | **90.1, 0.419** | 88.2, 0.402 | promoted on HuSHeM |
| H11b | H11 on ViT-B / ViT-L | 87.9, 0.460 / 88.8, 0.430 | - | worse than ViT-S |
| **H11c** | **H11 + shape weight λ and bandwidth m in the grid** | **91.2, 0.393** | 88.2, 0.394 | **winner** on HuSHeM; not promoted on SMIDS |
| H11 | AniFA + joint SVM stack | 85.5, 0.429 | - | promoted (3rd) |
| H7 | confident-learning pruning inside training folds | - | 87.7, 0.453 | negative |
| H5 | head-masked views (background painted out) | - | 87.2, 0.443 | negative (context is evidence) |
| H12 | refer when AniFA and the joint SVM disagree | - | - | *see §5* |
| H4/H6/H8 | GPU fine-tuning on canonical views; SMIDS → HuSHeM transfer; ensemble | - | - | implemented and CPU-tested; **not run (needs Colab)** |

## 8. Inference time per image (CPU, AMD Ryzen 5 3450U, 4 threads)

LATENCY_PLACEHOLDER

## 9. Protocol lessons

1. **Pixel-identical grouping is not enough.** Same-cell re-photographs and re-crops need a
   rotation-invariant similarity check.
2. **Inner-CV estimates of stacks and single learners are not comparable.** AniFA's stacked
   inner estimate understated its outer accuracy by 3.5 points; the SVMs' estimates were
   close or optimistic. Screens should compare candidates with the same nested estimator.
3. **The fresh-seed confirmation earned its cost.** It turned a +4.0-point, 9-errors-per-
   repeat improvement into +0.5.
4. **Accuracy and triage quality can diverge.** The most accurate model was the worst at
   ranking its own errors.
5. **Infrastructure.** Two hard freezes of the laptop under load (E1, E2) led to per-fold
   checkpoints in every runner and `sync` after every commit. No result was lost.
