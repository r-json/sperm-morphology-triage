# Adviser brief: framing the paper (2026-10-12)

**Purpose.** Decide what leads the paper.

* Both accuracy pushes (95% and 92%) are closed, and neither target was reached.
* **§1's headline results** (F1 and its pre-registered tests) were each fixed before they
  ran and evaluated on held-out data. The SMIDS column is only partly held out; see the note
  under §1's table.
* **Other numbers are descriptive and were not pre-registered tests:**
  * the replication figures in §2 are the baselines' accuracies across our runs;
  * AniFA's robustness and data-efficiency numbers in §4 come from the v1 study;
  * §5 is post-hoc.
* Full detail: `07_results_95.md`, `09_results_92.md` and the log `08_experiments_92.md`.

## 1. Confirmed numbers

Protocol:

* group-aware 5 × 5 cross-validation;
* training folds purged of near-duplicates;
* accuracy as mean ± SD over folds;
* Holm over the pre-registered tests.

| | HuSHeM (216 images): fresh seeds, set A | SMIDS (2,947 images): held-out repeats 2-5 |
| --- | --- | --- |
| AniFA | 85.9 ± 5.2% | 87.9 ± 1.2% |
| Kılıç full (fine-tuned CBAM-ResNet50) | 85.6 ± 4.2% | 90.3 ± 1.4% |
| Ilhan & Serbes (VGG16 + GoogLeNet) | 90.8 ± 4.0% | 90.4 ± 1.0% |
| **F1**: equal-weight average of the three | **91.5 ± 4.3%**, 95% CI [86.7, 96.3] | **91.2 ± 1.3%**, 95% CI [89.7, 92.7] |
| F1 vs AniFA | +5.5 pts, Holm p = 0.017 | +3.3 pts, Holm p = 4 × 10⁻⁶ |
| F1 vs the two CNNs averaged | +3.4 pts, Holm p = 0.12 (n.s.) | +0.4 pts, Holm p = 0.27 (n.s.) |
| 92% target | not met (≈ 1 image per repeat short) | not met (≈ 24 images per repeat short) |

**Caveats on the SMIDS column.** SMIDS uses the original seeds. Only Ilhan & Serbes's
repeats 2-5 were unseen, and the members are unpurged; near-duplicates add about 0.3 pts.

**First looks overshot every time:**

* 92% push: by 0.5-0.8 pts (HuSHeM 92.2% → 91.5%; SMIDS 91.7% → 91.2%).
* 95% push: the winner's lead over AniFA fell from +4.0 to +0.5 pts on fresh seeds.

## 2. Replication and benchmark integrity

| | HuSHeM: published / here | SMIDS: published / here |
| --- | --- | --- |
| Kılıç (2025), full pipeline | 96.77 ± 0.8% / 85.6-87.7% | 96.08 ± 1.2% / 90.3-90.4% |
| Ilhan & Serbes (2022) | 92.13% / 89.6-90.8% | 90.87% / 90.4-90.5% |

**Replication.**

* **Kılıç (2025)** (PLOS ONE, doi:10.1371/journal.pone.0330914) evaluates "40 classification
  combinations … per dataset" (*Framework overview*). It reports the highest-scoring one per
  dataset (*Deep feature engineering results*; Tables 4 and 5 list the top 10 of the 40):
  * SMIDS: GAP + PCA + SVM-RBF, 96.08%;
  * HuSHeM: GAP + RF + SVM-RBF, 96.77%.
* **What the paper describes about its protocol:**
  * a 70/15/15 train/validation/test split (*Implementation details*);
  * 5-fold cross-validation (Abstract; Table 1).

  It does not say that the configuration was chosen on data separate from the data used to
  report accuracy, and it describes no nested selection.
* **Our protocol differs in four named ways:**
  * configuration selection nested inside each training fold;
  * group-aware 5 × 5 cross-validation;
  * SMIDS deduplicated, with near-duplicates purged from training folds;
  * the CNN fine-tuned inside each training fold, which the paper does not specify.

  Under it, the pipeline scores 85.6-90.4%.
* Ilhan & Serbes replicates on SMIDS and comes out 1.3-2.5 pts lower on HuSHeM.
* Both are our re-implementations, not the authors' code.

**Integrity of the SMIDS release.**

* It contains 49 pixel-identical pairs, 4 with conflicting labels. A naïve 5-fold split
  leaks 15.7 test images per fold.
* Same-cell near-duplicates that pixel-identity grouping misses: 3 pairs (HuSHeM), 89 pairs
  (SMIDS).

## 3. Fold-partition reproducibility finding

* **What happened.** The same code and seeds (`StratifiedGroupKFold`), run on Kaggle,
  produced a different partition: 867 of 1,080 HuSHeM and 11,749 of 14,735 SMIDS
  (image, repeat) rows landed in different folds, about 80%.
* **Both partitions are valid,** stratified and group-aware.
* **Cause unconfirmed.** A library-version difference is the likely explanation, but
  Kaggle's scikit-learn version was not recorded, and older versions could not be installed
  locally to test it.
* **Consequence.** Fold-paired tests across the two environments were silently invalid; one
  early comparison (p = 0.017) had to be withdrawn.
* **Fix,** which stands whatever the cause: fold assignments are committed as CSV files with
  SHA-256 hashes, and every run checks them before training.

## 4. AniFA: what it can and cannot claim now

**Can claim:**

* **Training-free:** no backpropagation, fewer than 10⁴ fitted parameters, trained on a CPU in
  minutes.
* **Invariant to rotation and reflection by construction** (continuous model). Measured:
  random rotation and mirroring changed 14 of 216 HuSHeM and 26 of 590 SMIDS predictions,
  against 48 and 84 for the same frozen features without canonicalisation.
* **Data-efficient:** with 25% of the training data it matches or exceeds those frozen
  features trained on all of it.
* **Beats both CPU baselines** in 5 of 5 repeats on both datasets.
* **Statistically level with the fine-tuned CNNs on HuSHeM** (Holm p ≥ 0.53).

**Cannot claim:**

* **Accuracy parity on SMIDS.** It is 2.4-2.5 pts behind both fine-tuned CNNs there (Holm
  p = 0.003).
* **That it adds to the CNNs.** The pre-registered test was not significant on either dataset.
* **Robustness or data efficiency relative to the CNNs.** Both were measured against frozen
  features only.
* **Better triage.** Coverage at 95% pooled accuracy is lower than Ilhan & Serbes's: HuSHeM
  71% vs 86%; SMIDS 77% vs 87%.
* **Faster inference.** It takes 1.6 s per image on a CPU, against 0.16 s (Kılıç) and 0.70 s
  (Ilhan & Serbes).
* **Novelty ("first").** Not yet checked in Scopus, IEEE Xplore or Google Scholar.

## 5. A post-hoc observation (untested)

* **What was seen.** On both purged HuSHeM fold sets, AniFA + Ilhan & Serbes alone matched
  the three-model fusion: 91.8% vs 91.5% (set A) and 91.4% vs 91.4% (AniFA's partition), at
  2.3 s instead of 2.5 s per image. Kılıç added nothing there.
* **Where it fails.** It does not hold on SMIDS (90.7% vs 91.2%).
* **Status.** It was noticed after the results were in, on the same 216 images. It would need
  a fresh-seed test before any claim.

## 6. Options for what leads the paper (not ranked)

| Lead | Evidence for | Caveats |
| --- | --- | --- |
| **A. Benchmark integrity and replication** | SMIDS duplicates and conflicting labels; near-duplicates; Kılıç's 96-97% falls to 85.6-90.4% under a leak-free protocol; Ilhan & Serbes replicates on SMIDS; scripts let reviewers check all of it | No new method. Two pipelines replicated, both re-implemented by us |
| **B. Reproducibility trap** | About 80% of rows moved under the same code and seeds; a concrete test had to be withdrawn; a simple, general fix | The cause is unconfirmed; the finding would be stronger with a controlled reproduction |
| **C. AniFA, a training-free invariant method** | Invariance by construction; measured robustness and data efficiency; CPU-only training; level with fine-tuned CNNs on HuSHeM | Behind the CNNs on SMIDS; robustness and data efficiency not measured against the CNNs; lower triage coverage; slower inference |
| **D. Fusion** | Significantly beats AniFA on both datasets (pre-registered, held out); provable two-against-one behaviour; 89% coverage at 95% accuracy (descriptive) | Not shown to beat the CNNs or Ilhan & Serbes alone; AniFA's contribution not significant; 2.5 s per image |

These can be combined, for example a protocol paper (A + B) with AniFA (C) as the method.

## 7. Decisions needed

1. **Framing:** which of A-D leads, and what is secondary.
2. **The held diff** (`proposals/held_for_adviser_review.diff`).
   * Rewrite it around the chosen framing. Statements in it that the 92% push has overtaken
     are listed in `proposals/README.md`.
   * Separately: apply the factual `proposals/results_92.diff`?
3. **Weights release and Zenodo DOI.** The release weights (`models/weights/`, 33 MB) and the
   per-fold main-study models (`results/runs/main/`, 168 MB) are not in git and currently
   exist only on the laptop.
   * For awareness: the per-fold 8-view outputs and embeddings of the GPU runs (≈ 620 MB) are
     also git-ignored. They are in the working tree and, byte-identical, in the two Kaggle
     output zips, which are being backed up with a git bundle of the repository.
4. **Novelty re-check** in Scopus, IEEE Xplore and Google Scholar before any "first" claim.
5. **Expert review of the error taxonomy.** It currently rests on a non-expert categorisation
   of 40 SMIDS errors.
6. **If B is used:** whether to attempt a controlled reproduction of the fold-partition
   difference.
