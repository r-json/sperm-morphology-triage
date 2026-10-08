# Experiments toward 92% (branch `exp/95-push`) - running log

**Goal.** ≥ 92% mean accuracy on HuSHeM and SMIDS under the 5×5 protocol, confirmed on a
new, never-used seed set. Fusion, new mathematics and changes to AniFA or the baselines are
all allowed. SMIDS may end with an honest "why not": it sits near its label-noise ceiling.

**Rules** (from the brief, plus the lessons in `07_results_95.md` §9):

* **Data hygiene.** Same folds and seeds; fit only on training folds; never touch test
  samples; report all 25 folds.
* **Pre-registration.** At most 5 candidates are pre-registered here, with ONE primary
  fusion rule named before any fused result is computed. The rest are Holm-corrected.
* **Confirmation.** The winner is confirmed on a new seed set; seeds 20251010-14 are spent.
* **Cost.** The inference cost of a fused system is the sum of its members.

---

## Step 1 - Housekeeping (2026-10-09, before any fusion)

### 1.1 What the GPU prediction files contain

Files: `gpu_baseline_predictions/results/method/v1/{hushem,smids}/*__predictions.csv`, from
Kaggle (T4).

| File | Rows | Repeats × folds | Content | Accuracy (25 folds) |
| --- | --- | --- | --- | --- |
| HuSHeM `kilic_full` | 1,080 (216 × 5) | 5 × 5 | label, pred, **per-class probabilities** (sum to 1; argmax = pred) | 87.7 ± 5.2% |
| HuSHeM `ilhan_serbes` | 1,080 | 5 × 5 | same | 89.6 ± 4.2% |
| SMIDS `kilic_full` | 14,735 (2,947 × 5) | 5 × 5 | same | 90.4 ± 1.0% |
| SMIDS `ilhan_serbes` | - | - | **not in the delivered folder** (1 of 5 repeats reported done) | - |

**Probabilities are present, so fusion is possible.**

### 1.2 Finding: the Kaggle runs used a different fold partition from AniFA

* **Mismatch.** For every image and repeat, the fold of the GPU prediction differs from the
  fold of the AniFA v1 prediction for 867 of 1,080 HuSHeM rows and 11,749 of 14,735 SMIDS
  rows: about 80%, as expected for an unrelated 5-way partition. AniFA's v1 folds match the
  folds regenerated locally exactly (0 mismatches), so it is the Kaggle side that differs.
* **Still a valid scheme.** The Kaggle partitions are stratified (fold sizes 43-44 /
  588-592) and group-aware (no identical-hash group is split). They look like the same
  `StratifiedGroupKFold` with the same seeds, but different splits.
* **Not the row order.** Re-sorting the local manifest by image id, path or hash does not
  reproduce them. On HuSHeM every image is its own group, so the splitter's inputs are the
  same on both machines. That points to a scikit-learn/NumPy version difference: local is
  1.9.1; Kaggle's is not recorded. It cannot be tested here, because only Python 3.14 is
  available and older scikit-learn has no wheels for it.

**Consequences.**

1. **Fold-paired statistics are invalid.** Fold k of the GPU run and fold k of AniFA hold
   different images, so the corrected t-test on (repeat, fold) pairs and any "beats AniFA,
   Holm p = 0.017" computed that way do not hold.
   * **Still valid:** per-image comparisons. Every image has one out-of-fold prediction per
     repeat from every model.
   * **Used from now on:**
     * exact McNemar per repeat (identical images);
     * per-repeat accuracy (5 paired values);
     * the corrected repeated-CV t-test on the 25 *AniFA* folds, scoring both models on the
       same test images. This is an approximation: the GPU training sets differ from
       AniFA's.
2. **Fixed fusion rules stay honest per image.** No member was trained on the image it
   predicts. But the members of one "fold" were not trained on the same training set, so a
   fused fold model never existed as such.
3. **Anything fitted on training folds** (gate thresholds, weights, stacking) needs GPU
   predictions on training images. These do not exist; see §2.4.
4. **Fix for every future GPU run.** The splits are written once to committed CSVs
   (image_id → fold for each seed). Kaggle *reads* them instead of regenerating them, and
   the run checks itself against them.

### 1.3 Near-duplicate leakage in the GPU runs

The GPU training folds were not purged of near-duplicates. On the frozen pair lists
(`results/method/x95/*/near_duplicate_pairs.csv`):

| | Twin-leaked test images per repeat | Accuracy on them | On the rest | Inflation of overall accuracy |
| --- | --- | --- | --- | --- |
| HuSHeM AniFA v1 | 3.6 | 66.7% | 86.3% | -0.33 pts |
| HuSHeM Kılıç full | 5.6 | 85.7% | 87.7% | -0.05 pts |
| HuSHeM Ilhan & Serbes | 5.6 | 75.0% | 90.0% | -0.39 pts |
| SMIDS AniFA v1 | 128.4 | 94.7% | 87.7% | +0.31 pts |
| SMIDS Kılıç full | 138.4 | 95.1% | 90.1% | +0.23 pts |

**The fine-tuned CNNs gain no more from twins than AniFA.** On SMIDS both are inflated by
about +0.3 pts, and HuSHeM shows no inflation. Kılıç's SMIDS lead over AniFA is therefore not
a leakage artefact. The confirmation runs will purge all members.

---

## Step 2 - CPU fusion on the saved predictions: pre-registration (2026-10-09, before computing any fused result)

### Members

| | HuSHeM | SMIDS |
| --- | --- | --- |
| AniFA v1 | `results/method/v1/*/anifa__predictions.csv` | same |
| Kılıç full | Kaggle | Kaggle |
| Ilhan & Serbes | Kaggle | *pending (1/5 repeats)*. Every SMIDS fusion result is **provisional** until it is complete, then recomputed with the same rules |

AniFA v1 (training folds not purged) is used rather than AniFA purged, so that every member
has the same hygiene. §1.3 bounds the difference at about 0.3 pts.

### Diversity statistics (descriptive; no selection)

For every pair and triple, per repeat, on identical images:

* disagreement rate;
* double-fault rate;
* Yule's Q of the correctness indicators;
* oracle accuracy (correct if any member is correct).

### Candidates (at most 5; all have nothing fitted on test data)

| ID | Rule | Definition |
| --- | --- | --- |
| **F1 - PRIMARY** | **Linear pool** | p(c\|x) = (1/M) Σ_j p_j(c\|x) over all available members, equal weights; ŷ = argmax. |
| F2 | Log-linear pool (geometric mean) | p ∝ Π_j p_j^(1/M), probabilities clipped at 10⁻⁶. Dempster-Shafer combination of Bayesian (singleton-only) mass functions is the normalised product Π_j p_j, which has the same argmax, so it is **not** a separate candidate. |
| F3 | Majority vote | Most frequent predicted class; ties broken by F1. With M = 2 (SMIDS) every disagreement is a tie, so F3 = F1 there. |
| F4 | Margin-gated | If AniFA's margin m(x) = p₍₁₎ - p₍₂₎ ≥ t, use AniFA's class; else use the linear pool of the GPU members. t is set **inside each training fold**: the smallest t at which AniFA's inner out-of-fold accuracy on training images with margin ≥ t is at least 95% (target fixed now). |
| F5 | View-gated | If all 8 canonical views of x get AniFA's predicted class from the fold's deep logistic regression applied to each view separately, use AniFA's class; else use the linear pool of the GPU members. Nothing is fitted beyond AniFA itself. |

**Why F1 is primary.** The members' probabilities are on very different scales:

* Kılıç full outputs Platt-scaled SVM scores that are often below 10⁻⁴ for the non-chosen
  classes.
* Ilhan & Serbes averages two softmaxes.
* AniFA uses a logistic stack.

A product (F2) lets one over-confident member veto the others. The arithmetic mean bounds
each member's influence by 1/M. It also needs no fitting, which matters when the next-best
alternative (stacking) cannot be honestly fitted (§2.4).

### Evaluation (fixed now)

* **Scores:**
  * accuracy over the 25 AniFA folds (mean ± SD);
  * per-repeat accuracy;
  * exact McNemar per repeat;
  * corrected repeated-CV t-test on the 25 AniFA folds (both systems scored on the same
    test images; an approximation, see §1.2).
* **Comparison families,** each Holm-adjusted over the 5 candidates × 2 datasets:
  * (a) vs AniFA v1;
  * (b) vs the best single GPU baseline (HuSHeM: Ilhan & Serbes; SMIDS: Kılıç full).
* **Ablations, reported but outside the families:** every pair of members under F1; each
  member alone.
* **Coverage:**
  * the accuracy-coverage curve of F1 (confidence = max fused probability);
  * certified SGR coverage, only where calibration data exist (§2.4).
* **Decision.** If **F1 reaches ≥ 92% on a dataset on the original folds**, the GPU run for
  that dataset becomes primarily a fresh-seed confirmation of F1 with all members
  retrained on pinned, purged folds.

### 2.4 What stacking or fitted gates would need (cost, not run)

**What is missing.** A learned combiner (stacking, fitted weights, fitted gate on CNN
behaviour) needs every member's out-of-fold probabilities on the **training** images of
each outer fold. The Kaggle runs saved test predictions only.

**What producing them would take.** For each outer fold, either:

* (a) an inner K-fold re-fine-tuning of each CNN: about K× the GPU cost, so 5× for K = 5;
  or
* (b) one extra cross-fitting pass: each training image predicted by the fold model of the
  repeat in which it was a test image. This is cheap, but it leaks across folds and is
  rejected.

**Cost estimate for (a)** (estimates, not measured):

* HuSHeM, about 6-10 min per repeat for each baseline, so ≈ 2.5-4 h of T4 time for
  K = 5 × 5 repeats × 2 baselines;
* SMIDS, about 25-50 h.

**Proposed instead.** Save per-view probabilities and embeddings for training *and* test
images of every fold model (brief, Step 3, item 2). This gives in-sample, not out-of-fold,
training predictions: usable for gates calibrated on AniFA alone, not for honest stacking.
Stacking is therefore not run.
