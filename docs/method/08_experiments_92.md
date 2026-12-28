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

---

## Step 2 - Results (2026-10-09; `scripts/fusion_92.py`, `results/method/x92/`)

All numbers are on AniFA's 25 folds, with every system scored on the same test images.
Members: AniFA v1, Kılıç full, Ilhan & Serbes (HuSHeM only; SMIDS pending). The AniFA gates
(F4, F5) were computed from 25 per-fold refits, each asserted identical to the saved v1
predictions.

### Diversity (mean over 5 repeats)

| Members | Disagreement | Double fault | Yule's Q | Oracle (any correct) |
| --- | --- | --- | --- | --- |
| HuSHeM AniFA + Kılıç full | 16.4% | 5.6% | 0.78 | 94.4% |
| HuSHeM AniFA + Ilhan & Serbes | 16.2% | 4.6% | 0.73 | 95.4% |
| HuSHeM Kılıç full + Ilhan & Serbes | 14.4% | 4.7% | 0.81 | 95.3% |
| HuSHeM all three | - | 3.5% (all wrong) | - | **96.5%** |
| SMIDS AniFA + Kılıç full | 10.3% | 6.0% | **0.91** | 94.0% |

### Accuracy

| System | HuSHeM | errors per repeat | SMIDS (provisional: 2 members) | errors per repeat |
| --- | --- | --- | --- | --- |
| AniFA v1 | 86.0 ± 4.8 | 30.2 | 88.0 ± 1.5 | 354.4 |
| Kılıç full | 87.7 ± 4.9 | 26.6 | 90.4 ± 1.3 | 283.6 |
| Ilhan & Serbes | 89.6 ± 3.8 | 22.4 | - | - |
| **F1 linear pool (PRIMARY)** | **92.2 ± 3.4** | **16.8** | **90.7 ± 1.1** | **274.2** |
| F2 log-linear pool | 91.6 ± 3.7 | 18.2 | 90.8 ± 1.2 | 271.6 |
| F3 majority vote | 92.5 ± 2.8 | 16.2 | 90.7 ± 1.1 (= F1, M = 2) | 274.2 |
| F4 margin-gated | 90.3 ± 3.6 | 21.0 | 90.5 ± 1.2 | 280.0 |
| F5 view-gated | 89.6 ± 4.9 | 22.6 | 89.8 ± 1.2 | 300.6 |
| *ablation:* F1 on AniFA + Ilhan & Serbes | 91.0 ± 3.0 | 19.4 | | |
| *ablation:* F1 on AniFA + Kılıç full | 90.2 ± 4.1 | 21.2 | (= F1) | |
| *ablation:* F1 on the two CNNs only | 89.4 ± 4.6 | 23.0 | | |

### Paired tests

* **Exact McNemar per repeat:** b = only the system right, c = only the reference right.
* **Corrected t-test** on the 25 AniFA folds.
* **Holm** over 5 candidates × 2 datasets per family, as pre-registered.

| Family | Dataset | System | Δ pts | t | p | Holm p | McNemar b/c per repeat |
| --- | --- | --- | --- | --- | --- | --- | --- |
| vs AniFA v1 | HuSHeM | **F1** | **+6.2** | 2.46 | **0.022** | 0.086 | 13/2, 20/4, 19/2, 17/5, 14/3 (each p ≤ 0.017) |
| vs AniFA v1 | HuSHeM | F3 | +6.5 | 2.87 | 0.009 | 0.043 | 13/2, 20/3, 19/0, 16/4, 13/2 |
| vs AniFA v1 | HuSHeM | F2 / F4 / F5 | +5.5 / +4.2 / +3.5 | | 0.05 / 0.13 / 0.28 | ≥ 0.15 | |
| vs AniFA v1 | SMIDS | **F1** | **+2.7** | 4.50 | 0.0001 | **0.0013** | 153/82, 161/78, 179/85, 163/72, 150/88 |
| vs AniFA v1 | SMIDS | F2 / F4 / F5 | +2.8 / +2.5 / +1.8 | | ≤ 0.003 | ≤ 0.019 | |
| vs best GPU baseline | HuSHeM (Ilhan & Serbes) | F1 | +2.6 | 1.01 | 0.32 | 1.00 | 10/5, 11/10, 15/5, 10/6, 12/4 |
| vs best GPU baseline | SMIDS (Kılıç full) | F1 | +0.3 | 1.08 | 0.29 | 1.00 | 21/18, 25/19, 25/14, 32/18, 33/20 |
| GPU baseline vs AniFA | HuSHeM | Kılıç full / Ilhan & Serbes | +1.7 / +3.6 | | 0.60 / 0.27 | 0.60 / 0.53 | |
| GPU baseline vs AniFA | SMIDS | Kılıç full | +2.4 | 3.75 | 0.0010 | 0.0030 | 171/103, 180/103, 193/110, 181/104, 170/121 |

**On the primary rule's p-value.** The brief tests the primary rule without correction:
p = 0.022 on HuSHeM. My pre-registration (above) put F1 inside the Holm family, which gives
0.086. Both are reported; the stricter one is the pre-registered analysis. The per-repeat
exact McNemar tests favour F1 over AniFA in every repeat (p ≤ 0.017 each).

### Reading

1. **HuSHeM: the primary rule reaches the target on the original folds: 92.2 ± 3.4%**
   (16.8 errors per repeat, against 30.2 for AniFA and 22.4 for the best single baseline).
   * Under the pre-registered decision rule, the HuSHeM GPU run becomes a **fresh-seed
     confirmation of F1**.
   * F1 is not significantly better than Ilhan & Serbes alone (+2.6, p = 0.32), so the
     confirmation must show it holds; it is not yet a proven gain over the best CNN.
2. **AniFA adds to the CNNs.** The two CNNs averaged give 89.4%; adding AniFA gives 92.2%.
   AniFA's errors are the least correlated with Ilhan & Serbes's (Q = 0.73).
3. **SMIDS: 92% is not reached.** F1 gives 90.7 ± 1.1%: +2.7 over AniFA, but only +0.3 over
   Kılıç full alone.
   * AniFA and Kılıç make strongly correlated errors (Q = 0.91). Their oracle is 94.0%, and
     6.0% of images are wrong for both.
   * This matches the x95 label-noise ceiling estimate (about 92-94%).
   * Ilhan & Serbes may add a few tenths: on HuSHeM its errors were the most complementary.
   * Reaching 92% would need about 1.3 more points from a member whose errors differ from
     both.
4. **Gating does not help.**
   * F4 and F5 trust AniFA on 63% / 37% (HuSHeM) and 76% / 58% (SMIDS) of images.
   * Where AniFA is confident, the CNNs are usually right too, while AniFA's confident errors
     slip through.
   * Equal-weight pooling beats every gate.
5. **Triage coverage** (descriptive pooled curves,
   `results/method/x92/figures/accuracy_coverage_92.png`): fusion raises the coverage at
   which accuracy reaches 95%.

   | Dataset | AniFA | Best single CNN | F1 |
   | --- | --- | --- | --- |
   | HuSHeM | 70% | 86% (Ilhan & Serbes) | **93%** |
   | SMIDS | 77% | 79% (Kılıç full) | **86%** |

   A certified (SGR) version needs calibration-split predictions for the GPU members (see
   §2.4).
6. **Inference time** (this CPU, 4 threads; the networks were timed with random weights,
   which does not change cost):

   | Model | Per image |
   | --- | --- |
   | AniFA | 1,611 ms |
   | Kılıç full (CBAM-ResNet50, 1 view) | 159 ms |
   | Ilhan & Serbes (VGG16 636 ms + GoogLeNet 67 ms) | 703 ms |
   | **F1 HuSHeM** (sum of the three) | **≈ 2.5 s** |
   | **F1 SMIDS** (AniFA + Kılıç) | **≈ 1.8 s** |

   With 8-view test-time averaging the CNNs would cost 1.2 s (Kılıç) and 3.3 s (Ilhan &
   Serbes).

---

## Step 3 - Proposed GPU plan (awaiting approval; no GPU code written yet)

### Infrastructure every GPU run needs

* **I1 - Pinned folds.** Commit `results/method/folds/{dataset}__seeds{first}-{last}.csv`
  (image_id → fold for each repeat) for:
  * (a) the original seeds 20251005-09, AniFA's partition;
  * (b) **confirmation set A: seeds 20251020-24**, never used, reserved for confirming F1
    only;
  * (c) **confirmation set B: seeds 20251030-34**, reserved for any later winner.

  Kaggle *reads* the CSVs, checks the manifest fingerprints, aborts on any mismatch, and
  purges training folds with the frozen near-duplicate lists.
* **I2 - Instrumentation.** Every GPU fold model saves, for its training *and* test images:
  * the softmax of all 8 dihedral views;
  * the penultimate embeddings (CBAM GAP; VGG16 and GoogLeNet pooled features).

  Every later fusion, test-time averaging or SVM-stage experiment then runs on CPU.
* **I3 - One resumable session.** Per-fold checkpoints in `/kaggle/working`, a wall-clock
  guard, and stages in the priority order below. "Save & Run All" restarts where it stopped.

### Session 1 (≤ 11 h on a T4; estimates to be checked against your repeat timings)

| Order | Run | Why | GPU time (est.) |
| --- | --- | --- | --- |
| 1 | HuSHeM, confirmation set A: Kılıç full and Ilhan & Serbes (stage 1 on SMIDS, trained once), instrumented; AniFA on CPU on the same folds | Required by the decision rule: confirm F1 at ≥ 92% | ≈ 2-2.5 h |
| 2 | SMIDS Ilhan & Serbes repeats 2-5, instrumented, on the partition of the existing repeat 1, with that partition dumped to CSV | Completes the 3-member SMIDS fusion (turns "provisional" final) | ≈ 6-8 h |
| 3 | If time remains: HuSHeM original seeds, Kılıç full and Ilhan & Serbes re-run on AniFA's pinned partition, instrumented | Exact fold pairing on the original folds; enables screening G1/G2 | ≈ 2 h (else session 2) |

### GPU candidates (at most 3), ranked by expected gain ÷ GPU hours

| Rank | ID | Candidate | Extra GPU hours | Expected gain |
| --- | --- | --- | --- | --- |
| 1 | **G1** | **Shape inside Kılıç's SVM stage**: CBAM DFE embeddings ‖ AniFA's 39 shape descriptors → nested PCA-SVM. The x95 ablations show shape descriptors carry the most | **0** (CPU, from I2 embeddings) | +0.5 to +1.5 pts on the Kılıç member (HuSHeM); +0.3 to +1 on F1 |
| 2 | **G2** | **Dihedral test-time averaging** for both CNNs (mean of the 8-view softmax) | **0** (CPU, from I2 view softmaxes) | +0.3 to +1 per CNN; smaller after fusion |
| 3 | **G3** | **A fourth, more diverse member:** DINOv2 ViT-B/14 fine-tuned on AniFA's canonical views (`finetune_canon.py`, already CPU-smoke-tested), HuSHeM | ≈ 1-1.5 h | Member at about 88-92% with different errors; F1 +0 to +1.5 |

**Not chosen.**

* **Noise-robust fine-tuning on SMIDS** (GCE or co-teaching): about 8-10 GPU hours for 5
  repeats. Expected ≤ +0.5, because test labels stay noisy and x95 H7 (confident-learning
  pruning) was negative.
* **SMIDS → HuSHeM transfer to a stronger backbone:** overlaps G3, about 2 h. Deferred.

**Screening and confirmation.**

* G1 and G2 are screened on the instrumented original-fold runs (item 3), using inner
  scores where training predictions allow.
* Any winner among them is confirmed on set B, never on set A. Set A is spent on F1 alone.

### SMIDS confirmation

SMIDS did not reach 92% on the original folds, so the decision rule asks for no SMIDS
fresh-seed confirmation. I propose none until a SMIDS system is close to 92%.

**If one is needed later,** fewer repeats cost little certainty under the corrected t-test,
whose variance factor is 1/(k·r) + n_test/n_train:

| Repeats | Variance factor | Standard error vs 5 repeats |
| --- | --- | --- |
| 5 | 0.29 | - |
| 2 | 0.35 | +10% |
| 1 | 0.45 | +25% |

The real cost of fewer repeats is fewer McNemar replications (2 instead of 5) and less
protection against an unlucky partition. **Two repeats** of both baselines on set A is the
proposed minimum: ≈ 6-8 h of T4 time.

---

## Decisions after review (2026-10-09)

* **Plan approved, split into two sessions.**
  * **Session A (HuSHeM, ≈ 3-4 h, runs first):**
    * item 1: confirmation on set A;
    * item 3: the GPU baselines re-run on AniFA's original partition.
  * **Session B (SMIDS, ≈ 9 h):** Ilhan & Serbes repeats 2-5.
  * **The DINOv2 fourth member (G3) is deferred:** it would change the pre-registered system.
* **SMIDS partition for Session B.** Ilhan & Serbes repeats 2-5 run on the **Kaggle partition
  reconstructed from the delivered Kılıç full SMIDS predictions** (`kaggle-v1`), so all GPU
  SMIDS runs share one partition with repeat 1.
  * Re-running on AniFA's partition instead would cost all 5 Ilhan & Serbes repeats
    (≈ 10-11 h) plus all 5 Kılıç repeats (≈ 5-6 h): about two sessions more.
* **Pinned folds** (`src/spermtriage/method/folds.py`, `results/method/folds/`).
  * Committed CSVs exist for: the original seeds, the spent x95 set, set A, set B, and
    `kaggle-v1` (both datasets).
  * Checks: AniFA's v1 predictions match the `seeds20251005-20251009` pin, and the Kaggle
    predictions match `kaggle-v1` (all 25 folds, both datasets). Both Kaggle HuSHeM runs used
    the same partition, so the Kaggle environment was self-consistent.
  * `outer_splits` now reads a pin when one exists.
  * Every run re-derives the assignment from the CSV and checks its SHA-256 against
    `HASHES.json` before training.

---

## CONFIRMATORY ANALYSIS - HuSHeM, confirmation set A (fixed 2026-10-09, committed before Session A; not to be changed)

**Folds.**

* `results/method/folds/hushem__seeds20251020-20251024.csv`, SHA-256
  `6f9c0ed378073e8a1b3204da6b2525fbec9fc2036f5fb2574fbf11f0426c2775`: 5 repeats × 5 folds,
  never used before.
* Every training fold is purged of near-duplicates of its test images
  (`results/method/x95/hushem/near_duplicate_pairs.csv`).
* Test folds are untouched.

**Members.** Each is retrained on these folds with its configuration unchanged; nothing is
tuned on them.

* **AniFA:** the v1 configuration, with all selection nested inside each training fold. CPU;
  `experiment.run`, tag `x92-confirmA`.
* **Kılıç full:** `gpu_baselines.kilic_full`, same settings as the Kaggle v1 run.
* **Ilhan & Serbes:** `gpu_baselines.ilhan_serbes`, with stage 1 on all of SMIDS (a different
  dataset), same settings as the Kaggle v1 run.

**Systems.** Every member's test probabilities come from the plain test image. The
saved 8-view outputs are **not** used here.

* **F1** = equal-weight mean of the three members' class probabilities.
* **C2** = equal-weight mean of Kılıç full and Ilhan & Serbes.
* Prediction = argmax.

**Tests.**

| | Comparison | Method |
| --- | --- | --- |
| **Primary H_A** | F1 vs C2 (does AniFA add anything?) | Corrected repeated k-fold t-test (Bouckaert & Frank, 2004) on the 25 paired fold accuracy differences (identical folds), n_train/n_test = 4, two-sided |
| **Secondary H_B** | F1 vs AniFA | same test |

* **Multiplicity:** Holm over {H_A, H_B} only, α = 0.05.
* **Supporting** (no inferential role): exact McNemar per repeat, mean ± SD over 25 folds,
  errors per repeat.
* **92% check:** F1's mean accuracy over the 25 set-A folds is ≥ 92.0%. Reported with a 95%
  interval: mean ± t₂₄,₀.₉₇₅ · √((1/25 + 1/4) · s²), where s² is the variance of the 25 fold
  accuracies.

**Failure handling.**

* If the fold-hash check fails, nothing trains.
* A missing fold or member is reported as missing. No configuration changes and no re-runs
  after results are seen.

**Exploratory, not confirmatory.**

* Everything on the original folds.
* The Session A item-3 re-runs on AniFA's partition.
* Any use of the saved 8-view outputs or embeddings.
* For F1 vs AniFA on the original folds, the number of record is the pre-registered
  **Holm p = 0.086** (not the uncorrected 0.022).

## Session A code (2026-10-09, before any Session A run)

* **`src/spermtriage/method/gpu92.py`.**
  * `run_kilic` / `run_ilhan` are the v1 configurations (`gpu_baselines.py`, unchanged since
    `c9300d7`), on pinned, hash-checked folds with an optional purge.
  * Instrumentation: 8-view softmax for training and test images; embeddings (Kılıç: CBAM
    GAP for all 8 views; Ilhan & Serbes: plain view for each network); Kılıç PCA-SVM
    probabilities for the 8 views of each test image.
  * Resumable per fold, with a wall-clock deadline.
  * `session-a` / `session-b` entry points.
* **`notebooks/kaggle_92_session_a.ipynb` + `notebooks/gpu_92_runbook.md`.**
  * The notebook pins scikit-learn 1.9.1 and asserts it.
  * It verifies the manifest fingerprints and the fold hashes before training; the same check
    script passed locally.
* **CPU smoke test** (`test_gpu92_session_cpu_smoke`): both pipelines end to end on the tiny
  dataset. It checks:
  * the instrumentation shapes;
  * that test images are never marked as training;
  * that the near-duplicate twin of a test image is excluded from training;
  * resume (no retraining);
  * the deadline stop;
  * that a tampered fold table stops everything before training.
* **AniFA on set A** has been computed on CPU (`results/method/x92-confirmA/hushem/anifa__*`;
  fold hash matches the pin). Its accuracy was not inspected; no decision depends on it.
* **`scripts/confirm_92.py`** implements the confirmatory analysis exactly as fixed above,
  and is tested on synthetic members.

## Configuration audit before Session A (2026-10-09; requested before any GPU run)

Every difference between `gpu92.run_kilic` / `run_ilhan` and the code path of the first
Kaggle run. That path is `gpu_baselines.kilic_full` / `ilhan_serbes` plus the first
notebook's runtime patches:

* a device-safe feature-size probe;
* a stage-1 cache keyed `{source}__{net}.pt`;
* a per-repeat `outer_splits`.

None of those patches changes training.

| Aspect | First Kaggle run | `gpu92` (as reviewed) | Action |
| --- | --- | --- | --- |
| Folds | regenerated by Kaggle's scikit-learn | pinned CSVs, hash-checked | allowed |
| Training-fold purge | none | frozen near-duplicate pairs | allowed (Session B: none, matching repeat 1) |
| Images | 224 px, `load_images` | same | - |
| TrainConfig (batch 32, ≤ 30 epochs, lr 1e-4, patience 6, warm-up 3; augmentation, early stopping on a 15% stratified validation split via `fit_finetune`) | - | same object values, same `_finetune` | - |
| Kılıç seeding | `seed_everything(1000r+k)` → build → fine-tune (`seed=1000r+k`, split `r*10+k`) | same | - |
| Kılıç features for the SVM stage | `net.features`, batches of 64 | **was:** plain view taken from the 8-view pass (batches of 32; numerically equivalent) | **fixed:** v1 code verbatim; the 8-view pass runs after, asserted equal |
| Kılıç PCA-SVM stage | `fit_predict([kilic_lite("cbam_gap")], …, inner_k=5, seed=r*10+k)` on the test fold | **was:** one call predicting all 8 views, view 0 reported (same fit; numerically equivalent) | **fixed:** the plain call reports; a separate 8-view call is asserted equal at view 0 (the assertion was missing) |
| Ilhan stage-1 seeding | `seed_everything(7)` → **build** → classifier → fine-tune | **was: build → seed_everything(7)** → classifier → fine-tune. A **real difference**: head initialisation and training randomness would have differed | **fixed:** v1 order |
| Ilhan stage-1 reuse | cached once per source dataset (whole-classifier state dict) | **was:** cached per tag (stage 1 would have trained twice) | **fixed:** one shared cache, same file format; only backbone weights are loaded |
| Ilhan stage 2 | `seed_everything(1000r+k)` → classifier around a copy of stage 1 → fine-tune; test softmax via `predict_logits` | **was:** test softmax from the 8-view pass (numerically equivalent) | **fixed:** `predict_logits` verbatim; the 8-view pass is asserted equal at view 0 |
| Instrumentation | none | after the reported predictions; no effect on them | allowed |

**After the fixes, nothing differs beyond the pinned folds, the purge and the instrumentation.**
The CPU smoke test runs the fixed code end to end. It checks:

* the view-0 assertions (Kılıç features and SVM output; Ilhan & Serbes softmax);
* the shared stage-1 cache: a second tag performs no stage-1 fit;
* Session B's refusal to train a stage 1;
* resume, the deadline stop, the purge, and tamper detection.

**Notebook changes.**

* The first notebook's data cell is ported:
  * browser User-Agent and wget fallback;
  * apt-get libarchive13 and unrar, then unrar / 7z / bsdtar;
  * verification against the committed manifests, never rebuilt.

  It passed locally on the real data.
* The bundle is found by glob, and the run stops unless exactly one exists.
* `EXPECTED_COMMIT` is required.
* `SPERMTRIAGE_ROOT` and `SPERMTRIAGE_DATA` are set, and `src/` is on `sys.path`, as in the
  first notebook. `project_root()` also resolves without the variable for an editable
  install.
* The time budget is counted from machine start.
* Resume copies the finished folds and the stage-1 networks.

**Instrumented training outputs** are in-sample. They will not be used to fit fusion weights,
temperatures or a stacker. Training an SVM head on training embeddings, as Kılıç's DFE stage
does, is allowed.

**AniFA's set-A accuracy** stays unopened until `confirm_92.py` runs on the complete Session A
outputs. Note: `experiment.run` appended its usual line, including the accuracy, to
`EXPERIMENTS.md` when it ran. That line has not been read, and the file will not be opened
before the confirmation.

**Correction to the previous entry.** The "Session A code" entry (commit `11ab63c`) listed
`notebooks/gpu_92_runbook.md`, but the file was never written: the shell step that created it
was skipped. It exists from this commit on.

---

## CONFIRMATORY RESULT - HuSHeM, set A (Session A on Kaggle T4; analysis run 2026-10-09)

**Session A completeness** (checked before any analysis): complete, nothing missing.

* Kılıç full and Ilhan & Serbes, on both `x92-confirmA` and `x92-origA`:
  * 1,080 predictions; 25 folds; every image once per repeat;
  * probabilities sum to 1; pred = argmax;
  * fold hash = pin, both in the predictions and in the meta;
  * `folds_done` = 25; purge on; scikit-learn 1.9.1; commit `962e7d4`; Tesla T4;
    torch 2.11.0+cu128.
* No assertion failed: each fold's prediction file is written only after its view-0
  assertions pass, and all 25 per member exist.
* All 100 instrumentation files are valid; no test image is marked as training.
* The AniFA set-A file in the archive is byte-identical to the local one.

**Output of `scripts/confirm_92.py`, unchanged analysis** (`results/method/x92-confirmA/hushem/confirmatory_result.json`):

| System (set A, 25 folds) | Accuracy | Errors per repeat |
| --- | --- | --- |
| AniFA | 85.9 ± 5.2 | 30.4 |
| Kılıç full | 85.6 ± 4.2 | 31.0 |
| Ilhan & Serbes | 90.8 ± 4.0 | 19.8 |
| C2 (two CNNs) | 88.1 ± 3.9 | 25.8 |
| **F1 (all three)** | **91.5 ± 4.3** | **18.4** |

| Test | Δ pts | t | p | Holm p | McNemar b/c per repeat (b = only F1 right) |
| --- | --- | --- | --- | --- | --- |
| **H_A (primary): F1 vs C2** | +3.4 | 1.60 | 0.123 | **0.123** | 11/1, 8/0, 6/4, 14/2, 7/2 (exact p 0.006, 0.008, 0.75, 0.004, 0.18) |
| **H_B: F1 vs AniFA** | +5.5 | 2.87 | 0.0084 | **0.017** | 12/4, 18/3, 17/1, 10/4, 17/2 |

**92% check: not met.** F1 = 91.47%, 95% interval [86.7, 96.3].

**Verdict, as pre-registered.**

* **H_A (does AniFA add to the two CNNs?): not significant** (Holm p = 0.12), although F1
  fixes more images than it breaks in all 5 repeats (46 vs 9 discordant images in total).
* **H_B: F1 is significantly more accurate than AniFA** (Holm p = 0.017).
* **F1 does not reach 92%** on fresh seeds.

**Descriptive, not a pre-registered test.** F1 is 0.6 pts above Ilhan & Serbes alone on set
A (91.5 vs 90.8).

### Exploratory: HuSHeM on AniFA's own partition (`x92-origA`, purged; fold-paired)

All three members are on the pinned `seeds20251005-20251009` folds; AniFA is the x95 purged
run.

| System | Accuracy | Errors per repeat |
| --- | --- | --- |
| AniFA | 85.9 ± 4.6 | 30.4 |
| Kılıç full | 86.9 ± 6.3 | 28.4 |
| Ilhan & Serbes | 90.5 ± 4.8 | 20.6 |
| C2 | 89.9 ± 5.1 | 21.8 |
| F1 | 91.4 ± 4.3 | 18.6 |

| Comparison | Δ pts | p | McNemar b/c |
| --- | --- | --- | --- |
| F1 vs C2 | +1.5 | 0.33 | 4/1, 5/2, 6/4, 9/3, 7/5 |
| F1 vs AniFA | +5.5 | 0.047 | 18/1, 21/5, 12/1, 13/2, 12/8 |
| F1 vs Ilhan & Serbes | +0.9 | 0.70 | |

**Reading.**

* **F1 sits at about 91.5% on two independent fold sets.** The earlier 92.2% (Kaggle
  partition, members unpurged) was on the high side.
* **The CNN pair is where most of F1's accuracy comes from.** AniFA's added value over it
  is +1.5 to +3.4 pts, not significant on either fold set.

### SMIDS provisional (repeat 0)

**Not run.** `ilhan_serbes__r0.csv` could not be downloaded, and the pasted copy was
truncated by the message limit (fold 0 and part of fold 1 only). It was not reconstructed. The
Session B notebook copies the file from the attached first-run output into its archive.

## Session B notebook (2026-10-09)

* **`notebooks/kaggle_92_session_b.ipynb`:** the Session A safeguards, plus three additions.
  * It finds the first run's `spermtriage-results/stage1/` and stops unless it exists once,
    with both `hushem__vgg16.pt` and `hushem__googlenet.pt`. Stage 1 is loaded (backbone
    weights only) and never retrained.
  * It checks that repeat 1's `ilhan_serbes__r0.csv` sits on the pinned `kaggle-v1`
    partition.
  * It copies that file into its download archive, under the path the provisional and final
    SMIDS fusion read from.
* **Runs:** Ilhan & Serbes repeats 2-5 on `kaggle-v1`, unpurged. ≈ 9-10 h including the
  8-view instrumentation; resumable.

### SMIDS provisional three-member fusion, repeat 1 only (2026-10-09) - PROVISIONAL

**Source.** `ilhan_serbes__r0.csv` was fetched from the first Kaggle run's output with the
Kaggle CLI (`kaggle kernels output rosxlarjay/anifa-project --file-pattern ilhan_serbes__r0`).

* 2,947 rows, on the `kaggle-v1` partition (asserted);
* its first row matches the copy pasted earlier;
* run time 7,396 s.

**Results.** Members on the Kaggle partition, unpurged; AniFA v1 on its own partition. All
predictions are out-of-fold per image.

| System (SMIDS, repeat 1) | Accuracy | Errors | vs AniFA b/c |
| --- | --- | --- | --- |
| AniFA v1 | 88.5% | 340 | - |
| Kılıç full | 90.8% | 272 | 171/103 |
| Ilhan & Serbes | 90.8% | 272 | 156/88 |
| C2 (two CNNs) | 90.9% | 267 | 166/93 |
| F1 (AniFA + Kılıç) | 90.9% | 269 | 153/82 |
| **F1 (three members)** | **91.7%** | **246** | 150/56 |

**Paired comparisons** (one repeat, exact McNemar; provisional, outside any pre-registered
family):

| Comparison | b/c | p |
| --- | --- | --- |
| F1 vs C2 | 37/16 | 0.0055 |
| F1 vs Ilhan & Serbes | 70/44 | 0.019 |

**Reading (provisional).**

* On this repeat AniFA does add to the two CNNs on SMIDS.
* F1 stays below 92%.
* The 5-repeat SMIDS fusion follows Session B.

**Session B status.** The Session B notebook started on Kaggle (2026-10-09 14:00) has no
saved output (the API returns "not found"), so there are no finished folds to resume. It will
start from repeat 2 when the GPU quota resets.

---

## G-screen: CPU candidates on Session A's instrumented runs (pre-registered 2026-10-11, before computing)

**Data.**

* HuSHeM, `x92-origA`: AniFA's pinned partition, training folds purged; fold-paired.
* Members: AniFA (x95 purged), Kılıç full and Ilhan & Serbes (`x92-origA`), using their
  saved instrumentation.
* **Exploratory:** this partition has already been analysed (F1 = 91.4%). Any promoted
  candidate is confirmed on **set B** (`seeds20251030-20251034`, never used), which needs a
  GPU session.

**Rules for the instrumented outputs.**

* Training-image outputs are in-sample. They are used only to train an SVM head on training
  embeddings, as Kılıç's own DFE stage does; never to fit fusion weights, temperatures or a
  stacker.
* Test-image outputs are used only through fixed rules (averaging).

**Candidates** (all keep F1's equal-weight linear pool of three members; only the members
change):

| ID | Change | Definition |
| --- | --- | --- |
| **G12 - PRIMARY** | G1 + G2 together | Kılıç member = **Kılıç + shape** with dihedral averaging; Ilhan & Serbes member with dihedral averaging |
| G1 | Shape inside Kılıç's SVM stage | Kılıç's PCA-SVM stage refitted on [CBAM GAP of the plain view ‖ AniFA's 39 shape descriptors]. GAP → standardise → PCA (n ∈ {32, 64, 128}, as Kılıç-lite); shape → standardise; RBF-SVM (C ∈ {1, 10}, γ = scale) with Platt probabilities. Selection by inner 5-fold log-loss on each purged training fold (seed r·10+k, as Kılıç). Plain-view prediction |
| G2 | Dihedral test-time averaging | Kılıç member = mean of its PCA-SVM probabilities over the 8 views (saved in-run); Ilhan & Serbes member = mean over the 8 views of each network's softmax, then mean of the two networks |

For G12, the fitted G1 model is applied to each view's GAP. The shape descriptors are
rotation-invariant, so they are shared by all views. The 8 outputs are averaged.

**Tests.**

* Each candidate's F1 vs the baseline F1 (plain members; 91.4%): corrected repeated-CV
  t-test on the 25 identical folds, plus exact McNemar per repeat.
* The primary is tested without correction; G1 and G2 are Holm-corrected together.

**Promotion rule (fixed now).** A candidate is proposed for set-B confirmation only if its F1
is **≥ 1.0 pt above the baseline F1 and higher in at least 4 of 5 repeats**.

**Inference cost:**

* G1 adds about 1 ms.
* G2 multiplies the CNN cost by 8: Kılıç 159 ms → 1.2 s; Ilhan & Serbes 0.70 s → 3.3 s; F1
  ≈ 2.5 s → ≈ 6.1 s per image.

### G-screen RESULT (2026-10-11; exploratory, `x92-origA`)

**Script:** `scripts/gscreen_92.py`, using `src/spermtriage/method/gscreen92.py`. Outputs are
in `results/method/x92/gscreen/`.

**Integrity checks (all passed):**

* All three members are on the pinned `seeds20251005-20251009` hash.
* The saved view-0 outputs reproduce the reported predictions: Kılıç to atol 1e-3, Ilhan &
  Serbes to atol 1e-4.
* **Control:** Kılıç's own PCA-SVM stage, refitted on the saved (float16) GAP, reproduces the
  reported Kılıç predictions exactly: 86.85%, 28.4 errors per repeat, and an identical fused
  F1. So G1 measures the shape block alone.

**Members:**

| Member | Accuracy | Errors per repeat |
| --- | --- | --- |
| Kılıç full | 86.9 ± 6.3 | 28.4 |
| Kılıç + shape (G1) | 87.0 ± 6.4 | 28.0 |
| Kılıç, 8-view mean (G2) | 89.2 ± 2.9 | 23.4 |
| Kılıç + shape, 8-view mean (G12) | 89.5 ± 2.9 | 22.8 |
| Ilhan & Serbes | 90.5 ± 4.8 | 20.6 |
| Ilhan & Serbes, 8-view mean (G2, G12) | 91.8 ± 3.6 | 17.8 |

**Fused (AniFA + the two CNN members, equal-weight linear pool):**

| System | Accuracy | Errors per repeat | Δ vs F1 | p | Holm | McNemar b/c per repeat | Promoted |
| --- | --- | --- | --- | --- | --- | --- | --- |
| F1 baseline | 91.4 ± 4.3 | 18.6 | | | | | |
| **G12 (primary)** | 92.3 ± 3.0 | 16.6 | +0.92 | 0.58 | (uncorrected) | 1/5, 6/2, 3/0, 3/2, 7/1 | **no** |
| G1 | 91.5 ± 4.4 | 18.4 | +0.09 | 0.71 | 1.00 | 0/0, 0/0, 1/0, 0/0, 0/0 | no |
| G2 | 92.3 ± 3.0 | 16.6 | +0.92 | 0.58 | 1.00 | 1/5, 6/2, 3/0, 3/2, 7/1 | no |

**Ablations of G2** (descriptive):

* 8-view mean for Kılıç only: 92.0.
* 8-view mean for Ilhan & Serbes only: 91.7.

**Verdict under the rule fixed before computing:** no candidate is promoted. G12 and G2 are
+0.92 pts, below the 1.0-pt bar, although higher in 4 of 5 repeats; nothing goes to set B.

**Reading:**

* **Shape inside Kılıç's SVM stage adds nothing:**
  * +0.2 pts as a member, one image after fusion;
  * G12 and G2 make identical fused decisions.
  * AniFA already brings the shape evidence into the pool. In the joint RBF kernel, the 39
    descriptors sit next to 32-128 PCA components.
* **Dihedral test-time averaging is where the remaining signal is:**
  * Kılıç +2.3 pts, with its fold SD falling from 6.3 to 2.9;
  * Ilhan & Serbes +1.3 pts;
  * fused +0.9 pts, with SD 4.3 → 3.0.
* **Descriptive:** Ilhan & Serbes with the 8-view mean alone (91.8) is as accurate as the F1
  pool (91.4) on this partition.
* **Why 92.3 is not a 92% result:**
  * the point estimate crosses 92% on an already-analysed partition;
  * it fails the pre-registered promotion bar;
  * it is far from significant (corrected t-test p = 0.58).
  * The same F1 baseline came out at 91.4 here and 91.5 on set A.

**Inference cost of G2/G12** (measured, 8 views as one batch, 4 threads; 2026-10-08,
re-measured today):

| Member | Cost |
| --- | --- |
| Kılıç | ≈ 1.1-1.2 s |
| Ilhan & Serbes | ≈ 3.2-3.3 s (VGG16 2.8 s + GoogLeNet 0.4 s) |
| AniFA | 1.6 s |
| **G2 total** | **≈ 6.1 s per image, vs ≈ 2.5 s for F1** |

The pre-registration's "multiplies the CNN cost by 8" was loose wording. Its numbers were these
batch timings, not 8× the single-view cost.

**Not done** (outside the pre-registration): set A (`x92-confirmA`) also has saved 8-view
outputs, but it has not been looked at for G2. It was the confirmation set for F1, so any look
at it now would be exploratory too.

---

## SMIDS FINAL ANALYSIS (pre-registered 2026-10-11, before Session B's results exist; not to be changed)

**State when committed.**

* Session B is running on Kaggle.
* No output of it exists locally (`results/method/v1-kaggle/` is absent), and none has been
  viewed.
* Repeats are named 1-5 in this section; the code uses 0-based 0-4.

**What has already been seen, and so what is held out.**

| Member | SMIDS outputs seen |
| --- | --- |
| AniFA v1 | all 5 repeats (Step 2) |
| Kılıç full | all 5 repeats, and the two-member F1 with AniFA on all 5 (90.7%) |
| Ilhan & Serbes | repeat 1 only (provisional: three-member F1 91.7%; F1 vs C2 b/c 37/16) |

**Held out:** Ilhan & Serbes on repeats 2-5. F1 and C2 both contain it, so every confirmatory
quantity depends on unseen predictions. What is held out is the third member's output, not new
seeds or partitions.

**Members.** Configurations are unchanged; all members are unpurged, the same hygiene as Step 2.

| Member | File | Partition |
| --- | --- | --- |
| AniFA v1 | `results/method/v1/smids/anifa__predictions.csv` | `seeds20251005-20251009` (hash-checked) |
| Kılıç full | `gpu_baseline_predictions/results/method/v1/smids/kilic_full__predictions.csv` | `kaggle-v1` (hash-checked) |
| Ilhan & Serbes, repeat 1 | `gpu_baseline_predictions/results/method/v1/smids/ilhan_serbes__r0.csv` (first Kaggle run) | `kaggle-v1` |
| Ilhan & Serbes, repeats 2-5 | `results/method/v1-kaggle/smids/ilhan_serbes__predictions.csv` (Session B) | `kaggle-v1` |

**Checks before any analysis** (`fusion92.smids_ilhan`; any failure stops everything):

* **Session B meta:**
  * folds `kaggle-v1` with the pinned SHA-256;
  * purge off;
  * scikit-learn 1.9.1;
  * `folds_done` = 20;
  * stage 1 trained on HuSHeM;
  * code commit `9e598c2f9d43b341fd9a00087cb10039441cc896`.
* **Every repeat:** 2,947 rows, each image once, and each row's fold equal to `kaggle-v1`.
  Probabilities sum to 1, and pred = argmax.
* **If a check fails or a repeat is missing:** nothing is analysed and the failure is
  reported. Before any analysis, you decide whether to analyse only the complete repeats.
  There are no re-runs and no configuration changes after results are seen.

**Systems.** Every member's probabilities come from the plain test image; no 8-view outputs.

* **F1** = equal-weight mean of AniFA, Kılıç full and Ilhan & Serbes.
* **C2** = equal-weight mean of Kılıç full and Ilhan & Serbes.
* Prediction = argmax.

**Confirmatory set:** repeats 2-5, that is 4 × 2,947 predictions per system and 20 folds.

**Tests:**

| | Comparison | Method |
| --- | --- | --- |
| **Primary H_A** | F1 vs C2 (does AniFA add to the two CNNs?) | Corrected repeated-CV t-test (Bouckaert & Frank) on the 20 fold-accuracy differences, folds = AniFA's partition, n_train/n_test = 4, two-sided |
| **Secondary H_B** | F1 vs AniFA | same test |

* **Multiplicity:** Holm over {H_A, H_B} only, α = 0.05.

**Exact versus approximate.**

* **Exact: McNemar per repeat** (binomial test on the discordant images).
  * Within a repeat, every system predicts the same 2,947 images, and each prediction is out
    of fold.
  * The test is exact for those trained models on those images. It does not include
    training-set variability.
  * The 4 repeats share their images, so their p-values are not combined.
  * Role: supporting.
* **Approximate: the corrected t-test.**
  * Its unit is a fold, assumed to be one system trained on one training set.
  * AniFA was trained on `seeds20251005-20251009` and the CNNs on `kaggle-v1`, so no fold of F1
    was ever a single trained system under either grouping.
  * The variance correction (1/J + n_test/n_train) is derived for that idealised design.
* **Grouping:** AniFA's folds.
  * This is the convention fixed for every SMIDS t-test in Step 2 on 2026-10-09.
  * For H_A, it also groups the images by the AniFA model whose vote is being tested.
* **Sensitivity (no inferential role):** the same two tests grouped by the `kaggle-v1` folds. If
  the two groupings disagree on significance, the report says so.
* **Disclosure:** before fixing the grouping, I computed power from repeat 1 (already seen)
  under both groupings:

  | Test | Grouping | Fold SD | Power at the repeat-1 effect (+0.7 pts) | Power at half that effect |
  | --- | --- | --- | --- | --- |
  | H_A | AniFA's folds | 0.44 pts | ≈ 0.8 | ≈ 0.3 |
  | H_A | `kaggle-v1` | 0.65 pts | ≈ 0.5 | ≈ 0.16 |
  | H_B | either | | ≈ 1 | |

  These SDs come from 5 folds each, so they are rough.

**92% check.**

* **Criterion:** F1's mean over the 20 confirmatory folds (AniFA grouping) is ≥ 92.0%.
* **Interval:** mean ± t₁₉,₀.₉₇₅ · √((1/20 + 1/4) · s²). On repeat 1 the half-width would be
  about 1.3 pts.
* **Near-duplicate check** (required by the brief before trusting a result above 92%). The
  members are unpurged.
  * A test image counts as leaked if, on any member's partition, a frozen near-duplicate of it
    (`results/method/x95/smids/near_duplicate_pairs.csv`, 89 pairs) was in that repeat's
    training fold.
  * Reported: leaked images per repeat, F1's accuracy on the rest, and the inflation
    (overall − rest, as in §1.3).
  * A pass counts as **robust** only if F1's accuracy on the non-leaked images is also ≥ 92.0%.

**Descriptive** (no inferential role):

* For all 5 repeats:
  * each system's accuracy per repeat and over AniFA's 25 folds;
  * exact McNemar per repeat for both comparisons, with repeat 1 flagged as seen.
* **The Step 2 analysis recomputed with all three SMIDS members,** under Step 2's rules and
  Holm families. It is on the original folds, so it is exploratory under the CONFIRMATORY
  ANALYSIS section.
* Updated accuracy-coverage curves.

**What each outcome lets us claim:**

| Outcome | Claim |
| --- | --- |
| H_A: Holm p < 0.05, Δ > 0 | AniFA adds accuracy to the two fine-tuned CNNs on SMIDS, on held-out repeats. The test is approximate; the exact per-repeat McNemar tests are reported beside it. On HuSHeM set A the same hypothesis was not significant (p = 0.12) |
| H_A not significant | Not shown on SMIDS. Power is moderate (table above), so this is not evidence of no effect |
| H_B: Holm p < 0.05, Δ > 0 | F1 is more accurate than AniFA on SMIDS |
| 92% check met and robust | "F1 reaches ≥ 92% on SMIDS under 5×5 on the original seeds, with its third member's repeats 2-5 held out." **This is not the brief's fresh-seed confirmation**: the seeds are the original ones, and AniFA's and Kılıç's outputs on them were all seen. Step 2's decision rule would then call for a fresh-seed SMIDS run; I would give its cost, not start it |
| 92% check met, not robust | "≥ 92% with unpurged members; below 92% on the images without a leaked near-duplicate" |
| 92% check not met | SMIDS ends with the "why not": label-noise ceiling (about 92-94%) and strongly correlated member errors |

**Code** (committed with this section; tested on synthetic members; nothing run on Session B
data):

* `fusion92.smids_ilhan`: assembles Ilhan & Serbes and runs the checks above;
* `fusion92.leak_flags`, `fusion92.final_analysis`, `fusion92.smids_final`;
* `scripts/smids_final_92.py`;
* `aligned()` now picks up the assembled member, so `scripts/fusion_92.py hushem smids`
  recomputes Step 2. Re-running Step 2 on HuSHeM after this change reproduced its committed
  outputs byte for byte.

---

## G2 CHECK ON SET A (pre-registered 2026-10-11, before computing; not to be changed)

**A decision made after the G-screen.**

* G2 was proposed in the Step 3 plan (rank 2), before any set-A result existed.
* It has never been computed on set A: the 8-view outputs saved there have not been opened.
* The G-screen on `x92-origA` formed the hypothesis: +0.92 pts, not promoted.
* This check evaluates it, as pre-registered here, on a partition where it was not formed.

**Caveats, fixed before computing:**

* **Same images.** Every HuSHeM partition uses the same 216 images. Set A tests G2 on new
  training/test splits, not on new images, so it is not independent of `x92-origA` in the
  sense a new dataset would be.
* **Plain F1 on set A is already known** (91.47%), and the members' plain outputs were seen
  in the confirmation.
* **This is a second look at set A,** after F1 fell 0.5 pts short of 92%. It was chosen
  knowing that.
* **It cannot be the brief's fresh-seed confirmation of G2.** At most, it is a pre-registered
  held-out check.

**System:** G2 exactly as defined in the G-screen.

* Kılıç member = mean over the 8 dihedral views of its PCA-SVM probabilities (saved in-run,
  same fitted SVM).
* Ilhan & Serbes member = mean over the 8 views of each network's softmax, then the mean of the
  two networks.
* AniFA = the set-A AniFA run (purged), plain.
* Equal-weight linear pool; argmax.

**Data and checks** (`gscreen92.g2_check`; any failure stops it):

* All three members are on the set-A pin `seeds20251020-20251024`.
* Saved view 0 reproduces the reported predictions: Kılıç to atol 1e-3, Ilhan & Serbes to atol
  1e-4.
* The recomputed plain F1 equals the confirmatory F1 in `confirmatory_result.json`.

**Test (one test, no multiplicity):**

* G2's F1 vs plain F1: corrected repeated-CV t-test on the 25 identical set-A folds,
  n_train/n_test = 4, two-sided, α = 0.05.
* Supporting: exact McNemar per repeat (identical images, identical fold models).
* Descriptive:
  * G2's mean with the 95% interval mean ± t₂₄ · √((1/25 + 1/4) s²);
  * each member's 8-view accuracy.

**Power, computed from `x92-origA`** (already seen) before running:

* The corrected standard error there was 1.64 pts.
* At set A's likely similar SE, power is about **0.08** for a true +0.92 pts and about 0.06
  for +0.46.
* Reaching p < 0.05 would need an observed gain of about +3.4 pts.
* **So a non-significant result is the expected outcome even if the origA effect is real.**

**What each outcome lets us claim:**

| Outcome | Condition | Claim |
| --- | --- | --- |
| **A: improvement shown** | Δ > 0 and p < 0.05 | 8-view averaging improves the fused HuSHeM system on a partition where the hypothesis was not formed. If G2's mean is also ≥ 92.0%, we may say "G2 reached X% on set A in a pre-registered check". This is still **not** the brief's confirmation on a new seed set, because of the caveats above |
| **B: not shown** | Δ > 0 and p ≥ 0.05 | The direction is consistent with origA, but improvement is not demonstrated (power ≈ 0.08). G2 stays exploratory. A G2 mean ≥ 92% would be **descriptive only**, not a 92% claim |
| **C: not reproduced** | Δ ≤ 0 | The origA gain does not carry over. It is treated as noise and G2 is dropped |

**Code** (committed with this section; tested on synthetic instrumentation):

* `gscreen92.g2_check`;
* `scripts/g2_setA_92.py` → `results/method/x92/g2_setA/g2_check.json`;
* `gscreen92.load_members` now takes AniFA from the tag's own run on set A (`x95` remains the
  source for `x92-origA`).

### G2 CHECK ON SET A - RESULT (2026-10-11)

**Run:** `scripts/g2_setA_92.py` → `results/method/x92/g2_setA/g2_check.json`.

**Checks (all passed):** the set-A pin; view 0 = reported predictions; plain F1 = confirmatory
F1 (91.47%).

| System (set A, 25 folds) | Accuracy | Errors per repeat |
| --- | --- | --- |
| Kılıç full | 85.6 ± 4.2 | 31.0 |
| Kılıç, 8-view mean | 89.9 ± 4.0 | 21.8 |
| Ilhan & Serbes | 90.8 ± 4.0 | 19.8 |
| Ilhan & Serbes, 8-view mean | 91.6 ± 4.0 | 18.2 |
| F1 (plain) | 91.5 ± 4.3 | 18.4 |
| **G2** | **92.2 ± 3.7** | **16.8** |

| Test | Δ pts | t | p | McNemar b/c per repeat (b = only G2 right) | Repeats better |
| --- | --- | --- | --- | --- | --- |
| G2 vs plain F1 | +0.75 | 0.48 | 0.63 | 4/0, 4/4, 1/3, 5/3, 7/3 | 3 of 5 |

**Outcome B (not shown), as pre-registered.**

* The direction matches `x92-origA`, but the improvement is not demonstrated.
* G2 remains exploratory.
* **G2's 92.2% (95% interval [88.1, 96.3]) is descriptive only, not a 92% claim.**

**Reading, across the two looks** (both descriptive beyond the pre-registered test):

| | `x92-origA` | Set A |
| --- | --- | --- |
| G2 − F1 | +0.92 | +0.75 |
| Kılıç member, 8-view vs plain | +2.3 | +4.3 |
| Ilhan & Serbes member, 8-view vs plain | +1.3 | +0.7 |
| G2 | 92.3 | 92.2 |
| Plain F1 | 91.4 | 91.5 |

* The fused gain has the same sign on both partitions and is about +0.8 pts. The test used
  cannot resolve it: power ≈ 0.08 each time.
* The member-level gain is largest and most consistent for Kılıç, whose single-view
  PCA-SVM stage is the most orientation-sensitive.
* Both looks use the same 216 images.

---

## SMIDS FINAL ANALYSIS - RESULT (2026-10-12; Session B on Kaggle T4)

**Session B delivered** `x92_session_b.zip`. It was unzipped into `x92_session_b/` and its
`results/method/v1-kaggle/` was moved into place.

**Checks before analysis** (`fusion92.smids_ilhan`, run on their own first): all passed.

* **Meta:**
  * folds `kaggle-v1` with the pinned SHA-256 `3fa810cc…`;
  * purge off; scikit-learn 1.9.1; `folds_done` = 20;
  * stage 1 trained on HuSHeM (the first run's networks, loaded);
  * commit `9e598c2`; Tesla T4; torch 2.11.0+cu128.
* **Predictions:** 5 × 2,947, every image once per repeat, every row on `kaggle-v1`.
  Probabilities sum to 1; pred = argmax.
* The archive's copy of repeat 1 (`ilhan_serbes__r0.csv`) is byte-identical to the local
  file.

**Output of `scripts/smids_final_92.py`, unchanged analysis**
(`results/method/x92/smids/smids_final.json`):

| System (repeats 2-5, 20 AniFA folds) | Accuracy | Errors per repeat |
| --- | --- | --- |
| AniFA v1 | 87.9 ± 1.2 | 358.0 |
| Kılıç full | 90.3 ± 1.4 | 286.5 |
| Ilhan & Serbes | 90.4 ± 1.0 | 281.5 |
| C2 (two CNNs) | 90.8 ± 1.5 | 271.0 |
| **F1 (all three)** | **91.2 ± 1.3** | **260.0** |

| Test | Δ pts | t | p | Holm p | Exact McNemar b/c per repeat (b = only F1 right) |
| --- | --- | --- | --- | --- | --- |
| **H_A (primary): F1 vs C2** | +0.37 | 1.14 | 0.27 | **0.27** | 26/25, 38/20, 33/22, 42/28 (p 1.0, 0.025, 0.18, 0.12) |
| **H_B: F1 vs AniFA** | +3.33 | 6.68 | 2.2 × 10⁻⁶ | **4.4 × 10⁻⁶** | 159/61, 175/70, 163/57, 146/63 (each p < 10⁻⁸) |

**Sensitivity** (grouped by the `kaggle-v1` folds): H_A p = 0.27, H_B p = 3 × 10⁻⁷. Same
conclusions.

**92% check: not met.**

* F1 = 91.18%, 95% interval [89.7, 92.7].
* Near-duplicate check:
  * 159.5 test images per repeat had a near-duplicate in some member's training fold;
  * F1 is 90.9% on the rest;
  * inflation +0.30 pts, as in §1.3.

**Verdict, as pre-registered.**

* **H_A (does AniFA add to the two CNNs on SMIDS?): not significant** (Holm p = 0.27).
  F1 fixes more images than it breaks in all 4 held-out repeats (139 vs 95 discordant).
* **H_B: F1 is significantly more accurate than AniFA** (Holm p = 4 × 10⁻⁶).
* **F1 does not reach 92% on SMIDS.**

**Descriptive, all 5 repeats** (F1 per repeat):

| Repeat 1 (seen) | Repeat 2 | Repeat 3 | Repeat 4 | Repeat 5 | Mean (25 folds) |
| --- | --- | --- | --- | --- | --- |
| 91.65 | 91.08 | 91.58 | 91.28 | 90.77 | 91.27 |

The provisional 91.7% came from the best of the five repeats, as HuSHeM's 92.2% did on the
Kaggle partition. McNemar for F1 vs C2 on repeat 1 was 37/16; on the held-out repeats the
gap is smaller.

### Step 2 recomputed with all three SMIDS members (as pre-registered there; original folds, exploratory)

HuSHeM's rows are unchanged.

| SMIDS system (25 AniFA folds) | Accuracy | Errors per repeat | Coverage at 95% accuracy |
| --- | --- | --- | --- |
| AniFA v1 | 88.0 ± 1.5 | 354.4 | 77.1% |
| Kılıç full | 90.4 ± 1.3 | 283.6 | 78.9% |
| Ilhan & Serbes | 90.5 ± 1.0 | 279.6 | 86.8% |
| **F1 linear pool** | **91.3 ± 1.3** | **257.2** | **88.9%** |
| F2 log-linear pool | 91.3 ± 1.3 | 256.0 | 89.3% |
| F3 majority vote | 91.1 ± 1.3 | 261.2 | 88.6% |
| F4 margin-gated | 90.7 ± 1.1 | 275.4 | 85.7% |
| F5 view-gated | 90.1 ± 1.2 | 292.6 | 86.2% |

**F1 against the references** (Holm over 5 rules × 2 datasets, as in Step 2):

* vs AniFA: +3.3 pts, Holm p < 10⁻⁴.
* vs Kılıç full, the pre-registered "best single GPU baseline" for SMIDS: +0.9 pts,
  p = 0.021, Holm p = 0.18.
* Ilhan & Serbes alone is now marginally above Kılıç (90.5 vs 90.4). The family is kept as
  pre-registered.

**Diversity (SMIDS, three members):**

* Yule's Q: AniFA-Kılıç 0.91, AniFA-Ilhan 0.93, Kılıç-Ilhan 0.96.
* All three are wrong on 4.7% of images; the oracle is 95.3%.

**Accuracy-coverage curves:** updated in `results/method/x92/figures/accuracy_coverage_92.png`.
SMIDS F1 now reaches 95% accuracy at 88.9% coverage (86% with two members).

**Inference cost:** SMIDS F1 is now the sum of three members, ≈ 1.6 + 0.16 + 0.70 ≈ 2.5 s per
image.

### Why SMIDS stops short of 92%

1. **The members fail on the same images.** Every pairwise Q is ≥ 0.91, and the two CNNs
   reach 0.96. Averaging can only fix images on which most of the probability mass is already
   right.
   * Each added member is worth less:
     * AniFA + Kılıç: 90.7;
     * + Ilhan & Serbes: 91.3 (+0.6);
     * AniFA's contribution on top of the CNN pair: +0.4, not significant.
2. **4.7% of images defeat all three members.** That is close to the x95 label-noise estimate,
   whose ceiling was about 92-94%. F1 sits 1-3 pts below that ceiling, and roughly 0.3 pts of
   its accuracy comes from near-duplicate leakage.
3. **No fixed rule does better.** The rules span 90.1-91.3%, and the gates are worse than
   plain pooling.
   * A fitted combiner would need out-of-fold training predictions for the CNNs. That costs
     about 5× the GPU time (§2.4), for a pool whose oracle is 95.3% and whose members
     disagree on only 7-10% of images.

---

## Final report (2026-10-12)

**The deliverables of the 92% brief** are in `docs/method/09_results_92.md`:

* everything tried, with Holm vs AniFA and vs the best single baseline;
* F1's math and ablations;
* accuracy-coverage;
* inference time.

The tables come from `scripts/report_92.py` (`results/method/x92/report/`).

**The G-screen now also saves its per-image probabilities** (`gscreen_probs.npz`). Re-running
it reproduced its three committed CSVs byte for byte. It also verified, per image, that G12
and G2 make identical decisions on all 1,080 rows; the G-screen result above had stated this
without that check.

**Unapplied documentation edits:** `docs/method/proposals/results_92.diff`. The held
adviser-review diff is untouched; the statements in it that are now out of date are listed in
`docs/method/proposals/README.md`.

---

## Amendment for the 95b push (2026-10-13)

The rule in "Configuration audit before Session A" that instrumented training outputs "will
not be used to fit fusion weights, temperatures or a stacker" is amended **for the 95b push
only**. Outputs on each fold's early-stopping split may be used, per fold, after AniFA and
Kılıç's SVM stage are refitted without that split. Anything fitted or certified on it is
labelled approximate. See `12_experiments_95b.md` §2. No result in this log is affected.
