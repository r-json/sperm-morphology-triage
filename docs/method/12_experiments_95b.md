# Experiments toward 95% (95b push; branch `exp/95-push`) - running log and pre-registration

**Goal (internal adviser target; never manuscript text).** ≥ 95% accuracy, in either form:

* full-coverage accuracy;
* triage: accuracy on the cells the system accepts, the rest referred to an expert, made
  **certified**, with certified coverage maximised. Full-coverage accuracy is always reported
  beside it.

**Inputs.** The audit `docs/method/11_audit_95.md`, approved plan of 2026-10-13. Everything
below §1-§8 was written and committed **before** any 95b number was computed. The
planning simulations of the audit's Appendix B, computed on already-analysed out-of-fold
predictions before this pre-registration, are the only numbers that informed it.

---

## 1. Rules

* **Folds.** Pinned, hash-checked folds only. Training folds are purged of near-duplicates of
  their test images (frozen pair lists). Test images are never changed. Every fold is
  reported.
* **Fitting.** Everything is fitted inside training folds.
* **Screen, then confirm.**
  * **Screens** use fold sets that were already analysed:
    * HuSHeM `x92-origA` (pin `seeds20251005-20251009`, purged);
    * HuSHeM set A (`x92-confirmA`, pin `seeds20251020-20251024`, purged);
    * SMIDS Session B (`v1-kaggle`, `kaggle-v1` partition, repeats 2-5, unpurged as that
      session was).
  * **Confirmations** use pins never used for their dataset, each opened once:
    * HuSHeM set B: `hushem/seeds20251030-20251034`, SHA-256 `248e6a09…`;
    * SMIDS: `smids/seeds20251030-20251034`, SHA-256 `9be753e0…`.

    HuSHeM set B is a new partition of the **same 216 images**, and is described as such.
* **Leakage alarm.** Any SMIDS full-coverage accuracy ≥ 95% is audited for leakage before it
  is reported.
* **Record everything.** Every candidate is logged, failures included. Label-corrected or
  expert-relabelled numbers are separate, labelled analyses and never count toward a target.
  None is planned.
* **No re-runs after results are seen.** A failed or interrupted GPU session is resumed, never
  restarted with changes.
* **Hardware.** GPU work runs in Kaggle notebooks with the Session A/B safeguards (§7). CPU
  work runs one job at a time, checkpointed per fold.

## 2. Amendment to the 92% rule on instrumented training outputs (dated 2026-10-13)

`08_experiments_92.md` states that instrumented training outputs "will not be used to fit
fusion weights, temperatures or a stacker". For the 95b push only, that rule is amended:

* **What may be used.** The outputs on each fold's **early-stopping split**: 15% of the
  training fold, never used for gradient updates. The split is re-derived exactly
  (`heldout95b.es_split`) and pinned with SHA-256 (`results/method/heldout/`).
* **How.** Per fold only; never pooled across folds, because one fold's early-stopping images
  are another fold's test images.
* **Twins removed.** Any image with a near-duplicate in its fold's 85% fit part is removed
  first (`val_clean`).
* **Out-of-sample members.** AniFA and Kılıç's PCA-SVM stage are first refitted on the 85% fit
  part, so that their outputs on the split are out of sample.
* **Label.** Everything fitted or certified on that split is labelled **approximate**: the split
  chose each network's stopping epoch.
* **Certified claims** use only a calibration split untouched by any training or stopping step
  (§6, E).

## 3. Definitions

**Members** (each one's probabilities on a test image):

| Name | Definition |
| --- | --- |
| AniFA | v1 configuration, nested inner CV (k = 5 HuSHeM, 3 SMIDS) |
| AniFA-85 | AniFA refitted on the fold's 85% fit part |
| Kılıç-SVM-8 | the 8-view mean of Kılıç full's PCA-SVM probabilities (as in G2) |
| Kılıç-head-8 | the 8-view mean of the softmax of Kılıç's own fine-tuned network head |
| Kılıç-SVM85-8 | as Kılıç-SVM-8, with the SVM stage refitted on the 85% fit part's saved GAP features |
| Ilhan-plain | the mean of the two networks' plain-view softmax (as in F1) |
| Ilhan-8 | the mean over the two networks of their 8-view mean softmax (as in G2) |

**8 views** are the dihedral group D4: rotations by 0, 90, 180 and 270°, each with and without
a flip.

**Systems.**
* Pools are equal-weight linear pools, with prediction = argmax.
* **F1** = AniFA + Kılıç full + Ilhan-plain (confirmed system).
* **G2** = AniFA + Kılıç-SVM-8 + Ilhan-8.

**Certificates.** Fitted on a calibration set, applied once to the test fold. The score is the
maximum pooled probability. Target accepted accuracy 0.95 (α = 0.05), δ = 0.05.
* **Primary: Learn-then-Test with fixed-sequence testing (LTT).**
  * Grid λ = 0.95, 0.94, …, 0.50 (46 values), fixed on the confidence scale.
  * Tested from 0.95 downward. For each λ, H0 is "the error rate among images with
    score ≥ λ is ≥ 0.05", with p = BinomCDF(errors; n(λ), 0.05). Reject if p ≤ 0.05.
  * The scan stops at the first non-rejection. The certified threshold is the last rejected
    λ; if the first fails, every image is referred.
  * Implementation: `evaluation.selective.ltt_fixed_sequence`.
  * **Disclosure.** The adviser-approved example started at 0.99. The start was moved to 0.95
    because pooled scores are rarely ≥ 0.99: in the planning simulation (audit, Appendix B),
    the 0.99 start certified nothing for F1 in 97% of draws, while starts from 0.97 down to
    0.90 gave about 79%. The grid was fixed before any 95b calibration prediction existed.
* **Secondary: SGR** (Geifman & El-Yaniv 2017; `guaranteed_threshold`) at the same α and δ, for
  comparability with the 95% push.
* **Reported for every system, dataset and fold, including folds that certify nothing:**
  * threshold, coverage, number accepted, accepted accuracy;
  * per true class: the referral rate and the error rate among accepted images;
  * the full-coverage accuracy of the same model.
* **Summaries:** mean, SD, median, min, max, number of folds certifying nothing, pooled
  accepted accuracy, and folds whose accepted accuracy fell below 95%.

**Tests.**
* **Corrected repeated-CV t-test** (Bouckaert & Frank / Nadeau & Bengio) on per-fold
  differences, identical folds, n_train/n_test = 4, two-sided, α = 0.05.
* **Supporting:** exact McNemar per repeat (identical images).
* **Interval for a mean accuracy:** mean ± t_{J-1, 0.975} · √((1/J + 1/4) s²). The one-sided
  95% lower bound uses t_{J-1, 0.95}.

## 4. Corrections (C0), computed from saved predictions

| ID | What | Rule |
| --- | --- | --- |
| C0a | AniFA's x95 SMIDS certificate (34.5%, SGR, 20% calibration split). Drop calibration images whose near-duplicate is in the model's 80% fit part (≈ 18.5 per fold); recompute SGR, and LTT as above, from the saved calibration and test predictions (no refit) | The recomputed as-reported SGR must reproduce the saved fold coverages exactly, or C0a stops. The twin-purged numbers are reported as a **correction** of the 95% push's figure |
| C0b | H12 acceptance with a −1 disagreement score | Record whether any saved H12 fold certified down to −1 (if so, the reported H12 is corrected) |
| C0c | Coverage at 95% for every 92%-report system and member, as reported and tie-aware | Report every row whose value changes |

## 5. Zero-GPU screens (analysed fold sets; screening only, never claims)

### Z1. Kılıç's member: head instead of its in-sample SVM (HuSHeM; `x92-origA` and set A)

* **Systems:** G2 vs **Z1** = AniFA + **Kılıç-head-8** + Ilhan-8.
* **Check first:** the recomputed G2 reproduces the committed G2: 92.3087% on `x92-origA`
  (G-screen table) and 92.21987% on set A (G2 check). Otherwise nothing is used.
* **Single primary test:** Z1 vs G2 on `x92-origA`, corrected t-test (25 folds).
  * Power: SE ≈ 1.64 pts, so ≈ 0.06 at a true +0.5 pt and ≈ 0.09 at +1 pt.
  * It is reported, but the decision is the rule below.
* **Decision rule:** the 95b base uses Kılıç-head-8 **iff** the mean of (Z1 − G2) over the two
  partitions is ≥ +0.5 pt **and** Z1 ≥ G2 on each partition. Otherwise it keeps Kılıç-SVM-8.
  The chosen form is used on both datasets.
* **Also reported (approximate):** LTT and SGR certificates per fold on the clean
  early-stopping split for the 85% versions:
  * G2: AniFA-85 + Kılıç-SVM85-8 + Ilhan-8;
  * Z1: AniFA-85 + Kılıç-head-8 + Ilhan-8.

  Expected: none certifies anything (≈ 26 calibration images < 59).

### Z2. SMIDS score form for the certified rule (Session B repeats 2-5, 20 folds)

* **Systems:**
  * P = AniFA-85 + Ilhan-plain;
  * P8 = AniFA-85 + Ilhan-8.
  * Calibration: the clean early-stopping split (≈ 340 images per fold); approximate.
* **Single primary test:** per-fold LTT certified coverage, P8 vs P, corrected t-test,
  20 folds. Power: assuming a difference SD of about 9 pts, ≈ 0.2 at +5 pts.
* **Decision rule:** E uses Ilhan-8 **iff** P8's mean LTT coverage is strictly greater than
  P's. Otherwise, ties included, it uses Ilhan-plain.

### Z3. A learned two-member combiner (same data)

* **System:** p = w · AniFA-85 + (1 − w) · Ilhan-plain.
  * w ∈ {0, 0.05, …, 1} is chosen per fold by NLL on the clean early-stopping split.
  * Evaluated by full-coverage accuracy on the test fold.
* **Single primary test:** per-fold accuracy, Z3 vs P, corrected t-test, 20 folds. Power:
  assuming a difference SD of about 0.44 pts, ≈ 0.25 at +0.3 pt and ≈ 0.55 at +0.5 pt.
* **Decision rule:** a learned combiner becomes a **secondary** E system **iff** Z3 − P ≥ +0.5 pt
  and Z3 > P in ≥ 3 of 4 repeats. It is never the primary.
* **If it passes,** E's secondary combiner fits one weight per member on the CNNs'
  early-stopping split inside F (§6), with AniFA and Kılıç's SVM refitted on the 85% part of F.

## 6. GPU candidates and confirmations

### Session C - HuSHeM screen of two new members on `x92-origA` (≈ 2.6 h; budget 3.5 h)

* **Folds:** `seeds20251005-20251009`, purged.
* **Early-stopping split:** the members' own formula (`train_test_split(tr, 0.15, stratify,
  random_state=10r+k)`), so all CNN members share each fold's held-out split.
* **Output tag:** `x95b-origA`.

**N2: DINOv2 ViT-B/14 fine-tuned on AniFA's canonical views, after a stage 1 on SMIDS** (H6).
* `finetune_canon.finetune_canon(init_from="smids")` with `FTConfig()` exactly as
  pre-registered in the 95% push:
  * batch 32;
  * head warm-up: 3 epochs at 1e-3;
  * full fine-tuning: ≤ 30 epochs at 5e-5, layer-wise decay 0.75, weight decay 0.05, label
    smoothing 0.1;
  * patience 8, at least 5 epochs, dropout 0.2, mixed precision.
* Stage 1: all of SMIDS, 15% stopping split, seed 7. Cached by configuration hash.
* Prediction: the mean softmax over the 8 anchored views.
* Cost: ≈ 0.4-0.6 h (stage 1) + ≈ 1.0-1.2 h.

**N3: mask-guided two-stream CNN** (`mask_member.py`, new).
* **Inputs:** the RGB image as the CNN members see it (224 px). The head mask is
  `canonical.head_mask` on the original image, padded to square with zeros, resized by
  nearest neighbour, and given as a 3-channel 0/1 image.
* **Mask quality check, before any N3 training:**
  * Render 24 HuSHeM masks, 6 per class, chosen by `numpy.random.default_rng(20251013)` within
    each class.
  * Record for each whether the pale acrosome lies inside the mask.
  * If it lies outside in more than 4 of the 24, the mask is dilated by 0.04 of the image side
    (`features.MASK_DILATION`) before use.
  * The figure and the decision are committed before Session C.
* **Network:**
  * two ImageNet ResNet-18 streams (`resnet18.tv_in1k`), image and mask, each with its
    backbone's normalisation;
  * mid-level fusion: the mask stream's layer2 and layer3 outputs are added to the image
    stream's;
  * head: the two streams' pooled features are concatenated, then dropout 0.2 and a linear
    layer.
* **Training:**
  * the members' two-stage loop (`fit_finetune`): 3 head-only epochs at 1e-3, then full
    fine-tuning at 1e-4 with weight decay 1e-4 and cosine decay;
  * a longer budget than the replicated members (audit A3): ≤ 50 epochs, patience 10, at
    least 10 epochs;
  * stopping on validation NLL; batch 32;
  * augmentation: the same random D4 transform and random-resized crop (0.8-1.0) applied
    jointly to image and mask, colour jitter on the image only;
  * seeds 1000r + k.
* **Prediction:** the mean softmax over the 8 dihedral views, applied jointly to image and mask.
* Cost ≈ 0.8-1.0 h.

**Screen analysis** (`scripts/nscreen_95b.py`, committed before Session C's outputs exist).
* **Base B** = AniFA + Kılıç (form per Z1, 8-view) + Ilhan-8.
* **Candidates:** S_N = B + N (8-view), a 4-member equal-weight pool, for N ∈ {N2, N3}.
* **Single primary test per candidate:** S_N vs B, corrected t-test on 25 folds, Holm over
  {N2, N3}. Power ≈ 0.09 at +1 pt, ≈ 0.22 at +2 pts, ≈ 0.53 at +3.5 pts.
* **Promotion rule:** the S_N with the higher mean accuracy goes to set B **iff** S_N − B ≥ +1.0 pt
  and S_N > B in ≥ 4 of 5 repeats. Otherwise set B stays reserved and Session D is not run.
* **Also reported:**
  * each N alone;
  * Yule's Q of N with each member;
  * the oracle and the agreement decomposition;
  * approximate certificates on the clean early-stopping split.

### Session D - HuSHeM set B confirmation (only if promoted; ≈ 3.3 h)

* **Folds:** `hushem/seeds20251030-20251034`, purged.
* **Members retrained:**
  * Kılıç full and Ilhan & Serbes: `gpu92.run_kilic` / `run_ilhan` unchanged (v1
    configurations, instrumented). Ilhan's stage 1 on SMIDS is Session A's cached networks.
  * the promoted N, as in Session C (N2's stage 1 from Session C's cache);
  * AniFA on CPU (`experiment.run`, purged, tag `x95b-setB`).
* **Systems:** F1, B and S* = B + N.
* **Single primary test H1:** S* vs F1, corrected t-test on 25 folds, two-sided α = 0.05.
  Power ≈ 0.53 if S* is truly 95% (+3.5 pts), ≈ 0.22 at +2 pts.
* **Secondary** (Holm over two): S* vs B; S* vs AniFA.
* **95% check:**
  * S*'s mean over 25 folds ≥ 95.0% (point estimate);
  * reported with its 95% interval, its one-sided 95% lower bound and errors per repeat
    (95% allows ≤ 10.8).
  * A point estimate ≥ 95% with a lower bound below 95% is reported as exactly that.
* **Certificates:** approximate, on the clean early-stopping split; expected to certify nothing.

### Session E - SMIDS certified-triage confirmation (≈ 8.3 h)

* **Folds:** `smids/seeds20251030-20251034`, repeats 0-2 (15 folds).
* **Per fold:**
  1. `tr` is purged of the test fold's near-duplicates.
  2. Calibration split C = `train_test_split(tr, test_size=0.25, stratify=y[tr],
     random_state=20251030 + 10r + k)`.
  3. Fit part F = (`tr` \ C), with every near-duplicate of a C image removed.
  4. Every member is trained on F only:
     * Kılıç full and Ilhan & Serbes keep their v1 configurations, with their own 15%
       early-stopping split drawn inside F by their formula;
     * Ilhan's stage 1 is the first Kaggle run's HuSHeM networks, as in Session B;
     * AniFA on CPU, inner k = 3.
* **Instrumentation:**
  * the 8-view softmax of every image for every network;
  * Kılıç's 8-view SVM probabilities for C and the test fold;
  * Kılıç's GAP features of F;
  * the indices of F, its early-stopping split and C.
* **System T\*** = AniFA + Kılıç (form per Z1, 8-view) + Ilhan (form per Z2). Score = maximum
  pooled probability.
* **Certificates** (LTT primary, SGR secondary) fitted on C and applied once to the test fold.
  AniFA alone gets the same certificates from the same C.
* **Single primary test:** per-fold LTT certified coverage, T* minus AniFA, corrected t-test on
  15 folds, two-sided α = 0.05. Planning power: 0.50 at the simulated +22.6 pts, 0.17 at
  +11.3 pts.
* **Secondary** (Holm over two):
  * full-coverage accuracy, T* vs AniFA;
  * SGR certified coverage, T* vs AniFA.
* **Reported:**
  * everything in §3 per fold;
  * F1-form and G2-form variants as descriptive rows;
  * the 95% full-coverage check, with the leakage alarm;
  * the secondary combiner, only if Z3 passed.

## 7. GPU code, sessions and hours

* **Code:** `method/gpu95b.py` (sessions C, D, E), `method/mask_member.py`,
  `notebooks/kaggle_95b_session_{c,d,e}.ipynb`, `notebooks/gpu_95b_runbook.md`. Committed
  before any session runs.
* **Session A/B safeguards:**
  * pinned, hash-checked folds;
  * manifest fingerprints;
  * scikit-learn 1.9.1 asserted;
  * `EXPECTED_COMMIT` required;
  * bundle found by glob;
  * atomic per-fold checkpoints and resume;
  * a deadline counted from machine start;
  * view-0 assertions;
  * required stage-1 networks;
  * the calibration, early-stopping and fit indices saved and re-checked.
* **Smoke test:** a CPU smoke test runs every session end to end on the tiny dataset.

| Session | Content | T4 hours |
| --- | --- | --- |
| C | N2 stage 1 + N2 and N3 on `x92-origA` | ≈ 2.6 (budget 3.5) |
| D | set B: Kılıç, Ilhan, promoted N (conditional) | ≈ 3.3 |
| E | SMIDS repeats 0-2 with the 25% calibration split | ≈ 8.3 |
| **Total** | | ≈ 15 (≈ 11.6 without D); approved budget 16 |

**Order.**
1. C0 and Z1-Z3 (CPU).
2. A dated **"systems fixed"** entry fixes, as the rules dictate:
   * B's Kılıç form;
   * T*'s Ilhan form;
   * whether Z3's secondary exists.

   It changes nothing else.
3. The mask quality check.
4. Session C, then the N screen and the promotion decision.
5. Sessions E and D.
6. The confirmatory analyses, run unchanged.
7. Final report `13_results_95b.md`.

## 8. Reporting rules

* Every number states its system, dataset, fold set and protocol, and whether it is
  **certified** or **descriptive**. Certified and descriptive coverage are never mixed in one
  table column.
* Certified coverage is shown as a distribution, including folds that certify nothing, beside
  full-coverage accuracy and per-class referral and accepted error.
* HuSHeM triage numbers are descriptive only. HuSHeM cannot be certified at δ = 0.05 with
  ≤ 43 held-out images per fold (≥ 59 error-free accepted images needed even under LTT).
* The deployed desktop application is the main study's MobileNetV3. No result here is
  attributed to it.
* Statements about other papers' methods follow the provenance rule of `11_audit_95.md` §5.

**Expectations, written now:**
* HuSHeM ≥ 95% point estimate on set B: ≈ 5% (1-15%).
* SMIDS full-coverage ≥ 95%: ≈ 1%.
* SMIDS T* certified coverage (LTT): ≈ 70-80%, against ≈ 57% for AniFA.
* HuSHeM certified: 0%.

---

## Log

*(Entries below are added as work proceeds, each dated; nothing above changes.)*

### 2026-10-13 - Held-out splits pinned; their re-derivation checked

**Pins.** `scripts/screen_95b.py pin` → `results/method/heldout/`, checked by
`heldout95b.load`:

| Run | Folds | Held-out per fold | After removing twins of the fit part | SHA-256 |
| --- | --- | --- | --- | --- |
| HuSHeM `x92-origA` | 25 | 26 | 25.5 | `7de0f984…` |
| HuSHeM set A (`x92-confirmA`) | 25 | 26 | 25.6 | `3a33b5cc…` |
| SMIDS Session B (`v1-kaggle`, repeats 2-5) | 20 | 354 | 339.8 | `085ca87d…` |

**Statistical check of the re-derivation.** Accuracy of each network's plain view:

| Network | `x92-origA` (fit / held-out / wrong seed) | set A (fit / held-out / wrong seed) | SMIDS (fit / held-out / wrong seed) |
| --- | --- | --- | --- |
| GoogLeNet | 97.6 / 92.0 / 96.3 | 97.2 / 91.1 / 96.0 | 94.3 / 90.9 / 93.8 |
| VGG16 | 94.1 / 90.0 / 92.9 | 93.3 / 91.2 / 92.9 | 94.1 / 90.3 / 93.2 |
| Kılıç head | 95.9 / 88.5 / 93.9 | 94.7 / 89.2 / 94.6 | - |

* The re-derived split is the one the networks did not train on: accuracy on it is lower
  than on the fit part.
* A split drawn with a wrong seed gives nearly fit-level accuracy.

### 2026-10-13 - C0 corrections (§4)

**C0a: AniFA's 95%-push SMIDS certificate** (20% calibration split, saved predictions,
no refit).
* About 18.5 calibration images per fold had a near-duplicate in the fit part (B1).

| | SGR (as reported in the 95% push) | SGR, twins dropped (**correction**) | LTT, as reported | LTT, twins dropped |
| --- | --- | --- | --- | --- |
| Certified coverage, mean ± SD | 34.5 ± 24.2% | **34.3 ± 24.0%** | 47.6 ± 28.2% | 44.3 ± 29.2% |
| Folds certifying nothing | 7 / 25 | 7 / 25 | 6 / 25 | 7 / 25 |
| Pooled accuracy on accepted test images | 97.4% | 97.4% | 96.6% | 96.6% |

* **Reading:** the leak barely moved AniFA's certificate (−0.2 pts).
* **The reproduction check** of the as-reported figure passed after one fix to the check
  itself: the saved fold table is written with 6 decimals, so its first version (tolerance
  10⁻⁹ on coverage) stopped on rounding (largest difference 4.8 × 10⁻⁷). The fixed check
  compares accepted counts exactly and coverage to 10⁻⁶. Thresholds, calibration coverage
  and accepted counts agreed exactly in all 25 folds. No analysis was changed.

**C0b: H12.** No saved H12 fold certified down to the −1 disagreement score: the lowest
threshold was 0.794 (SMIDS), and HuSHeM certified nothing. **The reported H12 stands.** The
code now never accepts a disagreement.

**C0c: ties.** Of 41 coverage-at-95% values in the 92% report, one changes when ties are
respected: Kılıç full, SMIDS original seeds, 78.87% → 78.86%. F1's figures are unchanged.

### 2026-10-13 - Z1 result (§5): Kılıç keeps its SVM form

**Check first:** the recomputed G2 reproduced the committed G2 on both partitions (92.3087%
and 92.21987%).

| | `x92-origA` | Set A |
| --- | --- | --- |
| G2 (Kılıç-SVM-8) | 92.31% (16.6 errors per repeat) | 92.22% (16.8) |
| **Z1** (Kılıç-head-8) | 92.49% (16.2) | 92.49% (16.2) |
| Z1 − G2 | +0.19 pts; t 0.30, p 0.76 (primary test); better in 3 of 5 repeats; McNemar b/c 1/0, 1/0, 1/1, 1/2, 1/0 | +0.27 pts; p 0.62; 3 of 5 |
| Kılıç member: SVM plain / SVM 8-view / head 8-view | 86.85 / 89.17 / 88.89% | 85.64 / 89.91 / 88.52% |

* **Decision, as pre-registered:**
  * mean Z1 − G2 = **+0.23 pt < +0.5**, and Z1 ≥ G2 on each partition;
  * so **the 95b systems keep Kılıç-SVM-8 (the G2 form)**.
* **Reading:**
  * As a member, the 8-view SVM is level with, or better than, the 8-view head (89.2-89.9
    vs 88.5-88.9%). Its in-sample over-confidence (audit A1) is undone by 8-view averaging,
    not by switching to the head.
  * In the pool the two differ by about one image per repeat.
* **Approximate certificates** (clean early-stopping split, 25.5 images per fold): G2 and
  Z1 certify nothing in all 50 folds under LTT and under SGR, as the arithmetic says (fewer
  than 59 images).

### 2026-10-13 - N3 mask decision (§6), before any N3 training

* **What was checked:** `scripts/mask_qa_95b.py` rendered 24 HuSHeM heads, 6 per class,
  `default_rng(20251013)` (`results/method/x95b/figures/mask_qa.png`).
* **Result** (visual, non-expert; borderline cases counted as outside):
  * the pale acrosome lies inside the head mask in 22 of 24;
  * borderline: Normal `image_050` (thin pale rim at the lower left) and Tapered
    `image_001` (pale tip partly outside);
  * Pyriform `image_043`'s mask is over-inclusive: it takes in cytoplasmic debris below the
    head.
* **Decision:** 2 ≤ 4, so **no dilation**. Recorded in `results/method/x95b/mask_qa.json`.

### 2026-10-13 - Z2 and Z3 results (§5)

**Data.** SMIDS Session B (`kaggle-v1` repeats 2-5, 20 folds, unpurged). AniFA refitted on
each fold's 85% fit part. Certified on the clean early-stopping split (≈ 340 images per
fold); **approximate**.

**Z2: score form.**

| System | LTT (primary): mean ± SD, median, min-max | LTT folds certifying nothing | LTT pooled accepted accuracy (folds < 95%) | SGR: mean ± SD (folds certifying nothing) | Full-coverage accuracy |
| --- | --- | --- | --- | --- | --- |
| **P** = AniFA-85 + Ilhan-plain | **75.2 ± 10.1%**, 77.2, 51.4-88.6 | 0 / 20 | 96.65% (1 fold: 94.46% at 88.6% coverage) | 39.1 ± 37.2% (9 / 20) | 90.66% |
| P8 = AniFA-85 + Ilhan-8 | 73.7 ± 18.7%, 79.3, 0-88.0 | 1 / 20 | 96.80% (1 fold: 94.96%) | 40.4 ± 38.1% (9 / 20) | 90.65% |

* **Primary test:** P8 − P LTT coverage = −1.48 pts, t −0.16, p 0.87. P8 was better in 2 of
  4 repeats (per-repeat differences −11.9, +2.5, +5.1, −1.7 pts).
* **Decision:** P8 is not strictly greater, so **T\* uses Ilhan-plain**.
* **Reading:**
  * **LTT vs SGR.** With about 340 calibration images, LTT certifies about 75% of SMIDS
    cells, against about 39% for SGR. SGR's binary search must pass at about 170 accepted
    images with at most 1 error, so 9 of 20 folds certify nothing. This is the cliff
    predicted in the audit (C5).
  * **Folds below 95%.** One LTT fold per system came in just under 95% on its test fold.
    With δ = 0.05 per fold, about one in 20 is expected, and these certificates are
    approximate (B2).

**Z3: learned combiner.**
* The NLL-chosen AniFA weight averaged 0.10 (median 0.075, range 0-0.35): the combiner
  leans heavily on Ilhan & Serbes.
* Accuracy 90.63% vs P's 90.66%: −0.03 pts, t −0.07, p 0.94. Better in 2 of 4 repeats.
  McNemar b/c per repeat: 46/57, 58/48, 52/51, 59/63.
* **Decision:** not ≥ +0.5 pt, so **no secondary combiner in E**.
* **Answer to the audit question (C1):** a learned combiner fitted on held-out
  early-stopping predictions does not beat equal weights on SMIDS.

### 2026-10-13 - SYSTEMS FIXED (by the rules above; nothing else changes)

Recorded in `results/method/x95b/systems_fixed.json`:

* **Base B (HuSHeM, Session C screen):** AniFA + Kılıç-SVM-8 + Ilhan-8, i.e. G2.
* **T\* (SMIDS, Session E):** AniFA + Kılıç-SVM-8 + Ilhan-plain.
* **Z3's secondary:** none.

### 2026-10-13 - Provenance of the zero-GPU results, and the GPU code

**Order of commits:**
1. Pre-registration: `571fb52`.
2. Pins, refits, C0 and Z1-Z3 computed.
3. GPU and analysis code: `5d0ac32`, committed before any GPU session, as §7 requires.

**Re-run check.**
* The refits ran from `571fb52`. Their meta files say `-dirty` because the GPU code was
  being written while they ran; the refit process had loaded its modules at start.
* Every zero-GPU stage was re-run from the clean commit `5d0ac32` (pin, refit from the
  per-fold checkpoints, C0, Z1, Z2/Z3). All outputs (pins, predictions, screen tables and
  JSONs) are **byte-identical**.
* The only difference is the `code_commit` field of the three refit meta files, now
  `5d0ac32`.
* The refit code paths (`classify`, `experiment`, `gscreen92`, `leakage`, `features`) did
  not change between the two commits. `heldout95b` only gained `calib_split`, which the
  refits do not use.

**Test isolation incident (no result affected).**
* While the Session E smoke test was being written, a test called `monkeypatch.undo()`,
  which also undid the fixture's project-root redirection.
* It then wrote a synthetic `results/method/x95b/mask_qa.json` (`{"dilate": true}`) into the
  real repository at 01:08, and failed.
* The file was deleted before the real mask check was run, and the test was fixed: a scoped
  patch, plus an assertion that the project root stays inside the test project.
* The committed `mask_qa.json` is the real decision above.

**Next.** Sessions C and E can run now; Session D only if C promotes a member. See
`notebooks/gpu_95b_runbook.md`.

### 2026-10-13 - Session C and the N screen (§6): N2 promoted to set B

**Session C** (Kaggle T4; `x95b_session_c.zip`). Checked before any analysis by
`scripts/nscreen_95b.py`, all passed:
* both members on the pinned `seeds20251005-20251009` hash;
* 25 folds each, purged;
* N2 initialised from SMIDS;
* N3 run with the committed mask decision (no dilation).

**Result** (`results/method/x95b/nscreen/nscreen.json`). Base B = G2 (92.31%, 16.6 errors per
repeat).

| | N alone | S_N = B + N | S_N − B | t-test p (Holm) | Repeats better | McNemar b/c per repeat | Yule's Q with AniFA / Kılıç / Ilhan | Oracle of the 4 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **N2** | **94.0%** | **93.33%** (14.4 errors per repeat) | **+1.02 pts** | 0.26 (0.52) | **5 / 5** | 3/0, 3/0, 2/1, 4/1, 2/1 | 0.86 / 0.86 / 0.92 | 97.6% |
| N3 | 87.0% | 92.49% (16.2) | +0.19 pts | 0.83 (0.83) | 3 / 5 | 2/3, 3/2, 0/1, 2/0, 3/2 | 0.83 / 0.88 / 0.90 | 96.1% |

* **Decision, as pre-registered:** N2 has the higher mean and meets the rule (+1.02 ≥ +1.0
  pt; better in 5 of 5 repeats). **N2 is promoted; Session D runs with N2.** Recorded in
  `nscreen/promotion.json`.
* **Not a claim:**
  * the test is not significant (power at +1 pt ≈ 0.09);
  * this partition was analysed before, and first looks have overshot by 0.5-0.8 pts;
  * S_N2's 14.4 errors per repeat is still above the 10.8 that 95% allows.
* **Approximate certificates** (clean early-stopping split): nothing certified in any fold,
  for B, S_N2 or S_N3, under LTT or SGR.

### 2026-10-14 - Session D: HuSHeM set B confirmation (§6) - 95% NOT reached

**Provenance** (checked before analysis):
* all three members on the set-B pin (`248e6a09…`), purged, 25 folds;
* commit `fb54104`, the given `EXPECTED_COMMIT`;
* scikit-learn 1.9.1; Tesla T4;
* N2's stage 1 has the same configuration hash as Session C (`088c819f6b`; identical sidecar);
* every prediction file has 1,080 rows, every image once per repeat, each row on its pinned
  fold, probabilities sum to 1, pred = argmax.

(N2's meta carries a `split_seed` field of 20251005. That is the function's default
argument; the folds come from the pin, whose hash matches.)

**AniFA on set B** (CPU, purged, `x95b-setB`): 87.1 ± 4.8%.

**Confirmatory analysis** (`scripts/confirm_95b.py setb` → `results/method/x95b/setB_confirmatory.json`):

| System (set B, 25 folds) | Accuracy | Errors per repeat |
| --- | --- | --- |
| AniFA | 87.15% | 27.8 |
| F1 (plain three-member pool) | 92.05% | 17.2 |
| B = G2 | 92.87% | 15.4 |
| **S\* = B + N2** | **93.98%** | **13.0** |

| Test | Δ pts | t | p | Holm p | Repeats better | McNemar b/c per repeat |
| --- | --- | --- | --- | --- | --- | --- |
| **H1 (primary): S\* vs F1** | +1.93 | 1.37 | **0.18** | - | 5 / 5 | 4/1, 11/4, 6/2, 5/0, 3/1 |
| S\* vs B | +1.11 | 0.85 | 0.40 | 0.40 | 3 / 5 | 4/0, 5/1, 0/0, 4/0, 2/2 |
| S\* vs AniFA | +6.84 | 2.72 | 0.012 | **0.024** | 5 / 5 | 20/1, 15/2, 17/2, 15/2, 15/1 |

* **95% check: not met.** S\* = 93.98%, 95% interval [90.3, 97.6], one-sided 95% lower
  bound 91.0%. That is 13.0 errors per repeat against the 10.8 that 95% allows.
* **Verdict, as pre-registered:**
  * H1 is not significant: S\*'s gain over F1 is not shown (expected power ≈ 0.2-0.5).
  * S\* is significantly more accurate than AniFA.
  * HuSHeM does not reach 95% at full coverage.
* **Approximate certificates** (clean early-stopping split): nothing certified in any of
  the 25 folds, for B or S\*, under LTT or SGR.

**Descriptive, not tested.** Members alone on set B:

| Member | Accuracy | Errors per repeat |
| --- | --- | --- |
| AniFA | 87.15% | 27.8 |
| Kılıç, plain | 86.23% | 29.8 |
| Kılıç, 8-view | 88.52% | 24.8 |
| Ilhan & Serbes, plain | 90.93% | 19.6 |
| Ilhan & Serbes, 8-view | 91.86% | 17.6 |
| **N2 alone** | **94.45%** | **12.0** |

* **N2 alone is more accurate than the pool S\*** (94.45 vs 93.98%). The same held on
  `x92-origA` (94.0 vs 93.33%).
* This is a post-hoc observation on the last unused HuSHeM partition. It cannot be
  confirmed without new data, and N2 alone was not a pre-registered system.

### 2026-10-14 - Session E: SMIDS certified-triage confirmation (§6) - PRIMARY SIGNIFICANT

**Provenance** (checked before analysis):
* both CNN members on the SMIDS set-B pin (`9be753e0…`), repeats 0-2, 15 folds each;
* 25% calibration split (seed base 20251030); stage 1 on HuSHeM;
* commit `9775ece` (no source changes between it and `fb54104`); scikit-learn 1.9.1;
  Tesla T4;
* every prediction file has 8,841 rows, each on its pinned fold, valid;
* **`confirm95b.anifa_cal` re-derived every fold's fit part F, calibration split C and
  early-stopping split, and asserted them equal to the indices Session E saved.**
* AniFA was fitted on F on CPU.

**System T\*** = AniFA + Kılıç-SVM-8 + Ilhan-plain (fixed 2026-10-13). Certificates fitted on
C (≈ 590 images), applied once to the test fold.

| System (15 folds) | **LTT certified coverage**: mean ± SD, median, min-max | LTT folds certifying nothing | LTT pooled accepted accuracy (folds < 95%) | SGR coverage: mean ± SD (folds certifying nothing) | Full-coverage accuracy |
| --- | --- | --- | --- | --- | --- |
| **T\*** | **81.7 ± 3.4%**, 81.7, 76.1-88.6 | **0** | **96.50%** (1: 94.72% at 83.4% coverage) | 69.6 ± 20.4% (1) | **91.09%** [89.7, 92.5] |
| AniFA alone | 52.3 ± 23.2%, 57.2, 0-74.4 | 2 | 96.65% (1) | 31.9 ± 21.3% (4) | 87.63% |
| F1 form (descriptive) | 80.4 ± 3.5%, 79.8, 73.7-86.2 | 0 | 96.48% (2) | 68.6 ± 20.3% (1) | 90.43% |
| G2 form (descriptive) | 82.3 ± 4.5%, 83.5, 69.8-89.6 | 0 | 96.38% (1) | 69.1 ± 20.8% (1) | 91.21% |

| Test | Δ pts | t | p | Holm p | Repeats better |
| --- | --- | --- | --- | --- | --- |
| **Primary: LTT certified coverage, T\* − AniFA** | **+29.4** | 2.37 | **0.033** | - | 3 / 3 |
| Full-coverage accuracy, T\* − AniFA | +3.46 | 7.87 | 1.7 × 10⁻⁶ | **3.3 × 10⁻⁶** | 3 / 3 |
| SGR certified coverage, T\* − AniFA | +37.6 | 2.71 | 0.017 | **0.017** | 3 / 3 |

**Verdict, as pre-registered.**
* **Primary: T\* certifies significantly more SMIDS cells than AniFA alone** (+29.4 pts,
  p = 0.033).
* **The triage form of 95% is reached on SMIDS.** On unseen folds, LTT certified ≥ 95%
  accepted accuracy (δ = 0.05 per fold) for 81.7% of cells on average (76.1-88.6%), with
  no fold certifying nothing.
* **Realised accepted accuracy** was 96.5% pooled. One of 15 folds came in at 94.7%; with
  δ = 0.05 per fold, about 0.75 such folds are expected.
* **Full coverage:** T\* reaches 91.1%. The 95% check is not met, and **no leakage alarm**
  (no system ≥ 95%).

**Per class** (true label, fold means, T\* under LTT):

| Class | Referred | Error among accepted cells | AniFA alone: referred / error among accepted |
| --- | --- | --- | --- |
| Normal | 18.5% | 3.6% | 51.6% / 2.9% |
| **Abnormal** | 25.8% | **5.8%** | 62.2% / 7.6% |
| Non-sperm | 10.7% | 1.5% | 29.2% / 1.1% |

* **The certificate is for all accepted cells together, not per class.** Accepted
  Abnormal cells average about 94.2% accuracy, below 95%. Any triage claim must say so.
* **Certifying each class separately** was not pre-registered. It would need about 590
  calibration images per class.

### 2026-10-14 - Corrections to earlier log entries (found by the critique of 13)

Earlier entries are not edited; corrections are recorded here.

* **The "within δ" argument (Z2 entry; Session E entry) was wrong.**
  * δ bounds the probability that the *population* accepted error exceeds 5%. It does not
    predict how many folds land below 95% on realised accuracy.
  * The Session E fold r1f1 (466/492 = 94.7%) is consistent with test-sampling noise: at a
    true error of exactly 5%, 26 or more errors in 492 occur with probability ≈ 0.41.
  * The same applies to the Z2 folds at 94.46% and 94.96%. Neither is evidence about δ.
* **Session E calibration splits** had 581-585 images per fold, not "≈ 590" (twin purging and
  stratification).
* **"Accepted Abnormal cells average about 94.2%" (Session E entry)** is a point estimate:
  pooled 2,039/2,165 = 94.18%; fold range 89.9-97.2%; 9 of 15 folds below 95%; corrected-t
  95% interval of the fold mean 91.8-96.7%.
* **C0a.** "The leak barely moved AniFA's certificate (−0.2 pts)" holds for SGR only. Under
  LTT it moved 47.6 → 44.3%.

### 2026-10-14 - EXPLORATORY: class-conditional certificate on Session E's (opened) splits

**What was run.**
* Code: `classcond95b.py`, `scripts/classcond_95b.py`; results in `results/method/x95b/classcond/`.
* T\* is exactly as confirmed. The script first asserts that it reproduces every fold's
  confirmed marginal LTT coverage.
* **Rule:** LTT (α = 0.05, grid 0.95 → 0.50) run separately on the calibration images of each
  *predicted* class.
  * union bound: δ/3 per class (simultaneous guarantee);
  * sensitivity variant: δ per class.

**Results** (15 folds):

| Rule | Overall coverage | Predicted Normal | Predicted Abnormal | Predicted Non-sperm |
| --- | --- | --- | --- | --- |
| Union bound | 31.6 ± 4.3% | 3.2% coverage, 14 folds certify nothing | **0.0%, 15 folds certify nothing** | 93.9% |
| δ per class | 36.2% | 13.8%, 12 folds certify nothing | **0.0%, 15 folds certify nothing** | 96.7% |

Pooled accepted accuracy: 98.5% (union bound), 97.9% (δ per class).

**Diagnosis.**
* About 191 calibration images per fold are predicted Abnormal, of which only about 39 reach
  λ = 0.95 (80 error-free needed at δ/3).
* Testing each λ alone certifies Abnormal in 1 of 15 folds (λ 0.89).

**Planning simulation** (resampling Session E's test predictions; probability that a fold
certifies Abnormal at 95%):

| Calibration split | Grid start 0.95 | Grid start 0.85 |
| --- | --- | --- |
| 25% | 0.00 | 0.04 |
| 40% | 0.01 | 0.05 |
| 50% | 0.09 | 0.06 |

At a 90% per-class target (25% split, grid start 0.85), the probability is 0.60, with 43% of
predicted-Abnormal images accepted.

**Reading.** A per-class 95% certificate for Abnormal is not attainable with this classifier
at SMIDS's size.

**Repeats 3-4.** `smids/seeds20251030-34` repeats 3-4 are still unused (no output contains
them). A draft pre-registration for using them is in
`docs/method/proposals/classcond_preregistration_DRAFT.md`. It is **not committed**; the
adviser decides.

### 2026-10-15 - Planning figures reconciled; members alone (descriptive)

Prompted by the read-only critique of `14_adviser_update_95b.md`.

**Class-conditional planning simulation, one run** (`scripts/classcond_power_95b.py` →
`results/method/x95b/classcond/planning_simulation.json`; seed 7, 600 calibration draws of 583
images from Session E's opened test predictions, models held fixed, fold dependence ignored,
so optimistic):

| Per-class target (δ/3, grid 0.85 → 0.50) | Fold certifies Abnormal | Predicted-Abnormal coverage: mean with zeros (when certified) | Overall coverage | Power, 10 folds: bar 0 / bar 20% |
| --- | --- | --- | --- | --- |
| 95% | 0.03 | 1.9% (64%) | 32% | 0.00 / 0.00 |
| 90% | **0.64** | **47%** (74%) | 72% | **0.73** / **0.24** |

* The 2026-10-14 entry's "0.60, with 43% of predicted-Abnormal images accepted" came from a
  separate run with other draws. The figures above replace it; the committed script is the
  reference. The table of the 2026-10-14 entry (0.00-0.09) also came from separate runs and
  varies by about ±0.01-0.04 between runs; its reading does not change.

**Each SMIDS member alone on Session E's folds** (`scripts/members_95b.py` →
`results/method/x95b/smidsB_members.csv`; same calibration splits and LTT rule; not a
pre-registered test):

| System | LTT certified coverage (folds certifying nothing) | Full-coverage accuracy |
| --- | --- | --- |
| AniFA | 52.3% (2) | 87.63% |
| Kılıç-SVM-8 | 56.2% (4) | 90.82% |
| Ilhan & Serbes, plain | 73.4% (0) | 90.31% |
| Ilhan & Serbes, 8-view | 80.1% (0) | 90.86% |
| **T\*** | **81.7% (0)** | **91.09%** |

* Most of T\*'s +29.4 pts over AniFA is available from Ilhan & Serbes alone (8-view: 80.1%).
  Pooling vs the best single member was not tested.

**GPU hours used** (not logged by the sessions; from the first and last output timestamps in
the Kaggle zips, so lower bounds): C ≥ 1.0 h, D ≥ 2.7 h, E ≥ 7.7 h; together ≥ 11.4 of the
16 approved T4 hours.

### 2026-10-16 - Researcher's decisions (pending the adviser's sign-off); round closed

**Decisions.**
1. **No further experiments in this round.**
2. **The class-conditional confirmation is not run.** At 95% per class its power is ≈ 0, and
   it would spend SMIDS's last unused partition. The draft
   (`proposals/classcond_preregistration_DRAFT.md`) stays uncommitted, and repeats 3-4 of
   `smids/seeds20251030-34` stay unused.
3. **The SMIDS triage claim is a property of the certified rule, not a fusion advantage.**
   Ilhan & Serbes 8-view alone certified 80.1% against T\*'s 81.7% on the same folds
   (descriptive, 2026-10-15 entry), and the pool vs its best single member was not tested.
4. **External validation of N2 alone is future work, with no new runs.**

**Descriptive breakdown added to the exploratory class-conditional analysis.**
`classcond95b.certify_classcond` and `scripts/classcond_95b.py` now also record accepted
images by true × predicted label (`acc_true{t}_pred{c}`; pooled in `classcond_summary.json`).
All earlier columns and values are unchanged (checked). True Abnormal images accepted,
pooled over 15 folds:

| Rule | Accepted | as Normal | as Non-sperm | Correct |
| --- | --- | --- | --- | --- |
| Union bound, δ/3 | 32 | 3 | 29 | 0 |
| δ per class | 53 | 10 | 43 | 0 |

* All are wrong by construction, because no predicted-Abnormal image was accepted.
* Most went to Non-sperm, where they would be discarded with no review.
* This is recorded as a limitation (`13_results_95b.md` §6).

### 2026-10-16 - Limitation stated for the confirmed rule; draft moved out of the repository

* **Limitation, confirmed rule** (`13_results_95b.md` §6, `14_adviser_update_95b.md` §3).
  Under the confirmed marginal LTT rule, 126 true Abnormal images were accepted wrongly,
  pooled over 15 folds (8.4 per fold): 110 as Normal and 16 as Non-sperm. It is reported
  first, beside the exploratory class-conditional figures above (32 and 53). Each figure is
  labelled with its rule. These are the Session E numbers already in 13 §1; nothing was
  recomputed.
* **Draft pre-registration moved.** `classcond_preregistration_DRAFT.md`, never committed,
  was moved unchanged (same SHA-256, `21257e1e…`) to `~/Documents/sperm-triage-drafts/`, outside
  the repository. It stays unregistered. `proposals/README.md` records where it is. The
  earlier log entries that name its old path are left as written.
* **Repository hygiene.** `.claude/`, `.cursor/`, `.kiro/` and `CLAUDE.md` are git-ignored.
  From now on, files are staged by name; `git add -A` is not used in this repository.
