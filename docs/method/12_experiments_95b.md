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
