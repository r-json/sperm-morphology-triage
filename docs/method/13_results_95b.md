# The 95b push - results (branch `exp/95-push`)

This document answers the 95b brief.

* **Internal target.** ≥ 95% accuracy, at full coverage or as certified triage. It is an
  adviser target, not manuscript text.
* **Sources.**
  * Audit: `11_audit_95.md`.
  * Pre-registration and dated log: `12_experiments_95b.md`. Every rule was committed before
    the 95b number it governs. The one exception is the C0a reproduction check's
    tolerance, fixed after the check stopped on rounding; this is disclosed in 12, and no
    analysis changed.
  * The screens reused partitions analysed in earlier pushes; only the confirmations used
    unused pins.
* **Code.**
  * `src/spermtriage/method/`: `heldout95b.py`, `screen95b.py`, `gpu95b.py`,
    `mask_member.py`, `confirm95b.py`, `classcond95b.py`;
  * `evaluation/selective.py` (`ltt_fixed_sequence`);
  * scripts `*_95b.py`;
  * notebooks `kaggle_95b_session_{c,d,e}.ipynb`.
* **Results.** `results/method/x95b*/` and `results/method/heldout/`.
* **Revision of 2026-10-14.** After a read-only critique (§8), wording that claimed more
  than its test was corrected, missing comparisons were added, and one wrong argument was
  replaced. No number changed.
* **Revision of 2026-10-16.** The SMIDS triage result is stated as a property of the
  certified rule, not a fusion advantage (§1, §5). The Abnormal limitation of the
  class-conditional rule is stated (§6). The researcher's decisions, pending the adviser's
  sign-off, are in §7.

## 1. Answer

| | HuSHeM (216 images) | SMIDS (2,947 images) |
| --- | --- | --- |
| **≥ 95% at full coverage?** | **Not reached.** S\* = 93.98%, 13.0 errors per repeat (95% allows 10.8). The 95% interval [90.3, 97.6] does not exclude 95%; the pre-registered one-sided lower bound is 91.0% | **No.** T\* = 91.09%, 95% interval [89.7, 92.5]. No leakage alarm |
| **≥ 95% as certified triage?** | **Not certifiable with a per-fold held-out calibration split.** 25-26 clean held-out images per fold (test folds have 43-44), against ≥ 59 error-free accepted images for LTT (≥ 90 for SGR at this size). Nothing certified in any fold. Cross-fitted designs were not tried | **Yes, for all classes together; not per class** (accepted true-Abnormal images: 94.2%). LTT certifies a threshold in every fold (δ = 0.05 per fold). At that threshold T\* accepted 81.7% of test images on average (SD 3.4 over 15 folds; range 76.1-88.6; 95% interval for the mean ≈ 77.6-85.7) and referred the rest to an expert. Pooled accuracy on accepted images: 96.5% (descriptive). **This is a property of the certified rule, not a fusion advantage:** Ilhan & Serbes 8-view alone certified 80.1% on the same folds (descriptive), and the pool vs its best single member was not tested (§5) |
| Pre-registered primary test | S\* vs F1 on set B (F1 = 92.05%): +1.93 pts, p = 0.18. **Not significant** | LTT certified coverage, T\* − AniFA alone on the same folds and calibration splits: **+29.4 pts** (95% interval ≈ +2.8 to +56; median +22.1; T\* ahead in 15 of 15 folds), **p = 0.033** |
| Pre-registered secondary tests (Holm) | S\* vs B: +1.11 pts, p 0.40. S\* vs AniFA: +6.84 pts, Holm p 0.024 | Full-coverage accuracy T\* vs AniFA: +3.46 pts, Holm p 3.3 × 10⁻⁶. SGR coverage T\* vs AniFA: +37.6 pts, Holm p 0.017 |
| Same folds, descriptive | F1 92.05%; B (G2) 92.87%; N2 alone 94.45% (post-hoc, §5) | AniFA: LTT 52.3% (2 folds certify nothing), SGR 31.9%. T\*: SGR 69.6% (1 fold certifies nothing). F1 form: LTT 80.4%, accuracy 90.43%. G2 form: LTT 82.3%, accuracy 91.21%. Ilhan & Serbes alone: 8-view LTT 80.1%, accuracy 90.86%; plain LTT 73.4%, accuracy 90.31% |

**Earlier figures** (other folds and protocols; not comparable with the row above):
* HuSHeM: F1 91.5% and G2 92.2% on set A.
* SMIDS: F1 91.2% on `kaggle-v1` repeats 2-5, members unpurged and trained on 100% of each
  training fold.
* SMIDS certificates: AniFA 34.5% (SGR, 20% split, 95%-push folds), corrected to 34.3%
  (C0a); LTT on the same split 44.3%.

### What the SMIDS certificate means, and does not mean

* **It is a statistical guarantee from Learn-then-Test, not regulatory or clinical
  certification.**
* **What it guarantees.** For each fold, with that fold's models held fixed: with
  probability ≥ 0.95 over the random draw of the calibration split C, the *expected* error
  rate among accepted images from C's distribution is ≤ 5%.
* **What it does not bound.** The realised accuracy of any particular batch. It also gives
  no per-image confidence.
* **Scope.**
  * It covers all three classes together, at SMIDS's roughly equal class mix. A sample with
    more Abnormal cells would see more referrals and lower accepted accuracy.
  * It assumes new images are exchangeable with C: same centre, stain, optics, cropping and
    class mix.
  * "Correct" means agreeing with SMIDS's own labels.
* **"Images", not "cells".** About a third of SMIDS images are Non-sperm objects.

### Per class (true label; T\* under LTT, 15 folds; descriptive)

| True class | Referred | Accuracy of accepted images: pooled (fold range) | Folds below 95% | 95% interval of the fold mean |
| --- | --- | --- | --- | --- |
| Normal | 18.5% | 96.4% = 2,360/2,449 (92.2-100) | 1 / 15 | 94.1-98.6% |
| **Abnormal** | 25.8% | **94.2% = 2,039/2,165 (89.9-97.2)** | **9 / 15** | 91.8-96.7% |
| Non-sperm | 10.7% | 98.5% = 2,570/2,608 (96.0-99.4) | 0 / 15 | 97.5-99.6% |

**Where the accepted errors go** (pooled, 15 folds; rows are true labels, columns predicted):

| | Predicted Normal | Predicted Abnormal | Predicted Non-sperm |
| --- | --- | --- | --- |
| True Normal | 2,360 | 87 | 2 |
| True Abnormal | **110** | 2,039 | 16 |
| True Non-sperm | 3 | 35 | 2,570 |

**Workload per test fold** (about 589 images):
* about 108 referred to the expert: 37 Normal, **50 Abnormal**, 21 Non-sperm;
* about 482 accepted, of which about 17 are wrong and seen by nobody. About 8 of those are
  true Abnormal cells, mostly accepted as Normal.

**Two consequences for a reader:**
* Because referral rates differ by class, the accepted images over-represent Normal. A "%
  normal forms" estimate from accepted images alone is biased unless the referred images
  are read by an expert.
* 89.3% of Non-sperm objects are discarded with no review.

**Class-conditional certification was explored and is not feasible at this data size**
(exploratory, §6). It also does not protect true Abnormal images: those it accepted came in
under other labels and were all wrong (§6).

## 2. Everything tried

Every step was pre-registered. Screens on analysed folds are not claims.

| ID | What | Data | Status | Result | Decision |
| --- | --- | --- | --- | --- | --- |
| C0a | AniFA's 95%-push SMIDS certificate, after dropping calibration images with a near-duplicate in the fit part | saved predictions | correction | SGR 34.5 → **34.3%**; LTT 47.6 → 44.3% | Correction recorded |
| C0b/c | H12 acceptance; tie-aware coverage at 95% | saved | check | no change (1 of 41 coverage values moved by 0.007 pts) | - |
| Z1 | Kılıç's own head instead of its in-sample SVM (8-view) | HuSHeM `x92-origA` + set A | screen | +0.19 / +0.27 pts (mean +0.23 < +0.5) | Keep the SVM |
| Z2 | SMIDS score form, 8-view vs plain | SMIDS Session B (20 folds); two-member pool, no Kılıç; approximate certificates | screen | LTT 73.7 vs 75.2% (p 0.87) | Plain. On Session E the rejected form (G2 form) gave 82.3% vs T\*'s 81.7% (descriptive): the choice made no material difference |
| Z3 | Learned combiner on the early-stopping split | same | screen | −0.03 pts (p 0.94) | Not used |
| N2 | DINOv2 ViT-B/14 fine-tuned on canonical views after a stage 1 on SMIDS | HuSHeM `x92-origA` | screen | member 93.98%; pool 93.33% vs B 92.31% (+1.02 pts; 5/5 repeats; p 0.26, Holm 0.52) | **Promoted to set B**, knife-edge (bar +1.0) |
| N3 | Mask-guided two-stream ResNet-18 | same | screen | member 87.0%; pool +0.19 pts | Not promoted |
| D | HuSHeM set B, S\* = B + N2 | set B (25 folds) | confirmatory | 93.98%; vs F1 +1.93 pts, p 0.18 | 95% not reached |
| D′ | Replication of N2's promotion: S\* vs B on set B | set B | confirmatory (secondary) | +1.11 pts, p 0.40; better in 3 of 5 repeats (2 tied) | Would not meet the promotion rule again |
| E | SMIDS certified triage of T\*, 25% calibration split | SMIDS set B (15 folds) | confirmatory | LTT 81.7% vs AniFA 52.3%, p 0.033 | **Triage 95% reached for all classes together; not per class.** A property of the certified rule, not a fusion advantage (§5) |
| CC | Class-conditional LTT (per predicted class) | Session E splits (opened) | exploratory | Abnormal never certified (§6) | No pre-registration proposed as designed |

**Not run** (reasons in `12_experiments_95b.md`):
* ViT-B without transfer; SigLIP2;
* re-training the replicated members with a fixed CBAM initialisation or a longer budget;
* noise-robust losses;
* per-fold self-supervised pretraining;
* HuSHeM certification through inner cross-fitting.

## 3. The systems, written out

**Members, for an image x** (as in `09_results_92.md` §3.2):
* p_A: AniFA.
* p_K⁸: Kılıç full, with its Platt-SVM probabilities averaged over the 8 dihedral views.
* p_I: Ilhan & Serbes. p_I⁸ averages each network's softmax over the 8 views first.
* p_N2⁸: DINOv2 ViT-B/14, fine-tuned per fold on AniFA's 8 anchored canonical views after a
  stage 1 on all of SMIDS, with its softmax averaged over the 8 views.

**Systems:**
* **S\*** (HuSHeM) = ¼ [p_A + p_K⁸ + p_I⁸ + p_N2⁸]; prediction = argmax.
* **T\*** (SMIDS) = ⅓ [p_A + p_K⁸ + p_I]; prediction = argmax.

**Why S\* and T\* differ.**
* **N2.**
  * T\* was fixed on 2026-10-13 (`9775ece`), and Session E ran at that commit. N2 was
    screened and promoted only afterwards, and only on HuSHeM (`fb54104`).
  * N2's stage 1 used all of SMIDS, so as built it cannot be evaluated on SMIDS without
    leakage.
* **Ilhan & Serbes form.** 8-view in S\* (G2), plain in T\* (Z2: a near-tie decided on
  approximate certificates).
* **Shared core:** AniFA + Kılıç-SVM-8 + Ilhan & Serbes.
* **Only the G2 form has numbers on both datasets:** HuSHeM set B 92.87% (system B; it
  appears in a pre-registered secondary test); SMIDS LTT 82.3%, accuracy 91.21%
  (descriptive).

**T\*'s certified rule** (refer-to-expert):
* Score s(x) = max_c T\*(c | x).
* Accept iff s(x) ≥ λ̂, where λ̂ comes from Learn-then-Test fixed-sequence testing:
  * on λ = 0.95, 0.94, …, 0.50;
  * fitted on a calibration split C (25% of the training fold; 581-585 images) that no
    training or stopping step saw, and that has no near-duplicate in any member's training
    data;
  * each λ is tested with p = BinomCDF(errors(λ); n(λ), 0.05) ≤ 0.05;
  * the scan stops at the first λ that fails.
* Guarantee: as in §1.
* On SMIDS set B, λ̂ was 0.69-0.83 (median 0.75).

**Cost per image** (CPU: AMD Ryzen 5 3450U, 4 threads; sum over members):
* S\* ≈ 11.4 s: 6.1 s measured for the G2 members, plus ≈ 5.3 s *estimated* for N2's 8
  ViT-B/14 views. N2 has not been timed.
* T\* ≈ 3.5 s: AniFA 1.6 + Kılıç 8-view 1.2 + Ilhan & Serbes plain 0.7.

## 4. How the final systems were chosen (for the paper)

Each step followed a rule written before its 95b numbers were computed.

1. **Audit.** `11_audit_95.md` found the early-stopping splits re-derivable and the
   calibration twins.
2. **Pre-registration.** All candidates, rules and tests were committed before computing
   (`571fb52`).
   * The LTT grid start (0.95, instead of the adviser's example 0.99) was chosen then, from a
     planning simulation on already-analysed out-of-fold predictions (audit, Appendix B).
     No 95b calibration prediction existed yet.
3. **Zero-GPU screens on already-analysed folds** fixed the member forms:
   * Kılıç keeps its SVM (Z1);
   * Ilhan & Serbes enters SMIDS plain (Z2);
   * no learned combiner (Z3).

   Committed as "systems fixed" before any GPU session (`9775ece`).
4. **GPU screen of two new members** on an already-analysed HuSHeM partition. N2 met the
   promotion bar (+1.02 ≥ +1.0 pt, 5/5 repeats); N3 did not. Promotion was committed before
   Session D (`fb54104`).
5. **Confirmations on pins never used for their dataset, opened once.** Both are new
   partitions of images used throughout the project, not new images:
   * HuSHeM set B (`seeds20251030-34`);
   * SMIDS `seeds20251030-34`, repeats 0-2. Repeats 3-4 remain unused.

## 5. Caveats

* **Reused images.**
  * HuSHeM set B is a new partition of the same 216 images. HuSHeM has no unused partition
    left.
  * SMIDS set B is likewise a new partition of the same 2,947 images used to develop every
    member and T\*'s form. LTT strictly needs a score function chosen independently of C.
    The departure here is small, because the three candidate forms certified 80.4-82.3% on
    the same folds.
* **N2 alone (post-hoc).**
  * N2 alone was numerically ahead of the pool: 94.45 vs 93.98% on set B, 12.0 vs 13.0
    errors per repeat (about one image). On `x92-origA`, its screening partition, it was
    93.98 vs 93.33%.
  * This was not tested. The two partitions share the same 216 images. Dilution by weaker
    members is one possible explanation, also untested.
  * N2 alone was never a pre-registered system. No further HuSHeM test will be run on it;
    confirming it needs external data (§7).
  * Even N2 alone makes 12.0 errors per repeat, above the 10.8 that 95% allows.
  * Note: N2 alone on `x92-origA` and S\* on set B both come to 93.98097%. This was checked:
    both have 65 errors, 13 of them in the 44-image folds. It is not a copy error.
* **The certificate.** Its meaning and limits are in §1. Agreement between laboratories on
  sperm morphology is reported to be low (unverified; `11_audit_95.md` §C4), so "95%
  accurate" means agreement with SMIDS's labels.
* **One SMIDS fold of 15 came in at 94.7%** realised accepted accuracy (466/492). This is
  consistent with test-sampling noise: even at a true error rate of exactly 5%, 26 or more
  errors in 492 images happen about 41% of the time. It is not evidence that the
  certificate failed; LTT bounds the population error rate, not a fold's realised accuracy.
  (`12_experiments_95b.md` gave a wrong δ-based argument here; corrected in a dated entry.)
* **75% training.** The SMIDS members were trained on 75% of each training fold, the rest
  being calibration. T\*'s 91.09% is for those models. Do not set it beside F1's 91.2%
  (100% training, other folds, unpurged).
* **Comparator.** The primary test is against AniFA alone, the weakest member. It shows
  that the pool certifies more than AniFA; it does not test the 95b member choices. T\* was
  +1.3 pts over the F1 form (descriptive).
* **Best single member (descriptive, added 2026-10-15; `scripts/members_95b.py` →
  `smidsB_members.csv`).** On the same folds and calibration splits, LTT certified coverage
  alone was AniFA 52.3%, Kılıç-SVM-8 56.2%, Ilhan & Serbes plain 73.4% and **Ilhan & Serbes
  8-view 80.1%** (no fold certifying nothing), against T\*'s 81.7%. Most of the +29.4 pts
  over AniFA is therefore available from Ilhan & Serbes alone; pooling vs the best single
  member was not tested. **The claim for the paper is therefore a certified triage rule,
  not that fusion certifies more.**
* **Not clinical validation.** This is research software, not a diagnostic device. The
  desktop application runs the main study's MobileNetV3, and no 95b result applies to it.
  Another laboratory would need at least an expert-labelled calibration split of its own and
  a prospective evaluation. Recalibrating alone does not validate the system.
* **Approximate certificates** (on early-stopping splits) appear only in the screens and are
  labelled as such. Every certified claim above comes from Session E's untouched
  calibration splits.

## 6. Exploratory: class-conditional certificate (SMIDS; Session E splits, already opened)

**Rule.** The same LTT (α = 0.05, grid 0.95 → 0.50), run separately on the calibration
images of each *predicted* class. A test image is accepted if it passes its own predicted
class's threshold.
* **Union bound:** δ/3 per class, so all three classes hold simultaneously with probability
  ≥ 0.95.
* **Sensitivity variant:** δ per class.

The guarantee concerns accepted images with a given *predicted* label, not a given true
label. Results are in `results/method/x95b/classcond/`; the code is `classcond95b.py`.

| Rule (15 folds) | Overall coverage | Predicted Normal: coverage (folds certifying nothing) | Predicted Abnormal | Predicted Non-sperm | Pooled accepted accuracy |
| --- | --- | --- | --- | --- | --- |
| Marginal LTT (confirmed) | 81.7% | 80.2% (0) | 74.8% (0) | 90.1% (0) | 96.5% |
| Class-conditional, union bound | 31.6% | 3.2% (14) | **0.0% (15)** | 93.9% (0) | 98.5% |
| Class-conditional, δ per class | 36.2% | 13.8% (12) | **0.0% (15)** | 96.7% (0) | 97.9% |

**Why Abnormal never certifies.**
* Each fold has about 191 calibration images predicted Abnormal. Only about 39 of them reach
  λ = 0.95, fewer than the 80 error-free images needed at δ/3.
* Even testing each λ alone, without the fixed sequence, Abnormal certifies in 1 of 15
  folds.
* A planning simulation that resamples Session E's test predictions gives the probability
  that a fold certifies Abnormal at 95%:

  | Calibration split | Grid start 0.95 | Grid start 0.85 |
  | --- | --- | --- |
  | 25% | 0.00 | 0.04 |
  | 50% | 0.09 | 0.06 |

* At a 90% per-class target, with a 25% split and grid start 0.85: 0.64 per fold; mean
  predicted-Abnormal coverage 47% counting folds that certify nothing as 0 (74% in folds
  that certify); overall coverage 72%.
* The simulation holds the models fixed (so the 50% row assumes models trained on 50% score
  like those trained on 75%) and ignores fold dependence: every figure is optimistic. The
  90% figures were reconciled on 2026-10-15 in one run (`scripts/classcond_power_95b.py` →
  `classcond/planning_simulation.json`); an earlier separate run gave 0.60 and 43%.

**Limitation: true Abnormal images accepted under another label** (descriptive; true
Abnormal images, 2,916 in all, pooled over 15 folds; accepted images by true × predicted
label are in `classcond_summary.json`):

| Rule | Accepted | Wrong, as Normal | Wrong, as Non-sperm | Wrong in total (per fold) |
| --- | --- | --- | --- | --- |
| **Marginal LTT (confirmed; the rule the paper claims)** | 2,165 | **110** | 16 | **126 (8.4)** |
| Class-conditional, union bound δ/3 (exploratory) | 32 | 3 | 29 | 32 (2.1) |
| Class-conditional, δ per class (exploratory) | 53 | 10 | 43 | 53 (3.5) |

* **Confirmed rule.** 126 true Abnormal images were accepted wrongly, 110 of them as Normal
  (about 7 per fold). They are half of all 253 wrongly accepted images, and no one reviews
  them. Abnormal cells passed as Normal is the failure that matters most for triage, and
  it pushes a "% normal forms" figure upward.
* **Exploratory class-conditional rule.** Every accepted true-Abnormal image is wrong by
  construction: no predicted-Abnormal image was accepted, so a true Abnormal image can only
  be accepted under another label. Most went to Non-sperm (union bound: 29, above that
  fold's Non-sperm threshold, median 0.67), where they would be discarded with no review;
  a few went to Normal (union bound: 3, above that fold's Normal threshold, median 0.93).
  A per-*predicted*-label guarantee says nothing about the true class.
* Both belong in the paper as limitations; the confirmed-rule figures come first.

**Conclusion.** A per-class 95% certificate for Abnormal is not attainable with this
classifier and SMIDS's size. A draft pre-registration is in
`~/Documents/sperm-triage-drafts/classcond_preregistration_DRAFT.md`, outside the repository.
It is unregistered, and the researcher's suggested default is not to run it (§7).

## 7. Open options and decisions

See `14_adviser_update_95b.md`. The researcher's decisions of 2026-10-16, pending the
adviser's sign-off:
* **No further experiments in this round.**
* **Class-conditional confirmation: not run.** At 95% per class its power is ≈ 0, and it
  would spend SMIDS's last unused partition. The draft is kept outside the repository,
  unregistered (`proposals/README.md` says where), and repeats 3-4 of
  `smids/seeds20251030-34` stay unused.
* **External validation of N2 alone: future work, with no new runs.** No candidate dataset
  is a clean match (14, annex).

Still open for the adviser:
* **Expert review** of the SMIDS label-noise cases and the 40-error taxonomy (brief §7.5).
* **Which system is "the method"** for the paper; the comparator; the deployment cost; the
  application/method mismatch.

## 8. Checks run on this document (2026-10-14)

* **Five-minds debate step**: five read-only critics (devil's advocate, data analyst,
  pragmatist, user advocate, innovator).
  * They confirmed every number in §1-§5 against the result files.
  * They flagged:
    * certificate semantics stated too strongly;
    * a wrong δ-based argument for the 94.7% fold;
    * a "previous best" row that mixed protocols;
    * missing same-fold comparators and secondary tests;
    * the missing replication of N2's promotion (D′);
    * an understated per-class weakness;
    * no SMIDS reuse caveat;
    * a causal reading of the N2-alone observation;
    * "at most 43" (wrong count);
    * missing reproducibility notes.

    All were fixed above.
* **Independent recomputation** from the raw prediction files, without the analysis
  modules, reproduced set B exactly: F1 92.0486%, B 92.8732%, S\* 93.9810%, N2 alone
  94.4461%. It also produced the per-class counts and error directions above. The
  class-conditional script reproduced every SMIDS fold's confirmed marginal coverage
  (asserted).
* **The built-in code review could not run.** Its file reads were declined in two attempts,
  so it reviewed nothing. A manual review of the code paths behind the reported numbers
  (`confirm95b`, `screen95b`, `heldout95b`, `classcond95b`, `ltt_fixed_sequence`) found no
  error, and the two recomputations above agree with it.

## 9. Reproduce

**Commits.**

| Stage | Commit |
| --- | --- |
| Pre-registration | `571fb52` |
| GPU code | `5d0ac32` |
| Systems fixed | `9775ece` |
| Session C | ran at `9775ece` |
| Promotion | `fb54104` |
| Session D | ran at `fb54104` |
| Session E | ran at `9775ece` (no source change between it and `fb54104`) |
| Results | `a4127ed` and later |

Environment: scikit-learn 1.9.1, Tesla T4.

**Per-fold GPU outputs are git-ignored** (`results/**/_parts/`). They exist only in the
working tree and in the Kaggle zips `x95b_session_{c,d,e}.zip`. `confirm_95b.py` cannot run
without them.

| Folder | Size |
| --- | --- |
| `x95b-origA` | 1.5 MB |
| `x95b-setB` | 180 MB |
| `x95b-smidsB` | 370 MB |
| `x92-origA` and `x92-confirmA` (inputs to the screens) | 179 MB each |
| `v1-kaggle` (input to the screens) | 266 MB |

**Rerun, in order:**
1. `scripts/screen_95b.py {pin,refit,c0,z1,z23}`
2. `scripts/nscreen_95b.py`
3. `scripts/confirm_95b.py {setb,smids}`
4. `scripts/classcond_95b.py` (exploratory)
5. `scripts/members_95b.py` (descriptive) and `scripts/classcond_power_95b.py` (planning)
