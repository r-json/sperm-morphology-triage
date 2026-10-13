# The 95b push - results (branch `exp/95-push`)

This document answers the 95b brief.

* **Internal target.** ≥ 95% accuracy, at full coverage or as certified triage. It is an
  adviser target, not manuscript text.
* **Sources.** Audit `11_audit_95.md`. Pre-registration and running log
  `12_experiments_95b.md`; every rule was committed before the number it governs.
* **Code.**
  * `src/spermtriage/method/`: `heldout95b.py`, `screen95b.py`, `gpu95b.py`,
    `mask_member.py`, `confirm95b.py`;
  * `evaluation/selective.py` (`ltt_fixed_sequence`);
  * scripts `screen_95b.py`, `nscreen_95b.py`, `confirm_95b.py`, `mask_qa_95b.py`;
  * notebooks `kaggle_95b_session_{c,d,e}.ipynb`.
* **Results.** `results/method/x95b*/` and `results/method/heldout/`.

## 1. Answer

| | HuSHeM (216 images) | SMIDS (2,947 images) |
| --- | --- | --- |
| **≥ 95% at full coverage?** | **No.** S\* = 93.98% on set B (13.0 errors per repeat; 95% allows 10.8), 95% interval [90.3, 97.6] | **No.** T\* = 91.09% [89.7, 92.5]; no leakage alarm |
| **≥ 95% as certified triage?** | **Not certifiable.** At most 43 held-out images per fold, against the 59 error-free accepted images LTT needs (102 for SGR). Nothing certified in any fold | **Yes.** T\* certifies ≥ 95% accepted accuracy (LTT, δ = 0.05 per fold) for **81.7 ± 3.4%** of cells (76.1-88.6%, no fold at zero), on unseen folds. Realised accuracy on accepted cells: 96.5% |
| Pre-registered primary test | S\* vs F1: +1.93 pts, p = 0.18 (not significant) | Certified coverage, T\* − AniFA alone: **+29.4 pts, p = 0.033** |
| Previous best | F1 91.5% (set A); G2 92.2% (descriptive) | F1 91.2%; certified 34.3% (AniFA, corrected) |

**Per-class caveat for the SMIDS triage claim.** The certificate covers all accepted cells
together. Among accepted cells whose true label is Abnormal, the error rate averages 5.8%
(about 94.2% accuracy). Normal is 3.6% and Non-sperm 1.5%. Each class's referral rate:
Normal 18.5%, Abnormal 25.8%, Non-sperm 10.7%.

## 2. Everything tried (all pre-registered; failures included)

| ID | What | Data | Result | Decision |
| --- | --- | --- | --- | --- |
| C0a | AniFA's 95%-push SMIDS certificate, after dropping calibration images with a near-duplicate in the fit part | saved predictions | SGR 34.5 → **34.3%**; LTT 44.3% | Correction recorded |
| C0b | H12 accepting disagreements | saved | never happened | H12 stands |
| C0c | Tie-aware coverage at 95% | 92% report | 1 of 41 values changes by 0.007 pts | No change |
| Z1 | Kılıç's own head instead of its in-sample SVM (8-view) | HuSHeM `x92-origA` + set A | +0.19 / +0.27 pts (mean +0.23 < +0.5) | Keep the SVM |
| Z2 | Score form for the SMIDS certificate, 8-view vs plain | SMIDS Session B (20 folds) | LTT 73.7 vs 75.2% (p 0.87) | Plain |
| Z3 | Learned combiner on the early-stopping split | same | −0.03 pts (p 0.94) | Not used |
| N2 | DINOv2 ViT-B/14 fine-tuned on canonical views after a stage 1 on SMIDS | HuSHeM `x92-origA` | member 94.0%; pool 93.33% vs 92.31% (+1.02 pts, 5/5 repeats, p 0.26) | **Promoted to set B** |
| N3 | Mask-guided two-stream ResNet-18 | same | member 87.0%; pool +0.19 pts | Not promoted |
| D | HuSHeM set B confirmation of S\* = G2 + N2 | set B (25 folds) | 93.98%; vs F1 +1.93 pts, p 0.18 | 95% not reached |
| E | SMIDS certified triage of T\*, 25% calibration split | SMIDS set B (15 folds) | LTT 81.7% vs AniFA 52.3%, p 0.033 | **Triage 95% reached** |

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

**T\*'s certified rule** (refer-to-expert):
* Score s(x) = max_c T\*(c | x).
* Accept iff s(x) ≥ λ̂, where λ̂ comes from Learn-then-Test fixed-sequence testing:
  * on λ = 0.95, 0.94, …, 0.50;
  * fitted on a calibration split C (25% of the training fold) that no training or stopping
    step saw, with no near-duplicate in any member's training data;
  * each λ is tested with p = BinomCDF(errors(λ); n(λ), 0.05) ≤ 0.05;
  * the scan stops at the first λ that fails.
* With probability ≥ 0.95 over C, accepted cells are ≥ 95% accurate.
* On SMIDS set B, λ̂ was 0.69-0.83 (median 0.75).

**Cost per image** (CPU, sum over members):
* S\* ≈ 11.4 s: G2's 6.1 s plus N2's 8 ViT-B/14 views, ≈ 5.3 s. N2 was not timed; that
  figure is the 95% push's ViT-B estimate.
* T\* ≈ 3.5 s: AniFA 1.6 + Kılıç 8-view 1.2 + Ilhan & Serbes plain 0.7.

## 4. How the final systems were chosen (for the paper)

Every step below followed a rule written before its data were analysed.

1. **Audit.** `11_audit_95.md` found the early-stopping splits re-derivable and the
   calibration twins.
2. **Pre-registration.** All candidates, rules and tests were committed before computing:
   `571fb52`.
3. **Zero-GPU screens on already-analysed folds** fixed the member forms:
   * Kılıç keeps its SVM (Z1);
   * Ilhan & Serbes enters SMIDS plain (Z2);
   * no learned combiner (Z3).

   They were committed as "systems fixed" before any GPU session (`9775ece`).
4. **GPU screen of two new members** on an already-analysed HuSHeM partition. N2 met the
   promotion bar (+1.02 ≥ +1.0 pt, 5/5 repeats); N3 did not. Promotion was committed before
   Session D (`fb54104`).
5. **Confirmations on unused pins, opened once:**
   * HuSHeM set B (`seeds20251030-34`);
   * SMIDS `seeds20251030-34`, repeats 0-2.

## 5. Caveats

* **HuSHeM set B reuses the same 216 images,** re-partitioned. It is not new data. HuSHeM
  has no unused partition left.
* **N2 alone beat the pool on both HuSHeM partitions** (94.45 vs 93.98% on set B; 94.0 vs
  93.33% on `x92-origA`).
  * Equal-weight pooling with weaker members dilutes it.
  * This is post-hoc. N2 alone was never a pre-registered system, and confirming it needs
    new data.
  * Even N2 alone makes 12.0 errors per repeat, above the 10.8 that 95% allows.
* **The certificate.**
  * It is marginal over classes (§1).
  * It assumes the test cells are exchangeable with the calibration cells (same centre,
    stain and pipeline). A new laboratory needs a new calibration split.
  * Certified accuracy is measured against SMIDS's own labels. Inter-laboratory agreement on
    sperm morphology is low (reported κ 0.05-0.15; unverified, see `11_audit_95.md`).
* **The LTT grid start was changed** from the adviser's example (0.99) to 0.95. This was
  done before any calibration prediction existed, because pooled scores are rarely ≥ 0.99.
  It is disclosed in the pre-registration.
* **The SMIDS members were trained on 75% of each training fold** (the rest is calibration).
  The full-coverage 91.1% is for those models. The 92% push's F1 (91.2%) used 100%, on
  other folds, unpurged.
* **One SMIDS fold (of 15) came in at 94.7%** realised accepted accuracy. This is within
  δ = 0.05 per fold (≈ 0.75 such folds expected).
* **Approximate certificates** (on early-stopping splits) appear only in the screens and are
  labelled as such. Every certified claim above is from Session E's untouched calibration
  splits.

## 6. Open options (none started)

1. **A fresh HuSHeM test of N2 alone** against F1. It needs data never used for HuSHeM
   (e.g. another centre's heads with the same classes). All HuSHeM partitions are spent.
2. **Class-conditional certification on SMIDS** (e.g. Abnormal certified separately). It
   needs a pre-registration and probably a larger calibration split.
3. **Expert review of the SMIDS label-noise cases and of the 40-error taxonomy** (adviser
   decision list, item 5).
