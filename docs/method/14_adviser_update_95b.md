# Adviser update: the 95b push (2026-10-15; defaults added 2026-10-16)

**Internal:** the 95% target appears only in these method notes, never in manuscript text.
Details: `13_results_95b.md`; rules and log: `12_experiments_95b.md`. **Four decisions (§4);
the suggested defaults are mine, pending your sign-off. No further experiments are planned
in this round.**

## 1. Confirmed results against the pre-registered expectations

Run on fold partitions never used for their dataset: new partitions of the same images, not
new images. "Expected" is from `12` §8, written before any GPU run.

| Target | Expected | Result | Test |
| --- | --- | --- | --- |
| HuSHeM ≥ 95%, full coverage | ≈ 5% chance (1-15%) | **93.98%**, 13.0 errors per repeat (95% allows 10.8). **Not reached.** Interval [90.3, 97.6], one-sided bound 91.0%: contains both 95% and F1 | 95% is a point-estimate rule, not a test. H1 vs F1 (92.05%): +1.93 pts, p = 0.18, **n.s.** (planned power ≈ 0.22) |
| SMIDS ≥ 95%, full coverage | ≈ 1% chance | **91.09%** [89.7, 92.5]. **Not reached**; no leakage alarm | Secondary vs AniFA: +3.46 pts, Holm p 3.3 × 10⁻⁶ |
| SMIDS ≥ 95%, certified triage | 70-80% of images (AniFA ≈ 57%) | **Reached for all classes together, not per class:** 81.7% accepted (SD 3.4; 76.1-88.6), all 15 folds certified. A property of the certified rule, not a fusion advantage (§4.3) | Primary vs AniFA alone (52.3%), the weakest member: +29.4 pts (95% CI ≈ +2.8 to +56), **p = 0.033** |
| HuSHeM certified triage | 0% | 0% (≥ 59 error-free accepted images needed, 25-26 held out per fold; cross-fitting not tried) | Arithmetic |

## 2. The exact certified claim (SMIDS, system T\*)

**For each fold, with its models fixed: with probability ≥ 0.95 over the draw of its
calibration split, the accuracy of accepted images, on new images drawn like that split, is
≥ 95% for the three classes as a whole, not per class** (Learn-then-Test, fixed sequence,
α = δ = 0.05 per fold).

* It does not bound any one batch: one fold came in at 94.7% (466/492), consistent with
  sampling noise (P ≈ 0.41).
* It is approximate in one respect: T\*'s form was chosen on other partitions of the same
  2,947 images (the candidate forms certified 80.4-82.3%).
* It holds for images like SMIDS's (centre, stain, optics, cropping, class mix), and
  "accurate" means agreeing with SMIDS's labels. It is not clinical certification.

| Accepted accuracy (pooled, descriptive) | All | True Normal | True Abnormal | True Non-sperm |
| --- | --- | --- | --- | --- |
| Accuracy (folds of 15 below 95%) | 96.5% (1) | 96.4% (1) | **94.2% (9)** | 98.5% (0) |

Per fold of ≈ 589 images: ≈ 482 accepted (≈ 17 wrong), ≈ 108 referred.

## 3. The per-class caveat and the exploratory result

* **Abnormal is the weak spot** (confirmed rule; descriptive). Accepted true-Abnormal
  accuracy is 94.2%, and Abnormal is referred more often (25.8% vs 18.5%). A "% normal
  forms" figure from accepted images would read high; expert reading of referrals fixes the
  referral imbalance, not the accepted errors.
* **Exploratory, on Session E's opened splits.** A class-conditional LTT (one threshold per
  *predicted* class; same α and grid; δ/3 per class by the union bound, δ per class as a
  sensitivity check) certified **Abnormal in 0 of 15 folds** and predicted Normal in 1.
  Coverage fell to 31.6% (36.2%), mostly Non-sperm. About 191 calibration images per fold
  are predicted Abnormal; about 39 reach 0.95, where 80 error-free are needed.
* **Limitation: true Abnormal images accepted under another label** (pooled over 15 folds):
  * *Confirmed marginal rule (the one the paper claims):* 126 accepted wrongly (8.4 per
    fold), **110 of them as Normal**, 16 as Non-sperm; half of all 253 accepted errors, and
    no one reviews them.
  * *Exploratory class-conditional rule (union bound):* 32 accepted, all wrong by
    construction, since no predicted-Abnormal image was accepted: 29 as Non-sperm,
    discarded unseen, and 3 as Normal. A guarantee per predicted label says nothing about
    the true class.
* **Planning simulation** (models fixed, opened data; optimistic). At 95%, a fold certifies
  Abnormal with probability ≤ 0.09, even with half of each training fold for calibration.
  At 90% (25% split; grid from 0.85, chosen on these data), the probability is 0.64.

## 4. Decisions needed

1. **Class-conditional confirmation on SMIDS repeats 3-4.** The draft is kept outside the
   repository (`~/Documents/sperm-triage-drafts/`) and is unregistered.
   * *Options:*
     * 95%: power ≈ 0.
     * 90% per *predicted* label: power ≈ 0.73 for any Abnormal coverage, ≈ 0.24 for
       ≥ 20% (optimistic). This is below the target and says nothing per true class.
     * Neither.
   * *Cost:* ≈ 5.5 T4 h beyond the ≥ 11.4 of 16 approved hours already used, plus ≈ 2-3
     days of code (estimate).
   * **It cannot be undone:** these are SMIDS's last unused folds.
   * *Suggested default: don't run it.* At 95% per class its power is ≈ 0, and it would
     spend SMIDS's last unused partition. The draft stays uncommitted and repeats 3-4 stay
     unused. The paper reports the per-class accepted accuracies and the exploratory result
     instead.
2. **External test of the ViT-B (N2) observation.**
   * *Facts:*
     * N2 alone scored 94.45% vs the pool's 93.98% on set B, a gap of one image per repeat.
       This is post-hoc, and N2 still made 12.0 errors per repeat (10.8 allowed).
     * Its promotion did not replicate (S\* vs B +1.11 pts, p 0.40).
     * External data can show whether N2 holds in another laboratory, but not settle a
       0.5-pt gap.
   * *Cost:* a pre-registration before any data are opened; small GPU (N2's fold weights
     were not kept).
   * *Suggested default: future work, with no new runs.* No candidate is a clean match
     (annex): SCIAN, the closest, has 35 × 35 px crops, weak expert agreement and access by
     request only.
3. **Paper framing.**
   * *The claim is a certified triage rule, not a fusion advantage.* Ilhan & Serbes 8-view
     alone certifies 80.1% against T\*'s 81.7% (descriptive), and the pool vs its best
     single member was not tested.
   * *Tested:* on SMIDS, the pool certifies more than AniFA alone, the weakest member.
   * *Descriptive only:* LTT over SGR (81.7 vs 69.6%). HuSHeM: 95% not reached, gain over
     F1 not shown.
   * *Choose:* the lead (brief 10's A-D, or certified triage); and "the method". S\* (with
     N2) and T\* (without it) differ; only the G2 form has numbers on both datasets (92.87%;
     LTT 82.3%). The comparator stays AniFA, as pre-registered.
   * *The desktop application runs MobileNetV3:* disclose it, or port T\* (≈ 3.5 s per
     image on CPU).
   * *Default:* decide in the meeting; this blocks decision 4.
4. **The diffs.**
   * The held diff is untouched, and no 95b number is in manuscript text. Rewrite it after
     decision 3 (≈ 1-2 days).
   * `results_92.diff` is factual and independent of the held diff, and git can undo it.
     *Default:* apply it now.

**Still open from brief 10 §7:** weights and Zenodo DOI; novelty re-check; expert review of
the error taxonomy and SMIDS's borderline labels; a controlled reproduction if framing B.

---

### Annex: external data for decision 2

Read by a research agent from each primary paper or data page on 2026-10-15; **not re-checked
by me.** Every set differs from HuSHeM in stain, optics or labelling, so a drop would mix
domain and label shift. Matching class names does not mean matching definitions.

| Candidate | Maps to HuSHeM | Images and labels | Access |
| --- | --- | --- | --- |
| **SCIAN-MorphoSpermGS** (Chang et al. 2017) | All 4; drop Small | 1,060 heads in the public 2-of-3-agreement set (373 with full agreement, only 7 Pyriform); 35 × 35 px; modified H&E; Fleiss κ 0.36; the paper's best baseline 49% | Request form (cimt.uchile.cl/gold10); no licence stated |
| **Hi-LabSpermMorpho** (Aktaş et al. 2024) | All 4; drop 5 other head classes | Public "minimal" subset: 1,962 mapped whole-sperm patches (179/419/293/1,071), stain per image unknown; 2 experts, no agreement statistic; shares an author with SMIDS | Full set withheld; README link removed 2026-07-30; no licence; needs the group's agreement |
| **SMD/MSS** (Abdelkefi et al. 2025) | Normal (116) and Tapered (40) only | 1,000 whole-cell images, 37 patients, RAL stain, 3 experts | Public folder, custom non-commercial terms |

No other usable 4-class set was found (search not exhaustive):
* Chenwy has segmentation masks only.
* MHSMA is binary and greyscale.
* VISEM, SVIA and N-SEED are unstained, video, or lack head-shape labels.
* External-quality-assessment schemes hold only tens of images.
* At least one Kaggle-based set mixes in HuSHeM itself.
