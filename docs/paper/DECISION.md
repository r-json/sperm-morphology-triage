# Which paper to write (Phase 3)

**Decision (2026-11-08): D**, chosen by the researcher (Arjay N. Rosel). Adviser sign-off
(decision 3 of `docs/method/14`) is still pending.

2026-11-08. Venue: IEEE conference (`IEEEtran`), 6 pages + references. Inputs:
`docs/review/CODE_REVIEW.md`, `docs/method/10` (framing brief) and `14` (adviser update,
decision 3 = this decision), `docs/research/02`. Every number below is from those files or
was recomputed in Phase 1. **Novelty has not been searched yet** (Phase 6), so every
novelty score is provisional.

## Options

| | Story | Main evidence | Main weakness |
| --- | --- | --- | --- |
| **A. Reliability** (current manuscript) | Calibration, SGR referral and conformal sets for single CNNs, plus the SMIDS duplicate finding | SMIDS MobileNetV3-FT: SGR certifies 4/5 folds, 42.7% auto-classified over 5 folds (53.4% over the certified 4) at 98.1% selective accuracy; conformal LAC 90.0% coverage, 1.05 labels; 15.7 leaked test images per naive fold | Accuracy 79.2% (HuSHeM) / 87.8% (SMIDS), far below published figures; one seed; T fitted on the early-stopping split (M2); "leakage-free" false (C3); TS result misread (C1) |
| **B. AniFA method** | Training-free representation, invariant to rotation and reflection by construction | Level with fine-tuned CNNs on HuSHeM; 14 vs 48 changed predictions under rotation; CPU-only | 2.4-2.5 pt behind the CNNs on SMIDS (Holm p = 0.003); gain confounded with the shape features (M4); v1 unpurged (M3); robustness measured against frozen features only; slower inference |
| **C. Unified** (AniFA inside certified triage) | AniFA as the classifier under a certified referral layer | Already run in x95b: a calibration split carved inside each training fold (F/C/test, purged, asserted disjoint), no test fold touched. AniFA alone certifies 52.3% of SMIDS at the 95% target, 2 of 15 folds empty | AniFA is the weakest member; the 52.3% is the comparator in D. As a lead it reports the worse system |
| **D. Certified expert referral (recommended)** | A pre-registered, held-out certified triage rule on SMIDS; a quantified explanation of why HuSHeM cannot be certified; benchmark integrity as the protocol foundation | x95b confirmatory on unused SMIDS partitions: Learn-then-Test, fixed sequence, alpha = delta = 0.05 per fold. The fused system T\* auto-classifies **81.7% (SD 3.4), 15/15 folds certified**, pooled accepted accuracy 96.5%. Primary test vs AniFA +29.4 pt, p = 0.033 (pre-registered). Grid-free secondary: SGR +37.6 pt, Holm p = 0.017. HuSHeM: 0% certifiable, by arithmetic. Duplicates and replication (Kilic 96-97% -> 85.6-90.4% under a nested, group-aware protocol) | Per-class: Abnormal accepted accuracy 94.2%, with 110 true Abnormal accepted as Normal. The primary p depends on the corrected-t convention (0.054 at ratio 1/3, M1) and on the grid start (m1). 14/15 folds if delta is split over the 2 forms considered (m2). Members were fine-tuned on a GPU (Kaggle); the deployed app is not T\* (M6) |

## Scores (1 = poor, 5 = strong)

| | Novelty (provisional) | Soundness | Fit to 6-page IEEE | CPU cost to finish | Reviewer risk (5 = low) | Total |
| --- | --- | --- | --- | --- | --- | --- |
| A | 3 | 2 | 4 | 5 (post-hoc only) | 2 | 16 |
| B | 3 | 3 | 4 | 4 (one paired test) | 2 | 16 |
| C | 3 | 4 | 3 | 5 | 2 | 17 |
| **D** | **4** | **4** | **4** | **5** (post-hoc, < 1 CPU h) | **3** | **20** |

D scores higher on soundness because its headline was pre-registered, run once on
partitions never used before, and recomputed independently in Phase 1, and it uses one
protocol throughout (group-aware, near-duplicates purged). That avoids the two-protocol
mismatch (tension 1). It also turns tension 3 (HuSHeM cannot be certified) into a
contribution, and it does not rest on an accuracy comparison with the published state of
the art. A, B and C each lead with a weaker result. A also carries the most Phase 1
corrections.

## Recommendation: D

**Title (13 words):** *Certified Expert Referral for Sperm Morphology Classification: Guarantees on
SMIDS, Limits on HuSHeM*

**Contributions**
1. A certified referral rule (Learn-then-Test on a fused classifier), pre-registered and
   confirmed on held-out SMIDS partitions: 81.7% of images auto-classified, with accepted
   accuracy certified at >= 95% per fold, in 15 of 15 folds. The guarantee is stated
   exactly: per fold, population-level, over the classes as a whole. (Ch. 4, Table I, Fig. 2)
2. A quantified limit: the calibration size certification needs, as a function of the
   target and delta, compared with what HuSHeM (25-35 calibration images per fold) and
   SMIDS can supply. It explains HuSHeM's 0% instead of excusing it. (Fig. 3)
3. Benchmark integrity: SMIDS pixel duplicates (49 groups, 4 with conflicting labels, 15.7
   test images leaked per naive fold) and same-cell near-duplicates (89 SMIDS pairs). Two
   published pipelines re-run under a nested, group-aware protocol. (Ch. 3, Table II)
4. A per-class audit of the certificate: where it fails (Abnormal), and why a
   class-conditional guarantee is not reachable at this sample size (exploratory). (Fig. 4)

**Research questions.** RQ1: how much do duplicates and the protocol change reported
accuracy? RQ2: what share of SMIDS images can a certified rule auto-classify at >= 95%
accepted accuracy, compared with the AniFA comparator and with SGR? RQ3: how many
calibration images does certification need, and why does HuSHeM fall short? RQ4: does the
guarantee hold per class?

**Headline table:** SMIDS confirmatory results for T\*, its members, AniFA and SGR:
full-coverage accuracy, certified coverage (mean +- SD, folds certified), accepted accuracy,
and the tests with their conventions. **Figures:** (1) protocol and referral pipeline (F/C/test,
LTT); (2) accuracy-coverage curves with the certified operating points; (3) minimum
calibration size curve with HuSHeM and SMIDS marked; (4) per-class accepted accuracy and
referral rates.

**Still missing (all post-hoc on saved predictions, CPU, no training):**

| Analysis | Finding addressed | Estimate |
| --- | --- | --- |
| Minimum-n curve (target x delta x n_cal) for LTT and SGR | RQ3 | < 5 min |
| Sensitivities: corrected-t ratio 1/3; delta split over forms; grid start (descriptive) | M1, m1, m2 | < 10 min |
| Certificate with C images that have a near-duplicate twin in F removed, at a looser dHash | suspicion, C3 | < 10 min |
| Emit the x95b intervals (+2.8 to +56; 77.6-85.7; per class) from code | m3 | minutes |
| T\* vs its best single member (Ilhan-8, 81.7 vs 80.1%), reported as descriptive only | adviser decision 3 | < 5 min |

Total < 1 CPU hour of the 8 allowed. No extra seeds or GPU runs are needed.

**Goes elsewhere.** The reliability study (A: single-CNN calibration, conformal sets,
temperature bias) and AniFA (B) each become a second paper or a thesis chapter. AniFA stays
in D only as the pre-registered comparator. Class-conditional confirmation, external
validation (the N2 observation) and the fold-partition reproducibility trap go to future
work; the trap gets one sentence in Ch. 3.

**Conventions D needs (decided here unless you object).** (i) The corrected-t convention
stays as pre-registered (ratio 1/4), and the fit-set ratio is reported beside it. (ii) The
certification target (accepted accuracy >= 95%, alpha = delta = 0.05) is a protocol
parameter and appears in the paper. The internal accuracy-push targets (92% and 95% at full
coverage) do not, which keeps the rule in `docs/method/14`. (iii) The deployed desktop app
is disclosed as running MobileNetV3 with SGR, not T\* (M6).

**Adviser sign-off.** This is decision 3 of `docs/method/14`, still pending. If you choose D
now, I proceed and record it as the researcher's choice, pending the adviser.
