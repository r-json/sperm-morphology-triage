# R4 Meta-review, round 2 (Area Chair)

**Paper:** "Certified Expert Referral for Sperm Morphology Classification: Guarantees on SMIDS, Limits on HuSHeM"

**What I read:**
- All seven rendered pages (p-1 to p-7) and `main.pdf`.
- The LaTeX sources: `main.tex`, `chapters/*.tex`, `generated/*.tex` and `MANIFEST.csv`.
- Spot checks in `results/paper-v1/`, including a refit of my own from the released member probabilities. I wrote nothing in the repository.

There was no response letter, so every status below is judged from the revised text alone.

**Note on the item count:** the brief says my round-1 section 4 had 8 weaknesses, 3 of them major. The round-1 file actually lists 13: three major (1-3) and ten minor (4-13). I give a status for all 13 below.

## 1. Status of the round-1 weaknesses

| # | Round-1 item (severity) | Status now | Evidence (quote from the revised paper) |
|---|---|---|---|
| 1 | Headline guarantee stated as exact; K undefined; delta/2 quoted; no SD under the split (major) | **Resolved.** Small wording residue remains, see new item N3. | Abstract: "each nominally guaranteeing accepted accuracy of 95% or more ... Because the system was chosen on earlier partitions of the same images, the guarantee is approximate: splitting delta over the three fused forms considered lowered coverage to 74.2%, with one fold certifying nothing." Contribution 1: "(74.2% when delta is split over the fused forms considered)". Sec. IV-B now gives K: "(delta/2: T\* and G2, between which the final screen chose; delta/3: also F1) ... This split does not count the member variants or the grid start, so even it is approximate." Table III now shows "75.4 +/- 21.1" and "74.2 +/- 20.8". |
| 2 | Placeholders; availability not checkable (major) | **Open, but these are author-supplied items** (see section 3) | All five red markers are still there: "[VERIFY: author e-mail addresses]", "[VERIFY: Ilhan & Serbes published values against their own table; currently taken from Aktas et al.'s Table 7]", "[VERIFY: public repository URL]", "[VERIFY: Zenodo DOI for the weights]", "[VERIFY: wording against the venue's AI-use policy]". |
| 3 | RQ2 answer depends on an arbitrary grid constant (major) | **Declared limitation, now stated in the abstract.** No re-analysis was added, but my own check suggests the headline is robust (below). Downgraded to minor. | Abstract: "Coverage also depends on the threshold grid: starting it at 0.99 instead of 0.95 certified 16.5%." Sec. V: "Certified coverage depends on the score's scale through the grid". |
| 4 | When the grid was fixed: contradiction (minor) | **Resolved** | Sec. III-D: "was fixed before the calibration data of these partitions were seen." |
| 5 | Conclusion overclaims the effect of duplicates (minor) | **Resolved** | Sec. V: "SMIDS should be deduplicated before results on it are compared". |
| 6 | Nomenclature; "confirmed" used for two systems (minor) | **Partly.** "Confirmed" is now used only for T\*, but there is no system table, "earlier round" is unexplained, and G2 is ambiguous. | Sec. III-C: "tested against F1, the fused system of an earlier round of this study"; "G2 uses Ilhan and Serbes's pair over eight views". |
| 7 | Replication table lacks uncertainty and an original-protocol control (minor) | **Open (declared)** | Table I still gives ranges only. Sec. IV-A: "We did not run the pipelines under their original protocols, so the gap may also reflect our re-implementation." |
| 8 | Training and AniFA details incomplete (minor) | **Open** | Sec. III-C is unchanged: "on a cloud GPU"; AniFA is still one sentence. |
| 9 | Abstract per-class sentence omits the interval (minor) | **Open** | Abstract: "accepted Abnormal images were 94.2% correct." Body: "(95% CI [91.8, 96.7]): a point estimate below the target, with an interval that includes it." |
| 10 | Novelty search incomplete for an IEEE venue (minor) | **Open** | Sec. V: "The novelty search did not cover Scopus or IEEE Xplore." |
| 11 | Staining, acquisition and annotation not described (minor) | **Open** | Sec. III-A gives class lists only. |
| 12 | Figure details (minor) | **Partly.** Fig. 2 is fixed. Fig. 1 is not. The test-twin result is still only in the text. | Fig. 2: the legend no longer covers the "LTT minimum" label. Fig. 1: the legend still keys only a grey circle ("Certified operating point (LTT)"). The square (AniFA) and triangle (Ilhan-8) are not keyed, and the triangle still overlaps the T\* circle. Test-twin result: "left coverage at 81.6% and accepted accuracy at 96.4%" appears in the text only. Table III's "Twins" rows are the calibration-twin variant. |
| 13 | HuSHeM "limit" not scoped to alpha = delta = 0.05 (minor) | **Open** | Abstract: "no fold could certify anything, because certification needs at least 59 error-free accepted calibration images". Sec. V: "for a reason that can be computed before any model is trained: the calibration set is too small." The body does give "(29 at a 90% target)". |

**Summary of round-1 items:**
- Resolved: 3 (items 1, 4, 5).
- Declared and now framed in the abstract: 1 (item 3).
- Partly: 2 (items 6, 12).
- Open: 6 minor (items 7-11, 13).
- Author-supplied: 1 (item 2).

All three round-1 major items are resolved, declared, or moved into the author-supplied category.

**My own check on item 3** (descriptive; not in the paper):
- I refitted LTT from `results/paper-v1/smidsB_member_probs.csv.gz`, outside the repository.
- The paper's grids reproduce exactly:

  | System | Grid from 0.95 | Grid from 0.99 |
  |---|---|---|
  | T\* | 81.69% (SD 3.36), 0 empty folds | 16.48% (SD 34.14), 12 empty folds |
  | AniFA | 52.30%, 2 empty folds | 56.87%, 0 empty folds |

- I then used a scale-free fixed sequence instead: thresholds at calibration-score quantiles that give calibration coverage from 15% (or 20%, or 30%) up to 100% in 1% steps.

  | System | Quantile grid result |
  |---|---|
  | T\* | 81.39% (SD 3.17), 0 empty folds, pooled accepted accuracy 96.54%, for every start tested |
  | AniFA | 48.6-55.3%, 0-2 empty folds, depending on the start |
  | Ilhan-8 | 79.98%, 0 empty folds |

- So the collapse at 0.99 is an artifact of the raw-probability grid hitting the ceiling of T\*'s averaged scores. Under a scale-free grid, both the headline coverage and the direction of the primary comparison are unchanged.
- Caveat: quantiles taken from the unlabelled C scores make the hypothesis sequence depend on C. A strictly valid version would set the quantiles on F (or on its early-stopping split).
- The paper understates its own robustness here. One table row would turn a declared weakness into evidence.

## 2. New problems introduced or exposed by this revision

**Numbers agree across places.** I checked every abstract number against Tables II and III and the generated macros. All agree:

| Quantity | Value | Where it agrees |
|---|---|---|
| T\* coverage | 81.7% (SD 3.4) | Table II "81.7 +/- 3.4" |
| Pooled accepted accuracy | 96.5% | Table II |
| delta/3 split | 74.2%, 1 empty fold | Table III "74.2 +/- 20.8", Empty 1 |
| Grid from 0.99 | 16.5% | Table III "16.5 +/- 34.1", 12 empty |
| 15 folds | 15 | Table II caption |
| Accepted Abnormal accuracy | 94.2 | macro `CertAbnormalAccMean` = 94.2 |
| LTT minimum; HuSHeM calibration size | 59; 24-26 | Sec. III-D, IV-C |
| SMIDS duplicate groups; leaked images per fold | 49; 15.7 | Sec. III-A, IV-A |

Contribution 1 also quotes 74.2%, matching the abstract. Sec. IV-B's "1.6 points" equals 81.7 - 80.1.

**No contradiction remains** between abstract, contributions, body and conclusion on the status of the guarantee.

**Small new issues** (all minor; listed as N1-N4 in section 4):
- **N1. Table III caption vs Sec. III-E disagree on what was registered when.**
  - The caption says "Registered after the confirmatory result; run once." That reads as covering every row, including "Confirmatory" (pre-registered) and possibly the "t ratio" rows.
  - Sec. III-E separates the fit-set ratio from "the other sensitivity and exploratory analyses [which] were registered after the confirmatory result was known".
- **N2. Fig. 2's x-axis has a point at 583 that the text and caption do not explain.** The text says subsampling went "to sizes from 25 to 400". The 583 point is evidently the full split, the unsubsampled confirmatory result.
- **N3. Residual exact-sounding wording outside the abstract.**
  - Title: "Guarantees on SMIDS".
  - Sec. V: "auto-classified most images at a certified accepted accuracy".
  - Sec. IV-E: "handles most images at a stated error rate".
  - Abstract: "which leak 15.7 test images per fold into training". The test images are not moved; they have a pixel-identical copy in training.
- **N4. Provenance coupling and release scope.**
  - Sec. IV-A attributes "An independent audit also reduced SMIDS to 2,947 images [17]" through the authors' own macro `\DataSmidsKept`. Any change to their own count would silently change a claim about another paper. Type it from [17] (and allowlist it) or use a separate macro.
  - The availability statement says probabilities of "every member" are released. Sec. III-F covers only "all 30 certificates (T\* and AniFA, every fold)", which are SMIDS only. Say whether the HuSHeM per-image probabilities are released.

**Layout and format: compliant.**
- The PDF is 7 pages, US letter, IEEEtran, with all 26 fonts embedded.
- The body (Conclusion, Data and Code Availability, Use of AI Tools, Acknowledgment) ends in the left column of page 6, and the references run onto page 7, which is allowed.
- `main.log` shows 0 overfull boxes, no undefined references, and one harmless underfull hbox.
- Tables II and III and Figs. 1-3 are readable at print size.
- The page budget is still exhausted. Any additions (for example the quantile-grid row or a system table) must be offset by cuts.

## 3. Author-supplied placeholders (rated separately from the science)

1. Title block: "[VERIFY: author e-mail addresses]".
2. Table I caption: "[VERIFY: Ilhan & Serbes published values against their own table; currently taken from Aktas et al.'s Table 7]". This is a primary-source check of two published numbers.
3. Data and Code Availability: "[VERIFY: public repository URL]".
4. Data and Code Availability: "[VERIFY: Zenodo DOI for the weights]".
5. Use of AI Tools: "[VERIFY: wording against the venue's AI-use policy]".

Related, also author-side: if the venue is double-blind, the author block, the acknowledgment and "commit 571fb52, 2026-10-13" must be anonymised, and the repository link must be an anonymised mirror. The reproducibility claims (released probabilities, pre-registration commit) can only be checked once item 3 is a working link. I have rated the science on the assumption that the release matches what I could inspect locally.

## 4. Remaining weaknesses

1. **Grid dependence is declared but not tested with the obvious fix.** (minor; was major)
   - Location: Sec. IV-B, Table III, Sec. V.
   - Quote: "The certified coverage therefore depends on the scale of the score as well as on how well it ranks errors."
   - Fix: add one Table III row for a fixed sequence on score quantiles, with the quantiles set on F, or report a temperature-calibrated fused score. My refit (section 1) suggests T\* stays at about 81% with 0 empty folds. If confirmed, change the abstract sentence to say the 0.99 collapse is an artifact of the raw-probability grid.

2. **Abstract per-class evidence is the weakest available.** (minor)
   - Location: Abstract.
   - Quote: "accepted Abnormal images were 94.2% correct."
   - Fix: add "(95% CI 91.8-96.7)", or replace it with the stronger evidence: "accepted predictions of Abnormal were below the target in 10 of 15 folds, and a class-conditional rule certified that class in none."

3. **System nomenclature is still dense, and G2 is ambiguous.** (minor)
   - Location: Sec. III-C.
   - Quotes: "G2 uses Ilhan and Serbes's pair over eight views"; "F1, the fused system of an earlier round of this study".
   - Problem: G2 reads like the single Ilhan-8 system, which certified 80.1%. G2 is in fact the three-member fusion with Ilhan-8 in place of Ilhan-plain, which certified 82.3% in Table II.
   - Fix: write "G2 is T\* with Ilhan and Serbes's pair over eight views in place of Ilhan-plain". Explain "earlier round" in a clause (the pre-registered screen on earlier partitions). Ideally add a four- or five-row system key as a footnote to Table II.

4. **Replication without uncertainty or an original-protocol control.** (minor; declared)
   - Location: Table I, Sec. IV-A.
   - Quote: "We did not run the pipelines under their original protocols, so the gap may also reflect our re-implementation."
   - Fix: add fold SDs or CIs to Table I.

5. **Training and model details incomplete.** (minor)
   - Location: Sec. III-C.
   - Quotes: "on a cloud GPU"; "AniFA is our classifier without network fine-tuning: frozen DINOv2 ViT-S/14 features ...".
   - Fix: give the optimiser, learning rate and schedule, augmentation, GPU type and framework versions. A pointer to a named config file in the release is enough.

6. **Novelty search gap declared instead of closed.** (minor)
   - Location: Sec. V.
   - Quote: "The novelty search did not cover Scopus or IEEE Xplore."
   - Fix: run the IEEE Xplore and Scopus search before submitting to an IEEE venue, then report the result or delete the sentence.

7. **Dataset acquisition and annotation not described.** (minor)
   - Location: Sec. III-A.
   - Problem: staining, magnification, annotation criteria, number of annotators and agreement are all missing.
   - Fix: one sentence from [5], [6], [27], [28]. Where the dataset papers do not report this, say so.

8. **Fig. 1 legend; test-twin result only in text.** (minor)
   - Location: Fig. 1; Sec. IV-B.
   - Problem: the legend shows only a grey circle. The AniFA square and Ilhan-8 triangle are not keyed, and the triangle overlaps the T\* circle.
   - Fix: key each marker by colour and shape, and offset or outline the overlapping markers. Add "(not in Table III)" after the test-twin numbers, or add a row.

9. **HuSHeM limit not scoped.** (minor)
   - Location: Abstract; Sec. V.
   - Quote: "certification needs at least 59 error-free accepted calibration images".
   - Fix: add "at a 95% target and delta = 0.05". (HuSHeM's 24-26 calibration images also fall below the 90% floor of 29, so the conclusion holds either way.)

10. **N1. Registration timing ambiguous in Table III.** (minor)
    - Location: Table III caption vs Sec. III-E.
    - Quote: "Registered after the confirmatory result; run once."
    - Fix: "Rows below Confirmatory and the t-ratio rows were registered after the confirmatory result", or mark the pre-registered rows explicitly.

11. **N2. Unexplained 583 point in Fig. 2.** (minor)
    - Location: Fig. 2 caption; Sec. III-D ("to sizes from 25 to 400").
    - Fix: add "rightmost point: full calibration split (no subsampling)" to the caption.

12. **N3. Residual exact-sounding wording.** (minor)
    - Location: title; Sec. IV-E; Sec. V; abstract.
    - Quotes: "Guarantees on SMIDS"; "at a stated error rate"; "at a certified accepted accuracy"; "leak 15.7 test images per fold into training".
    - Fix: "at a nominally certified accepted accuracy". "Guarantees" in the title is acceptable given the abstract, but "Certified Referral on SMIDS" would be safer. For the abstract: "put 15.7 test images per fold next to a pixel-identical copy in training".

13. **N4. Provenance coupling and release scope.** (minor)
    - Location: Sec. IV-A; Data and Code Availability; Sec. III-F.
    - Quotes: "An independent audit also reduced SMIDS to 2,947 images [17]"; "the per-image calibration and test probabilities of every member".
    - Fix: decouple the cited count from the authors' own macro. State whether the HuSHeM probabilities are in the release.

**Count, excluding author-supplied placeholders: fatal 0, major 0, minor 13.**

## 5. Scores

These assume the five placeholders are resolved and the release matches what I could inspect.

- **Overall: 4 / 5.**
- **Confidence: 4 / 5.** I checked every abstract number against the tables and macros, and independently reproduced the headline certificate and two sensitivity rows. I did not verify the references against primary sources.
- **Recommendation: accept.**

**Rationale:**
- The three major issues from round 1 are gone or reduced to declared, abstract-level caveats:
  - The guarantee is called "nominally" and "approximate" wherever it is headlined.
  - K is stated and the delta/3 figure is quoted.
  - The grid dependence is stated up front.
- My own scale-free refit suggests the headline coverage is not an artifact of the grid.
- What remains is presentation and completeness: per-class wording in the abstract, the nomenclature, training details, figure keys, and dataset description. None of it changes a claim.
- Methodological novelty is modest. This is a standard LTT fixed-sequence application, and the duplicate audit partly overlaps Zayman and Inceoglu (2026), which is cited. The value lies in a careful, reproducible and candid case study of what a finite-sample referral guarantee delivers, and fails to deliver, on small medical-imaging benchmarks. That fits a trustworthy-ML or medical-imaging conference.
- Strongly encouraged for the camera-ready: weakness 1 (one Table III row), weakness 2 (abstract per-class sentence) and weakness 3 (the G2 definition).
