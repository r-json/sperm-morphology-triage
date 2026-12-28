# Review response: paper D (Phase 8, round 1)

Reviews: `docs/paper/reviews/R1.md` (methods and statistics, 3/5), `R2.md` (reproducibility,
3/5), `R3.md` (clinical domain, 2/5). Each reviewer was a fresh subagent that saw only the
rendered PDF, `paper/` and `results/` (R2 also read the number generators). None saw the
drafting conversation, `DECISION.md`, `PLAN.md` or another review. The meta-review (R4) is in
`docs/paper/reviews/R4.md`.

**Checked against the files first.** The two factual errors that two reviewers found
independently were confirmed before any text changed:

- HuSHeM's certificates use the 15% early-stopping split, labelled approximate
  (`results/method/x95b/setB_confirmatory.json`, `certificates_approximate`, "S\* (85%)";
  `method/heldout95b.py` docstring). The paper had described a 25% split $C$.
- T\* = AniFA + Kılıç-SVM-8 + Ilhan-**plain** (`results/method/x95b/systems_fixed.json`).
  "Its best member" was Ilhan-8, which is not a member.

**New analyses.** P6-P9 were pre-registered in `EXPERIMENTS.md` (2026-11-10) before they
ran, registered as post-hoc, and run once in 16 s with no training
(`scripts/paper_revision_d.py` -> `results/paper-v1/paper_d_revision.json`,
`smidsB_member_probs.csv.gz`). Every expectation held. No reported number changed. Every new
number is a macro in `reporting/numbers.py`.

Action codes: **T** text changed, **A** new analysis, **L** declared limitation, **R** rebuttal
with evidence, **O** open (needs the authors).

## Fatal and major items

| ID | Reviewer | Objection | Action | Location in the paper |
| --- | --- | --- | --- | --- |
| R1-W1 | R1 | "Confirmed on partitions never used before" overstates independence: the same images informed the design, and $\delta/K$ undercounts the choices | **T + L.** "Never used before" removed everywhere (abstract, contributions, Sec. II, III-B, conclusion), replaced by "new partitions of the same images, opened once". Sec. III-C now lists what was chosen on earlier partitions (member forms, pooling, score, grid start). Sec. IV-B and the Limitations say the $\delta$ split covers only the fused forms, so even it is approximate, and only new data would remove this. A count K over every variant is not given: it cannot be reconstructed honestly after the fact | Abstract; Sec. I; II; III-B; III-C; IV-B; V |
| R1-W2 | R1 | The abstract gives only the uncorrected certificate; "every one of the 15 folds ... with probability" reads as simultaneous | **T.** The abstract and contributions now give the $\delta/2$ result (75.4%, one empty fold) next to 81.7%. Eq. (2) says "per fold, not jointly over folds", and IV-B says each fold holds on its own, so an occasional fold below target is expected | Abstract; Sec. I; III-D; IV-B |
| R1-W3, R2-W3 | R1, R2 | HuSHeM protocol misdescribed (25% $C$ vs the 15% early-stopping split) | **T** (verified in the files). Sec. III-B describes HuSHeM as run: no separate $C$, members fitted on the fold minus its 15% early-stopping split, and LTT on that split with twins removed, so the certificates are approximate. IV-C says so too and adds that a 25% split would also hold fewer than 59 | Sec. III-B; IV-C; V |
| R1-W4, R2-W5 | R1, R2 | T\*'s Ilhan member is single-view; the "best member" comparator (Ilhan-8) is not a member | **T** (verified). III-C names the members exactly (Kılıç-SVM-8, Ilhan-plain). IV-B reports each member's own certified coverage (52.3 / 56.2 / 73.4%; macros from `smidsB_members.csv`) and calls Ilhan-8 "the strongest single system screened (not a member)" | Sec. III-C; IV-B |
| R1-W5 | R1 | The primary test (T\* vs its weakest member) is weak by design and fragile | **T + L.** The same sentence now says the test is a weak check by design and passes only under the pre-registered convention. The certificate is the headline; the test is secondary in the abstract. The pre-registered hypothesis cannot be changed after the fact | Sec. IV-B; V |
| R1-W6 | R1 | The grid on the raw score makes coverage depend on the score's scale | **T + L.** IV-B explains the 0.99 failure (T\*'s averaged probabilities rarely reach it) and states that certified coverage depends on the score's scale as well as on ranking. The Limitations and Future work propose a quantile grid or a calibrated fused score. No redesigned grid was run: that would be a new method chosen after seeing the data | Sec. IV-B; V |
| R1-W7 | R1 | The abstract says both pipelines fell well below their published accuracy; only Kılıç's did. Protocol vs re-implementation is not separated | **T + L.** Abstract, discussion and conclusion now say "one of two". IV-A says the pipelines were not run under their original protocols, so the gap may also reflect re-implementation. The Table I caption states the protocol of its runs (see R2-W6) | Abstract; Sec. IV-A; IV-E; V; Table I |
| R1-W10, R2-W4 | R1, R2 | F1, G2, the HuSHeM fused system and AniFA undefined; "training-free" is misleading | **T.** III-C defines AniFA (frozen DINOv2 ViT-S/14 features over head-mask orientation frames, shape descriptors, nested logistic stacking; "without network fine-tuning"), F1, G2 and S\* (G2 + DINOv2 ViT-B/14), and says that member probabilities are not recalibrated before averaging | Sec. III-C; IV-C |
| R2-W1 | R2 | The headline certificate cannot be re-derived from released files (`_parts/*.npz` is ignored) | **A (P9).** `results/paper-v1/smidsB_member_probs.csv.gz` (17,586 rows: calibration and test probabilities of every T\* member and Ilhan-8; 1.9 MB; deterministic gzip). LTT refitted from it alone reproduces all 30 committed certificates. III-F and the availability statement say so. `paper_posthoc_d.py` (P1-P3 subsampling) still reads `_parts`: see open items | Sec. III-F; Data and Code Availability |
| R2-W2 | R2 | Repository URL, weights DOI and author e-mails are placeholders | **O.** Authors' decision (`READINESS.md` sections 2 and 4). `make submission` fails while they remain | Title block; Data and Code Availability |
| R2-W6 | R2 | Table I's protocol claim does not match its runs (no calibration split; SMIDS runs not purged; overlapping partition sets; second-hand published values) | **T + O.** The caption now states: range over three HuSHeM and two overlapping SMIDS partition sets, group-aware folds and nested selection, no calibration split, SMIDS runs not purged of near-duplicates. The Ilhan & Serbes values stay `\verify` until checked against the primary paper | Table I; Sec. IV-A |
| R2-W7 | R2 | Not enough to retrain the GPU members | **T + A.** III-C gives the training settings as macros from the run metadata (224 px, batch 32, 3 warm-up epochs, at most 30 epochs, patience 6, one seed per fold, cloud GPU). The per-image probabilities (P9) make the certificates checkable without retraining. Bit-exact GPU retraining is not claimed | Sec. III-C; III-F |
| R1-W16, R2-W8 | R1, R2 | Pre-registration is not verifiable; the sensitivity analyses were registered after the result was known | **T + L.** III-B cites the pre-registration commit (571fb52, 2026-10-13; results committed 2026-10-14 in a4127ed) and says the timestamps are the repository's own. III-E and Table III now say that the sensitivity and exploratory analyses were registered after the confirmatory result was known, and that their $p$-values are descriptive. An OSF or Zenodo snapshot is an open item | Sec. III-B; III-E; Table III; V |
| R3-W1 | R3 | Per-cell guarantee at a balanced class mix is never translated to the per-sample normal-forms share | **A (P6, P7) + T + L.** New paragraph "What it means for a sample" (IV-D). Exploratory and model-based (per-class rates assumed to carry over): at 5% normal forms, accepted accuracy 94.3% and normal-forms share from accepted cells 10.1% (8.5% if an expert reads the referrals correctly); at 10%, 15.1% (13.2%). The abstract states "per image at the dataset's class mix, not per class or per sample". Future work: a per-sample guarantee. The WHO reference limit was not quoted (not verified) | Abstract; Sec. I; III-D; IV-D; V |
| R3-W2 | R3 | Workload saving asserted but not quantified | **A (P6d) + T.** About 44.2 of every 200 sperm cells referred (fold range 26.4-57.2). The Discussion says time saving was not measured, and the workload claim was replaced | Sec. IV-D; IV-E; V |
| R3-W3 | R3 | Labels do not match WHO categories; Non-sperm inflates the headline | **T + A (P6a).** III-A: HuSHeM shows only the head (its Normal means a normal head); SMIDS has one Abnormal class and a Non-sperm class that is not a morphology category. IV-D gives sperm-only coverage 77.9% and accepted accuracy 95.3%. Annotator protocol and agreement: not reported in the paper (the dataset papers were not re-read for it); see open items | Sec. III-A; IV-D |
| R3-W4 | R3 | The clinical motivation is not supported by its citations | **T.** Two primary studies on manual variability were added after reading their abstracts: Barroso et al. 1999 (*Hum Reprod*, "high inter-laboratory variability for the manual method") and Ombelet et al. 1998 (*Arch Androl*, multicentre reproducibility). Paragraph 2 is recast around per-sample reporting. The unsupported "which has motivated automatic classification" was removed | Sec. I |
| R3-W5 | R3 | Single source, image-level folds, no patient identifiers; what "certified" means for another laboratory | **T + L.** III-A states that neither release carries patient or slide identifiers. The Limitations say cells of one patient may be in both $C$ and test. The Discussion says a laboratory would have to calibrate on its own expert-labelled cells. Stain and acquisition details were not added (not checked in the dataset papers) | Sec. III-A; IV-E; V |

## Minor items

| ID | Reviewer | Objection | Action | Location |
| --- | --- | --- | --- | --- |
| R1-W8 | R1 | Abnormal 94.2% "below the target", but the CI includes 95%; the other error direction and precision are missing | **T + A (P6b, c).** "A point estimate below the target, with an interval that includes it"; 87 Normal -> Abnormal against 110 Abnormal -> Normal; predicted-Abnormal precision 94.4%, below target in 10 of 15 folds; differential referral named as a cause of bias | Sec. IV-D |
| R1-W9 | R1 | "Requirement for data collection rather than model design" overgeneralizes | **T.** The floor of 59 follows from $\alpha$, $\delta$ alone (29 at a 90% target); "several hundred" is a property of these scores | Sec. III-D; IV-C |
| R1-W11 | R1 | The guarantee statement needs i.i.d. sampling and a convention for "nothing accepted" | **T.** "If $C$ and future images are independent draws from the same distribution (the dataset's images at its class mix)"; when nothing is accepted, the rule makes no claim; SGR uses a "binomial-tail (Clopper-Pearson)" bound | Sec. III-D |
| R1-W12, R2-W9 | R1, R2 | "SGR needs 94 at n = 35": no split has 35 | **T.** Now "at n = 25, about the size of a HuSHeM calibration split, SGR needs 90" (macro from `p1_min_n_analytic.csv`) | Sec. III-D |
| R1-W13 | R1 | Testing hierarchy and families | **T.** Secondary tests are Holm-adjusted among themselves and read only after the primary; sensitivity and exploratory $p$-values are descriptive | Sec. III-E |
| R1-W14 | R1 | One seed per fold; image-level folds | **L.** Both in the Limitations | Sec. V |
| R1-W15 | R1 | Near-duplicate check on C only, not on test images | **A (P8).** Test images with a twin in $F$ removed (7.3 per fold at dHash <= 8, 39.3 at <= 10): coverage 81.6%, accepted accuracy 96.4% at the looser distance | Sec. IV-B |
| R1-W17 | R1 | Fig. 1 caption explanation is wrong | **T.** "The points need not lie on the pooled curves, because each fold has its own threshold" | Fig. 1 |
| R1-W18, R3-W8 | R1, R3 | Placeholders in the PDF | **O.** See `READINESS.md` | - |
| R1-W19 | R1 | Related work misses conformal risk control and class-conditional conformal | **T.** Conformal risk control (arXiv 2208.02814, verified on OpenAlex) and Mondrian conformal prediction (Vovk et al.) added | Sec. II |
| R2-W9 | R2 | "One script" true only for the last step; some hand-typed values | **T.** III-F now says that the results come from several pipelines and that the last step is one script. Subsampling sizes and draws, dHash thresholds, the alternative grid start, the 90% target and the training settings are macros now | Sec. III-D, III-F, IV-B, IV-C |
| R2-W10 | R2 | Interval method not stated | **T.** "The 95% CIs for fold means use the same [corrected] variance" | Sec. III-E |
| R2-W11, R3-W7 | R2, R3 | The app's "certified" label; "certified" may read as regulatory | **T + O.** The abstract defines the certificate as statistical, not regulatory. The availability statement says the app's threshold was certified on one fold of an earlier protocol. Relabelling in the app and README is open | Abstract; Data and Code Availability |
| R2-W12 | R2 | Licence holder is a project name, not the authors | **O.** Authors' decision | - |
| R3-W6 | R3 | 95% target not justified clinically | **T.** "The target of 95% is an illustration, not a clinical requirement" | Sec. III-D |
| R3-W9 | R3 | Expert error not modelled | **T + L.** "Referred cells are the hard ones, on which experts may also disagree"; listed in the Limitations | Sec. IV-E; V |

## Area chair, round 1 (`reviews/R4.md`: weak accept, 4/5; 0 fatal, 3 major)

R4 read R1-R3 and the revised paper (not this response). It refitted the certificates
independently from `smidsB_member_probs.csv.gz` and matched the paper (81.69%, SD 3.36, 0
empty folds; delta/2 75.38%, delta/3 74.19%).

| ID | Objection | Action | Location |
| --- | --- | --- | --- |
| R4-1 (major) | Abstract and contributions call the guarantee exact; the Limitations call it approximate; K not stated; the abstract quoted the more favourable delta/2 | **T.** "Nominally guaranteeing" and "the guarantee is approximate" in the abstract; abstract and contributions now quote delta/3 (74.2%, three fused forms); IV-B names the forms (delta/2: T\* and G2, between which the final screen chose; delta/3: also F1); Table III adds the SD of every coverage cell (macros) | Abstract; Sec. I; IV-B; Table III |
| R4-2 (major) | Five `\verify` placeholders; reproducibility claims rest on an unreachable repository | **O** (authors) | `READINESS.md` |
| R4-3 (major) | RQ2's answer depends on the grid start | **T + L.** The abstract now says it: starting the grid at 0.99 instead of 0.95 certified 16.5%. The first contribution names the grid among the sensitivities. A scale-free grid is future work (not run: it would be a method chosen after seeing the results) | Abstract; Sec. I; IV-B; V |
| R4-4 (minor) | "Grid fixed before any calibration data were seen" vs grid start chosen on earlier partitions | **T.** "Fixed before the calibration data of these partitions were seen" | Sec. III-D |
| R4-5 (minor) | "Needs deduplication before any result can be trusted" overclaims | **T.** "SMIDS should be deduplicated before results on it are compared" | Sec. V |
| R4-6 (minor) | "Confirmed" used for F1 and T\*; many system names | **T + L.** F1 is now "the fused system of an earlier round of this study"; no system table (no room) | Sec. III-C |
| R4-7 (minor) | Table I lacks uncertainty and an original-protocol control | **L.** Declared in IV-A | Sec. IV-A |
| R4-8 (minor) | Training and AniFA details incomplete | **L.** Pointer to the run metadata in the release; see open items | Sec. III-C, III-F |

## Area chair, round 2 (`reviews/R4_round2.md`: **accept**, conditional on the placeholders; 4/5)

0 fatal and 0 major items remain, excluding the author-supplied placeholders. All abstract
numbers were checked against Tables II and III. This meets the skill's stop rule, so there is
no round 3. The four new minor items were fixed in text:

| ID | Objection | Action |
| --- | --- | --- |
| N1 | Table III caption implied every row was registered after the result | Caption: "Confirmatory row pre-registered; the others registered after the confirmatory result was known; each run once" |
| N2 | Fig. 2's point at 583 unexplained | Caption: "Rightmost point: the full calibration splits (581-585 images)" (macros) |
| N3 | Exact-sounding wording left; "leak test images into training" | Conclusion "nominally certified"; Discussion "a stated, approximate error rate"; abstract "a naive split puts 15.7 test images per fold next to a copy in training" |
| N4 | Zayman & İnceoğlu's count came from our own macro; release scope of probabilities | "An independent audit reached the same deduplicated count [17]"; availability statement: "every member of the SMIDS system" |

The other R4 round-2 minors (system table, Table I uncertainty, training and AniFA detail,
title wording "Guarantees") are declared or left to the authors. There is no page room for
additions without cuts.

## Not done, with reasons

- **A K-corrected certificate over every variant tried (R1-W1)** and **a redesigned grid
  (R1-W6):** both would choose a method after seeing the test results. They are declared as
  limitations and future work instead.
- **Running the published pipelines under their original protocols (R1-W7, R1 Q8):** GPU
  work that is not in the compute budget. The gap is described as possibly also caused by
  re-implementation.
- **Multi-seed retraining (R1-W14):** GPU. Declared.
- **WHO reference values, stain and annotator details (R3):** not quoted, because they were
  not verified from the sources.

## Open items for the authors (also in `READINESS.md`)

1. Repository URL, Zenodo DOI and what the weights archive contains; author e-mails;
   licence holder.
2. Ilhan & Serbes's published values against their own table.
3. A public, timestamped snapshot (Zenodo/OSF) of the x95b pre-registration commit 571fb52.
4. The `_parts/*.npz` archive (373 MB), needed by the P1-P3 subsampling scripts, on Zenodo.
5. The dataset papers' labelling protocol (criteria, annotators, agreement), and the stain
   and acquisition details.
6. Relabel the desktop app's certificate (protocol, fold, n_cal) in the app and README.
