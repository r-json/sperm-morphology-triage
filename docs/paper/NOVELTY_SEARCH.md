# Novelty search for paper D (skill `citation-verifier`)

Run on 2026-11-08 by the agent through the public APIs below. Raw outputs were inspected in
the session; every relevant hit is listed with how it differs from paper D. **Scopus, IEEE
Xplore and Google Scholar were not searched** (they need a login or block automated access).
The strings for a human to run are at the end. Until that search is done, every novelty
statement in the paper stays at "to our knowledge".

## Queries and sources

| Query | OpenAlex hits | Semantic Scholar | arXiv | PubMed |
| --- | --- | --- | --- | --- |
| sperm morphology selective prediction | 16,112 (top 8 off-topic biology) | rate-limited (HTTP 429) | - | - |
| sperm morphology conformal prediction | 2,393 (top 8 off-topic) | rate-limited | - | - |
| sperm morphology uncertainty referral expert | 2,342 | 34 (none relevant) | - | - |
| sperm morphology reject option | 2,646 (top 8 off-topic) | rate-limited | - | - |
| learn then test medical image classification | 399,219 (top 8 general) | rate-limited | - | - |
| certified selective classification medical imaging risk control | 16,219 | rate-limited | - | - |
| conformal triage medical imaging | 5,644 | rate-limited | - | - |
| SMIDS duplicate images | 1,872 | rate-limited | - | - |
| HuSHeM SMIDS data leakage | 3 | rate-limited | - | - |
| sperm morphology deep learning calibration | 1,440 | rate-limited | - | - |
| `"sperm morphology" AND (conformal OR selective OR uncertainty OR reject)` | - | - | 3 (none relevant) | - |
| `HuSHeM OR SMIDS` | - | - | 16 (4 on sperm morphology, none on referral) | - |
| `sperm morphology AND (conformal OR "selective prediction" OR "reject option" OR uncertainty) AND (deep learning OR neural network)` | - | - | - | 0 |
| `(HuSHeM OR SMIDS) AND sperm` | - | - | - | 11 (all accuracy studies except Zayman & İnceoğlu 2026) |

Crossref title searches for the reference list (2026-11-08) surfaced one more relevant work
(Angelopoulos et al. 2024, conformal triage).

## Relevant hits

| Work | What it does | How paper D differs |
| --- | --- | --- |
| Zayman & İnceoğlu, *Diagnostics* 16(20):3390, 2026-10-18, doi:10.3390/diagnostics16203390 | Audits SMIDS for duplicate images and labels and keeps **2,947 images** (as we do), with similarity-grouped nested CV. Compares a two-stage and a direct classifier, and accuracy of the images left after referring a **fixed number** (973) for review (93.67% / 94.48%) | **Partly covers contribution 3:** an independent SMIDS duplicate audit exists. Paper D must cite it and claim only what it adds: the per-fold leakage of a naive split (15.7 images), the label-conflict groups, same-cell near-duplicates, and the replication under a nested protocol. Their referral has no guarantee and a fixed volume; ours is a certified threshold with a stated per-fold guarantee |
| Angelopoulos et al., "Conformal Triage for Medical Imaging AI Deployment", medRxiv 2024, doi:10.1101/2024.02.09.24302543 | Conformal techniques that guarantee PPV/NPV for low- and high-risk groups of a black-box model, with an uncertain group; binary, clinical imaging | The closest methodological precedent for certified triage. Paper D uses Learn-then-Test fixed-sequence testing on multi-class accepted accuracy, in sperm morphology. Cite it as related work; it weakens any claim to novelty in *method* |
| Angelopoulos, Bates, Candès, Jordan, Lei, "Learn then Test", *Ann. Appl. Stat.* 2025, doi:10.1214/24-aoas1998 | The LTT framework paper D applies | Paper D is an application and an audit, not a new method |
| Lu et al., "Fair Conformal Predictors for Applications in Medical Imaging", AAAI 2022 | Conformal prediction sets in medical imaging (dermatology, mammography) | Sets, not referral; no sperm data |
| "Uncertainty-Aware Selective Prediction in Brain-Tumour MRI Classification", *Bioengineering* 2026, doi:10.3390/bioengineering13101184 | Confidence- and entropy-based selective prediction for a fine-tuned vision-language model; reports risk-coverage | No finite-sample guarantee; different domain |
| MEELF (Wei et al., SSRN 2026, doi:10.2139/ssrn.7324360) | 94.47% accuracy on a three-class sperm benchmark with stratified 5-fold CV | Accuracy study; no referral or guarantee. Note its protocol (stratified, not group-aware) when comparing numbers |
| Survey: "Deep Learning for Semen Analysis in Male Infertility", arXiv 2607.05311 (2026) | Review of AI sperm analysis, datasets and robustness | Check its sections on uncertainty and datasets by hand before submission |

## Verdict per contribution

| Contribution (DECISION.md) | Verdict |
| --- | --- |
| 1. Certified referral rule for sperm morphology (LTT, held-out confirmation) | **Novel as far as searched** for sperm morphology. The method is existing (LTT); conformal triage exists in other imaging. Write "to our knowledge, the first ... in sperm morphology" only after the human Scopus/IEEE search; until then "to our knowledge, no prior sperm-morphology study ..." |
| 2. Minimum calibration size explaining HuSHeM's 0% | **Novel as far as searched** as an analysis of these benchmarks; the arithmetic itself is standard (binomial tail) |
| 3. Benchmark integrity (SMIDS duplicates, leakage, near-duplicates, replication) | **Partially covered** by Zayman & İnceoğlu (2026): cite them for the duplicate audit. Keep as ours: the leakage simulation, near-duplicates, and the replication of published pipelines under a nested group-aware protocol |
| 4. Per-class audit of the certificate | **Novel as far as searched** (no per-class certificate analysis found in this domain) |

## For a human to run (Scopus, IEEE Xplore, Google Scholar)

- Scopus: `TITLE-ABS-KEY("sperm morphology" AND (conformal OR "selective prediction" OR "selective classification" OR "reject option" OR abstain* OR referral OR "risk control" OR "learn then test"))`
- Scopus: `TITLE-ABS-KEY((HuSHeM OR SMIDS) AND (duplicate* OR leakage OR "data integrity"))`
- IEEE Xplore (Command Search): `("All Metadata":"sperm morphology") AND ("All Metadata":conformal OR "All Metadata":"selective" OR "All Metadata":uncertainty OR "All Metadata":"reject")`
- IEEE Xplore: `("All Metadata":"learn then test" OR "All Metadata":"risk control") AND ("All Metadata":"medical image")`
- Google Scholar: `"sperm morphology" "conformal prediction"`; `"sperm morphology" "selective prediction"`; `"SMIDS" duplicate images`; `"learn then test" medical imaging triage`

Record the date, hit counts and every relevant hit in this file.
