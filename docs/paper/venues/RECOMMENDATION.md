# Journal Targeting Recommendation

Evaluated across all 7 shortlisted journals (verified via live web search on 2026-12-28; all
unconfirmed portal specifics are tagged `[VERIFY]`).

## Ranking Matrix

| Venue | Publisher | Free ($0) Route | Scope Fit for Paper D | Desk-Reject Risk | Template | Recommendation |
| --- | --- | --- | --- | --- | --- | --- |
| **Computer Methods and Programs in Biomedicine (CMPB)** | Elsevier (Q1/SCIE/PubMed) | Hybrid (Subscription) | **Best** — formal computing methods, clinical decision support, open-source reproducible software | Low--Moderate | `elsarticle` | **Primary target** |
| **Biomedical Signal Processing and Control (BSPC)** | Elsevier (Q1/SCIE/PubMed) | Hybrid (Subscription) | **Strong** — medical imaging + prior SMIDS literature (Ilhan & Serbes 2022) | Low--Moderate | `elsarticle` | **Backup #1** (same Elsevier template) |
| **Medical & Biological Engineering & Computing (MBEC)** | Springer (Q1/Q2, SCIE) | Hybrid (Subscription) | Good — biomedical engineering & medical AI | Moderate | `sn-jnl` | Backup #2 |
| **Journal of Imaging Informatics in Medicine (JIIM)** | Springer (Q1/SCIE) | Hybrid (Subscription) | Good — clinical workflow focus, more radiology-skewed | Moderate | `sn-jnl` | Alternative |
| **Computerized Medical Imaging and Graphics (CMIG)** | Elsevier (Q1/SCIE) | Hybrid (Subscription) | Good — high bar for imaging architecture novelty | Higher | `elsarticle` | Stretch |
| **Computers in Biology and Medicine (CBM)** | Elsevier (Q1/SCIE) | Hybrid (Subscription) | Moderate — explicitly screens out non-SOTA-beating ML papers | High | `elsarticle` | Not recommended first |
| **Philippine Journal of Science (PJS)** | DOST-STII (Scopus/SCIE) | **Diamond OA ($0, no paywall)** | Good — multidisciplinary national flagship | Low | MS Word | **Diamond OA backup** |

## Why CMPB (Primary) + BSPC (Backup #1) + PJS (Diamond OA Backup)

1. **CMPB matches our exact contributions.** Paper D's strengths are statistical risk control
   (Learn-then-Test / SGR), a quantified calibration-size theorem/empirical floor, benchmark
   leakage auditing, honest per-class failure reporting, and a tested, SHA-256-reproducible
   open-source software package (`spermtriage`) with desktop and web prototypes. CMPB explicitly
   welcomes formal biomedical computing methodologies and demonstrable software tools rather
   than demanding raw leaderboard-chasing accuracy gains.
2. **Zero-friction fallback to BSPC.** Both CMPB and BSPC use Elsevier's `elsarticle` format,
   CRediT author statements, Highlights, Graphical Abstract, and Elsevier's Generative AI
   declaration. BSPC also published prior SMIDS papers directly cited in our replication table,
   giving strong subject familiarity if CMPB transfers or rejects.
3. **Zero-cost open-access option via PJS.** If the team or institution requires immediate open
   access without an APC, PJS (DOST-STII) is Scopus/SCIE-indexed Diamond OA (convert the
   finalized LaTeX manuscript to MS Word via `pandoc` + manual formatting check).

## Conversion Strategy

The journal manuscript is prepared on branch `paper/journal-cmpb` (branched from the finalized
conference/repo branch) in Elsevier full-length research article structure (`elsarticle`-compatible
layout, Highlights, Graphical Abstract, expanded Background/Methodology/Results/Discussion
integrating our existing P1--P9, main CPU reliability study, AniFA context, and software
architecture — with **zero new experiments** and **zero hand-typed numbers**).
